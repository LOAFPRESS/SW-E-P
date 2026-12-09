"""Rebuild the adoption census, gold dataset and Table VII evaluation from Zenodo."""

import argparse
import csv
import hashlib
import json
import statistics
import re
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from swep.data.zenodo import GOLD_LABELS, SAMPLES, build_gold_records, parse_comment_url, write_jsonl
from swep.errors import DataValidationError
from swep.paper_evaluation import score_groups, source_mean


# Paper Tables II and IV, in tool ID order. Directory names follow the appendix.
ACTIONS = [
    ("anc95_ChatGPT-CodeReview", "file"), ("mattzcarey_code-review-gpt", "file"),
    ("coderabbitai_ai-pr-reviewer", "hunk"), ("aidar-freeed_ai-codereviewer", "hunk"),
    ("kxxt_chatgpt-action", "PR"), ("cirolini_genai-code-review", "PR"),
    ("truongnh1992_gemini-ai-code-reviewer", "hunk"), ("feiskyer_ChatGPT-Reviewer", "PR"),
    ("adshao_chatgpt-code-review-action", "PR"), ("tmokmss_bedrock-pr-reviewer", "hunk"),
    ("Integral-Healthcare_robin-ai-reviewer", "PR"), ("presubmit_ai-reviewer", "hunk"),
    ("gvasilei_AutoReviewer", "file"), ("unsafecoerce_chatgpt-action", "hunk"),
    ("magnificode-ltd_chatgpt-code-reviewer", "file"), ("ca-dp_code-butler", "PR"),
]
OPTIONAL_SETTINGS = ("task_config_parameter", "task_trigger_parameter", "input_file_setting",
                     "model_env", "model", "model_parameter", "prompt", "prompt_setting", "output_setting")


def read_csv(path, required):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = set(required) - set(reader.fieldnames or ())
        if missing:
            raise ValueError("%s lacks columns %s" % (path, sorted(missing)))
        return list(reader)


def index_rows(rows, column, context, casefold=False):
    result = {}
    for row in rows:
        key = (row[column] or "").strip()
        if casefold:
            key = key.casefold()
        if not key or key in result:
            raise ValueError("%s: empty or duplicate %s %r" % (context, column, key))
        result[key] = row
    return result


def require_same_keys(expected, actual, context):
    expected, actual = set(expected), set(actual)
    missing, extra = expected - actual, actual - expected
    if missing or extra:
        raise ValueError("%s: %d missing, %d unexpected keys. Examples: %s / %s" %
                         (context, len(missing), len(extra), sorted(missing)[:2], sorted(extra)[:2]))


def adoption_census(read):
    stats_dir = Path("analyze_config_file/data")
    commits = index_rows(read(stats_dir / "commit_statistics.csv", ["Repository", "Modification_Count"]),
                         "Repository", "commit statistics", casefold=True)
    configs = index_rows(read(stats_dir / "final_config_stats.csv", ["Repository", "Fail_To_Parse", *OPTIONAL_SETTINGS]),
                         "Repository", "final configurations", casefold=True)
    require_same_keys(commits, configs, "mature configuration cohort")
    customized = 0
    for name, row in configs.items():
        if row["Fail_To_Parse"] != "False" or any(row[key] not in ("True", "False") for key in OPTIONAL_SETTINGS):
            raise ValueError("Missing or unparsed configuration for " + name)
        customized += any(row[key] == "True" for key in OPTIONAL_SETTINGS)

    totals = Counter()
    declared = set()
    comment_urls = set()
    alias_rows = 0
    actions = {}
    for slug, level in ACTIONS:
        directory = Path("_data") / slug / "crawled_data"
        repos = index_rows(read(directory / "repo_mentioning.csv", ["Repository"]),
                           "Repository", slug, casefold=True)
        if declared.intersection(repos):
            raise ValueError("Repository assigned to multiple actions in " + slug)
        declared.update(repos)
        mature = set(commits).intersection(repos)
        # The archive has no PR map for the two actions with zero mature adopters.
        activity = []
        if mature:
            general = level == "PR" or slug == "mattzcarey_code-review-gpt"
            name = "pr_comment_map.csv" if general else "pr_review_map.csv"
            activity = read(directory / name, ["Repository", "Affiliated_PR_URL", "Comment_ID", "Comment_URL"])
            for row in activity:
                repo = row["Repository"].strip()
                cid = row["Comment_ID"].strip()
                url = row["Comment_URL"].strip().casefold()
                pr = row["Affiliated_PR_URL"].strip()
                match = re.fullmatch(r"https://api\.github\.com/repos/([^/]+/[^/]+)/(issues|pulls)/comments/(\d+)", url)
                if (not match or match[3] != cid or url in comment_urls
                        or not re.fullmatch(re.escape("https://api.github.com/repos/" + match[1]) + r"/pulls/\d+", pr, re.IGNORECASE)
                        or (row.get("PR_Number") and row["PR_Number"].strip() != pr.rsplit("/", 1)[1])):
                    raise ValueError("Invalid or duplicate archived comment mapping in %s: %s" % (slug, cid))
                comment_urls.add(url)
                alias_rows += match[1] != repo.casefold()
        active = {row["Repository"].strip().casefold() for row in activity}
        prs = {row["Affiliated_PR_URL"].strip().casefold() for row in activity}
        comments = index_rows(activity, "Comment_URL", slug)
        if not active.issubset(mature) or "" in prs:
            raise ValueError("Invalid repository or PR in " + slug)
        counts = dict(declared=len(repos), mature=len(mature), active=len(active),
                      prs=len(prs), comments=len(comments))
        actions[slug] = dict(granularity=level, **counts)
        totals.update(counts)
    if not set(commits).issubset(declared):
        raise ValueError("Mature repository missing from action declarations")
    changes = [int(row["Modification_Count"]) for row in commits.values()]
    top_four = sorted(actions, key=lambda key: actions[key]["comments"], reverse=True)[:4]
    return {"by_action": actions, "totals": dict(totals), "customized": customized,
            "validated_unique_comment_urls": len(comment_urls), "repository_name_differs_from_url": alias_rows,
            "mature_without_activity": totals["mature"] - totals["active"],
            "zero_config_changes": changes.count(0), "mean_config_changes": statistics.mean(changes),
            "top_four_actions": top_four,
            "top_four_totals": {key: sum(actions[name][key] for name in top_four)
                                for key in ("active", "prs", "comments")}}


def evaluate(records, predictions):
    require_same_keys((r.comment_id for r in records), predictions, "model predictions vs gold")
    groups = {source: [] for source, _, _ in SAMPLES}
    for rec in records:
        label = predictions[rec.comment_id]
        if label not in GOLD_LABELS.values():
            raise ValueError("Unrecognized prediction %r on %s" % (label, rec.comment_id))
        groups[rec.source].append((rec.gold_label, label))
    return score_groups(groups)


def run(root, output, annotations=None):
    inputs = {}

    def read(relative, columns):
        path = root / relative
        inputs[relative.as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
        return read_csv(path, columns)

    rq1 = adoption_census(read)
    urls = {}
    for source, stem, resolved in SAMPLES:
        sample = index_rows(read(Path("llm_analysis/input") / (stem + ".csv"), ["Comment_URL"]),
                            "Comment_URL", source)
        labeled = index_rows(read(Path("llm_analysis/labeled") / (resolved + ".csv"), ["Comment_URL", "Final Result"]),
                             "Comment_URL", resolved)
        require_same_keys(sample, labeled, source + " human labels")
        if len(sample) != 50:
            raise ValueError("%s has %d sampled comments; expected 50" % (source, len(sample)))
        urls[source] = set(sample)
    records, gold = build_gold_records(root)
    if gold["duplicate_comment_ids"] or gold["unlabeled"]:
        raise ValueError("Duplicate or unmatched gold comments")
    gold_info = {key: gold[key] for key in ("count", "per_source", "labels", "deleted_file_rows", "duplicate_comment_ids")}
    gold_info["missing_subsequent_changes"] = sum(not r.subsequent_changes for r in records)
    archive = []
    repeated_labels = {record.comment_id: [] for record in records}
    for index in range(1, 6):
        predictions = {}
        for source, stem, _ in SAMPLES:
            filename = "Addressed_openai-o3-mini_p=4.7({0})_based_Suggestion_openai-gpt-4.1_p=3.12({0})(f).csv".format(index)
            rows = index_rows(read(Path("llm_analysis/output") / stem / filename, ["Comment_URL", "Resolution_Formated"]),
                              "Comment_URL", filename)
            require_same_keys(urls[source], rows, source + " " + filename)
            for url, row in rows.items():
                code = row["Resolution_Formated"].strip()
                if code not in GOLD_LABELS:
                    raise ValueError("Unknown prediction code %r in %s" % (code, filename))
                predictions[parse_comment_url(url)[2]] = GOLD_LABELS[code]
        archive.append(dict(run=index, **evaluate(records, predictions)))
        for cid, label in predictions.items():
            repeated_labels[cid].append(label)
    report = dict(rq1=rq1, gold=gold_info, archived_runs=archive, archived_mean=source_mean(archive), inputs=inputs)
    stable = sum(len(set(labels)) == 1 for labels in repeated_labels.values())
    report["archived_stability"] = dict(runs=len(archive), records=len(records),
                                        identical_six_class_labels=stable, agreement=stable / len(records))
    if annotations is not None:
        rows = index_rows(read_csv(annotations, ["comment_id", "source", "final_label", "error"]),
                          "comment_id", str(annotations))
        if any(row["error"].strip() for row in rows.values()):
            raise ValueError("Annotation file contains failed rows")
        require_same_keys((r.comment_id for r in records), rows, "annotation IDs")
        if any(rows[r.comment_id]["source"] != r.source for r in records):
            raise ValueError("Annotation source disagrees with rebuilt gold")
        annotated = evaluate(records, {cid: row["final_label"] for cid, row in rows.items()})
        report["annotations"] = dict(sha256=hashlib.sha256(annotations.read_bytes()).hexdigest(),
                                     source_mean=source_mean([annotated]), **annotated)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=str(output)) as temp:
        gold_file = write_jsonl(records, Path(temp) / "gold150.jsonl")
        if annotations is not None:
            with (Path(temp) / "scored-annotations.csv").open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["comment_id", "source", "gold_label", "final_label"])
                for rec in records:
                    writer.writerow([rec.comment_id, rec.source, rec.gold_label, rows[rec.comment_id]["final_label"]])
        with (Path(temp) / "table-vii.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["run", "task", "accuracy", "macro_f1"])
            for name, summary in [("archived-five-run-mean", report["archived_mean"]),
                                  ("project", report.get("annotations", {}).get("source_mean", {}))]:
                for task, values in summary.items():
                    writer.writerow([name, task, values["accuracy"], values["macro_f1"]])
        report_file = Path(temp) / "data-evaluation.json"
        report_file.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        gold_file.replace(output / gold_file.name)
        report_file.replace(output / report_file.name)
        (Path(temp) / "table-vii.csv").replace(output / "table-vii.csv")
        if annotations is not None:
            (Path(temp) / "scored-annotations.csv").replace(output / "scored-annotations.csv")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zenodo-root", type=Path, default=REPO.parent / "AIReviewActionAnalysis(Zenodo)")
    parser.add_argument("--output-dir", type=Path, default=REPO / "artifacts" / "member-a")
    parser.add_argument("--annotations", type=Path, help="also score one complete project annotations.csv")
    args = parser.parse_args(argv)
    try:
        report = run(args.zenodo_root, args.output_dir, args.annotations)
    except (OSError, ValueError, csv.Error, DataValidationError) as exc:
        parser.exit(2, "Data/evaluation error: %s\n" % exc)
    print("Gold: %d comments. RQ1: %s" % (report["gold"]["count"], report["rq1"]["totals"]))
    for view, metrics in report["archived_mean"].items():
        if metrics["accuracy"] is None:
            print("Table VII %s: insufficient observations for a source mean" % view)
        else:
            print("Table VII %-17s OA %.1f%%, macro-F1 %.1f%%" %
                  (view, 100 * metrics["accuracy"], 100 * metrics["macro_f1"]))
    print("Results:", args.output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
