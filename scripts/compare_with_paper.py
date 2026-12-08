"""Compare annotation CSVs with Table VII using the paper's scoring protocol.

With no arguments, use the two historical DeepSeek label files in data/predictions.
To score a different run, pass its annotations.csv and optionally --gold.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from swep.paper_evaluation import PAPER_AVG, score_groups, source_mean
from swep.schema import KNOWN_SOURCES, SIX_CLASS_LABELS


PAPER_SIX_BY_SOURCE = {"file-level": (0.836, 0.781), "hunk-level": (0.892, 0.834),
                       "human": (0.856, 0.624)}
VIEW_NAMES = {
    "stage1_validity": "Stage 1, valid suggestion",
    "stage2_addressing": "Stage 2, addressed given joint validity",
    "six_class": "Final six classes",
    "binary": "Addressed across all comments",
}


def read_gold(path):
    gold = {}
    with path.open(encoding="utf-8-sig") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if not row.get("gold_label"):
                continue
            cid = str(row.get("comment_id") or "").strip()
            if not cid or cid in gold:
                raise ValueError("%s: empty or duplicate gold ID %r" % (path, cid))
            if row["gold_label"] not in SIX_CLASS_LABELS:
                raise ValueError("%s: unknown gold label on %s" % (path, cid))
            gold[cid] = row
    return gold


def compare_run(path, gold):
    groups = {source: [] for source in KNOWN_SOURCES}
    seen = set()
    outside_gold = failed_or_blank = 0
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not {"comment_id", "final_label"}.issubset(reader.fieldnames or []):
            raise ValueError("%s requires comment_id and final_label columns" % path)
        for row in reader:
            cid = (row["comment_id"] or "").strip()
            if not cid or cid in seen:
                raise ValueError("%s: empty or duplicate annotation ID %r" % (path, cid))
            seen.add(cid)
            label = (row["final_label"] or "").strip()
            if cid not in gold:
                outside_gold += 1
                continue
            if (row.get("error") or "").strip() or not label:
                failed_or_blank += 1
                continue
            source = gold[cid].get("source") or row.get("source")
            if source not in groups or (row.get("source") and row["source"] != source):
                raise ValueError("%s: unknown or conflicting source for %s" % (path, cid))
            if label not in SIX_CLASS_LABELS:
                raise ValueError("%s: unknown final_label %r on %s" % (path, label, cid))
            groups[source].append((gold[cid]["gold_label"], label))
    result = score_groups(groups)
    result["source_mean"] = source_mean([result])
    result["coverage"] = dict(gold=len(gold), scored=result["pooled"]["six_class"]["n"],
                              missing=len(gold.keys() - seen), failed_or_blank=failed_or_blank,
                              outside_gold=outside_gold)
    return result


def score_pair(accuracy, macro_f1):
    if accuracy is None or macro_f1 is None:
        return "—"
    return "%.1f%% / %.1f%%" % (accuracy * 100, macro_f1 * 100)


def table(runs):
    def row(cells):
        return "| " + " | ".join(cells) + " |"

    lines = ["Each project run is scored once. Table VII averages five runs. "
             "Accuracy and macro-F1 are computed within each source, then averaged equally.",
             "", row(["Task"] + list(runs) + ["Paper"]), row(["---"] * (len(runs) + 2))]
    for view, title in VIEW_NAMES.items():
        cells = [title]
        for result in runs.values():
            item = result["source_mean"][view]
            n = result["pooled"][view]["n"]
            cells.append("%s (n=%d)" % (score_pair(item["accuracy"], item["macro_f1"]), n))
        lines.append(row(cells + [score_pair(*PAPER_AVG[view])]))
    lines.extend(["", "Six-class accuracy / macro-F1 by source", "",
                  row(["Source"] + list(runs) + ["Paper"]), row(["---"] * (len(runs) + 2))])
    for source in KNOWN_SOURCES:
        cells = [source]
        for result in runs.values():
            item = result["by_source"][source]["six_class"]
            cells.append("%s (n=%d)" % (score_pair(item["accuracy"], item["macro_f1"]), item["n"]))
        lines.append(row(cells + [score_pair(*PAPER_SIX_BY_SOURCE[source])]))
    lines.append("")
    for name, result in runs.items():
        coverage = result["coverage"]
        lines.append("- %s scored %d/%d gold comments (%d missing, %d failed or blank, "
                     "%d outside gold)." % (name, coverage["scored"], coverage["gold"],
                                            coverage["missing"], coverage["failed_or_blank"],
                                            coverage["outside_gold"]))
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", nargs="*", type=Path, help="one or more annotation CSVs")
    parser.add_argument("--gold", type=Path, default=REPO / "data/gold150.jsonl")
    parser.add_argument("--labels", nargs="+", help="display name for each CSV, in order")
    parser.add_argument("--json", type=Path, help="save scores, confusion matrices and coverage")
    args = parser.parse_args(argv)
    paths = args.annotations or [REPO / "data/predictions" / ("deepseek-%s.csv" % v) for v in ("v2", "v2.1")]
    names = args.labels or [path.parent.name if path.name == "annotations.csv" else path.stem for path in paths]
    if len(names) != len(paths) or len(set(names)) != len(names):
        parser.error("supply one distinct --labels name for each CSV")
    try:
        gold = read_gold(args.gold)
        runs = {name: compare_run(path, gold) for name, path in zip(names, paths)}
        if args.json:
            args.json.parent.mkdir(parents=True, exist_ok=True)
            args.json.write_text(json.dumps(runs, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                                 encoding="utf-8")
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
    print(table(runs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
