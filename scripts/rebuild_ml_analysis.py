"""Rebuild the Table X cohorts from the appendix and refit RQ3 on CPU."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
from rq3_conclusions import analyse
from swep import explain, rq3
from swep.features import SOURCE_VALUES, topic_columns

MATRIX = Path("address_feature_matrix")
RAW = MATRIX / "_all_review_with_features/all_reviews_with_features.csv"
RESOLUTIONS = Path("llm_analysis/output/reviews(llm_input)(consider_path)") / (
    "Addressed_openai-o3-mini_p=4.7(1)_based_Suggestion_openai-o3-mini_p=3.12(1)(f).csv"
)
TOPICS = MATRIX / "_selected_reviews_with_features/reviews_contains_valid_by_LLM_lda_topics.csv"
# Inputs for the four groups in Table X, prior to one-hot encoding.
RAW_COLUMNS = [
    "Comment_ID", "Source", "Trigger_Mode", "Model_Configured",
    "Repo_Total_File_Size", "Repo_Total_Issue_Number", "Repo_Total_NonBot_Contributor_Number",
    "Is_Anonymous", "Is_Bot", "Past_Commit_Count", "Commit_Accumulated_Total_Del_Line_Count",
    "Commit_Base_Total_Line_Count", "File_Final_Type", "File_Depth", "File_Add_Line_Count",
    "File_Del_Line_Count", "File_Base_Line_Count", "Comment_Adds", "Comment_Dels",
    "Cumulative_Prior_Text_Length", "Cleaned_Body", "Text_Length", "Has_Inline_Code",
    "Has_Multiline_Code", "Code_Text_Ratio",
]
STATUS_TO_LABEL = {"2,0": 0, "2,1": 1, "2,2": 1}
SEED = 42


def keyed(table, key):
    if table[key].isna().any() or table[key].duplicated().any():
        raise ValueError("Missing or duplicate identifiers in %s" % key)
    return table.set_index(key)


def rebuild_frame(root):
    raw = keyed(pd.read_csv(root / RAW, usecols=RAW_COLUMNS), "Comment_ID")
    stages = keyed(pd.read_csv(root / RESOLUTIONS, usecols=["Comment_URL", "Resolution_Formated"],
                               dtype=str), "Comment_URL")["Resolution_Formated"]
    topics = keyed(pd.read_csv(root / TOPICS, usecols=["Comment_ID"] + topic_columns()), "Comment_ID")
    if not raw.index.symmetric_difference(stages.index).empty:
        raise ValueError("Comment IDs differ between the feature and resolution tables")
    if not stages.isin(set(STATUS_TO_LABEL) | {"0", "1", "2,-1"}).all():
        raise ValueError("Missing or unrecognised Resolution_Formated value")
    labels = stages[stages.isin(STATUS_TO_LABEL)].map(STATUS_TO_LABEL)
    if not labels.index.symmetric_difference(topics.index).empty:
        raise ValueError("Topic rows must cover exactly the labelled modelling cohort")
    if (not np.isfinite(topics.values).all() or (topics.values < 0).any()
            or not np.allclose(topics.sum(axis=1), 1, rtol=0, atol=1e-6)):
        raise ValueError("Invalid LDA topic probabilities")
    frame = raw.loc[raw.index.isin(labels.index)].join(labels.rename(rq3.LABEL_COLUMN)).join(topics)
    if frame.isna().any().any() or not frame["Source"].isin(SOURCE_VALUES).all():
        raise ValueError("Incomplete Table X inputs or unrecognised Source")
    length = frame["Cleaned_Body"].str.len()
    if not length.eq(frame["Text_Length"]).all():
        raise ValueError("Published Text_Length differs from cleaned comment length")
    frame["Text_Length"] = length
    return frame.reset_index(), {key: int(count) for key, count in stages.value_counts().items()}


def direction_rows(table):
    importance = table.importance_frame()
    correlations = {}
    for feature, x, phi in zip(table.feature_names, table.samples.T, table.values.T):
        correlations[feature] = (float(np.corrcoef(x, phi)[0, 1])
                                 if np.ptp(x) and np.ptp(phi) else None)
    return [dict(row, pearson_r=correlations[row["feature"]])
            for row in importance.to_dict(orient="records")]


def fit_cohort(frame, ai_only, output):
    cohort = frame[frame["Source"] != "Human"] if ai_only else frame
    result = rq3.run_experiment(frame, ai_only=ai_only, random_state=SEED)
    if not result["shap"]["available"]:
        raise RuntimeError(result["shap"]["error"])
    table = result["_shap_table"]
    mode = result["mode"]
    # explain_with_cv concatenates each held-out matrix in the same split order.
    splits = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    held_out = [test for _, test in splits.split(cohort, cohort[rq3.LABEL_COLUMN])]
    ids = cohort.iloc[np.concatenate(held_out)]["Comment_ID"].to_numpy(dtype=str)
    fold_ids = np.concatenate([np.full(len(test), i) for i, test in enumerate(held_out, 1)])
    np.savez_compressed(output / (mode + "-shap.npz"), comment_id=ids, fold=fold_ids,
                        feature_names=np.array(table.feature_names), features=table.samples,
                        positive_class_shap=table.values)
    np.random.seed(SEED)  # fixes beeswarm jitter in the pinned SHAP version
    explain.write_summary_plot(table, str(output / (mode + "-beeswarm.png")), max_display=12)
    return {
        "rows": len(cohort), "addressed": int(cohort[rq3.LABEL_COLUMN].sum()),
        "cv": result["cross_validation"], "features": table.feature_names,
        "groups": result["shap"]["groups"], "importance": direction_rows(table),
    }


def comparison_plot(cohorts, path):
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.8),
                             gridspec_kw={"width_ratios": [1.3, 1]}, constrained_layout=True)
    for (mode, values), (importance_ax, direction_ax) in zip(cohorts.items(), axes):
        rows = values["importance"][:8][::-1]
        labels = [r["feature"].replace("Source_coderabbitai/ai-pr-reviewer", "Source: CodeRabbit")
                  .replace("Commit_Accumulated_Total_Del_Line_Count", "Commit deleted lines")
                  .replace("_", " ") for r in rows]
        y = np.arange(len(rows))
        importance_ax.barh(y, [r["mean_abs_shap"] for r in rows], color="#146e75")
        importance_ax.set_yticks(y, labels)
        importance_ax.set_xlim(0, max(r["mean_abs_shap"] for c in cohorts.values()
                                      for r in c["importance"]) * 1.08)
        importance_ax.set_title(("AI reviews" if mode == "ai_only" else "Human and AI reviews")
                                + "  (n={:,})".format(values["rows"]), loc="left")
        importance_ax.set_xlabel("Mean absolute SHAP value")
        rhos = [r["pearson_r"] for r in rows]
        valid = [i for i, rho in enumerate(rhos) if rho is not None]
        direction_ax.barh(y[valid], [rhos[i] for i in valid],
                          color=["#24754c" if rhos[i] >= 0 else "#ac5039" for i in valid])
        direction_ax.axvline(0, color="#333333", lw=0.8)
        direction_ax.set_xlim(-1.05, 1.05)
        direction_ax.set_yticks(y, [])
        direction_ax.set_ylim(importance_ax.get_ylim())
        direction_ax.set_title("Direction for the Addressed class", loc="left")
        direction_ax.set_xlabel("Pearson r (feature value, SHAP value)")
        for ax in (importance_ax, direction_ax):
            ax.spines[["right", "top"]].set_visible(False)
            ax.grid(axis="x", alpha=0.15)
            ax.set_axisbelow(True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zenodo-root", type=Path, default=REPO.parent / "AIReviewActionAnalysis(Zenodo)")
    parser.add_argument("--output-dir", type=Path, default=REPO / "artifacts" / "member-c")
    args = parser.parse_args(argv)
    matplotlib.use("Agg")
    frame, status_counts = rebuild_frame(args.zenodo_root)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cohorts = {}
    for mode in ("all_reviews", "ai_only"):
        print("Training and explaining %s ..." % mode, flush=True)
        cohorts[mode] = fit_cohort(frame, mode == "ai_only", args.output_dir)
    comparison_plot(cohorts, args.output_dir / "shap-comparison.png")
    strata = analyse(frame)
    ai = frame[frame["Source"] != "Human"]
    for name, mask in {
        "prior_commits_le_30": ai["Past_Commit_Count"] <= 30,
        "prior_commits_gt_1013": ai["Past_Commit_Count"] > 1013,
        "code_ratio_zero": ai["Code_Text_Ratio"] == 0,
        "code_ratio_gt_0.52": ai["Code_Text_Ratio"] > 0.52,
    }.items():
        strata["ai_only"][name] = {"rows": int(mask.sum()),
                                   "addressed": int(ai.loc[mask, rq3.LABEL_COLUMN].sum())}
    from importlib.metadata import version

    summary = {
        "input_sha256": {p.as_posix(): hashlib.sha256((args.zenodo_root / p).read_bytes()).hexdigest()
                         for p in (RAW, RESOLUTIONS, TOPICS)},
        "versions": {p: version(p) for p in ("numpy", "pandas", "scikit-learn", "shap", "matplotlib")},
        "resolution_counts": status_counts, "cohorts": cohorts, "strata": strata,
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    print("Wrote RQ3 results to %s" % args.output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
