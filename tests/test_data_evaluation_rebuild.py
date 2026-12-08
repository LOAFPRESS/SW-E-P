"""Regression tests for the raw-data joins and Table VII aggregation."""

from types import SimpleNamespace

import pytest

from scripts import rebuild_data_evaluation as rebuild
from swep.paper_evaluation import source_mean, views


def test_identifier_join_accepts_iterators_and_reports_both_differences():
    rebuild.require_same_keys(iter(["a", "b"]), {"b", "a"}, "sample")
    with pytest.raises(ValueError, match="1 missing, 1 unexpected"):
        rebuild.require_same_keys(iter(["a", "b"]), iter(["b", "c"]), "sample")


def test_ambiguous_repository_identity_is_rejected():
    rows = [{"Repository": "Owner/Repo"}, {"Repository": "owner/repo"}]
    with pytest.raises(ValueError, match="duplicate Repository"):
        rebuild.index_rows(rows, "Repository", "declarations", casefold=True)


def test_stage2_scores_only_jointly_valid_comments():
    result = views([("Valid-Fully", "None"), ("Valid-Partially", "Valid-Fully"),
                            ("None", "General"), ("Valid-Uncertain", "Valid-Unaddressed")])
    assert result["six_class"]["accuracy"] == 0
    assert result["stage1_validity"]["accuracy"] == 0.75
    assert result["stage2_addressing"]["accuracy"] == 1
    assert result["stage2_addressing"]["n"] == 2
    assert result["binary"]["accuracy"] == 0.75


def test_source_mean_and_pooled_metrics_keep_different_denominators():
    data = [("a", "file-level", "None", "None"),
            ("b", "hunk-level", "Valid-Fully", "None"),
            ("c", "human", "Valid-Fully", "Valid-Fully"),
            ("d", "human", "Valid-Fully", "Valid-Fully")]
    gold = [SimpleNamespace(comment_id=cid, source=source, gold_label=truth)
            for cid, source, truth, pred in data]
    result = rebuild.evaluate(gold, {cid: pred for cid, source, truth, pred in data})
    means = source_mean([result])
    assert means["six_class"]["accuracy"] == pytest.approx(2 / 3)
    assert result["pooled"]["six_class"]["accuracy"] == 0.75
    assert result["by_source"]["file-level"]["six_class"]["macro_f1"] == 1
    assert means["stage2_addressing"]["accuracy"] is None


def test_missing_map_for_a_mature_action_does_not_become_zero_activity():
    def read(relative, columns):
        if relative.name == "commit_statistics.csv":
            return [{"Repository": "A/B", "Modification_Count": "0"}]
        if relative.name == "final_config_stats.csv":
            row = dict.fromkeys(columns, "False")
            row["Repository"] = "a/b"
            return [row]
        if relative.name == "repo_mentioning.csv":
            return [{"Repository": "a/b"}]
        raise FileNotFoundError(relative)

    with pytest.raises(FileNotFoundError, match="pr_review_map"):
        rebuild.adoption_census(read)
