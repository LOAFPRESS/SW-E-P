import json

import pytest

from scripts import compare_with_paper as comparison


def test_public_runs_reproduce_table_vii_and_stage2_denominators(tmp_path, capsys):
    output = tmp_path / "scores.json"
    assert comparison.main(["--labels", "v2", "v2.1", "--json", str(output)]) == 0
    runs = json.loads(output.read_text(encoding="utf-8"))
    for run, expected_n in (("v2", 109), ("v2.1", 113)):
        assert runs[run]["coverage"] == dict(gold=150, scored=150, missing=0, failed_or_blank=0, outside_gold=0)
        assert runs[run]["pooled"]["stage2_addressing"]["n"] == expected_n
    report = capsys.readouterr().out
    assert "| Final six classes | 78.0% / 67.2% (n=150) | 81.3% / 68.6% (n=150) | 86.1% / 74.6% |" in report
    assert "| file-level | 62.0% / 52.8% (n=50) | 74.0% / 62.5% (n=50) |" in report
    assert "| Stage 2, addressed given joint validity | 91.2% / 89.0% (n=109) | 90.7% / 89.5% (n=113) |" in report


def test_partial_csv_counts_unmatched_and_failed_comments(tmp_path):
    gold = {cid: {"source": "file-level", "gold_label": "General"} for cid in "abc"}
    csv_path = tmp_path / "partial.csv"
    csv_path.write_text("comment_id,final_label,error\nb,General,\na,,timeout\nd,None,\n", encoding="utf-8")
    result = comparison.compare_run(csv_path, gold)
    assert result["coverage"] == dict(gold=3, scored=1, missing=1, failed_or_blank=1, outside_gold=1)
    assert result["by_source"]["file-level"]["six_class"]["macro_f1"] == 1
    assert result["source_mean"]["six_class"]["macro_f1"] is None


@pytest.mark.parametrize("rows,message", [
    ("a,file-level,None\na,file-level,None\n", "duplicate annotation ID"),
    ("a,human,None\n", "conflicting source"),
    ("a,file-level,Unknown\n", "unknown final_label"),
])
def test_ambiguous_inputs_fail_before_scoring(tmp_path, rows, message):
    path = tmp_path / "bad.csv"
    path.write_text("comment_id,source,final_label\n" + rows, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        comparison.compare_run(path, {"a": {"source": "file-level", "gold_label": "None"}})
