import json

from swep.cli import _with_default_command
from swep.data import load_dataset


def test_default_rebuild_selects_archived_predictions_and_preserves_annotation_flags():
    args = _with_default_command([])
    assert args[:2] == ["rebuild", "--annotations"]
    from pathlib import Path
    assert Path(args[2]).is_file()
    assert _with_default_command(["--limit", "1"]) == ["annotate", "--limit", "1"]


def test_annotation_loader_validates_22326_text_records(tmp_path):
    # Controlled volume test. The public full-corpus index is validated separately.
    corpus = tmp_path / "capacity.jsonl"
    with corpus.open("w", encoding="utf-8") as handle:
        for index in range(22326):
            row = dict(comment_id=str(index), source="file-level",
                       comment_text="Handle an empty input before indexing.", review_diff="@@ -1 +1 @@")
            handle.write(json.dumps(row) + "\n")
    records = load_dataset(corpus)
    assert len(records) == 22326
    assert [record.comment_id for record in records] == [str(i) for i in range(22326)]
    assert all(record.comment_text and record.review_diff for record in records)
