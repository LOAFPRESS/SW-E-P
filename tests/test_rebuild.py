import csv
import subprocess

import pytest

from swep import cli, rebuild


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        csv.writer(handle).writerows(rows)


@pytest.fixture
def corpus(tmp_path):
    base = tmp_path / "llm_analysis"
    archive = base / "output" / rebuild.CORPUS
    write_rows(base / "input" / (rebuild.CORPUS + ".csv"),
               [("Comment_ID", "Source"), ("a", "human"), ("b", "hunk")])
    write_rows(archive / rebuild.STAGE1,
               [("Comment_URL", "Classification"), ("b", "0"), ("a", "2")])
    write_rows(archive / rebuild.STAGE2,
               [("Comment_URL", "Resolution_Formated"), ("a", "2,1"), ("b", "0")])
    return tmp_path


def test_adoption_uses_all_reviews_and_joins_by_id(corpus):
    result = rebuild.adoption_by_source(corpus)
    assert result["overall"]["addressed_rate"] == 0.5
    assert result["by_source"]["human"]["labels"]["Valid-Partially"] == 1
    assert result["by_source"]["hunk"]["labels"]["None"] == 1
    assert len(result["inputs_sha256"]) == 3


@pytest.mark.parametrize("row", [("c", "0"), ("a", "0"), ("b", "2,0"), ("b", "9")])
def test_invalid_joins_or_labels_are_rejected(corpus, row):
    archive = corpus / "llm_analysis" / "output" / rebuild.CORPUS
    write_rows(archive / rebuild.STAGE2,
               [("Comment_URL", "Resolution_Formated"), ("a", "2,1"), row])
    with pytest.raises(ValueError):
        rebuild.adoption_by_source(corpus)


def test_failed_rebuild_preserves_previous_results(corpus, tmp_path, monkeypatch):
    output = tmp_path / "completed"
    output.mkdir()
    previous = output / "earlier"
    previous.mkdir()

    def fail(command, check):
        raise subprocess.CalledProcessError(2, command)

    monkeypatch.setattr(subprocess, "run", fail)
    assert cli.main(["rebuild", "--zenodo-root", str(corpus), "--output-dir", str(output)]) == 2
    assert list(output.iterdir()) == [previous]
