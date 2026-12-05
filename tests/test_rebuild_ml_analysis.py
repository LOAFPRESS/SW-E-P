"""Exercise the upstream joins and the paper's definition of direction."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


@pytest.fixture(scope="module")
def module():
    path = Path(__file__).resolve().parents[1] / "scripts/rebuild_ml_analysis.py"
    spec = importlib.util.spec_from_file_location("rebuild_ml_analysis", str(path))
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


@pytest.fixture()
def release(module, tmp_path):
    # Earlier source tables contain two valid comments and one excluded row.
    ids = ["comment-c", "comment-b", "comment-a"]
    raw = pd.DataFrame(1, index=range(3), columns=module.RAW_COLUMNS)
    raw["Comment_ID"] = ids
    raw["Cleaned_Body"] = "x"
    raw["Source"] = "Human"
    stages = pd.DataFrame({"Comment_URL": ids[::-1], "Resolution_Formated": ["2,1", "2,-1", "2,0"]})
    topics = pd.DataFrame(np.eye(2, 6), columns=module.topic_columns())
    topics["Comment_ID"] = [ids[2], ids[0]]
    for path, table in ((module.RAW, raw), (module.TOPICS, topics), (module.RESOLUTIONS, stages)):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(tmp_path / path, index=False)
    return tmp_path


def test_rebuild_uses_comment_ids_and_only_eligible_labels(module, release):
    frame, counts = module.rebuild_frame(release)
    assert list(frame["Comment_ID"]) == ["comment-c", "comment-a"]
    assert list(frame["Change_Label"]) == [0, 1]
    assert list(frame["LDA_Topic_Prob_0"]) == [0.0, 1.0]
    assert counts == {"2,1": 1, "2,-1": 1, "2,0": 1}


def test_missing_topic_row_stops_rebuild(module, release):
    path = release / module.TOPICS
    pd.read_csv(path).iloc[:1].to_csv(path, index=False)
    with pytest.raises(ValueError, match="Topic rows"):
        module.rebuild_frame(release)


def test_direction_uses_correlation_and_handles_constants(module):
    samples = np.array([[0., 1.], [1., 1.], [2., 1.]])
    shap = np.array([[3., 1.], [2., 2.], [1., 3.]])
    rows = module.direction_rows(module.explain.ShapTable(["varying", "constant"], shap, samples))
    values = {r["feature"]: r["pearson_r"] for r in rows}
    assert values["varying"] == pytest.approx(-1)
    assert values["constant"] is None
