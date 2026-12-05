"""Rebuild the data/evaluation and modelling results from the Zenodo release."""

import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path

from .data.zenodo import GOLD_LABELS
from .export import write_json


PROJECT = Path(__file__).resolve().parents[2]
ZENODO = PROJECT.parent / "AIReviewActionAnalysis(Zenodo)"
CORPUS = "reviews(llm_input)(consider_path)"
STAGE1 = "Suggestion_openai-gpt-4.1_p=3.12(1)(f).csv"
STAGE2 = "Addressed_openai-o3-mini_p=4.7(1)_based_Suggestion_openai-o3-mini_p=3.12(1)(f).csv"


def adoption_by_source(zenodo):
    """Reconstruct Table IX from three archived files joined by comment URL."""
    import pandas as pd

    base = zenodo / "llm_analysis"
    archive = base / "output" / CORPUS
    files = [
        (base / "input" / (CORPUS + ".csv"), "Comment_ID", "Source"),
        (archive / STAGE1, "Comment_URL", "Classification"),
        (archive / STAGE2, "Comment_URL", "Resolution_Formated"),
    ]
    columns = []
    inputs = {}
    for path, key, value in files:
        frame = pd.read_csv(path, usecols=[key, value], dtype=str, keep_default_na=False)
        if frame.empty or frame[key].str.strip().eq("").any() or frame[value].str.strip().eq("").any():
            raise ValueError("Empty input, identifier or value in %s" % path.name)
        series = frame.set_index(key, verify_integrity=True)[value]
        if columns and not columns[0].index.sort_values().equals(series.index.sort_values()):
            raise ValueError("Comment identifiers differ between the corpus and %s" % path.name)
        columns.append(series)
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        inputs[path.relative_to(zenodo).as_posix()] = digest.hexdigest()

    records = pd.concat(columns, axis=1)
    resolutions = records["Resolution_Formated"]
    if not resolutions.isin(GOLD_LABELS).all():
        raise ValueError("Unknown final resolution in the archived predictions")
    if not resolutions.str.split(",").str[0].equals(records["Classification"]):
        raise ValueError("Stage-1 classification disagrees with final resolution")

    def counts(labels):
        frequencies = labels.value_counts()
        by_label = {name: int(frequencies.get(code, 0)) for code, name in GOLD_LABELS.items()}
        addressed = by_label["Valid-Partially"] + by_label["Valid-Fully"]
        return {"n": len(labels), "labels": by_label, "addressed": addressed,
                "addressed_rate": addressed / len(labels)}

    return {
        "inputs_sha256": inputs,
        "overall": counts(resolutions),
        "by_source": {source: counts(group["Resolution_Formated"])
                      for source, group in records.groupby("Source")},
    }


def run(args):
    zenodo = Path(args.zenodo_root).resolve()
    destination = Path(args.output_dir).resolve()
    try:
        adoption = adoption_by_source(zenodo)
        destination.mkdir(parents=True, exist_ok=True)
        # Publish a new directory only after all three analyses have succeeded.
        with tempfile.TemporaryDirectory(prefix="run-", dir=str(destination)) as temporary:
            staging = Path(temporary) / "results"
            staging.mkdir()
            for script, folder in (("rebuild_data_evaluation.py", "data-evaluation"),
                                   ("rebuild_ml_analysis.py", "ml-analysis")):
                command = [sys.executable, str(PROJECT / "scripts" / script),
                           "--zenodo-root", str(zenodo), "--output-dir", str(staging / folder)]
                if folder == "data-evaluation" and args.annotations:
                    command.extend(["--annotations", str(Path(args.annotations).resolve())])
                subprocess.run(command, check=True)
            write_json(adoption, staging / "rq2-adoption.json")
            completed = destination / (Path(temporary).name + "-complete")
            staging.rename(completed)
        print("Completed rebuild: %s" % completed)
    except subprocess.CalledProcessError as exc:
        return exc.returncode
    except (ValueError, OSError) as exc:
        print("rebuild: %s" % exc, file=sys.stderr)
        return 2
    return 0
