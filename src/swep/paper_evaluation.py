"""Reproduce the four Table VII metrics and their equal-weight source averages."""

import statistics

from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from .metrics import to_binary
from .schema import KNOWN_SOURCES


PAPER_AVG = {"six_class": (0.861, 0.746), "stage1_validity": (0.945, 0.908),
             "stage2_addressing": (0.918, 0.885), "binary": (0.915, 0.898)}


def scores(pairs):
    if not pairs:
        return dict(n=0, accuracy=None, macro_f1=None, per_class={}, labels=[], confusion_matrix=[])
    truth, predicted = zip(*pairs)
    # sklearn's default in the appendix is the union of observed labels within this source and run.
    labels = sorted(set(truth) | set(predicted))
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, predicted, labels=labels, zero_division=0)
    per_class = {label: dict(precision=p, recall=r, f1=f, support=int(n))
                 for label, p, r, f, n in zip(labels, precision, recall, f1, support)}
    return dict(n=len(pairs), accuracy=accuracy_score(truth, predicted), macro_f1=float(f1.mean()),
                labels=labels, per_class=per_class, confusion_matrix=confusion_matrix(
                    truth, predicted, labels=labels).tolist())


def views(pairs):
    validity = [(t.startswith("Valid-"), p.startswith("Valid-")) for t, p in pairs]
    binary = [(to_binary(t), to_binary(p)) for t, p in pairs]
    stage1 = [("Valid" if t else "NonValid", "Valid" if p else "NonValid") for t, p in validity]
    stage2 = [pair for pair, (t, p) in zip(binary, validity) if t and p]
    return {"six_class": scores(pairs), "stage1_validity": scores(stage1),
            "stage2_addressing": scores(stage2), "binary": scores(binary)}


def score_groups(groups):
    """Score each of the three sources separately and retain pooled diagnostics."""
    by_source = {source: views(groups[source]) for source in KNOWN_SOURCES}
    pooled = [pair for source in KNOWN_SOURCES for pair in groups[source]]
    return {"by_source": by_source, "pooled": views(pooled)}


def source_mean(evaluations):
    result = {}
    for view, reference in PAPER_AVG.items():
        result[view] = {}
        for metric, paper in zip(("accuracy", "macro_f1"), reference):
            values = [source[view][metric] for run in evaluations for source in run["by_source"].values()]
            mean = statistics.mean(values) if None not in values else None
            result[view][metric] = mean
            result[view][metric + "_paper"] = paper
            result[view][metric + "_delta_pp"] = None if mean is None else 100 * (mean - paper)
    return result
