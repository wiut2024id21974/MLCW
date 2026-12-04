import numpy as np
import pandas as pd

from fema.evaluation import cost_optimal_threshold, group_metrics, metrics_at


def test_metrics_at_perfect():
    y = np.array([0, 0, 1, 1])
    m = metrics_at(y, np.array([0.1, 0.2, 0.8, 0.9]), 0.5)
    assert m["roc_auc"] == 1.0 and m["tpr"] == 1.0 and m["tnr"] == 1.0 and m["f1"] == 1.0
    assert set(m) == {"roc_auc", "pr_auc", "tpr", "tnr", "precision", "f1", "accuracy", "brier",
                      "tp", "fp", "tn", "fn"}


def test_metrics_at_counts():
    y = np.array([1, 1, 1, 0, 0, 0, 0])
    p = np.array([0.9, 0.6, 0.2, 0.7, 0.3, 0.1, 0.1])
    m = metrics_at(y, p, 0.5)
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (2, 1, 1, 3)
    assert m["tpr"] == 2 / 3 and m["tnr"] == 3 / 4 and m["precision"] == 2 / 3
    assert abs(m["brier"] - np.mean((p - y) ** 2)) < 1e-12


def test_cost_threshold_ties_take_highest():
    # Perfectly separated: every threshold in (0.3, 0.7] costs 0, so the highest of them wins.
    y = np.array([0, 0, 1, 1])
    t, cost = cost_optimal_threshold(y, np.array([0.2, 0.3, 0.7, 0.8]), k=3.0)
    assert t == 0.7 and cost == 0.0


def test_cost_threshold_weights_false_negatives():
    # One positive at 0.4 and one negative at 0.6: k=3 prefers catching the positive
    # (cost 1 FP) over missing it (cost 3 FN).
    y = np.array([1, 0, 1, 0])
    p = np.array([0.4, 0.6, 0.9, 0.1])
    t, cost = cost_optimal_threshold(y, p, k=3.0)
    assert t <= 0.4 and cost == 1000 * 1 / 4


def test_group_metrics_tpr():
    y = np.array([1, 1, 0, 1, 0, 0])
    p = np.array([0.9, 0.2, 0.8, 0.7, 0.1, 0.6])
    g = pd.Series(["A", "A", "A", "B", "B", "B"])
    out = group_metrics(y, p, g, 0.5)
    assert list(out.columns) == ["n", "selection_rate", "tpr", "fpr"]
    assert out.loc["A", "tpr"] == 0.5 and out.loc["B", "tpr"] == 1.0
    assert out.loc["A", "fpr"] == 1.0 and out.loc["B", "fpr"] == 0.5
    assert out.loc["A", "n"] == 3
