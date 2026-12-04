"""metrics, cost-based threshold, per-group rates (fairness)"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

# 0.01 ... 0.99
THRESHOLD_GRID = np.round(np.arange(1, 100) / 100, 2)


def _counts(y: np.ndarray, pred: np.ndarray) -> tuple[int, int, int, int]:
    """confusion matrix cells"""
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    return tp, fp, tn, fn


def _ratio(a: int, b: int) -> float:
    """a/b, nan if b == 0"""
    return a / b if b else float("nan")


def metrics_at(y, p, threshold: float) -> dict:
    """AUC / PR-AUC / Brier (no threshold) + everything from the confusion matrix at `threshold`.
    eligible if p >= threshold
    """
    y, p = np.asarray(y).astype(int), np.asarray(p, dtype=float)
    tp, fp, tn, fn = _counts(y, (p >= threshold).astype(int))
    precision, tpr = _ratio(tp, tp + fp), _ratio(tp, tp + fn)
    return {
        "roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
        "tpr": tpr, "tnr": _ratio(tn, tn + fp), "precision": precision,
        "f1": _ratio(2 * precision * tpr, precision + tpr) if tp else 0.0,
        "accuracy": (tp + tn) / len(y), "brier": brier_score_loss(y, p),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
    }


def cost_optimal_threshold(y, p, k: float = 3.0) -> tuple[float, float]:
    """threshold with the lowest k*FN + FP, returns (threshold, cost per 1000).
    missing an eligible household (FN) is k times worse than a wrong fast-track (FP)
    """
    y, p = np.asarray(y).astype(int), np.asarray(p, dtype=float)
    best_t, best_cost = None, np.inf
    for t in THRESHOLD_GRID:
        _, fp, _, fn = _counts(y, (p >= t).astype(int))
        cost = 1000 * (k * fn + fp) / len(y)
        # <= so ties go to the higher threshold
        if cost <= best_cost:
            best_t, best_cost = float(t), cost
    return best_t, float(best_cost)


def group_metrics(y, p, groups: pd.Series, threshold: float) -> pd.DataFrame:
    """n, selection rate, TPR, FPR per group. TPR gap = equal opportunity check"""
    df = pd.DataFrame({"y": np.asarray(y).astype(int), "pred": (np.asarray(p) >= threshold).astype(int),
                       "g": np.asarray(groups, dtype=object)})
    # blank -> own row
    df["g"] = df["g"].where(pd.notna(df["g"]), "not reported")
    rows = {}
    for g, d in df.groupby("g", sort=True):
        tp, fp, tn, fn = _counts(d["y"].to_numpy(), d["pred"].to_numpy())
        rows[g] = {"n": len(d), "selection_rate": d["pred"].mean(), "tpr": _ratio(tp, tp + fn),
                   "fpr": _ratio(fp, fp + tn)}
    return pd.DataFrame.from_dict(rows, orient="index")[["n", "selection_rate", "tpr", "fpr"]]
