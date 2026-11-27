"""Binary metrics and validation threshold selection."""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def arrays(labels, scores):
    if len(labels) == 0 or len(labels) != len(scores):
        raise ValueError("empty or mismatched prediction arrays")
    if any(type(y) is not int or y not in (0, 1) for y in labels):
        raise ValueError("y_true must contain binary integers")
    if any(isinstance(s, bool) or not isinstance(s, (float, int)) or not math.isfinite(s)
           for s in scores):
        raise ValueError("scores must be finite real numbers, never hard-label objects")
    return np.asarray(labels, dtype=np.int64), np.asarray(scores, dtype=np.float64)


def ranking_metrics(labels, scores):
    y, s = arrays(labels, scores)
    positives = int(y.sum())
    ap = float(average_precision_score(y, s)) if positives else None
    auroc = float(roc_auc_score(y, s)) if 0 < positives < len(y) else None
    return {"average_precision": ap, "auroc": auroc}


def point_metrics(labels, scores, threshold):
    y, s = arrays(labels, scores)
    if not isinstance(threshold, (int, float)) or not math.isfinite(threshold):
        raise ValueError("finite threshold required")
    pred = s >= threshold
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    tn = int(np.sum(~pred & (y == 0)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else None
    specificity = tn / (tn + fp) if tn + fp else None
    denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {"threshold": float(threshold), "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "precision": precision, "recall": recall,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
            "f05": 1.25 * tp / (1.25 * tp + .25 * fn + fp) if tp + fn + fp else 0.0,
            "accuracy": (tp + tn) / len(y), "mcc": (tp * tn - fp * fn) / denominator if denominator else 0.0,
            "specificity": specificity, "fpr": fp / (fp + tn) if fp + tn else None,
            "sample_count": len(y), "recall_na_reason": None if recall is not None else "no_positive_labels"}


def select_f1_threshold(labels, scores):
    y, s = arrays(labels, scores)
    positives = int(y.sum())
    if not positives:
        return {"threshold": None, "status": "undefined", "reason": "no_positive_labels",
                "objective": "max_f1", "selection_split": "validation"}
    order = np.argsort(-s, kind="stable")
    sorted_y, sorted_s = y[order], s[order]
    cumulative = np.cumsum(sorted_y)
    ends = np.r_[np.flatnonzero(sorted_s[:-1] != sorted_s[1:]), len(s) - 1]
    candidates = {float(sorted_s[i]): (int(cumulative[i]), int(i + 1 - cumulative[i])) for i in ends}
    candidates[math.nextafter(float(sorted_s[0]), math.inf)] = (0, 0)
    fixed_tp = int(y[s >= .5].sum())
    candidates[.5] = (fixed_tp, int(np.sum(s >= .5)) - fixed_tp)

    def key(threshold):
        tp, fp = candidates[threshold]
        return (Fraction(2 * tp, positives + tp + fp),
                Fraction(tp, tp + fp) if tp + fp else Fraction(0),
                -abs(threshold - .5), threshold)

    threshold = max(candidates, key=key)
    tp, fp = candidates[threshold]
    return {"threshold": threshold, "status": "selected", "objective": "max_f1",
            "selection_split": "validation", "candidate_count": len(candidates),
            "selected_tp": tp, "selected_fp": fp,
            "rule": "all_unique_scores_plus_05_and_reject_all; max_f1_then_precision_then_nearest_05_then_higher_threshold"}
