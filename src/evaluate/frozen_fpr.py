"""Freeze validation FP budgets and apply them unchanged to held-out probabilities."""
from __future__ import annotations

import json
import math

from .fp_budget import selectRecallAtFpBudget
from .threshold_strategies import arrays, point_metrics


BUDGET_PERCENTAGES = (1, 5, 10)


def _probability_arrays(labels, scores):
    y, s = arrays(labels, scores)
    if ((s < 0) | (s > 1)).any():
        raise ValueError("FPR evaluation requires probabilities in [0, 1]")
    return y, s


def freeze_validation_fpr_budgets(labels, scores):
    """Select maximum-recall working points for the three validation budgets."""
    y, _ = _probability_arrays(labels, scores)
    negatives = len(y) - int(y.sum())
    if negatives in (0, len(y)):
        # There is no FP/Recall trade-off to estimate from single-class validation.
        return None
    return {
        str(percent): selectRecallAtFpBudget(labels, scores, negatives * percent // 100)
        | {"selection_split": "validation"}
        for percent in BUDGET_PERCENTAGES
    }


def apply_frozen_fpr_budgets(labels, scores, selections):
    """Evaluate frozen rules on the held-out population without selecting on it."""
    if selections is None:
        return None
    _probability_arrays(labels, scores)
    if not isinstance(selections, dict) or selections.keys() != {str(p) for p in BUDGET_PERCENTAGES}:
        raise ValueError("frozen validation selections must contain the 1%, 5%, and 10% budgets")
    result = {}
    for percent in BUDGET_PERCENTAGES:
        selection = selections[str(percent)]
        if not isinstance(selection, dict) or selection.get("selection_split") != "validation":
            raise ValueError("frozen FPR selections must come from validation")
        threshold = selection.get("threshold")
        rule = selection.get("decisionRule")
        reject_all = rule == "rejectAll" and threshold is None and "threshold" in selection
        valid_threshold = (rule == "score>=threshold" and type(threshold) in (int, float)
                           and math.isfinite(threshold) and 0 <= threshold <= 1)
        if not (reject_all or valid_threshold):
            raise ValueError(f"invalid frozen decision rule for the {percent}% FPR budget")
        point = point_metrics(labels, scores, 2.0 if reject_all else threshold)
        point["threshold"] = threshold
        negatives = point["fp"] + point["tn"]
        point["budget_met"] = point["fp"] * 100 <= percent * negatives if negatives else None
        point["validationSelection"] = selection
        result[str(percent)] = point
    return result


def read_prediction_json(path, split):
    """Read a score pair or a supported paper archive's prefix-level predictions."""
    with path.open(encoding="utf-8-sig") as stream:
        document = json.load(stream)
    try:
        if document.get("split", split) not in ({"val", "validation"} if split == "validation" else {"test"}):
            raise ValueError(f"expected {split} predictions")
        other = "test" if split == "validation" else "validation"
        if f"{other}Predictions" in document and f"{split}Predictions" not in document:
            raise ValueError(f"expected {split} predictions")
        block = document.get(f"{split}Predictions", document)
        if "records" in block:
            rows = block["records"]
            labels = [row["y_true"] for row in rows]
            scores = [row["y_score"] for row in rows]
            lengths = [row["prefix_length"] for row in rows]
        elif "binaryLabels" in block:
            labels, scores = block["binaryLabels"], block["deviationScores"]
            lengths = block.get("prefixLengths")
            if "orderedKeys" in block:
                lengths = [length for _, length in block["orderedKeys"]]
        else:
            labels = block["y_true"]
            scores = block["y_score"] if "y_score" in block else block["probs"]
            lengths = block.get("prefix_lengths")
        if lengths is not None:
            if not all(type(length) is int and length >= 1 for length in lengths):
                raise ValueError("prefix lengths must be positive integers")
            rows = [(label, score) for label, score, length in zip(labels, scores, lengths, strict=True)
                    if length >= 2]
            labels = [label for label, _ in rows]
            scores = [score for _, score in rows]
        _probability_arrays(labels, scores)
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{path}: invalid {split} prediction JSON: {error}") from error
    return labels, scores
