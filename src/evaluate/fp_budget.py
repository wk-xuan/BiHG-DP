"""固定FP上限的可达Recall工作点；纯标准库，供训练与离线校验共用。"""
from __future__ import annotations

import math
from itertools import groupby


def selectRecallAtFpBudget(targets: list[int], scores: list[float], budget: int) -> dict:
    if type(budget) is not int or budget < 0:
        raise ValueError("FP预算必须为非负整数")
    if not targets or len(targets) != len(scores) or any(type(t) is not int or t < 0 for t in targets):
        raise ValueError("validation标签或分数数量无效")
    if any(isinstance(s, bool) or not isinstance(s, (int, float)) or not math.isfinite(s) or not 0 <= s <= 1 for s in scores):
        raise ValueError("validation分数必须有限且位于[0,1]")
    positives = sum(t > 0 for t in targets)
    negatives = len(targets) - positives
    if not positives or not negatives or budget > negatives:
        raise ValueError("固定FP目标要求validation有正负类且预算不超过负类数")
    # None明确表示拒绝全部；即使存在score=1，也能实现零告警。
    best = (0, 0, math.inf)
    bestThreshold = None
    tp = fp = 0
    for threshold, rows in groupby(sorted(zip(scores, targets), reverse=True), key=lambda row: row[0]):
        labels = [target > 0 for _, target in rows]
        tp += sum(labels); fp += len(labels) - sum(labels)
        if fp > budget:
            break
        rank = (tp, -fp, threshold)
        if rank > best:
            best, bestThreshold = rank, float(threshold)
    tp, fp = best[0], -best[1]
    return {"fpBudget": budget, "threshold": bestThreshold,
            "decisionRule": "rejectAll" if bestThreshold is None else "score>=threshold",
            "sampleCount": len(targets), "deviantCount": positives, "normalCount": negatives,
            "truePositive": tp, "falsePositive": fp, "falseNegative": positives - tp, "trueNegative": negatives - fp,
            "deviantRecall": tp / positives, "deviantPrecision": tp / (tp + fp) if tp + fp else 0.,
            "falsePositiveRate": fp / negatives, "unusedFpBudget": budget - fp}
