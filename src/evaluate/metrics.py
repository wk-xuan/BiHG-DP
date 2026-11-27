"""二分类、排序和偏差位置指标。"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def computeMetrics(
        predictions: list[int],
        targets: list[int],
        deviationScores: list[float] | None = None,
        *,
        includePositionMetrics: bool = True,
) -> dict[str, float | int]:
    sampleCount = len(targets)
    predictedDeviation = [prediction > 0 for prediction in predictions]
    targetDeviation = [target > 0 for target in targets]

    truePositive = 0
    falsePositive = 0
    falseNegative = 0
    trueNegative = 0
    for predictedValue, targetValue in zip(predictedDeviation, targetDeviation):
        if predictedValue and targetValue:
            truePositive += 1
        elif predictedValue and not targetValue:
            falsePositive += 1
        elif not predictedValue and targetValue:
            falseNegative += 1
        else:
            trueNegative += 1

    precisionDenominator = truePositive + falsePositive
    recallDenominator = truePositive + falseNegative
    precision = truePositive / precisionDenominator if precisionDenominator else 0.0
    recall = truePositive / recallDenominator if recallDenominator else 0.0
    f1Denominator = precision + recall
    deviantF1 = 2 * precision * recall / f1Denominator if f1Denominator else 0.0

    betaSquared = 0.25
    f05Denominator = betaSquared * precision + recall
    deviantF05 = 0.0
    if f05Denominator:
        deviantF05 = (1 + betaSquared) * precision * recall / f05Denominator
    accuracy = 0.0
    if sampleCount:
        accuracy = (truePositive + trueNegative) / sampleCount

    auroc = float("nan")
    auprc = float("nan")
    deviantCount = sum(targetDeviation)
    if deviationScores is not None and len(deviationScores) == sampleCount and sampleCount:
        binaryTargets = np.asarray(targetDeviation, dtype=int)
        scoreArray = np.asarray(deviationScores, dtype=float)
        auprc = float(average_precision_score(binaryTargets, scoreArray)) if deviantCount else 0.0
        if 0 < deviantCount < sampleCount:
            auroc = float(roc_auc_score(binaryTargets, scoreArray))

    normalCount = sampleCount - deviantCount
    noDeviationRecall = trueNegative / normalCount if normalCount else 0.0
    positiveRate = deviantCount / sampleCount if sampleCount else 0.0
    metrics = {
        "accuracy": accuracy,
        "deviantPrecision": precision,
        "deviantRecall": recall,
        "macroRecall": (recall + noDeviationRecall) / 2,
        "deviantF1": deviantF1,
        "deviantF05": deviantF05,
        "auroc": auroc,
        "auprc": auprc,
        "positiveRate": positiveRate,
        "randomAuprcBaseline": positiveRate,
        "auprcLift": auprc / positiveRate if positiveRate else float("nan"),
        "noDeviationRecall": noDeviationRecall,
        "sampleCount": sampleCount,
        "deviantCount": deviantCount,
        "normalCount": normalCount,
        "truePositive": truePositive,
        "falsePositive": falsePositive,
        "falseNegative": falseNegative,
        "trueNegative": trueNegative,
    }
    if not includePositionMetrics:
        return metrics

    deviantPairs = []
    for prediction, target in zip(predictions, targets):
        if target > 0:
            deviantPairs.append((prediction, target))

    exactPositionCount = 0
    topTwoPositionCount = 0
    absoluteErrorTotal = 0
    detectedLeadValues = []
    earlyWarningCount = 0
    for prediction, target in deviantPairs:
        if prediction == target:
            exactPositionCount += 1
        if abs(prediction - target) <= 1:
            topTwoPositionCount += 1
        absoluteErrorTotal += abs(prediction - target)
        if prediction > 0:
            detectedLeadValues.append(target - prediction)
        if 0 < prediction < target:
            earlyWarningCount += 1

    positionAccuracy = exactPositionCount / deviantCount if deviantCount else 0.0
    positionTopTwoAccuracy = topTwoPositionCount / deviantCount if deviantCount else 0.0
    meanAbsoluteError = absoluteErrorTotal / deviantCount if deviantCount else 0.0
    meanLead = float(np.mean(detectedLeadValues)) if detectedLeadValues else float("nan")
    medianLead = (
        float(np.median(detectedLeadValues)) if detectedLeadValues else float("nan")
    )
    earlyWarningFraction = earlyWarningCount / deviantCount if deviantCount else 0.0

    metrics.update({
        "positionAccuracy": positionAccuracy,
        "positionTopTwoAccuracy": positionTopTwoAccuracy,
        "meanAbsoluteError": meanAbsoluteError,
        "meanLead": meanLead,
        "medianLead": medianLead,
        "earlyWarningFraction": earlyWarningFraction,
        "leadSampleCount": len(detectedLeadValues),
    })
    return metrics
