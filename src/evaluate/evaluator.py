"""模型输出收集、固定主分类和验证阈值补充比较。"""
from __future__ import annotations

import torch

from .metrics import computeMetrics

@torch.no_grad()
def collectOutputs(model, dataLoader, device) -> tuple[list[int] | None, list[int], list[float]]:
    model.eval()
    positionPredictions: list[int] | None = []
    targets: list[int] = []
    deviationScores: list[float] = []
    for graphBatch in dataLoader:
        graphBatch = graphBatch.to(device)
        deviationLogits, positionLogits = model(graphBatch)
        deviationProbabilities = torch.sigmoid(deviationLogits).view(-1)
        if positionLogits is None:
            positionPredictions = None
        elif positionPredictions is not None:
            predictedPositions = positionLogits.argmax(dim=1) + 1
            positionPredictions.extend(predictedPositions.tolist())
        targets.extend(graphBatch.y.view(-1).tolist())
        deviationScores.extend(deviationProbabilities.tolist())
    return positionPredictions, targets, deviationScores


def calculateMetricsAtThreshold(
        positionPredictions: list[int] | None,
        targets: list[int],
        deviationScores: list[float],
        threshold: float,
) -> dict:
    if positionPredictions is None:
        finalPredictions = [int(score >= threshold) for score in deviationScores]
    else:
        finalPredictions = [
            position if score >= threshold else 0
            for position, score in zip(positionPredictions, deviationScores)
        ]
    metrics = computeMetrics(
        finalPredictions, targets, deviationScores,
        includePositionMetrics=positionPredictions is not None,
    )
    metrics["decisionThreshold"] = float(threshold)
    return metrics


@torch.no_grad()
def evaluateModel(model, dataLoader, device, threshold: float = 0.5) -> dict:
    outputs = collectOutputs(model, dataLoader, device)
    return calculateMetricsAtThreshold(*outputs, threshold)
