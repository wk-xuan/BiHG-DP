"""Convert alignment moves to structured deviations."""
from __future__ import annotations

from .deviation_policy import DeviationPolicy


SKIP_MARK = ">>"


def isSkipLabel(label: object) -> bool:
    return label == SKIP_MARK or label is None


def extractDeviations(
        alignment: dict,
        policy: DeviationPolicy,
) -> list[dict]:
    """把已有 alignment 移动序列转换为偏差类型和 1-based 位置。"""
    deviations: list[dict] = []
    eventCursor = 0
    ignoredLogActivities = set(policy.ignoredLogActivities)
    ignoredModelActivities = set(policy.ignoredModelActivities)

    for move in alignment["alignment"]:
        logLabel = move[0]
        modelLabel = move[1]
        logIsSkip = isSkipLabel(logLabel)
        modelIsSkip = isSkipLabel(modelLabel)

        if not logIsSkip and not modelIsSkip:
            isReplacement = logLabel != modelLabel
            isIgnored = (
                str(logLabel) in ignoredLogActivities
                or str(modelLabel) in ignoredModelActivities
            )
            if isReplacement and policy.countReplacements and not isIgnored:
                deviations.append({
                    "kind": "replacement",
                    "position": eventCursor + 1,
                    "logLabel": logLabel,
                    "modelLabel": modelLabel,
                })
            eventCursor += 1
            continue

        if not logIsSkip and modelIsSkip:
            if policy.countLogMoves and str(logLabel) not in ignoredLogActivities:
                deviations.append({
                    "kind": "logMove",
                    "position": eventCursor + 1,
                    "logLabel": logLabel,
                    "modelLabel": None,
                })
            eventCursor += 1
            continue

        if logIsSkip and not modelIsSkip:
            if policy.countModelMoves and str(modelLabel) not in ignoredModelActivities:
                deviations.append({
                    "kind": "modelMove",
                    "position": eventCursor + 1,
                    "logLabel": None,
                    "modelLabel": modelLabel,
                })
    return deviations


def createDeviationType(deviation: dict) -> str:
    logLabel = deviation.get("logLabel")
    modelLabel = deviation.get("modelLabel")
    logPart = SKIP_MARK if logLabel is None else str(logLabel)
    modelPart = SKIP_MARK if modelLabel is None else str(modelLabel)
    return f"({logPart}, {modelPart})"
