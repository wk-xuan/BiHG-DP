"""按 case 划分集合，并从完整轨迹生成预测前缀。"""
from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class CaseSplit:
    trainIds: list[str]
    validationIds: list[str]
    testIds: list[str]


def splitCases(
        caseIds: list[str],
        validationRatio: float,
        testRatio: float,
        seed: int,
) -> CaseSplit:
    """划分互斥的 train/validation/test，不创建独立 reference 集。"""
    if validationRatio < 0 or testRatio < 0:
        raise ValueError("划分比例不能为负")
    if validationRatio + testRatio >= 1:
        raise ValueError("validationRatio + testRatio 必须小于 1")
    shuffledIds = list(caseIds)
    randomGenerator = random.Random(seed)
    randomGenerator.shuffle(shuffledIds)

    caseCount = len(shuffledIds)
    testCount = int(caseCount * testRatio)
    validationCount = int(caseCount * validationRatio)
    trainCount = caseCount - testCount - validationCount
    if min(trainCount, validationCount, testCount) <= 0:
        raise ValueError("数据量不足以产生非空 train/validation/test 集合")
    testEnd = testCount
    validationEnd = testCount + validationCount
    return CaseSplit(
        trainIds=shuffledIds[validationEnd:],
        validationIds=shuffledIds[testEnd:validationEnd],
        testIds=shuffledIds[:testEnd],
    )


def validateCaseSplit(caseIds: list[str], caseSplit: CaseSplit) -> None:
    splitLists = (
        caseSplit.trainIds,
        caseSplit.validationIds,
        caseSplit.testIds,
    )
    splitSets = [set(identifierList) for identifierList in splitLists]
    for leftIndex in range(len(splitSets)):
        for rightIndex in range(leftIndex + 1, len(splitSets)):
            if splitSets[leftIndex].intersection(splitSets[rightIndex]):
                raise RuntimeError("train/validation/test case 集合发生重叠")

    coveredIds: set[str] = set()
    for identifierSet in splitSets:
        coveredIds.update(identifierSet)
    if coveredIds != set(caseIds):
        raise RuntimeError("case 划分未完整覆盖数据集")


def createSplitMap(caseSplit: CaseSplit) -> dict[str, str]:
    splitMap: dict[str, str] = {}
    for caseId in caseSplit.trainIds:
        splitMap[caseId] = "train"
    for caseId in caseSplit.validationIds:
        splitMap[caseId] = "validation"
    for caseId in caseSplit.testIds:
        splitMap[caseId] = "test"
    return splitMap


def buildPrefixSamples(
        caseEvents: dict[str, list[dict]],
        positionsByCase: dict[str, list[int]],
        splitMap: dict[str, str],
        deviationsByCase: dict[str, list[dict]] | None = None,
        allowedDeviationTypes: set[str] | None = None,
        predictionHorizon: int | None = None,
) -> list[dict]:
    """只生成首次偏差发生前的前缀；可选仅预测未来若干对齐位置。"""
    if predictionHorizon is not None and (
        type(predictionHorizon) is not int or predictionHorizon < 1
    ):
        raise ValueError("predictionHorizon 必须是正整数或 None")
    samples: list[dict] = []
    for caseId, splitName in splitMap.items():
        events = caseEvents[caseId]
        deviationPositions = positionsByCase.get(caseId, [])
        eventCount = len(events)
        firstDeviation = deviationPositions[0] if deviationPositions else 0

        if firstDeviation == 0:
            lastPrefixLength = eventCount - 1
        else:
            lastPrefixLength = min(eventCount - 1, firstDeviation - 1)

        for prefixLength in range(1, lastPrefixLength + 1):
            relativeTarget = 0
            if firstDeviation > 0:
                distance = firstDeviation - prefixLength
                if predictionHorizon is None or distance <= predictionHorizon:
                    relativeTarget = distance
            sample = {
                "caseId": caseId,
                "split": splitName,
                "prefixLength": prefixLength,
                "traceLength": eventCount,
                "relativeTarget": relativeTarget,
                # 对齐中的 model move 可位于最后一个日志事件之后，因此删失窗口
                # 还包含一个终止边界位置，而不只是真实剩余事件数。
                "remainingSteps": eventCount + 1 - prefixLength,
                "prefixEvents": events[:prefixLength],
            }
            if deviationsByCase is not None:
                futureTypes = set()
                futureFirstPositions: dict[str, int] = {}
                for deviation in deviationsByCase.get(caseId, []):
                    if deviation["position"] <= prefixLength or (
                        predictionHorizon is not None
                        and deviation["position"] - prefixLength > predictionHorizon
                    ):
                        continue
                    deviationType = deviation["type"]
                    if (
                        allowedDeviationTypes is not None
                        and deviationType not in allowedDeviationTypes
                    ):
                        continue
                    futureTypes.add(deviationType)
                    relativePosition = deviation["position"] - prefixLength
                    previousPosition = futureFirstPositions.get(deviationType)
                    if previousPosition is None or relativePosition < previousPosition:
                        futureFirstPositions[deviationType] = relativePosition
                sample["futureDeviationTypes"] = sorted(futureTypes)
                sample["futureDeviationFirstPositions"] = futureFirstPositions
            samples.append(sample)
    return samples
