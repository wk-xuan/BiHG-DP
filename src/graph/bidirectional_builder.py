"""B1 双向异构图：按训练集属性规范动态创建节点、特征和关系。"""
from __future__ import annotations

import math

import torch
from torch_geometric.data import HeteroData

from src.preprocessing.log_parser import MISSING_TOKEN
from src.preprocessing.preprocessor import (
    UNKNOWN_TOKEN,
    CategoricalAttributeSpec,
    NumericAttributeSpec,
    aggregateNumericValues,
    normalizeCategoryValue,
    parseBoolean,
)


def createOneHotVector(index: int, size: int) -> list[float]:
    vector = [0.0] * size
    vector[index] = 1.0
    return vector


class BidirectionalGraphBuilder:
    def __init__(
            self,
            activityToIndex: dict[str, int],
            maximumTraceLength: int,
            hasResource: bool,
            resourceToIndex: dict[str, int],
            hasRole: bool,
            roleToIndex: dict[str, int],
            hasAmount: bool,
            useTimeFeatures: bool,
            timeFeatureStats: dict[str, tuple[float, float]] | None,
            includeEventSelfLoops: bool,
            learnedCategoricalNodeEmbeddings: bool = False,
            concatenateEventTimeEncoding: bool = False,
            categoricalAttributes: tuple[CategoricalAttributeSpec, ...] | None = None,
            numericAttributes: tuple[NumericAttributeSpec, ...] = (),
            graphDirection: str = "bidirectional",
    ):
        if graphDirection not in {"bidirectional", "forward"}:
            raise ValueError("未知 graphDirection")
        self.graphDirection = graphDirection
        self.activityToIndex = activityToIndex
        self.activityCount = len(activityToIndex)
        self.maximumTraceLength = maximumTraceLength
        self.useTimeFeatures = useTimeFeatures
        self.timeFeatureStats = timeFeatureStats
        self.includeEventSelfLoops = includeEventSelfLoops
        self.learnedCategoricalNodeEmbeddings = learnedCategoricalNodeEmbeddings
        self.concatenateEventTimeEncoding = concatenateEventTimeEncoding
        self.legacyAttributes = categoricalAttributes is None
        if categoricalAttributes is None:
            attributes: list[CategoricalAttributeSpec] = []
            if hasResource:
                attributes.append(CategoricalAttributeSpec(
                    "resource", ("resource",), "event", resourceToIndex,
                ))
            if hasRole:
                attributes.append(CategoricalAttributeSpec(
                    "role", ("role",), "event", roleToIndex,
                ))
            categoricalAttributes = tuple(attributes)
        self.categoricalAttributes = categoricalAttributes
        self.numericAttributes = numericAttributes
        self.hasAmount = hasAmount and self.legacyAttributes
        if useTimeFeatures and timeFeatureStats is None:
            raise ValueError("启用时序特征时必须提供训练集统计量")

    @property
    def featureDimensions(self) -> dict[str, int]:
        dimensions = {
            "event": 4 + (
                8 if self.useTimeFeatures and self.concatenateEventTimeEncoding
                else 2 if self.useTimeFeatures else 0
            ) + sum(
                spec.dimension for spec in self.numericAttributes
                if spec.level == "event"
            ),
            "activity": 1 if self.learnedCategoricalNodeEmbeddings else self.activityCount,
            "global": 3 + self.activityCount + sum(
                spec.dimension for spec in self.numericAttributes
                if spec.level == "case"
            ),
        }
        if self.useTimeFeatures:
            dimensions["global"] += 2
            dimensions["time"] = 6
        if self.hasAmount:
            dimensions["global"] += 1
        for spec in self.categoricalAttributes:
            dimensions[spec.nodeType] = (
                1 if self.learnedCategoricalNodeEmbeddings else len(spec.vocabulary)
            )
        return dimensions

    @property
    def categoricalCardinalities(self) -> dict[str, int]:
        if not self.learnedCategoricalNodeEmbeddings:
            return {}
        cardinalities = {"activity": self.activityCount}
        cardinalities.update({
            spec.nodeType: len(spec.vocabulary)
            for spec in self.categoricalAttributes
        })
        return cardinalities

    @staticmethod
    def resolveCategoryIndex(
            mapping: dict[str, int],
            value,
            fieldName: str,
    ) -> int:
        token = normalizeCategoryValue(value)
        if token in mapping:
            return mapping[token]
        if UNKNOWN_TOKEN in mapping:
            return mapping[UNKNOWN_TOKEN]
        raise KeyError(f"{fieldName} 出现训练词表外取值且没有 {UNKNOWN_TOKEN}: {token}")

    @classmethod
    def resolveCategoryToken(
            cls,
            mapping: dict[str, int],
            value,
            fieldName: str,
    ) -> str:
        token = normalizeCategoryValue(value)
        cls.resolveCategoryIndex(mapping, token, fieldName)
        return token if token in mapping else UNKNOWN_TOKEN

    @staticmethod
    def createEdgeTensor(edges: list[tuple[int, int]]) -> torch.Tensor:
        if not edges:
            return torch.empty((2, 0), dtype=torch.long)
        return torch.tensor(edges, dtype=torch.long).t().contiguous()

    def standardizeTime(self, event: dict) -> tuple[float, float]:
        if self.timeFeatureStats is None:
            raise RuntimeError("时序统计量尚未初始化")
        elapsedMean, elapsedStandardDeviation = self.timeFeatureStats["elapsedLog"]
        gapMean, gapStandardDeviation = self.timeFeatureStats["gapLog"]
        return (
            (event["elapsedLog"] - elapsedMean) / elapsedStandardDeviation,
            (event["gapLog"] - gapMean) / gapStandardDeviation,
        )

    @staticmethod
    def createTimeKey(event: dict) -> tuple[int, int]:
        return int(event["dayOfWeek"]), int(event["hour"])

    @staticmethod
    def createTimeNodeFeatures(timeKey: tuple[int, int]) -> list[float]:
        dayOfWeek, hour = timeKey
        hourAngle = 2.0 * math.pi * hour / 24.0
        weekdayAngle = 2.0 * math.pi * dayOfWeek / 7.0
        return [
            math.sin(hourAngle), math.cos(hourAngle),
            math.sin(weekdayAngle), math.cos(weekdayAngle),
            float(dayOfWeek >= 5),
            float(dayOfWeek < 5 and 8 <= hour < 18),
        ]

    def createEventTimeFeatures(self, event: dict) -> list[float]:
        return [
            *self.standardizeTime(event),
            *self.createTimeNodeFeatures(self.createTimeKey(event)),
        ]

    @staticmethod
    def reverseEdges(edges: list[tuple[int, int]]) -> list[tuple[int, int]]:
        return [(target, source) for source, target in edges]

    @staticmethod
    def attributeValue(event: dict, column: str):
        attributes = event.get("attributes", {})
        if column in attributes:
            return attributes[column]
        aliases = {
            "org:resource": "resource", "org:role": "role",
            "case:Amount": "amount", "event:amount": "amount",
            "lifecycle:transition": "lifecycle",
        }
        return event.get(aliases.get(column, column), MISSING_TOKEN)

    def categoryTokens(
            self,
            spec: CategoricalAttributeSpec,
            event: dict,
    ) -> list[str]:
        tokens = {
            self.resolveCategoryToken(
                spec.vocabulary,
                self.attributeValue(event, column),
                spec.nodeType,
            )
            for column in spec.columns
        }
        return sorted(tokens or {MISSING_TOKEN})

    def numericValues(
            self,
            spec: NumericAttributeSpec,
            event: dict,
    ) -> list[float]:
        values: list[float | None] = []
        for column in spec.columns:
            rawValue = self.attributeValue(event, column)
            if spec.isBoolean:
                parsed = parseBoolean(rawValue)
            else:
                try:
                    parsed = float(rawValue)
                    if not math.isfinite(parsed):
                        parsed = None
                except (TypeError, ValueError):
                    parsed = None
            values.append(parsed)
        if spec.aggregateFamily:
            values = aggregateNumericValues([
                value for value in values if value is not None
            ])
        encoded: list[float] = []
        for value, (fillValue, mean, standardDeviation) in zip(
                values, spec.statistics, strict=True,
        ):
            completed = fillValue if value is None else value
            encoded.append(
                completed if spec.isBoolean
                else (completed - mean) / standardDeviation
            )
        return encoded

    def categoryFeature(self, spec: CategoricalAttributeSpec, token: str):
        index = self.resolveCategoryIndex(spec.vocabulary, token, spec.nodeType)
        return index if self.learnedCategoricalNodeEmbeddings else createOneHotVector(
            index, len(spec.vocabulary),
        )

    @staticmethod
    def validateGraphEdges(graph: HeteroData) -> None:
        for sourceType, relation, targetType in graph.edge_types:
            edgeIndex = graph[sourceType, relation, targetType].edge_index
            assert edgeIndex.shape[0] == 2
            if edgeIndex.numel() == 0:
                continue
            assert int(edgeIndex.min()) >= 0
            assert int(edgeIndex[0].max()) < graph[sourceType].x.shape[0]
            assert int(edgeIndex[1].max()) < graph[targetType].x.shape[0]

    def buildGraph(self, sample: dict) -> HeteroData:
        prefixEvents = sample["prefixEvents"]
        prefixLength = len(prefixEvents)
        if prefixLength == 0:
            raise ValueError("不能为长度为 0 的前缀构图")

        activityTokens = [
            self.resolveCategoryToken(
                self.activityToIndex, event["activity"], "activity",
            )
            for event in prefixEvents
        ]
        activityValues = sorted(set(activityTokens))
        activityNodeIndex = {
            value: index for index, value in enumerate(activityValues)
        }
        activityFeatures = [
            (
                self.resolveCategoryIndex(self.activityToIndex, value, "activity")
                if self.learnedCategoricalNodeEmbeddings
                else createOneHotVector(
                    self.resolveCategoryIndex(self.activityToIndex, value, "activity"),
                    self.activityCount,
                )
            )
            for value in activityValues
        ]

        categoryFeatures: dict[str, list] = {}
        eventCategoryEdges: dict[str, list[tuple[int, int]]] = {}
        globalCategoryEdges: dict[str, list[tuple[int, int]]] = {}
        for spec in self.categoricalAttributes:
            if spec.level == "case":
                tokens = self.categoryTokens(spec, prefixEvents[0])
            else:
                tokens = sorted({
                    token
                    for event in prefixEvents
                    for token in self.categoryTokens(spec, event)
                })
            indices = {value: index for index, value in enumerate(tokens)}
            categoryFeatures[spec.nodeType] = [
                self.categoryFeature(spec, token) for token in tokens
            ]
            if spec.level == "case":
                globalCategoryEdges[spec.nodeType] = [
                    (0, indices[token]) for token in tokens
                ]
            else:
                eventCategoryEdges[spec.nodeType] = [
                    (eventIndex, indices[token])
                    for eventIndex, event in enumerate(prefixEvents)
                    for token in self.categoryTokens(spec, event)
                ]

        timeKeys: list[tuple[int, int]] = []
        timeNodeIndex: dict[tuple[int, int], int] = {}
        if self.useTimeFeatures:
            timeKeys = sorted({self.createTimeKey(event) for event in prefixEvents})
            timeNodeIndex = {value: index for index, value in enumerate(timeKeys)}

        activityCounts: dict[str, int] = {}
        eventFeatures: list[list[float]] = []
        eventActivityEdges: list[tuple[int, int]] = []
        eventTimeEdges: list[tuple[int, int]] = []
        for eventIndex, (event, activity) in enumerate(zip(
                prefixEvents, activityTokens, strict=True,
        )):
            occurrenceCount = activityCounts.get(activity, 0) + 1
            activityCounts[activity] = occurrenceCount
            features = [
                (eventIndex + 1) / self.maximumTraceLength,
                (prefixLength - eventIndex - 1) / self.maximumTraceLength,
                occurrenceCount / prefixLength,
                float(occurrenceCount > 1),
            ]
            if self.useTimeFeatures:
                features.extend(
                    self.createEventTimeFeatures(event)
                    if self.concatenateEventTimeEncoding
                    else self.standardizeTime(event)
                )
                eventTimeEdges.append((
                    eventIndex, timeNodeIndex[self.createTimeKey(event)],
                ))
            for spec in self.numericAttributes:
                if spec.level == "event":
                    features.extend(self.numericValues(spec, event))
            eventFeatures.append(features)
            eventActivityEdges.append((eventIndex, activityNodeIndex[activity]))

        knownActivityCount = max(
            self.activityCount
            - int(UNKNOWN_TOKEN in self.activityToIndex)
            - int(MISSING_TOKEN in self.activityToIndex),
            1,
        )
        repeatedEventCount = sum(
            max(occurrenceCount - 1, 0)
            for occurrenceCount in activityCounts.values()
        )
        activityHistogram = [0.0] * self.activityCount
        for activity in activityTokens:
            activityHistogram[
                self.resolveCategoryIndex(self.activityToIndex, activity, "activity")
            ] += 1.0 / prefixLength

        globalFeatures = [
            prefixLength / self.maximumTraceLength,
            len(activityCounts) / knownActivityCount,
            repeatedEventCount / prefixLength,
            *activityHistogram,
        ]
        if self.useTimeFeatures:
            globalFeatures.extend(self.standardizeTime(prefixEvents[-1]))
        if self.hasAmount:
            globalFeatures.append(math.log1p(max(float(prefixEvents[0]["amount"]), 0.0)))
        for spec in self.numericAttributes:
            if spec.level == "case":
                globalFeatures.extend(self.numericValues(spec, prefixEvents[0]))

        nextEdges = [(index, index + 1) for index in range(prefixLength - 1)]
        if self.includeEventSelfLoops:
            nextEdges.extend((index, index) for index in range(prefixLength))
        eventToGlobalEdges = [(index, 0) for index in range(prefixLength)]

        graph = HeteroData()
        graph["event"].x = torch.tensor(eventFeatures, dtype=torch.float)
        categoryDtype = torch.long if self.learnedCategoricalNodeEmbeddings else torch.float
        graph["activity"].x = torch.tensor(activityFeatures, dtype=categoryDtype)
        graph["global"].x = torch.tensor([globalFeatures], dtype=torch.float)
        if self.useTimeFeatures:
            graph["time"].x = torch.tensor(
                [self.createTimeNodeFeatures(key) for key in timeKeys],
                dtype=torch.float,
            )
        for spec in self.categoricalAttributes:
            graph[spec.nodeType].x = torch.tensor(
                categoryFeatures[spec.nodeType], dtype=categoryDtype,
            )

        graph["event", "next", "event"].edge_index = self.createEdgeTensor(nextEdges)
        graph["event", "previous", "event"].edge_index = self.createEdgeTensor(
            self.reverseEdges(nextEdges),
        )
        graph["event", "acts_as", "activity"].edge_index = self.createEdgeTensor(
            eventActivityEdges,
        )
        graph["activity", "describes", "event"].edge_index = self.createEdgeTensor(
            self.reverseEdges(eventActivityEdges),
        )
        graph["event", "belongs_to", "global"].edge_index = self.createEdgeTensor(
            eventToGlobalEdges,
        )
        graph["global", "context_for", "event"].edge_index = self.createEdgeTensor(
            self.reverseEdges(eventToGlobalEdges),
        )
        if self.useTimeFeatures:
            graph["event", "occurs_at", "time"].edge_index = self.createEdgeTensor(
                eventTimeEdges,
            )
            graph["time", "time_context_for", "event"].edge_index = self.createEdgeTensor(
                self.reverseEdges(eventTimeEdges),
            )
        for spec in self.categoricalAttributes:
            nodeType = spec.nodeType
            if spec.level == "case":
                edges = globalCategoryEdges[nodeType]
                graph["global", f"has_{nodeType}", nodeType].edge_index = (
                    self.createEdgeTensor(edges)
                )
                graph[nodeType, f"context_for_{nodeType}", "global"].edge_index = (
                    self.createEdgeTensor(self.reverseEdges(edges))
                )
            else:
                edges = eventCategoryEdges[nodeType]
                forwardRelation = (
                    f"belongs_to_{nodeType}" if spec.level == "entity"
                    else f"has_{nodeType}"
                )
                reverseRelation = (
                    f"contains_{nodeType}_event" if spec.level == "entity"
                    else f"describes_{nodeType}"
                )
                graph["event", forwardRelation, nodeType].edge_index = (
                    self.createEdgeTensor(edges)
                )
                graph[nodeType, reverseRelation, "event"].edge_index = (
                    self.createEdgeTensor(self.reverseEdges(edges))
                )
        if self.graphDirection == "forward":
            # 与 schema 一致：每对关系只保留第一条，不补回反向边。
            for edgeType in graph.edge_types[1::2]:
                del graph[edgeType]
        graph.y = torch.tensor([sample["relativeTarget"]], dtype=torch.long)
        self.validateGraphEdges(graph)
        return graph
