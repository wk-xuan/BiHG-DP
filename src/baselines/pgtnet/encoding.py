"""Encode prefixes as PGTNet attributed directly-follows process graphs."""
from __future__ import annotations

import bisect
from dataclasses import dataclass

import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.utils import get_laplacian, to_scipy_sparse_matrix, to_undirected

from src.config import ExperimentConfig
from src.preprocessing.preprocessor import PreparedData, UNKNOWN_TOKEN
from .author_config import loadAuthorProfile, randomWalkSteps
from .input import encodeAttributes, fitAttributeEncoders


@dataclass(frozen=True)
class PGTNetEncodingMetadata:
    activityToIndex: dict[str, int]
    attributeEncoders: list[dict]
    inputSchema: dict
    hasLifecycle: bool
    edgeFeatureNames: list[str]
    maximumDirectlyFollowsCount: int
    maximumElapsedSeconds: float
    sortedTrainingStartTimes: list[float]
    sortedTrainingEndTimes: list[float]
    maximumActiveCaseCount: int
    laplacianDimension: int
    randomWalkDimension: int
    authorProfile: dict

    @property
    def edgeFeatureDimension(self) -> int:
        return len(self.edgeFeatureNames)


@dataclass(frozen=True)
class PGTNetGraphData:
    trainLoader: DataLoader
    validationLoader: DataLoader
    testLoader: DataLoader | None
    featureDimensions: dict[str, int]
    nodeTypes: list[str]
    edgeTypes: list[tuple[str, str, str]]
    includeEventSelfLoops: bool
    encodingMetadata: PGTNetEncodingMetadata


def createVocabulary(values: list[str]) -> dict[str, int]:
    vocabulary = sorted({
        str(value) for value in values if str(value) != UNKNOWN_TOKEN
    })
    vocabulary.append(UNKNOWN_TOKEN)
    return {value: index for index, value in enumerate(vocabulary)}


def resolveCategory(mapping: dict[str, int], value: str) -> int:
    if value in mapping:
        return mapping[value]
    return mapping[UNKNOWN_TOKEN]


def createEventClass(event: dict) -> str:
    activity = str(event["activity"])
    lifecycle = event.get("lifecycle")
    if lifecycle is None:
        return activity
    return f"{activity}::{lifecycle}"


def countDirectlyFollows(events: list[dict]) -> dict[tuple[str, str], int]:
    counts: dict[tuple[str, str], int] = {}
    eventClasses = [createEventClass(event) for event in events]
    for relation in zip(eventClasses[:-1], eventClasses[1:]):
        counts[relation] = counts.get(relation, 0) + 1
    return counts


def calculateMaximumActiveCases(
        starts: list[float],
        ends: list[float],
) -> int:
    boundaries: dict[float, int] = {}
    for startTime, endTime in zip(starts, ends):
        boundaries[startTime] = boundaries.get(startTime, 0) + 1
        boundaries[endTime] = boundaries.get(endTime, 0) - 1
    activeCount = 0
    maximumCount = 0
    for timestamp in sorted(boundaries):
        change = boundaries[timestamp]
        activeCount += change
        maximumCount = max(maximumCount, activeCount)
    return max(maximumCount, 1)


def fitEncodingMetadata(preparedData: PreparedData, config: ExperimentConfig) -> PGTNetEncodingMetadata:
    profile = loadAuthorProfile(config.dataset.name)
    settings = profile["configuration"]
    names = settings["dataset"]["node_encoder_name"].split("+")
    spectralName = "SignNet" if "SignNet" in names else "LapPE" if "LapPE" in names else None
    inputData = preparedData.pgtnetInput
    if inputData is None or not inputData["fullTrainingCaseEvents"]:
        raise ValueError("PGTNet requires the complete traces from the training cases.")
    trainingCases = inputData["fullTrainingCaseEvents"]
    if set(trainingCases) != set(preparedData.caseSplit.trainIds):
        raise ValueError("PGTNet encoder input does not match the training case split.")
    trainingEvents = [event for events in trainingCases.values() for event in events]
    activityToIndex = createVocabulary([
        createEventClass(event) for event in trainingEvents
    ])

    attributeEncoders = fitAttributeEncoders(inputData["fields"], trainingCases)
    maximumDirectlyFollowsCount = 1
    maximumElapsedSeconds = 0.0
    startTimes: list[float] = []
    endTimes: list[float] = []
    for events in trainingCases.values():
        relationCounts = countDirectlyFollows(events)
        if relationCounts:
            maximumDirectlyFollowsCount = max(
                maximumDirectlyFollowsCount,
                max(relationCounts.values()),
            )
        maximumElapsedSeconds = max(
            maximumElapsedSeconds,
            float(events[-1]["timestampEpoch"]) - float(events[0]["timestampEpoch"]),
        )
        startTimes.append(float(events[0]["timestampEpoch"]))
        endTimes.append(float(events[-1]["timestampEpoch"]))
    sortedStartTimes = sorted(startTimes)
    sortedEndTimes = sorted(endTimes)
    maximumActiveCaseCount = calculateMaximumActiveCases(startTimes, endTimes)
    if maximumElapsedSeconds <= 0:
        maximumElapsedSeconds = 1.0

    edgeFeatureNames = [
        "directlyFollowsFrequency",
        "lastOccurrenceDuration",
        "totalOccurrenceDuration",
        "latestTargetElapsedTime",
        "latestTargetTimeOfDay",
        "latestTargetTimeOfWeek",
        "activeCaseWorkload",
    ]
    for encoder in attributeEncoders:
        if encoder["kind"] == "categorical":
            edgeFeatureNames.extend(f"{encoder['name']}={value}" for value in encoder["categories"])
        else:
            edgeFeatureNames.append(encoder["name"])

    return PGTNetEncodingMetadata(
        activityToIndex=activityToIndex,
        attributeEncoders=attributeEncoders,
        inputSchema={key: value for key, value in inputData.items() if key != "fullTrainingCaseEvents"},
        hasLifecycle=any("lifecycle" in event for event in trainingEvents),
        edgeFeatureNames=edgeFeatureNames,
        maximumDirectlyFollowsCount=maximumDirectlyFollowsCount,
        maximumElapsedSeconds=maximumElapsedSeconds,
        sortedTrainingStartTimes=sortedStartTimes,
        sortedTrainingEndTimes=sortedEndTimes,
        maximumActiveCaseCount=maximumActiveCaseCount,
        laplacianDimension=(settings["posenc_" + spectralName]["eigen"]["max_freqs"]
                            if spectralName else 0),
        randomWalkDimension=len(randomWalkSteps(profile)) if "RWSE" in names else 0,
        authorProfile=profile,
    )


class PGTNetGraphBuilder:
    def __init__(self, metadata: PGTNetEncodingMetadata):
        self.metadata = metadata
        self.positionalEncodingCache: dict[
            tuple[int, tuple[tuple[int, int], ...]],
            dict[str, torch.Tensor],
        ] = {}

    def calculateActiveCaseFeature(self, timestamp: float) -> float:
        startedCount = bisect.bisect_right(
            self.metadata.sortedTrainingStartTimes,
            timestamp,
        )
        endedCount = bisect.bisect_right(
            self.metadata.sortedTrainingEndTimes,
            timestamp,
        )
        activeCount = startedCount - endedCount
        return activeCount / self.metadata.maximumActiveCaseCount

    def createEdgeFeature(
            self,
            sample: dict,
            occurrenceIndices: list[int],
    ) -> list[float]:
        events = sample["prefixEvents"]
        latestSourceIndex = occurrenceIndices[-1]
        latestTargetIndex = latestSourceIndex + 1
        targetEvent = events[latestTargetIndex]
        durations = [
            float(events[sourceIndex + 1]["timestampEpoch"]) - float(events[sourceIndex]["timestampEpoch"])
            for sourceIndex in occurrenceIndices
        ]
        maximumElapsed = self.metadata.maximumElapsedSeconds
        isLatestPrefixEdge = latestTargetIndex == len(events) - 1
        latestElapsed = 0.0
        timeOfDay = 0.0
        timeOfWeek = 0.0
        if isLatestPrefixEdge:
            latestElapsed = (
                (float(targetEvent["timestampEpoch"]) - float(events[0]["timestampEpoch"])) / maximumElapsed
            )
            timeOfDay = float(targetEvent["authorTimeOfDay"])
            timeOfWeek = (
                float(targetEvent["authorDayOfWeek"]) + timeOfDay
            ) / 7.0

        features = [
            len(occurrenceIndices) / self.metadata.maximumDirectlyFollowsCount,
            durations[-1] / maximumElapsed,
            sum(durations) / maximumElapsed,
            latestElapsed,
            timeOfDay,
            timeOfWeek,
            self.calculateActiveCaseFeature(
                float(targetEvent["timestampEpoch"]),
            ),
        ]
        features.extend(encodeAttributes(self.metadata.attributeEncoders, events[0], targetEvent))
        return features

    def createPositionalEncodings(self, nodeCount: int,
                                  edges: list[tuple[int, int]]) -> dict[str, torch.Tensor]:
        cacheKey = (nodeCount, tuple(edges))
        cached = self.positionalEncodingCache.get(cacheKey)
        if cached is not None:
            return {key: value.clone() for key, value in cached.items()}
        settings = self.metadata.authorProfile["configuration"]
        names = settings["dataset"]["node_encoder_name"].split("+")
        index = (torch.tensor(edges, dtype=torch.long).t().contiguous()
                 if edges else torch.empty((2, 0), dtype=torch.long))
        result = {}
        if self.metadata.laplacianDimension:
            name = "SignNet" if "SignNet" in names else "LapPE"
            eigen = settings["posenc_" + name]["eigen"]
            if eigen["laplacian_norm"] != "none" or eigen["eigvec_norm"] != "L2":
                raise ValueError("当前发布配置使用未归一化Laplacian与L2特征向量")
            laplacian = to_scipy_sparse_matrix(
                *get_laplacian(to_undirected(index), normalization=None, num_nodes=nodeCount),
                num_nodes=nodeCount,
            ).toarray()
            values, vectors = np.linalg.eigh(laplacian)
            count = min(nodeCount, self.metadata.laplacianDimension)
            order = values.argsort()[:count]
            vecs = torch.from_numpy(np.real(vectors[:, order])).float()
            vecs = torch.nn.functional.normalize(vecs, p=2, dim=0)
            vals = torch.from_numpy(np.real(values[order])).float().clamp_min(0)
            # GraphGPS includes the zero eigenvalue and pads absent frequencies with NaN.
            padding = self.metadata.laplacianDimension - count
            vecs = torch.nn.functional.pad(vecs, (0, padding), value=float("nan"))
            vals = torch.nn.functional.pad(vals, (0, padding), value=float("nan"))
            keyValues, keyVectors = (("eigvals_sn", "eigvecs_sn") if name == "SignNet"
                                    else ("EigVals", "EigVecs"))
            result[keyValues] = vals.view(1, -1, 1).repeat(nodeCount, 1, 1)
            result[keyVectors] = vecs
        if "RWSE" in names:
            adjacency = torch.zeros((nodeCount, nodeCount))
            if edges:
                adjacency[index[0], index[1]] = 1.0
            degrees = adjacency.sum(dim=1, keepdim=True)
            transition = adjacency / degrees.clamp_min(1.0)
            steps = randomWalkSteps(self.metadata.authorProfile)
            power = torch.eye(nodeCount)
            columns = []
            for step in range(1, max(steps) + 1):
                power = power @ transition
                if step in steps:
                    columns.append(torch.diagonal(power))
            result["pestat_RWSE"] = torch.stack(columns, dim=1)
        if "GraphormerBias" in names:
            pe = settings["posenc_GraphormerBias"]
            result["in_degrees"] = torch.bincount(index[1], minlength=nodeCount)
            result["out_degrees"] = torch.bincount(index[0], minlength=nodeCount)
            for key, limit in (("in_degrees", pe["num_in_degrees"]),
                               ("out_degrees", pe["num_out_degrees"])):
                if int(result[key].max()) >= limit:
                    raise ValueError(f"Graphormer {key} exceeds author vocabulary {limit}")
        self.positionalEncodingCache[cacheKey] = result
        return {key: value.clone() for key, value in result.items()}

    def buildGraph(self, sample: dict) -> Data:
        events = sample["prefixEvents"]
        activitySequence = [createEventClass(event) for event in events]
        uniqueActivities = list(dict.fromkeys(activitySequence))
        nodeIndexByActivity = {
            activity: index for index, activity in enumerate(uniqueActivities)
        }
        nodeFeatures = torch.tensor([
            resolveCategory(self.metadata.activityToIndex, activity)
            for activity in uniqueActivities
        ], dtype=torch.long)

        occurrencesByEdge: dict[tuple[int, int], list[int]] = {}
        for sourcePosition in range(len(activitySequence) - 1):
            edge = (
                nodeIndexByActivity[activitySequence[sourcePosition]],
                nodeIndexByActivity[activitySequence[sourcePosition + 1]],
            )
            occurrencesByEdge.setdefault(edge, []).append(sourcePosition)
        edges = list(occurrencesByEdge)
        if edges:
            edgeIndex = torch.tensor(edges, dtype=torch.long).t().contiguous()
            edgeFeatures = torch.tensor([
                self.createEdgeFeature(sample, occurrencesByEdge[edge])
                for edge in edges
            ], dtype=torch.float)
        else:
            edgeIndex = torch.empty((2, 0), dtype=torch.long)
            edgeFeatures = torch.empty(
                (0, self.metadata.edgeFeatureDimension),
                dtype=torch.float,
            )

        positionalEncodings = self.createPositionalEncodings(
            len(uniqueActivities),
            edges,
        )
        return Data(
            x=nodeFeatures,
            edge_index=edgeIndex,
            edge_attr=edgeFeatures,
            **positionalEncodings,
            y=torch.tensor([sample["relativeTarget"]], dtype=torch.long),
        )


def createLoader(
        builder: PGTNetGraphBuilder,
        samples: list[dict],
        batchSize: int,
        shuffle: bool,
) -> DataLoader:
    graphs = [builder.buildGraph(sample) for sample in samples]
    return DataLoader(graphs, batch_size=batchSize, shuffle=shuffle)


def encodePGTNetGraphTensors(
        config: ExperimentConfig,
        preparedData: PreparedData,
) -> PGTNetGraphData:
    metadata = fitEncodingMetadata(preparedData, config)
    builder = PGTNetGraphBuilder(metadata)
    trainLoader = createLoader(
        builder,
        preparedData.trainSamples,
        config.training.batchSize,
        True,
    )
    validationLoader = createLoader(
        builder,
        preparedData.validationSamples,
        config.training.batchSize,
        False,
    )
    testLoader = None
    if config.output.runMode == "test":
        testLoader = createLoader(
            builder,
            preparedData.testSamples,
            config.training.batchSize,
            False,
        )
    return PGTNetGraphData(
        trainLoader=trainLoader,
        validationLoader=validationLoader,
        testLoader=testLoader,
        featureDimensions={"eventClass": 1},
        nodeTypes=["eventClass"],
        edgeTypes=[("eventClass", "directlyFollows", "eventClass")],
        includeEventSelfLoops=False,
        encodingMetadata=metadata,
    )
