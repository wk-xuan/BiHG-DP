"""Build PROPHET-style multi-view heterogeneous prefix graphs with PyG."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256

import numpy as np
import torch
from torch_geometric.data import HeteroData
from torch_geometric.loader import DataLoader

from src.config import ExperimentConfig
from src.preprocessing.preprocessor import PreparedData, UNKNOWN_TOKEN


START_TOKEN = "<START>"
INPUT_EMBEDDING_DIMENSION = 100
WORD2VEC_PARAMETERS = {
    "vector_size": INPUT_EMBEDDING_DIMENSION,
    "window": 5,
    "min_count": 1,
    "sg": 0,
    "epochs": 50,
    "workers": 1,
}


@dataclass(frozen=True)
class ProphetEncodingMetadata:
    nodeTypes: list[str]
    edgeTypes: list[tuple[str, str, str]]
    vocabularyByNodeType: dict[str, dict[str, int]]
    timeBinBoundaries: list[float]
    amountBinBoundaries: list[float]
    inputEmbeddingDimension: int
    wordVectorsByNodeType: dict[str, torch.Tensor]
    word2VecParameters: dict[str, int]


@dataclass(frozen=True)
class ProphetGraphData:
    trainLoader: DataLoader
    validationLoader: DataLoader
    testLoader: DataLoader | None
    featureDimensions: dict[str, int]
    nodeTypes: list[str]
    edgeTypes: list[tuple[str, str, str]]
    includeEventSelfLoops: bool
    encodingMetadata: ProphetEncodingMetadata


def createVocabulary(values: list[str]) -> dict[str, int]:
    orderedValues = [START_TOKEN]
    orderedValues.extend(sorted({
        str(value)
        for value in values
        if str(value) not in {START_TOKEN, UNKNOWN_TOKEN}
    }))
    if UNKNOWN_TOKEN not in orderedValues:
        orderedValues.append(UNKNOWN_TOKEN)
    return {value: index for index, value in enumerate(orderedValues)}


def selectLongestPrefixPerCase(samples: list[dict]) -> list[dict]:
    longestByCase: dict[str, dict] = {}
    for sample in samples:
        caseId = sample["caseId"]
        current = longestByCase.get(caseId)
        if current is None or sample["prefixLength"] > current["prefixLength"]:
            longestByCase[caseId] = sample
    return list(longestByCase.values())


def collectEventValues(samples: list[dict], fieldName: str) -> list[str]:
    values: list[str] = []
    for sample in selectLongestPrefixPerCase(samples):
        for event in sample["prefixEvents"]:
            values.append(str(event[fieldName]))
    return values


def collectNumericValues(
        samples: list[dict],
        fieldName: str,
        caseLevel: bool,
) -> list[float]:
    values: list[float] = []
    for sample in selectLongestPrefixPerCase(samples):
        events = sample["prefixEvents"]
        selectedEvents = events[:1] if caseLevel else events
        for event in selectedEvents:
            values.append(float(event[fieldName]))
    if not values:
        raise ValueError(f"PROPHET 无法拟合空数值特征: {fieldName}")
    return values


def createEqualFrequencyBoundaries(
        values: list[float],
        requestedBinCount: int,
) -> list[float]:
    if requestedBinCount <= 1 or min(values) == max(values):
        return []
    quantiles = np.linspace(0.0, 1.0, requestedBinCount + 1)[1:-1]
    rawBoundaries = np.quantile(np.asarray(values, dtype=float), quantiles)
    minimumValue = min(values)
    maximumValue = max(values)
    return sorted({
        float(boundary)
        for boundary in np.atleast_1d(rawBoundaries)
        if minimumValue < float(boundary) < maximumValue
    })


def createBinVocabulary(boundaries: list[float]) -> dict[str, int]:
    values = [START_TOKEN]
    values.extend(f"bin:{index}" for index in range(len(boundaries) + 1))
    return {value: index for index, value in enumerate(values)}


def resolveBinToken(value: float, boundaries: list[float]) -> str:
    binIndex = int(np.searchsorted(boundaries, value, side="right"))
    return f"bin:{binIndex}"


def uniquePairs(pairs: list[tuple[int, int]]) -> list[tuple[int, int]]:
    return list(dict.fromkeys(pairs))


def createEdgeTensor(edges: list[tuple[int, int]]) -> torch.Tensor:
    if not edges:
        return torch.empty((2, 0), dtype=torch.long)
    return torch.tensor(edges, dtype=torch.long).t().contiguous()


class ProphetGraphBuilder:
    """Map each event characteristic to its own value-node view."""

    def __init__(self, metadata: ProphetEncodingMetadata):
        self.metadata = metadata
        self.viewNodeTypes = [
            nodeType for nodeType in metadata.nodeTypes if nodeType != "trace"
        ]

    def resolveCategory(self, nodeType: str, value: str) -> int:
        vocabulary = self.metadata.vocabularyByNodeType[nodeType]
        if value in vocabulary:
            return vocabulary[value]
        if UNKNOWN_TOKEN in vocabulary:
            return vocabulary[UNKNOWN_TOKEN]
        raise KeyError(f"PROPHET {nodeType} 词表没有取值 {value!r}")

    def createSequence(self, nodeType: str, sample: dict) -> list[str]:
        if nodeType == "trace":
            return [resolveBinToken(
                float(event["amount"]),
                self.metadata.amountBinBoundaries,
            ) for event in sample["prefixEvents"]]
        sequence = [START_TOKEN]
        for event in sample["prefixEvents"]:
            if nodeType == "time":
                sequence.append(resolveBinToken(
                    float(event["elapsedLog"]),
                    self.metadata.timeBinBoundaries,
                ))
            else:
                sequence.append(str(event[nodeType]))
        return sequence

    def buildGraph(self, sample: dict) -> HeteroData:
        graph = HeteroData()
        sequenceNodeIndices: dict[str, list[int]] = {}
        uniqueNodeCounts: dict[str, int] = {}

        for nodeType in self.viewNodeTypes:
            sequence = self.createSequence(nodeType, sample)
            nodeIndexByValue: dict[str, int] = {}
            uniqueValues: list[str] = []
            indices: list[int] = []
            for value in sequence:
                if value not in nodeIndexByValue:
                    nodeIndexByValue[value] = len(uniqueValues)
                    uniqueValues.append(value)
                indices.append(nodeIndexByValue[value])
            graph[nodeType].x = torch.tensor(
                [self.resolveCategory(nodeType, value) for value in uniqueValues],
                dtype=torch.long,
            )
            sequenceNodeIndices[nodeType] = indices
            uniqueNodeCounts[nodeType] = len(uniqueValues)

        if "trace" in self.metadata.nodeTypes:
            amountValue = float(sample["prefixEvents"][0]["amount"])
            amountToken = resolveBinToken(
                amountValue,
                self.metadata.amountBinBoundaries,
            )
            graph["trace"].x = torch.tensor(
                [self.resolveCategory("trace", amountToken)],
                dtype=torch.long,
            )

        edgeLists = {edgeType: [] for edgeType in self.metadata.edgeTypes}
        for nodeType in self.viewNodeTypes:
            sequenceIndices = sequenceNodeIndices[nodeType]
            followingEdges = uniquePairs(list(zip(
                sequenceIndices[:-1],
                sequenceIndices[1:],
            )))
            edgeLists[(nodeType, "follow", nodeType)] = followingEdges
            edgeLists[(nodeType, "reverseFollow", nodeType)] = uniquePairs([
                (target, source) for source, target in followingEdges
            ])

        for leftIndex, sourceType in enumerate(self.viewNodeTypes):
            for targetType in self.viewNodeTypes[leftIndex + 1:]:
                sourceIndices = sequenceNodeIndices[sourceType]
                targetIndices = sequenceNodeIndices[targetType]
                hasEdges = uniquePairs(list(zip(sourceIndices, targetIndices)))
                edgeLists[(sourceType, f"has_{targetType}", targetType)] = hasEdges
                edgeLists[(targetType, f"reverseHas_{sourceType}", sourceType)] = [
                    (target, source) for source, target in hasEdges
                ]

        if "trace" in self.metadata.nodeTypes:
            for nodeType in self.viewNodeTypes:
                traceEdges = [(index, 0) for index in range(uniqueNodeCounts[nodeType])]
                edgeLists[(nodeType, "has_trace", "trace")] = traceEdges
                edgeLists[("trace", f"reverseHas_{nodeType}", nodeType)] = [
                    (0, index) for index in range(uniqueNodeCounts[nodeType])
                ]

        for edgeType in self.metadata.edgeTypes:
            graph[edgeType].edge_index = createEdgeTensor(edgeLists[edgeType])
        graph.y = torch.tensor([sample["relativeTarget"]], dtype=torch.long)
        return graph


def buildEdgeTypes(
        viewNodeTypes: list[str],
        includeTraceNode: bool,
) -> list[tuple[str, str, str]]:
    edgeTypes: list[tuple[str, str, str]] = []
    for nodeType in viewNodeTypes:
        edgeTypes.append((nodeType, "follow", nodeType))
        edgeTypes.append((nodeType, "reverseFollow", nodeType))
    for leftIndex, sourceType in enumerate(viewNodeTypes):
        for targetType in viewNodeTypes[leftIndex + 1:]:
            edgeTypes.append((sourceType, f"has_{targetType}", targetType))
            edgeTypes.append((targetType, f"reverseHas_{sourceType}", sourceType))
    if includeTraceNode:
        for nodeType in viewNodeTypes:
            edgeTypes.append((nodeType, "has_trace", "trace"))
            edgeTypes.append(("trace", f"reverseHas_{nodeType}", nodeType))
    return edgeTypes


def fitEncodingMetadata(
        config: ExperimentConfig,
        preparedData: PreparedData,
) -> ProphetEncodingMetadata:
    trainSamples = preparedData.trainSamples
    metadata = preparedData.featureMetadata
    viewNodeTypes = ["activity"]
    vocabularies = {
        "activity": createVocabulary(collectEventValues(trainSamples, "activity")),
    }
    if metadata.hasResource:
        viewNodeTypes.append("resource")
        vocabularies["resource"] = createVocabulary(
            collectEventValues(trainSamples, "resource"),
        )
    if metadata.hasRole:
        viewNodeTypes.append("role")
        vocabularies["role"] = createVocabulary(
            collectEventValues(trainSamples, "role"),
        )

    timeBoundaries: list[float] = []
    categoricalCardinalities = [
        len(vocabulary) - 2 for vocabulary in vocabularies.values()
    ]
    numericBinCount = max(
        sum(categoricalCardinalities) // len(categoricalCardinalities),
        1,
    )
    if config.model.useTimeFeatures:
        viewNodeTypes.append("time")
        elapsedValues = collectNumericValues(trainSamples, "elapsedLog", False)
        timeBoundaries = createEqualFrequencyBoundaries(
            elapsedValues,
            numericBinCount,
        )
        vocabularies["time"] = createBinVocabulary(timeBoundaries)

    amountBoundaries: list[float] = []
    nodeTypes = list(viewNodeTypes)
    if metadata.hasAmount:
        amountValues = collectNumericValues(trainSamples, "amount", True)
        amountBoundaries = createEqualFrequencyBoundaries(
            amountValues,
            numericBinCount,
        )
        vocabularies["trace"] = createBinVocabulary(amountBoundaries)
        nodeTypes.append("trace")

    wordVectors: dict[str, torch.Tensor] = {}
    word2VecParameters = {**WORD2VEC_PARAMETERS, "seed": config.training.modelSeed}
    encodingMetadata = ProphetEncodingMetadata(
        nodeTypes=nodeTypes,
        edgeTypes=buildEdgeTypes(viewNodeTypes, metadata.hasAmount),
        vocabularyByNodeType=vocabularies,
        timeBinBoundaries=timeBoundaries,
        amountBinBoundaries=amountBoundaries,
        inputEmbeddingDimension=INPUT_EMBEDDING_DIMENSION,
        wordVectorsByNodeType=wordVectors,
        word2VecParameters=word2VecParameters,
    )
    from gensim.models import Word2Vec

    builder = ProphetGraphBuilder(encodingMetadata)
    for nodeType in nodeTypes:
        # Match the released per-view prefix corpus; START/OOV stay zero vectors.
        sentences = [
            [token for token in builder.createSequence(nodeType, sample)
             if token not in {START_TOKEN, UNKNOWN_TOKEN}]
            for sample in trainSamples
        ]
        word2Vec = Word2Vec(
            sentences=sentences,
            hashfxn=lambda token: int.from_bytes(sha256(token.encode("utf-8")).digest()[:4], "little"),
            **word2VecParameters,
        )
        vectors = torch.zeros(len(vocabularies[nodeType]), INPUT_EMBEDDING_DIMENSION)
        for token, index in vocabularies[nodeType].items():
            if token in word2Vec.wv:
                vectors[index] = torch.from_numpy(word2Vec.wv[token].copy())
        wordVectors[nodeType] = vectors
    return encodingMetadata


def createLoader(
        builder: ProphetGraphBuilder,
        samples: list[dict],
        batchSize: int,
        shuffle: bool,
) -> DataLoader:
    graphs = [builder.buildGraph(sample) for sample in samples]
    return DataLoader(graphs, batch_size=batchSize, shuffle=shuffle)


def encodeProphetGraphTensors(
        config: ExperimentConfig,
        preparedData: PreparedData,
) -> ProphetGraphData:
    metadata = fitEncodingMetadata(config, preparedData)
    builder = ProphetGraphBuilder(metadata)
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
    return ProphetGraphData(
        trainLoader=trainLoader,
        validationLoader=validationLoader,
        testLoader=testLoader,
        featureDimensions={
            nodeType: metadata.inputEmbeddingDimension
            for nodeType in metadata.nodeTypes
        },
        nodeTypes=metadata.nodeTypes,
        edgeTypes=metadata.edgeTypes,
        includeEventSelfLoops=False,
        encodingMetadata=metadata,
    )
