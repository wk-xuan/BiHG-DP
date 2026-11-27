"""Construct native prefix graphs and their training batches."""
from __future__ import annotations

from dataclasses import dataclass

from torch_geometric.loader import DataLoader

from src.config import ExperimentConfig
from src.preprocessing.preprocessor import PreparedData

from .bidirectional_builder import BidirectionalGraphBuilder
from .schema import buildSchema


@dataclass(frozen=True)
class GraphTensorData:
    trainLoader: DataLoader
    validationLoader: DataLoader
    featureDimensions: dict[str, int]
    nodeTypes: list[str]
    edgeTypes: list[tuple[str, str, str]]
    categoricalCardinalities: dict[str, int]


def createGraphBuilder(config: ExperimentConfig, prepared: PreparedData) -> BidirectionalGraphBuilder:
    model = config.model
    metadata = prepared.featureMetadata
    return BidirectionalGraphBuilder(
        activityToIndex=metadata.activityToIndex,
        maximumTraceLength=metadata.maximumTraceLength,
        hasResource=metadata.hasResource,
        resourceToIndex=metadata.resourceToIndex,
        hasRole=metadata.hasRole,
        roleToIndex=metadata.roleToIndex,
        hasAmount=metadata.hasAmount,
        useTimeFeatures=model.useTimeFeatures,
        timeFeatureStats=metadata.timeFeatureStats,
        includeEventSelfLoops=(
            model.eventSelfLoopMode == "on"
            or (model.eventSelfLoopMode == "auto" and model.convolutionType in {"gat", "gatv2"})
        ),
        categoricalAttributes=metadata.categoricalAttributes,
        numericAttributes=metadata.numericAttributes,
        learnedCategoricalNodeEmbeddings=(
            model.learnedCategoricalNodeEmbeddings or metadata.categoricalAttributes is not None
        ),
        concatenateEventTimeEncoding=model.concatenateEventTimeEncoding,
        graphDirection=model.graphDirection,
    )


def createDataLoader(
        builder: BidirectionalGraphBuilder, samples: list[dict], batchSize: int, shuffle: bool,
) -> DataLoader:
    graphs = [builder.buildGraph(sample) for sample in samples]
    return DataLoader(graphs, batch_size=batchSize, shuffle=shuffle)


def encodeGraphTensors(config: ExperimentConfig, prepared: PreparedData) -> GraphTensorData:
    metadata = prepared.featureMetadata
    builder = createGraphBuilder(config, prepared)
    nodeTypes, edgeTypes = buildSchema(
        hasResource=metadata.hasResource,
        hasRole=metadata.hasRole,
        useTimeFeatures=config.model.useTimeFeatures,
        categoricalAttributes=metadata.categoricalAttributes,
        graphDirection=config.model.graphDirection,
    )
    batchSize = config.training.batchSize
    return GraphTensorData(
        trainLoader=createDataLoader(builder, prepared.trainSamples, batchSize, True),
        validationLoader=createDataLoader(builder, prepared.validationSamples, batchSize, False),
        featureDimensions=builder.featureDimensions,
        nodeTypes=nodeTypes,
        edgeTypes=edgeTypes,
        categoricalCardinalities=builder.categoricalCardinalities,
    )
