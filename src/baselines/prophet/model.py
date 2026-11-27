"""PROPHET relation-specific GATv2 encoder adapted to deviation prediction."""
from __future__ import annotations

import torch
import torch.nn as nn
from torch_geometric.nn import GATv2Conv, HeteroConv, global_add_pool

from src.config import ExperimentConfig
from src.models.head import PredictionHead

from .encoding import ProphetEncodingMetadata


class ProphetDeviationPredictor(nn.Module):
    def __init__(
            self,
            config: ExperimentConfig,
            encodingMetadata: ProphetEncodingMetadata,
            positionClassCount: int | None,
    ):
        super().__init__()
        modelConfig = config.model
        hiddenDimension = modelConfig.hiddenDimension
        headCount = modelConfig.attentionHeadCount
        if hiddenDimension % headCount != 0:
            raise ValueError(
                "PROPHET hiddenDimension 必须能被 attentionHeadCount 整除"
            )
        if modelConfig.graphLayerCount <= 0:
            raise ValueError("PROPHET graphLayerCount 必须大于 0")

        self.nodeTypes = encodingMetadata.nodeTypes
        self.positionLossWeight = modelConfig.positionLossWeight
        self.taskWeighting = modelConfig.taskWeighting
        self.useResidualConnection = modelConfig.useResidualConnection
        self.dropout = nn.Dropout(modelConfig.dropoutRate)

        self.valueEmbeddings = nn.ModuleDict()
        self.inputProjections = nn.ModuleDict()
        for nodeType in self.nodeTypes:
            self.valueEmbeddings[nodeType] = nn.Embedding.from_pretrained(
                encodingMetadata.wordVectorsByNodeType[nodeType].clone(),
                freeze=True,
            )
            self.inputProjections[nodeType] = nn.Linear(
                encodingMetadata.inputEmbeddingDimension,
                hiddenDimension,
            )

        outputPerHead = hiddenDimension // headCount
        self.graphLayers = nn.ModuleList()
        for _ in range(modelConfig.graphLayerCount):
            convolutions = {}
            for edgeType in encodingMetadata.edgeTypes:
                convolutions[edgeType] = GATv2Conv(
                    (hiddenDimension, hiddenDimension),
                    outputPerHead,
                    heads=headCount,
                    concat=True,
                    dropout=modelConfig.dropoutRate,
                    add_self_loops=False,
                    share_weights=True,
                )
            self.graphLayers.append(HeteroConv(convolutions, aggr="sum"))

        self.predictionHead = PredictionHead(
            hiddenDimension=hiddenDimension,
            positionClassCount=positionClassCount,
            readoutVectorCount=1,
        )
        if self.taskWeighting == "uncertainty":
            self.binaryLogVariance = nn.Parameter(torch.zeros(()))
            self.positionLogVariance = nn.Parameter(torch.zeros(()))
        else:
            self.register_parameter("binaryLogVariance", None)
            self.register_parameter("positionLogVariance", None)

    def combineLosses(self, binaryLoss, positionLoss, hasPosition: bool = True):
        if self.taskWeighting == "uncertainty":
            combinedLoss = (
                torch.exp(-self.binaryLogVariance) * binaryLoss
                + self.binaryLogVariance
            )
            if hasPosition:
                combinedLoss = combinedLoss + (
                    torch.exp(-self.positionLogVariance) * positionLoss
                    + self.positionLogVariance
                )
            return combinedLoss
        return binaryLoss + self.positionLossWeight * positionLoss

    def encodeNodes(self, graphBatch) -> dict[str, torch.Tensor]:
        embeddings = {}
        for nodeType in self.nodeTypes:
            valueIndices = graphBatch[nodeType].x.view(-1).long()
            valueEmbeddings = self.valueEmbeddings[nodeType](valueIndices)
            projected = self.inputProjections[nodeType](valueEmbeddings)
            embeddings[nodeType] = self.dropout(torch.relu(projected))
        return embeddings

    def forward(self, graphBatch):
        embeddings = self.encodeNodes(graphBatch)
        for graphLayer in self.graphLayers:
            updated = graphLayer(embeddings, graphBatch.edge_index_dict)
            nextEmbeddings = {}
            for nodeType in self.nodeTypes:
                nodeUpdate = updated.get(nodeType)
                if nodeUpdate is None:
                    nodeUpdate = torch.zeros_like(embeddings[nodeType])
                if self.useResidualConnection:
                    nodeUpdate = nodeUpdate + embeddings[nodeType]
                nextEmbeddings[nodeType] = self.dropout(torch.relu(nodeUpdate))
            embeddings = nextEmbeddings

        graphCount = graphBatch.num_graphs
        graphEmbedding = None
        for nodeType in self.nodeTypes:
            typeEmbedding = global_add_pool(
                embeddings[nodeType],
                graphBatch[nodeType].batch,
                size=graphCount,
            )
            if graphEmbedding is None:
                graphEmbedding = typeEmbedding
            else:
                graphEmbedding = graphEmbedding + typeEmbedding
        if graphEmbedding is None:
            raise RuntimeError("PROPHET 图中没有可汇聚的节点")
        return self.predictionHead(graphEmbedding)
