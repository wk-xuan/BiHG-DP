"""支持 SAGE、GAT 和 GATv2 的异构图编码器。"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as functional
from torch_geometric.nn import GATConv, GATv2Conv, HeteroConv, SAGEConv


def buildConvolutionLayers(
        hiddenDimension: int,
        convolutionType: str,
        edgeTypes: list[tuple[str, str, str]],
        attentionHeadCount: int,
) -> dict:
    convolutionByEdge: dict = {}
    for edgeType in edgeTypes:
        if convolutionType == "sage":
            convolutionByEdge[edgeType] = SAGEConv(hiddenDimension, hiddenDimension)
        elif convolutionType == "gat":
            convolutionByEdge[edgeType] = GATConv(
                hiddenDimension,
                hiddenDimension,
                heads=attentionHeadCount,
                concat=False,
                add_self_loops=False,
            )
        elif convolutionType == "gatv2":
            convolutionByEdge[edgeType] = GATv2Conv(
                hiddenDimension,
                hiddenDimension,
                heads=attentionHeadCount,
                concat=False,
                add_self_loops=False,
            )
        else:
            raise ValueError("convolutionType 必须是 'sage'、'gat' 或 'gatv2'")
    return convolutionByEdge


class HeteroEncoder(nn.Module):
    def __init__(
            self,
            featureDimensions: dict[str, int],
            hiddenDimension: int,
            graphLayerCount: int,
            dropoutRate: float,
            convolutionType: str,
            nodeTypes: list[str],
            edgeTypes: list[tuple[str, str, str]],
            aggregation: str,
            attentionHeadCount: int,
            useResidualConnection: bool,
            categoricalCardinalities: dict[str, int] | None = None,
            homogeneousMessagePassing: bool = False,
    ):
        super().__init__()
        self.nodeTypes = nodeTypes
        self.useResidualConnection = useResidualConnection
        self.dropoutRate = dropoutRate
        self.homogeneousMessagePassing = homogeneousMessagePassing
        if homogeneousMessagePassing and convolutionType != "sage":
            raise ValueError("同质消息传递仅支持 SAGE")

        categoricalCardinalities = categoricalCardinalities or {}
        self.inputProjections = nn.ModuleDict()
        self.inputProjectionKeys = {}
        for nodeType in nodeTypes:
            projectionKey = nodeType
            while hasattr(self.inputProjections, projectionKey):
                projectionKey = f"node_{projectionKey}"
            self.inputProjectionKeys[nodeType] = projectionKey
            if nodeType in categoricalCardinalities:
                self.inputProjections[projectionKey] = nn.Embedding(
                    categoricalCardinalities[nodeType], hiddenDimension,
                )
            else:
                self.inputProjections[projectionKey] = nn.Linear(
                    featureDimensions[nodeType], hiddenDimension,
                )

        self.convolutionLayers = nn.ModuleList()
        for _ in range(graphLayerCount):
            if homogeneousMessagePassing:
                self.convolutionLayers.append(SAGEConv(hiddenDimension, hiddenDimension))
                continue
            edgeConvolutions = buildConvolutionLayers(
                hiddenDimension,
                convolutionType,
                edgeTypes,
                attentionHeadCount,
            )
            self.convolutionLayers.append(HeteroConv(edgeConvolutions, aggr=aggregation))

        self.normalizationLayers = nn.ModuleList()
        if useResidualConnection:
            for _ in range(graphLayerCount):
                self.normalizationLayers.append(nn.LayerNorm(hiddenDimension))

    def forward(self, featureByNodeType, edgeIndexByType):
        encodedFeatures = {}
        for nodeType in self.nodeTypes:
            encodedFeatures[nodeType] = self.inputProjections[
                self.inputProjectionKeys[nodeType]
            ](
                featureByNodeType[nodeType]
            )

        for layerIndex, convolutionLayer in enumerate(self.convolutionLayers):
            if self.homogeneousMessagePassing:
                # 输入按原字段适配到同维度；消息传递合并为一类节点和一种边。
                offsets, counts = {}, []
                for nodeType in self.nodeTypes:
                    offsets[nodeType] = sum(counts)
                    counts.append(encodedFeatures[nodeType].size(0))
                features = torch.cat([encodedFeatures[t] for t in self.nodeTypes])
                edges = torch.cat([
                    edge + edge.new_tensor([[offsets[source]], [offsets[target]]])
                    for (source, _, target), edge in edgeIndexByType.items()
                ], dim=1)
                values = convolutionLayer(features, edges)
                updatedFeatures = dict(zip(self.nodeTypes, values.split(counts), strict=True))
            else:
                updatedFeatures = convolutionLayer(encodedFeatures, edgeIndexByType)
            if self.useResidualConnection:
                for nodeType in self.nodeTypes:
                    residualValue = encodedFeatures[nodeType] + updatedFeatures[nodeType]
                    updatedFeatures[nodeType] = self.normalizationLayers[layerIndex](
                        residualValue
                    )

            for nodeType in self.nodeTypes:
                nodeFeatures = functional.relu(updatedFeatures[nodeType])
                if self.dropoutRate > 0:
                    nodeFeatures = functional.dropout(
                        nodeFeatures,
                        p=self.dropoutRate,
                        training=self.training,
                    )
                updatedFeatures[nodeType] = nodeFeatures
            encodedFeatures = updatedFeatures
        return encodedFeatures
