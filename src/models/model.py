"""BiHG-DP and its single-component ablations."""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence
from torch_geometric.nn import global_add_pool, global_mean_pool
from torch_geometric.utils import softmax

from src.config import ExperimentConfig

from .encoder import HeteroEncoder
from .head import PredictionHead


class DeviancePredictor(nn.Module):
    def __init__(
            self,
            config: ExperimentConfig,
            featureDimensions: dict[str, int],
            nodeTypes: list[str],
            edgeTypes: list[tuple[str, str, str]],
            categoricalCardinalities: dict[str, int],
    ):
        super().__init__()
        model = config.model
        hidden = model.hiddenDimension
        self.nodeTypes = nodeTypes
        self.encoder = HeteroEncoder(
            featureDimensions=featureDimensions,
            hiddenDimension=hidden,
            graphLayerCount=model.graphLayerCount,
            dropoutRate=model.dropoutRate,
            convolutionType=model.convolutionType,
            nodeTypes=nodeTypes,
            edgeTypes=edgeTypes,
            aggregation=model.aggregation,
            attentionHeadCount=model.attentionHeadCount,
            useResidualConnection=model.useResidualConnection,
            categoricalCardinalities=categoricalCardinalities,
            homogeneousMessagePassing=model.homogeneousMessagePassing,
        )
        self.eventSequenceEncoder = nn.GRU(hidden, hidden, batch_first=True) if model.useGru else None
        self.eventAttentionGate = nn.Linear(hidden, 1) if model.eventReadout == "attention" else None
        self.predictionHead = PredictionHead(hidden, positionClassCount=None, readoutVectorCount=3)

    def createTemporalContext(self, eventEmbeddings, eventBatch, graphCount: int):
        eventCounts = torch.zeros(graphCount, dtype=torch.long, device=eventBatch.device)
        eventCounts.scatter_add_(0, eventBatch, torch.ones_like(eventBatch))
        counts = eventCounts.cpu()
        sequences = eventEmbeddings.split(counts.tolist(), dim=0)
        if self.eventSequenceEncoder is None:
            # Preserve the width of the readout with the last event in place of the GRU state.
            return torch.stack([sequence[-1] for sequence in sequences])
        padded = pad_sequence(sequences, batch_first=True)
        packed = pack_padded_sequence(padded, counts, batch_first=True, enforce_sorted=False)
        _, finalState = self.eventSequenceEncoder(packed)
        return finalState.squeeze(0)

    def createEventReadout(self, eventEmbeddings, eventBatch, graphCount: int):
        if self.eventAttentionGate is None:
            return global_mean_pool(eventEmbeddings, eventBatch, size=graphCount)
        attentionScores = self.eventAttentionGate(eventEmbeddings).view(-1)
        attentionWeights = softmax(attentionScores, eventBatch)
        weightedEvents = eventEmbeddings * attentionWeights.unsqueeze(-1)
        return global_add_pool(weightedEvents, eventBatch, size=graphCount)

    def forward(self, graphBatch):
        features = {nodeType: graphBatch[nodeType].x for nodeType in self.nodeTypes}
        embeddings = self.encoder(features, graphBatch.edge_index_dict)
        events = embeddings["event"]
        eventBatch = graphBatch["event"].batch
        graphCount = graphBatch.num_graphs
        temporal = self.createTemporalContext(events, eventBatch, graphCount)
        eventReadout = self.createEventReadout(events, eventBatch, graphCount)
        globalReadout = global_mean_pool(embeddings["global"], graphBatch["global"].batch, size=graphCount)
        return self.predictionHead(torch.cat((temporal, eventReadout, globalReadout), dim=-1))
