"""Released PGTNet feature encoders/GPS/SAN backbone with one binary logit."""
from __future__ import annotations

from torch import nn
from torch_geometric.nn import BatchNorm, GINEConv, GPSConv, global_add_pool, global_mean_pool

from src.config import ExperimentConfig
from .author_config import validateAuthorConfig
from .author_encoders import (
    LapPENodeEncoder, NodeEncoder, RWSENodeEncoder, SignNetNodeEncoder,
)
from .encoding import PGTNetEncodingMetadata


class PGTNetDeviationPredictor(nn.Module):
    def __init__(self, config: ExperimentConfig, encodingMetadata: PGTNetEncodingMetadata,
                 positionClassCount: int | None = None):
        super().__init__()
        self.authorProfile = validateAuthorConfig(config)
        settings = self.authorProfile["configuration"]
        dataset, gt = settings["dataset"], settings["gt"]
        hidden = gt["dim_hidden"]
        names = dataset["node_encoder_name"].split("+")[1:]
        dimensions = {
            name: settings["posenc_" + name].get("dim_pe", 0) for name in names
        }
        self.nodeEmbedding = nn.Embedding(
            len(encodingMetadata.activityToIndex), hidden - sum(dimensions.values()),
        )
        encoders = []
        dimension = self.nodeEmbedding.embedding_dim
        for name in names:
            dimension += dimensions[name]
            if name == "GraphormerBias":
                pe = settings["posenc_GraphormerBias"]
                if not pe["node_degrees_only"] or settings["graphormer"]["use_graph_token"]:
                    raise ValueError("当前作者映射只使用Graphormer度数编码且无graph token")
                encoder = NodeEncoder(dimension, pe["num_in_degrees"],
                                      pe["num_out_degrees"], use_graph_token=False)
            else:
                encoderClass = {"LapPE": LapPENodeEncoder, "RWSE": RWSENodeEncoder,
                                "SignNet": SignNetNodeEncoder}[name]
                encoder = encoderClass(dimension, expand_x=False, profile=self.authorProfile)
            encoders.append(encoder)
        self.positionalEncoders = nn.ModuleList(encoders)
        self.nodeNormalization = BatchNorm(hidden, allow_single_element=True)
        edgeDimension = encodingMetadata.edgeFeatureDimension
        if dataset["edge_encoder_name"] == "LinearEdge":
            self.edgeEncoder = nn.Linear(edgeDimension, hidden)
        elif dataset["edge_encoder_name"] == "TwoLayerLinearEdge":
            middle = (edgeDimension + hidden) // 2
            # The author's two linear edge layers deliberately have no activation.
            self.edgeEncoder = nn.Sequential(nn.Linear(edgeDimension, middle),
                                             nn.Linear(middle, hidden))
        else:
            raise ValueError(f"未知作者边编码器: {dataset['edge_encoder_name']}")
        # Upstream FeatureEncoder's edge_encoder_bn is BatchNorm1dNode: it
        # normalizes nodes a second time, not edge_attr. Preserve that behavior.
        self.postEdgeNodeNormalization = BatchNorm(hidden, allow_single_element=True)
        if gt["layer_type"] != "GINE+Transformer" or not gt["batch_norm"] or gt["layer_norm"]:
            raise ValueError("作者配置必须是GINE+Transformer和BatchNorm")
        self.graphLayers = nn.ModuleList([
            GPSConv(
                hidden,
                GINEConv(nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(),
                                       nn.Linear(hidden, hidden))),
                heads=gt["n_heads"], dropout=gt["dropout"], norm="batch_norm",
                norm_kwargs={"allow_single_element": True},
                attn_kwargs={"dropout": gt["attn_dropout"]},
            ) for _ in range(gt["layers"])
        ])
        # GraphGPS SANGraphHead(L=2), changing dim_out to one binary logit.
        self.predictionHead = nn.Sequential(
            nn.Linear(hidden, hidden // 2), nn.ReLU(),
            nn.Linear(hidden // 2, hidden // 4), nn.ReLU(),
            nn.Linear(hidden // 4, 1),
        )
        self.eventReadout = settings["model"]["graph_pooling"]
        self.hasPositionOutput = False

    def forward(self, graphBatch):
        batch = graphBatch.clone()
        batch.x = self.nodeEmbedding(batch.x.view(-1).long())
        for encoder in self.positionalEncoders:
            batch = encoder(batch)
        nodes = self.nodeNormalization(batch.x)
        edges = self.edgeEncoder(batch.edge_attr)
        nodes = self.postEdgeNodeNormalization(nodes)
        for layer in self.graphLayers:
            nodes = layer(nodes, batch.edge_index, batch.batch, edge_attr=edges)
        pooling = global_add_pool if self.eventReadout == "add" else global_mean_pool
        return self.predictionHead(pooling(nodes, batch.batch, size=batch.num_graphs)), None
