"""Train and evaluate the native model and its ablations."""
from __future__ import annotations

import torch
from torch_geometric import seed_everything

from src.evaluate.evaluator import calculateMetricsAtThreshold, collectOutputs
from src.evaluate.frozen_fpr import freeze_validation_fpr_budgets
from src.evaluate.threshold_strategies import select_f1_threshold
from src.graph.tensor_encoder import createDataLoader, createGraphBuilder, encodeGraphTensors
from src.models.model import DeviancePredictor

from .checkpoint_selection import trainCheckpointSelection


def train_native(config, prepared):
    seed_everything(config.training.modelSeed)
    device = torch.device(config.training.preferredDevice)
    graphs = encodeGraphTensors(config, prepared)
    model = DeviancePredictor(
        config, graphs.featureDimensions, graphs.nodeTypes, graphs.edgeTypes,
        graphs.categoricalCardinalities,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.training.learningRate, weight_decay=config.training.weightDecay,
    )
    weight = torch.tensor([prepared.positiveWeightValue], device=device)
    chosen = trainCheckpointSelection(model, graphs, optimizer, device, weight, config)
    outputs = chosen["outputs"]
    labels = [int(target > 0) for target in outputs[1]]
    threshold = select_f1_threshold(labels, outputs[2])["threshold"]
    report = {
        "bestEpoch": chosen["bestEpoch"],
        "finalEpoch": chosen["finalEpoch"],
        "validationLoss": chosen["validationLoss"],
        "decisionThreshold": 0.5,
        "validationMetrics": chosen["validationMetrics"],
        "validationF1Threshold": threshold,
        "validationF1Metrics": None if threshold is None else calculateMetricsAtThreshold(*outputs, threshold),
        "validationFprBudgets": freeze_validation_fpr_budgets(labels, outputs[2]),
    }
    checkpoint = {
        "stateDictionary": chosen["stateDictionary"],
        "featureDimensions": graphs.featureDimensions,
        "nodeTypes": graphs.nodeTypes,
        "edgeTypes": graphs.edgeTypes,
        "categoricalCardinalities": graphs.categoricalCardinalities,
    }
    return report, checkpoint


def score_native(config, prepared, checkpoint):
    device = torch.device(config.training.preferredDevice)
    builder = createGraphBuilder(config, prepared)
    loader = createDataLoader(builder, prepared.testSamples, config.training.batchSize, False)
    model = DeviancePredictor(
        config=config,
        featureDimensions=checkpoint["featureDimensions"],
        nodeTypes=checkpoint["nodeTypes"],
        edgeTypes=checkpoint["edgeTypes"],
        categoricalCardinalities=checkpoint["categoricalCardinalities"],
    ).to(device)
    model.load_state_dict(checkpoint["stateDictionary"])
    return collectOutputs(model, loader, device)
