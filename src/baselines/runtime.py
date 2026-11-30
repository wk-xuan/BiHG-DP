"""Train the published baselines and score held-out prefixes with the saved encoders."""

from __future__ import annotations

from dataclasses import asdict

import torch
from torch_geometric import seed_everything

from src.evaluate.evaluator import calculateMetricsAtThreshold, collectOutputs
from src.evaluate.frozen_fpr import freeze_validation_fpr_budgets
from src.evaluate.threshold_strategies import select_f1_threshold


def _device(config):
    device = torch.device(config.training.preferredDevice)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; choose --device cpu.")
    return device


def _train_prophet(config, prepared, device):
    from src.train.trainer import trainModel

    from .prophet.encoding import encodeProphetGraphTensors
    from .prophet.model import ProphetDeviationPredictor

    graphs = encodeProphetGraphTensors(config, prepared)
    position_classes = prepared.featureMetadata.positionClassCount if config.model.positionLossWeight > 0 else None
    model = ProphetDeviationPredictor(config, graphs.encodingMetadata, position_classes).to(device)
    optimizer = torch.optim.Adam(
        (value for value in model.parameters() if value.requires_grad),
        lr=config.training.learningRate, weight_decay=config.training.weightDecay,
    )
    weight = torch.tensor([prepared.positiveWeightValue], device=device)
    outcome = trainModel(model, graphs, optimizer, device, weight, config)
    model.load_state_dict(outcome.bestState)
    encoding = asdict(graphs.encodingMetadata)
    encoding.pop("wordVectorsByNodeType")
    encoding["positionClassCount"] = position_classes
    summary = {"bestEpoch": outcome.bestEpoch, "finalEpoch": outcome.finalEpoch}
    return model, collectOutputs(model, graphs.validationLoader, device), summary, encoding


def _train_pgtnet(config, prepared, device):
    from .pgtnet.author_config import loadAuthorProfile
    from .pgtnet.encoding import encodePGTNetGraphTensors
    from .pgtnet.model import PGTNetDeviationPredictor
    from .pgtnet.training import trainAuthorModel

    graphs = encodePGTNetGraphTensors(config, prepared)
    model = PGTNetDeviationPredictor(config, graphs.encodingMetadata).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.training.learningRate, weight_decay=config.training.weightDecay,
    )
    profile = loadAuthorProfile(config.dataset.name)
    outcome, summary = trainAuthorModel(model, graphs, optimizer, device, config, profile)
    summary.update(bestEpoch=outcome.bestEpoch, finalEpoch=outcome.finalEpoch)
    return model, collectOutputs(model, graphs.validationLoader, device), summary, asdict(graphs.encodingMetadata)


def train_baseline(config, prepared):
    """Fit the selected baseline and its encoder on prepared training prefixes."""
    seed_everything(config.training.modelSeed)
    device = _device(config)
    backend = config.model.backend
    if backend == "bpdp":
        from .bpdp.runner import train_bpdp

        train = train_bpdp
    elif backend == "prophet":
        train = _train_prophet
    elif backend == "pgtnet":
        train = _train_pgtnet
    else:
        raise ValueError(f"Unknown baseline backend: {backend}")
    model, outputs, summary, encoding = train(config, prepared, device)
    _, targets, scores = outputs
    labels = [int(target > 0) for target in targets]
    threshold = select_f1_threshold(labels, scores)["threshold"]
    result = {
        **summary,
        "modelParameterCount": sum(parameter.numel() for parameter in model.parameters()),
        "decisionThreshold": 0.5,
        "validationMetrics": calculateMetricsAtThreshold(*outputs, 0.5),
        "validationF1Threshold": threshold,
        "validationF1Metrics": (
            None if threshold is None else calculateMetricsAtThreshold(*outputs, threshold)
        ),
        "validationFprBudgets": freeze_validation_fpr_budgets(labels, scores),
    }
    checkpoint = {
        "modelName": config.model.name,
        "encoding": encoding,
        "stateDictionary": {key: tensor.detach().cpu() for key, tensor in model.state_dict().items()},
    }
    return result, checkpoint


def score_baseline(config, prepared, checkpoint):
    """Return scores from the trained model without refitting any encoder."""
    if checkpoint["modelName"] != config.model.name:
        raise ValueError("The saved model does not match the run configuration.")
    device = _device(config)
    backend = config.model.backend
    if backend == "bpdp":
        from .bpdp.runner import score_bpdp

        return score_bpdp(config, prepared, checkpoint, device)
    encoding = dict(checkpoint["encoding"])
    state = checkpoint["stateDictionary"]
    if backend == "prophet":
        from .prophet.encoding import ProphetEncodingMetadata, ProphetGraphBuilder, createLoader
        from .prophet.model import ProphetDeviationPredictor

        position_classes = encoding.pop("positionClassCount")
        encoding["wordVectorsByNodeType"] = {
            name: state[f"valueEmbeddings.{name}.weight"] for name in encoding["nodeTypes"]
        }
        metadata = ProphetEncodingMetadata(**encoding)
        builder = ProphetGraphBuilder(metadata)
        model = ProphetDeviationPredictor(config, metadata, position_classes)
    elif backend == "pgtnet":
        from .pgtnet.encoding import PGTNetEncodingMetadata, PGTNetGraphBuilder, createLoader
        from .pgtnet.model import PGTNetDeviationPredictor

        metadata = PGTNetEncodingMetadata(**encoding)
        builder = PGTNetGraphBuilder(metadata)
        model = PGTNetDeviationPredictor(config, metadata)
    else:
        raise ValueError(f"Unknown baseline backend: {backend}")
    model.load_state_dict(state)
    loader = createLoader(builder, prepared.testSamples, config.training.batchSize, False)
    return collectOutputs(model.to(device), loader, device)
