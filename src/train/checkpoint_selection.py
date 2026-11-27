"""Native checkpoint selection by validation F1 at the fixed threshold."""
from __future__ import annotations

import math

import torch
from torch.nn import functional as F

from src.evaluate.evaluator import calculateMetricsAtThreshold

from .trainer import hardNegativeCoefficient, trainEpoch


@torch.no_grad()
def collectValidation(model, loader, device, positiveWeight):
    model.eval()
    targets, scores = [], []
    total_loss = 0.0
    for batch in loader:
        batch = batch.to(device)
        logits, _ = model(batch)
        logits, relative = logits.reshape(-1), batch.y.reshape(-1)
        total_loss += F.binary_cross_entropy_with_logits(
            logits.double(), (relative > 0).double(), pos_weight=positiveWeight.double(),
            reduction="sum",
        ).item()
        targets.extend(relative.cpu().tolist())
        scores.extend(torch.sigmoid(logits).cpu().tolist())
    if not targets:
        raise ValueError("The validation split has no eligible prefixes.")
    outputs = (None, targets, scores)
    return outputs, calculateMetricsAtThreshold(*outputs, 0.5), total_loss / len(targets)


def trainCheckpointSelection(model, graphData, optimizer, device, positiveWeight, config):
    training = config.training
    earliest = max(1, training.earlyStopWarmupEpochs)
    if training.hardNegativeLossWeight:
        earliest = max(earliest, training.hardNegativeWarmupEpochs + training.hardNegativeRampEpochs)
    if training.maximumEpochs < earliest:
        raise ValueError("The epoch budget ends before checkpoint selection can start.")

    best = best_rank = None
    patience_loss = math.inf
    wait = 0
    for epoch in range(1, training.maximumEpochs + 1):
        loss = trainEpoch(
            model, graphData.trainLoader, optimizer, device, positiveWeight, config,
            hardNegativeWeight=hardNegativeCoefficient(training, epoch),
        )
        outputs, metrics, validation_loss = collectValidation(
            model, graphData.validationLoader, device, positiveWeight,
        )
        rank = (metrics["deviantF1"], metrics["auprc"])
        if not all(math.isfinite(value) for value in (loss, validation_loss, *rank)):
            raise ValueError("Training and validation metrics must be finite.")
        if epoch >= earliest:
            if best_rank is None or rank > best_rank:
                best_rank = rank
                best = {
                    "stateDictionary": {
                        key: value.detach().cpu().clone() for key, value in model.state_dict().items()
                    },
                    "bestEpoch": epoch,
                    "validationMetrics": metrics,
                    "validationLoss": validation_loss,
                    "outputs": outputs,
                }
            if validation_loss < patience_loss and patience_loss - validation_loss >= training.earlyStopMinimumDelta:
                patience_loss, wait = validation_loss, 0
            else:
                wait += 1
        if epoch == 1 or epoch % training.logEveryEpochs == 0:
            print(f"[epoch {epoch}] loss={loss:.6f} validation BCE={validation_loss:.6f} "
                  f"F1@0.5={rank[0]:.6f} AP={rank[1]:.6f}", flush=True)
        if epoch >= earliest and wait >= training.earlyStopPatience:
            break
    return best | {"finalEpoch": epoch}
