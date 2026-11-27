"""Training for the native graph model and PROPHET."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from src.evaluate.evaluator import evaluateModel


@dataclass(frozen=True)
class TrainingOutcome:
    bestState: dict
    bestEpoch: int
    bestValidationAuprc: float
    finalEpoch: int


def hardNegativeCoefficient(training, epoch: int) -> float:
    progress = max(0, epoch - training.hardNegativeWarmupEpochs)
    return training.hardNegativeLossWeight * min(1.0, progress / training.hardNegativeRampEpochs)


def calculateNormalizedNegativeWeights(logits, targets, fraction: float, coefficient: float):
    weights = torch.ones_like(logits)
    negatives = (targets == 0).nonzero().reshape(-1)
    count = negatives.numel()
    if not count or not coefficient:
        return weights
    selected = math.ceil(count * fraction)
    # Stable ordering gives tied negatives their existing batch order.
    hardest = torch.argsort(logits.detach()[negatives], descending=True, stable=True)[:selected]
    weights[negatives] = 1.0 / (1.0 + coefficient * selected / count)
    weights[negatives[hardest]] *= 1.0 + coefficient
    return weights


def trainEpoch(model, dataLoader, optimizer, device, positiveWeight, config, *, hardNegativeWeight=0.0):
    model.train()
    total = 0.0
    count = 0
    for batch in dataLoader:
        batch = batch.to(device)
        optimizer.zero_grad()
        logits, position = model(batch)
        logits, targets = logits.reshape(-1), batch.y.reshape(-1)
        labels = (targets > 0).float()
        loss = F.binary_cross_entropy_with_logits(logits, labels, pos_weight=positiveWeight, reduction="none")
        if hardNegativeWeight:
            weights = calculateNormalizedNegativeWeights(
                logits, labels, config.training.hardNegativeFraction, hardNegativeWeight,
            )
            loss = (loss * weights).mean()
        else:
            loss = loss.mean()
        if position is not None:
            mask = (targets > 0) & (targets <= position.size(1))
            has_position = bool(mask.any())
            position_loss = F.cross_entropy(position[mask], targets[mask].long() - 1) if has_position else loss.new_zeros(())
            loss = model.combineLosses(loss, position_loss, hasPosition=has_position)
        loss.backward()
        optimizer.step()
        total += loss.item() * targets.numel()
        count += targets.numel()
    if not count:
        raise ValueError("The training split has no eligible prefixes.")
    return total / count


def trainModel(model, graphData, optimizer, device, positiveWeight, config) -> TrainingOutcome:
    """Train PROPHET and select its best validation average precision."""
    training = config.training
    best_ap = patience_ap = -math.inf
    best_state = None
    best_epoch = wait = 0
    for epoch in range(1, training.maximumEpochs + 1):
        loss = trainEpoch(model, graphData.trainLoader, optimizer, device, positiveWeight, config)
        metrics = evaluateModel(model, graphData.validationLoader, device)
        ap = metrics["auprc"]
        if not math.isfinite(loss) or not math.isfinite(ap):
            raise ValueError("Training loss and validation average precision must be finite.")
        if ap > best_ap:
            best_ap, best_epoch = ap, epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        if epoch <= training.earlyStopWarmupEpochs:
            patience_ap = best_ap
        elif ap > patience_ap and ap - patience_ap >= training.earlyStopMinimumDelta:
            patience_ap, wait = ap, 0
        else:
            wait += 1
        if epoch == 1 or epoch % training.logEveryEpochs == 0:
            print(f"[epoch {epoch}] loss={loss:.6f} validation AP={ap:.6f}", flush=True)
        if epoch > training.earlyStopWarmupEpochs and wait >= training.earlyStopPatience:
            break
    if best_state is None:
        raise ValueError("Training did not produce a validation checkpoint.")
    model.load_state_dict(best_state)
    return TrainingOutcome(best_state, best_epoch, best_ap, epoch)
