"""Author AdamW/cosine-warmup budget; validation BCE replaces regression MAE."""
from __future__ import annotations

import math

import torch
from torch.nn import functional as F

from src.evaluate.evaluator import calculateMetricsAtThreshold
from src.train.trainer import TrainingOutcome


def cosineWarmupFactor(epoch: int, warmup: int, maximum: int) -> float:
    # GraphGPS get_cosine_schedule_with_warmup, including its nonzero first LR.
    if epoch < warmup:
        return max(1e-6, epoch / max(1, warmup))
    progress = (epoch - warmup) / max(1, maximum - warmup)
    return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))


@torch.no_grad()
def validationBinaryLoss(model, loader, device):
    model.eval()
    total, count, targets, scores = 0.0, 0, [], []
    for batch in loader:
        batch = batch.to(device)
        logits, position = model(batch)
        if position is not None:
            raise ValueError("作者PGTNet适配仅允许偏差二分类输出")
        labels = (batch.y.view(-1) > 0).float()
        logits = logits.view(-1)
        loss = F.binary_cross_entropy_with_logits(logits, labels, reduction="sum")
        total += float(loss)
        count += len(labels)
        targets.extend(labels.long().cpu().tolist())
        scores.extend(torch.sigmoid(logits).cpu().tolist())
    if not count or not math.isfinite(total):
        raise RuntimeError("validation BCE为空或非有限")
    return total / count, calculateMetricsAtThreshold(None, targets, scores, 0.5)


def trainAuthorModel(model, graphData, optimizer, device, config, profile):
    settings = profile["configuration"]["optim"]
    maximum = config.training.maximumEpochs
    warmup = min(settings["num_warmup_epochs"], maximum - 1)
    if settings["scheduler"] != "cosine_with_warmup":
        raise ValueError("未支持的作者学习率调度")
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda epoch: cosineWarmupFactor(epoch, warmup, maximum),
    )
    bestLoss, bestState, bestEpoch, bestAP = float("inf"), None, 0, float("nan")
    history = []
    optimizerSteps = 0
    for epoch in range(1, maximum + 1):
        model.train()
        totalLoss, sampleCount = 0.0, 0
        learningRate = optimizer.param_groups[0]["lr"]
        for batch in graphData.trainLoader:
            batch = batch.to(device)
            optimizer.zero_grad()
            logits, position = model(batch)
            if position is not None:
                raise ValueError("作者PGTNet适配仅允许偏差二分类输出")
            labels = (batch.y.view(-1) > 0).float()
            loss = F.binary_cross_entropy_with_logits(logits.view(-1), labels)
            if not torch.isfinite(loss):
                raise RuntimeError(f"PGTNet训练损失非有限: epoch {epoch}")
            loss.backward()
            if settings["clip_grad_norm"]:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            optimizerSteps += 1
            totalLoss += float(loss.detach()) * len(labels)
            sampleCount += len(labels)
        if not sampleCount:
            raise RuntimeError("PGTNet训练集为空")
        validationLoss, metrics = validationBinaryLoss(model, graphData.validationLoader, device)
        history.append({"epoch": epoch, "learningRate": learningRate,
                        "trainingBinaryCrossEntropy": totalLoss / sampleCount,
                        "validationBinaryCrossEntropy": validationLoss,
                        "validationAuprc": metrics["auprc"]})
        if validationLoss < bestLoss:
            bestLoss, bestEpoch, bestAP = validationLoss, epoch, metrics["auprc"]
            bestState = {key: tensor.detach().cpu().clone()
                         for key, tensor in model.state_dict().items()}
        scheduler.step()
        if epoch == 1 or epoch % config.training.logEveryEpochs == 0 or epoch == maximum:
            print(f"[PGTNet epoch {epoch}/{maximum}] lr={learningRate:.8g} "
                  f"trainBCE={history[-1]['trainingBinaryCrossEntropy']:.6f} "
                  f"valBCE={validationLoss:.6f} valAP={metrics['auprc']:.6f}", flush=True)
    if bestState is None:
        raise RuntimeError("PGTNet未获得有效validation BCE checkpoint")
    model.load_state_dict(bestState)
    return TrainingOutcome(bestState, bestEpoch, bestAP, epoch), {
        "epochMetric": "validationBinaryCrossEntropy",
        "bestValidationLoss": bestLoss,
        "optimizer": "AdamW", "scheduler": "cosine_with_warmup",
        "warmupEpochs": warmup, "gradientClipNorm": 1.0 if settings["clip_grad_norm"] else None,
        "optimizerSteps": optimizerSteps, "history": history,
    }
