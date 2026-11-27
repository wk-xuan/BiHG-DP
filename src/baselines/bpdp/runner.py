"""Train or evaluate the released BPDP baseline."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as functional
from torch.utils.data import DataLoader, Subset

from src.config import ExperimentConfig

from .encoding import BpdpDataset, CibeEncoder, OssFeatureEncoder, createDeviationTargets
from .model import BpdpCollective, BpdpSeparate
from .sampling import oneSidedSelectionIndices


def copyState(module: torch.nn.Module) -> dict:
    return {
        parameterName: parameterValue.detach().cpu().clone()
        for parameterName, parameterValue in module.state_dict().items()
    }


def calculatePositiveWeight(labels: np.ndarray, config: ExperimentConfig) -> float:
    positiveCount = int(labels.sum())
    negativeCount = int(len(labels) - positiveCount)
    if positiveCount == 0 or negativeCount == 0:
        raise ValueError("BPDP 偏差类型标签必须同时包含正负样本")
    if config.training.classWeightMode == "none":
        return 1.0
    if config.training.classWeightMode == "fixed":
        return float(config.training.fixedPositiveWeight)
    if config.training.classWeightMode == "balanced":
        return (negativeCount / positiveCount) * config.training.positiveWeightFactor
    raise ValueError("classWeightMode 必须是 'balanced'、'fixed' 或 'none'")


def selectTrainingIndices(
        featureMatrix,
        labels: np.ndarray,
        config: ExperimentConfig,
        labelName: str | None = None,
):
    method = config.training.underSamplingMethod
    allIndices = np.arange(len(labels), dtype=np.int64)
    if method == "none":
        return allIndices
    if method != "one_sided":
        raise ValueError("underSamplingMethod 必须是 'none' 或 'one_sided'")

    return oneSidedSelectionIndices(
        featureMatrix=featureMatrix,
        labels=labels,
        labelName=labelName,
    )


def createLoader(
        dataset: BpdpDataset,
        batchSize: int,
        shuffle: bool,
        indices: np.ndarray | None = None,
        generator: torch.Generator | None = None,
) -> DataLoader:
    selectedDataset = dataset
    if indices is not None:
        selectedDataset = Subset(dataset, indices.tolist())
    return DataLoader(
        selectedDataset, batch_size=batchSize, shuffle=shuffle, generator=generator,
    )


def selectLearnableTypes(trainTargets: np.ndarray, deviationTypes: tuple[str, ...]):
    counts = trainTargets.sum(axis=0)
    validIndices = [index for index, count in enumerate(counts) if 0 < count < len(trainTargets)]
    excludedTypes = [name for index, name in enumerate(deviationTypes) if index not in validIndices]
    if not validIndices:
        raise RuntimeError("BPDP 训练集没有同时包含正负样本的偏差类型")
    return validIndices, excludedTypes


def calculateValidationLoss(
        model,
        validationLoader,
        device,
        positiveWeights,
        typeIndex: int | None = None,
) -> float:
    model.eval()
    lossTotal = 0.0
    sampleCount = 0
    with torch.no_grad():
        for features, _, typeTargets in validationLoader:
            features = features.to(device)
            typeTargets = typeTargets.to(device)
            if typeIndex is None:
                logits = model(features)
                targets = typeTargets
                loss = functional.binary_cross_entropy_with_logits(
                    logits,
                    targets,
                    pos_weight=positiveWeights,
                )
            else:
                logits = model.forwardClassifier(features, typeIndex)
                # 原 BPDP separate 的类别顺序为 [Deviation, NoDeviation]。
                targets = (1.0 - typeTargets[:, typeIndex]).long()
                classWeights = torch.stack([
                    positiveWeights,
                    torch.ones_like(positiveWeights),
                ])
                loss = functional.cross_entropy(
                    logits,
                    targets,
                    weight=classWeights,
                )
            currentBatchSize = features.size(0)
            lossTotal += loss.item() * currentBatchSize
            sampleCount += currentBatchSize
    return lossTotal / max(sampleCount, 1)


def trainSeparate(
        model: BpdpSeparate,
        trainDataset: BpdpDataset,
        validationLoader,
        trainFeatureMatrix,
        trainTypeTargets: np.ndarray,
        deviationTypes: tuple[str, ...],
        device,
        config: ExperimentConfig,
) -> dict:
    bestEpochByType: dict[str, int] = {}
    resampledCountByType: dict[str, int] = {}
    finalEpochByType: dict[str, int] = {}

    for typeIndex, deviationType in enumerate(deviationTypes):
        binaryLabels = trainTypeTargets[:, typeIndex].astype(np.int64)
        selectedIndices = selectTrainingIndices(
            trainFeatureMatrix, binaryLabels, config, deviationType,
        )
        resampledCountByType[deviationType] = int(len(selectedIndices))
        trainLoader = createLoader(
            trainDataset,
            config.training.batchSize,
            True,
            indices=selectedIndices,
        )
        classifier = model.classifiers[typeIndex]
        optimizer = torch.optim.Adam(
            classifier.parameters(),
            lr=config.training.learningRate,
            weight_decay=config.training.weightDecay,
        )
        positiveWeight = torch.tensor(
            calculatePositiveWeight(binaryLabels[selectedIndices], config),
            dtype=torch.float32,
            device=device,
        )
        bestValidationLoss = float("inf")
        bestState = None
        bestEpoch = 0
        epochsWithoutImprovement = 0
        finalEpoch = 0

        for epoch in range(1, config.training.maximumEpochs + 1):
            finalEpoch = epoch
            classifier.train()
            for features, _, typeTargets in trainLoader:
                features = features.to(device)
                targets = (1.0 - typeTargets[:, typeIndex]).long().to(device)
                optimizer.zero_grad()
                logits = classifier(features)
                classWeights = torch.stack([
                    positiveWeight,
                    torch.ones_like(positiveWeight),
                ])
                loss = functional.cross_entropy(
                    logits,
                    targets,
                    weight=classWeights,
                )
                loss.backward()
                optimizer.step()

            validationLoss = calculateValidationLoss(
                model,
                validationLoader,
                device,
                positiveWeight,
                typeIndex=typeIndex,
            )
            if validationLoss < bestValidationLoss:
                bestValidationLoss = validationLoss
                bestState = copyState(classifier)
                bestEpoch = epoch
                epochsWithoutImprovement = 0
            else:
                epochsWithoutImprovement += 1
            if epochsWithoutImprovement >= config.training.earlyStopPatience:
                break

        if bestState is None:
            raise RuntimeError(f"BPDP-separate 未获得最佳模型: {deviationType}")
        classifier.load_state_dict(bestState)
        bestEpochByType[deviationType] = bestEpoch
        finalEpochByType[deviationType] = finalEpoch
        print(
            f"BPDP-separate [{typeIndex + 1}/{len(deviationTypes)}] "
            f"{deviationType}: bestEpoch={bestEpoch}, samples={len(selectedIndices)}"
        )

    return {
        "bestEpochByDeviationType": bestEpochByType,
        "finalEpochByDeviationType": finalEpochByType,
        "resampledTrainCountByDeviationType": resampledCountByType,
        "bestEpoch": max(bestEpochByType.values()),
        "finalEpoch": max(finalEpochByType.values()),
    }


def trainCollective(
        model: BpdpCollective,
        trainDataset: BpdpDataset,
        validationLoader,
        trainFeatureMatrix,
        trainTypeTargets: np.ndarray,
        device,
        config: ExperimentConfig,
) -> dict:
    aggregateLabels = (trainTypeTargets.sum(axis=1) > 0).astype(np.int64)
    selectedIndices = selectTrainingIndices(
        trainFeatureMatrix, aggregateLabels, config, "anyDeviation",
    )
    trainLoader = createLoader(
        trainDataset,
        config.training.batchSize,
        True,
        indices=selectedIndices,
    )
    positiveWeights = torch.tensor(
        [
            calculatePositiveWeight(trainTypeTargets[:, index], config)
            for index in range(trainTypeTargets.shape[1])
        ],
        dtype=torch.float32,
        device=device,
    )
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.training.learningRate,
        weight_decay=config.training.weightDecay,
    )
    bestValidationLoss = float("inf")
    bestState = None
    bestEpoch = 0
    finalEpoch = 0
    epochsWithoutImprovement = 0
    for epoch in range(1, config.training.maximumEpochs + 1):
        finalEpoch = epoch
        model.train()
        for features, _, typeTargets in trainLoader:
            features = features.to(device)
            typeTargets = typeTargets.to(device)
            optimizer.zero_grad()
            logits = model(features)
            loss = functional.binary_cross_entropy_with_logits(
                logits,
                typeTargets,
                pos_weight=positiveWeights,
            )
            loss.backward()
            optimizer.step()

        validationLoss = calculateValidationLoss(
            model,
            validationLoader,
            device,
            positiveWeights,
        )
        shouldLog = epoch == 1 or epoch % config.training.logEveryEpochs == 0
        if shouldLog:
            print(f"[BPDP-collective epoch {epoch}] valLoss={validationLoss:.5f}")
        if validationLoss < bestValidationLoss:
            bestValidationLoss = validationLoss
            bestState = copyState(model)
            bestEpoch = epoch
            epochsWithoutImprovement = 0
        else:
            epochsWithoutImprovement += 1
        if epochsWithoutImprovement >= config.training.earlyStopPatience:
            break

    if bestState is None:
        raise RuntimeError("BPDP-collective 未获得最佳模型")
    model.load_state_dict(bestState)
    return {
        "bestEpoch": bestEpoch,
        "finalEpoch": finalEpoch,
        "resampledTrainCount": int(len(selectedIndices)),
    }


@torch.no_grad()
def collectOutputs(model, dataLoader, device):
    model.eval()
    targets: list[int] = []
    scores: list[float] = []
    for features, relativeTargets, _ in dataLoader:
        features = features.to(device)
        typeProbabilities = torch.sigmoid(model(features))
        anyDeviationProbability = typeProbabilities.max(dim=1).values
        targets.extend(relativeTargets.tolist())
        scores.extend(anyDeviationProbability.cpu().tolist())
    return None, targets, scores


def _create_model(config, feature_count, type_count):
    architecture = BpdpSeparate if config.model.variant == "separate" else BpdpCollective
    return architecture(feature_count, type_count, config.model.hiddenDimension, config.model.dropoutRate)


def train_bpdp(config, prepared, device):
    encoder = CibeEncoder()
    train_features = encoder.fitTransform(prepared.trainSamples)
    validation_features = encoder.transform(prepared.validationSamples)
    raw_targets = createDeviationTargets(prepared.trainSamples, prepared.deviationTypes)
    kept_indices, excluded_types = selectLearnableTypes(raw_targets, prepared.deviationTypes)
    types = tuple(prepared.deviationTypes[index] for index in kept_indices)
    train_targets = raw_targets[:, kept_indices]
    validation_targets = createDeviationTargets(prepared.validationSamples, types)
    train_data = BpdpDataset(train_features, prepared.trainSamples, train_targets)
    validation_data = BpdpDataset(validation_features, prepared.validationSamples, validation_targets)
    validation_loader = createLoader(validation_data, config.training.batchSize, False)
    sampling_features = (
        OssFeatureEncoder().fitTransform(prepared.trainSamples)
        if config.training.underSamplingMethod == "one_sided" else train_features
    )
    model = _create_model(config, encoder.featureCount, len(types)).to(device)
    if config.model.variant == "separate":
        summary = trainSeparate(
            model, train_data, validation_loader, sampling_features, train_targets, types, device, config,
        )
    else:
        summary = trainCollective(
            model, train_data, validation_loader, sampling_features, train_targets, device, config,
        )
    summary["deviationTypes"] = list(types)
    summary["excludedTrainingDegenerateTypes"] = excluded_types
    encoding = {
        "featureNames": encoder.featureNames,
        "featureVocabulary": encoder.vectorizer.vocabulary_,
        "featureScale": encoder.scaler.scale_.tolist(),
        "deviationTypes": list(types),
    }
    return model, collectOutputs(model, validation_loader, device), summary, encoding


def score_bpdp(config, prepared, checkpoint, device):
    encoding = checkpoint["encoding"]
    encoder = CibeEncoder()
    encoder.vectorizer.vocabulary_ = encoding["featureVocabulary"]
    encoder.vectorizer.feature_names_ = encoding["featureNames"]
    encoder.scaler.scale_ = np.asarray(encoding["featureScale"])
    encoder.scaler.n_features_in_ = encoder.featureCount
    types = tuple(encoding["deviationTypes"])
    model = _create_model(config, encoder.featureCount, len(types)).to(device)
    model.load_state_dict(checkpoint["stateDictionary"])
    samples = prepared.testSamples
    test_data = BpdpDataset(encoder.transform(samples), samples, createDeviationTargets(samples, types))
    loader = createLoader(test_data, config.training.batchSize, False)
    return collectOutputs(model, loader, device)
