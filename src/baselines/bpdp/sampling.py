"""BPDP 训练集使用的 One-Sided Selection。"""
from __future__ import annotations

from collections import Counter

import numpy as np
from imblearn.under_sampling import OneSidedSelection


def oneSidedSelectionIndices(
        featureMatrix,
        labels: np.ndarray,
        labelName: str | None = None,
) -> np.ndarray:
    """用官方 OSS 返回原训练矩阵行号，不把扁平特征传给后续模型。"""
    y_train = np.asarray(labels).reshape(-1)
    if len(y_train) != featureMatrix.shape[0]:
        raise ValueError("One-Sided Selection 的特征与标签数量不一致")
    if len(np.unique(y_train)) != 2:
        raise ValueError("One-Sided Selection 要求训练标签恰好包含两个类别")

    prefix = f" [{labelName}]" if labelName else ""
    beforeCounts = Counter(y_train.tolist())
    print(f"OSS采样前类别分布{prefix}: {beforeCounts}")
    print(f"参与OSS的特征维度{prefix}: {featureMatrix.shape[1]}")

    oss = OneSidedSelection(
        sampling_strategy="auto",
        random_state=0,
        n_seeds_S=250,
        n_neighbors=7,
    )
    majorityCount = max(beforeCounts.values())
    if len(set(beforeCounts.values())) == 1 or majorityCount <= oss.n_seeds_S:
        # OSS 无法从不足 251 个多数类样本中另留候选点；此时安全地保持训练集。
        X_resampled, y_resampled = featureMatrix, y_train
        sampleIndices = np.arange(len(y_train), dtype=np.int64)
    else:
        X_resampled, y_resampled = oss.fit_resample(featureMatrix, y_train)
        sampleIndices = np.asarray(oss.sample_indices_, dtype=np.int64)
    train_original_indices = np.arange(len(y_train), dtype=np.int64)
    x_train_idx = train_original_indices[sampleIndices].tolist()

    assert X_resampled.shape[0] == len(y_resampled)
    assert len(x_train_idx) == len(y_resampled)

    afterCounts = Counter(np.asarray(y_resampled).reshape(-1).tolist())
    print(f"OSS采样后类别分布{prefix}: {afterCounts}")
    positiveCount = afterCounts.get(1, 0)
    negativeCount = afterCounts.get(0, 0)
    if positiveCount > 0:
        print(
            f"OSS采样后实际比例{prefix} "
            f"positive:negative = 1:{negativeCount / positiveCount:.4f}"
        )
    else:
        print(f"警告：OSS采样后不存在positive样本{prefix}")
    print(
        f"OSS共删除 {len(y_train) - len(y_resampled)} 个训练样本，"
        f"保留 {len(y_resampled)} 个训练样本{prefix}"
    )
    return sampleIndices
