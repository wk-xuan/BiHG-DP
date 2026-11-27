"""从 BPDP 实现提取的两层 FFN 及分离式/集合式封装。"""
from __future__ import annotations

import torch
import torch.nn as nn


class BpdpFeedForward(nn.Module):
    def __init__(
            self,
            inputDimension: int,
            outputDimension: int,
            hiddenDimension: int = 256,
            dropoutRate: float = 0.10,
    ):
        super().__init__()
        self.layerOne = nn.Linear(inputDimension, hiddenDimension)
        self.normalizationOne = nn.LayerNorm(hiddenDimension)
        self.layerTwo = nn.Linear(hiddenDimension, hiddenDimension)
        self.normalizationTwo = nn.LayerNorm(hiddenDimension)
        self.outputLayer = nn.Linear(hiddenDimension, outputDimension)
        self.activation = nn.LeakyReLU()
        self.dropout = nn.Dropout(dropoutRate)

    def forward(self, inputs):
        hidden = self.normalizationOne(self.activation(self.layerOne(inputs)))
        hidden = self.normalizationTwo(self.activation(self.layerTwo(hidden)))
        return self.outputLayer(self.dropout(hidden))


class BpdpSeparate(nn.Module):
    """每个偏差类型使用一个互不共享参数的二分类器。"""

    def __init__(
            self,
            inputDimension: int,
            deviationTypeCount: int,
            hiddenDimension: int,
            dropoutRate: float,
    ):
        super().__init__()
        self.classifiers = nn.ModuleList([
            BpdpFeedForward(
                inputDimension=inputDimension,
                outputDimension=2,
                hiddenDimension=hiddenDimension,
                dropoutRate=dropoutRate,
            )
            for _ in range(deviationTypeCount)
        ])

    def forwardClassifier(self, inputs, typeIndex: int):
        return self.classifiers[typeIndex](inputs)

    def forward(self, inputs):
        deviationLogOdds = []
        for classifier in self.classifiers:
            classLogits = classifier(inputs)
            deviationLogOdds.append(
                (classLogits[:, 0] - classLogits[:, 1]).unsqueeze(1)
            )
        return torch.cat(deviationLogOdds, dim=1)


class BpdpCollective(BpdpFeedForward):
    """一个分类器同时输出全部偏差类型。"""
