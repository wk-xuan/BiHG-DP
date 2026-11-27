"""Binary classification head with an optional position output for PROPHET."""
from __future__ import annotations

import torch.nn as nn


class PredictionHead(nn.Module):
    def __init__(
            self,
            hiddenDimension: int,
            positionClassCount: int | None,
            readoutVectorCount: int,
    ):
        super().__init__()
        inputDimension = hiddenDimension * readoutVectorCount
        self.binaryHead = nn.Sequential(
            nn.Linear(inputDimension, hiddenDimension),
            nn.ReLU(),
            nn.Linear(hiddenDimension, 1),
        )
        self.positionHead = None if positionClassCount is None else nn.Sequential(
            nn.Linear(inputDimension, hiddenDimension),
            nn.ReLU(),
            nn.Linear(hiddenDimension, positionClassCount),
        )

    def forward(self, readoutVector):
        binaryLogit = self.binaryHead(readoutVector)
        positionLogits = (
            None if self.positionHead is None else self.positionHead(readoutVector)
        )
        return binaryLogit, positionLogits
