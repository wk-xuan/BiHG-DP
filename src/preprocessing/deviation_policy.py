"""可审计的结构偏差定义，取代独立 JSON 配置。"""
from __future__ import annotations

from dataclasses import dataclass

from src.config import LabelConfig

@dataclass(frozen=True)
class DeviationPolicy:
    policyId: str
    countLogMoves: bool
    countModelMoves: bool
    countReplacements: bool
    ignoredLogActivities: tuple[str, ...]
    ignoredModelActivities: tuple[str, ...]

    @classmethod
    def fromConfig(cls, labelConfig: LabelConfig) -> "DeviationPolicy":
        return cls(
            policyId=labelConfig.policyId,
            countLogMoves=labelConfig.countLogMoves,
            countModelMoves=labelConfig.countModelMoves,
            countReplacements=labelConfig.countReplacements,
            ignoredLogActivities=labelConfig.ignoredLogActivities,
            ignoredModelActivities=labelConfig.ignoredModelActivities,
        )
