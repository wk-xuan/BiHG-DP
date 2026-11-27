"""Node and edge types of the native graph."""
from __future__ import annotations

from src.preprocessing.preprocessor import CategoricalAttributeSpec


def buildSchema(
        hasResource: bool,
        hasRole: bool,
        useTimeFeatures: bool,
        categoricalAttributes: tuple[CategoricalAttributeSpec, ...] | None = None,
        graphDirection: str = "bidirectional",
) -> tuple[list[str], list[tuple[str, str, str]]]:
    if graphDirection not in {"bidirectional", "forward"}:
        raise ValueError("未知 graphDirection")
    nodeTypes = ["event", "activity", "global"]
    edgeTypes = [
        ("event", "next", "event"),
        ("event", "previous", "event"),
        ("event", "acts_as", "activity"),
        ("activity", "describes", "event"),
        ("event", "belongs_to", "global"),
        ("global", "context_for", "event"),
    ]
    if useTimeFeatures:
        nodeTypes.append("time")
        edgeTypes.extend([
            ("event", "occurs_at", "time"),
            ("time", "time_context_for", "event"),
        ])
    if categoricalAttributes is None:
        legacyAttributes = []
        if hasResource:
            legacyAttributes.append(CategoricalAttributeSpec(
                "resource", ("resource",), "event", {},
            ))
        if hasRole:
            legacyAttributes.append(CategoricalAttributeSpec(
                "role", ("role",), "event", {},
            ))
        categoricalAttributes = tuple(legacyAttributes)
    for spec in categoricalAttributes:
        nodeType = spec.nodeType
        nodeTypes.append(nodeType)
        if spec.level == "case":
            edgeTypes.extend([
                ("global", f"has_{nodeType}", nodeType),
                (nodeType, f"context_for_{nodeType}", "global"),
            ])
        elif spec.level == "entity":
            edgeTypes.extend([
                ("event", f"belongs_to_{nodeType}", nodeType),
                (nodeType, f"contains_{nodeType}_event", "event"),
            ])
        else:
            edgeTypes.extend([
                ("event", f"has_{nodeType}", nodeType),
                (nodeType, f"describes_{nodeType}", "event"),
            ])
    if graphDirection == "forward":
        # B1 按正向/反向成对登记；时间序列只保留 next。
        edgeTypes = edgeTypes[::2]
    return nodeTypes, edgeTypes
