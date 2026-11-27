"""Convert output values to JSON-compatible values."""
from __future__ import annotations

import math
from dataclasses import asdict, is_dataclass
from pathlib import Path


def makeJsonSafe(value):
    if is_dataclass(value):
        return makeJsonSafe(asdict(value))
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        safeDictionary = {}
        for key, item in value.items():
            safeDictionary[str(key)] = makeJsonSafe(item)
        return safeDictionary
    if isinstance(value, (list, tuple)):
        return [makeJsonSafe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value
