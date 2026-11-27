"""Released PGTNet input fields, preserving raw values and local clock time."""
from __future__ import annotations

from datetime import datetime
import math

import pandas as pd

from src.preprocessing.log_parser import (
    MISSING_TOKEN, TIMESTAMP_ALIASES, buildCaseEvents, normalizeEventLog,
    resolveColumn,
)
from .author_config import loadInputProfile


ATTRIBUTE_PREFIX = "pgtnet:raw:"
TIME_OF_DAY = "pgtnet:timeOfDay"
DAY_OF_WEEK = "pgtnet:dayOfWeek"


def inputFields(profile: dict) -> list[dict]:
    settings = profile["configuration"]
    return [
        {"name": ("case:" + name if level == "case" else name),
         "level": level, "kind": kind}
        for key, level, kind in (
            ("case_attributes", "case", "categorical"),
            ("case_num_att", "case", "numeric"),
            ("event_attributes", "event", "categorical"),
            ("event_num_att", "event", "numeric"),
        ) for name in settings.get(key, [])
    ]


def prepareAuthorFrame(raw: pd.DataFrame, config) -> tuple[pd.DataFrame, dict]:
    profile = loadInputProfile(config.dataset.name)
    fields = inputFields(profile)
    # Normalize identity/filtering for the existing alignment, but retain the
    # original attribute columns before resource/amount aliases are renamed.
    frame = normalizeEventLog(raw.copy(), config.dataset)
    bindings = {}
    for field in fields:
        name = field["name"]
        candidates = [name]
        if field["level"] == "case":
            candidates.append(name.removeprefix("case:"))
        if name == "org:resource":
            candidates.append(config.dataset.resourceColumn)
        elif name == "org:role":
            candidates.append(config.dataset.roleColumn)
        source = next((column for column in candidates if column in raw.columns), None)
        if source is not None:
            bindings[name] = source
            frame[ATTRIBUTE_PREFIX + name] = raw.loc[frame.index, source]
    timestampColumn = resolveColumn(
        raw, "time:timestamp", TIMESTAMP_ALIASES, config.dataset.timestampColumn, True,
    )
    clocks = []
    for value in raw.loc[frame.index, timestampColumn]:
        if isinstance(value, str) and config.dataset.timestampFormat:
            timestamp = datetime.strptime(value, config.dataset.timestampFormat)
        else:
            timestamp = pd.Timestamp(value)
        clocks.append((timestamp.hour / 24 + timestamp.minute / 1440
                       + timestamp.second / 86400, timestamp.weekday()))
    frame[TIME_OF_DAY] = [clock[0] for clock in clocks]
    frame[DAY_OF_WEEK] = [clock[1] for clock in clocks]
    schema = {
        "authorInputProfile": profile,
        "fieldBindings": bindings,
        "missingFields": [field["name"] for field in fields if field["name"] not in bindings],
        "fields": [field for field in fields if field["name"] in bindings],
        "timePolicy": "sourceLocalHourMinuteSecondAndWeekday",
    }
    return frame, schema


def buildAuthorCaseEvents(frame: pd.DataFrame, schema: dict) -> dict[str, list[dict]]:
    columns = {ATTRIBUTE_PREFIX + name for name in schema["fieldBindings"]}
    columns.update((TIME_OF_DAY, DAY_OF_WEEK))
    eventsByCase = buildCaseEvents(frame, columns)
    for events in eventsByCase.values():
        for event in events:
            attributes = event["attributes"]
            event["authorTimeOfDay"] = float(attributes[TIME_OF_DAY])
            event["authorDayOfWeek"] = int(attributes[DAY_OF_WEEK])
            event["attributes"] = {
                name: attributes[ATTRIBUTE_PREFIX + name]
                for name in schema["fieldBindings"]
            }
    return eventsByCase


def selectAuthorPrefixes(samples: list[dict]) -> list[dict]:
    return [sample for sample in samples
            if sample["prefixLength"] >= 2 and sample["traceLength"] >= 3]


def isMissing(value) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value == MISSING_TOKEN
    return bool(pd.isna(value))


def fitAttributeEncoders(fields: list[dict], trainingCases: dict[str, list[dict]]) -> list[dict]:
    encoders = []
    for field in fields:
        # The released converter computes numeric means over dataframe rows,
        # including repeated case attributes on every event.
        values = [event["attributes"].get(field["name"])
                  for events in trainingCases.values() for event in events]
        available = [value for value in values if not isMissing(value)]
        if field["kind"] == "categorical":
            categories = [str(value) for value in sorted(set(available))]
            if len(available) != len(values):
                categories.append(None)
            encoders.append({**field, "categories": categories})
        else:
            numeric = [float(value) for value in available]
            if any(not math.isfinite(value) for value in numeric):
                raise ValueError(f"PGTNet数值属性非有限: {field['name']}")
            encoders.append({**field, "minimum": min(numeric) if numeric else 0.0,
                             "maximum": max(numeric) if numeric else 0.0,
                             "mean": sum(numeric) / len(numeric) if numeric else 0.0,
                             "observedValueCount": len(numeric)})
    return encoders


def encodeAttributes(encoders: list[dict], caseEvent: dict, targetEvent: dict) -> list[float]:
    features = []
    for encoder in encoders:
        event = caseEvent if encoder["level"] == "case" else targetEvent
        value = event["attributes"].get(encoder["name"])
        if encoder["kind"] == "categorical":
            category = None if isMissing(value) else str(value)
            features.extend(float(known is not None and category == known) for known in encoder["categories"])
        else:
            numeric = encoder["mean"] if isMissing(value) else float(value)
            if not math.isfinite(numeric):
                raise ValueError(f"PGTNet数值属性非有限: {encoder['name']}")
            denominator = encoder["maximum"] - encoder["minimum"]
            features.append((numeric - encoder["minimum"]) / denominator if denominator else 0.0)
    return features
