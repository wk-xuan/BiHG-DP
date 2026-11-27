"""读取 CSV/XES，并标准化事件日志字段和训练可用特征。"""
from __future__ import annotations

import csv
import gzip
import math
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pm4py

from src.config import DatasetConfig


CASE_ALIASES = (
    "case:concept:name", "case_id", "caseid", "Case ID", "CaseID", "case", "CaseId",
)
ACTIVITY_ALIASES = (
    "concept:name", "ActivityID", "Activity", "activity", "activity_id",
)
TIMESTAMP_ALIASES = (
    "time:timestamp", "CompleteTimestamp", "StartTimestamp", "end", "start",
    "timestamp", "Complete Timestamp", "Start Timestamp",
)
RESOURCE_ALIASES = ("org:resource", "org:group", "resource", "Resource", "user")
ROLE_ALIASES = ("org:role", "role", "Role", "org:group_role")
AMOUNT_ALIASES = ("case:Amount", "amount", "Amount", "case:amount", "Case Amount")
MISSING_TOKEN = "<MISSING>"


def resolveColumn(
        dataFrame: pd.DataFrame,
        standardName: str,
        aliases: tuple[str, ...],
        explicitName: str | None,
        required: bool,
) -> str | None:
    """优先使用显式字段；显式字段写错时立即报错，不静默换列。"""
    if explicitName is not None:
        if explicitName not in dataFrame.columns:
            raise ValueError(
                f"显式字段 {explicitName!r} 不存在；实际字段: {list(dataFrame.columns)}"
            )
        return explicitName

    if standardName in dataFrame.columns:
        return standardName
    for alias in aliases:
        if alias in dataFrame.columns:
            return alias

    if required:
        raise ValueError(
            f"无法识别必需字段 {standardName!r}；实际字段: {list(dataFrame.columns)}"
        )
    return None


def readRawLog(logPath: str) -> pd.DataFrame:
    normalizedPath = str(logPath)
    if normalizedPath.lower().endswith((".xes", ".xes.gz")):
        eventLog = pm4py.read_xes(normalizedPath, variant="iterparse")
        return pm4py.convert_to_dataframe(eventLog)
    return pd.read_csv(normalizedPath)


def normalizeCaseAmount(dataFrame: pd.DataFrame) -> None:
    """校验金额为 case 级常量，再传播到该 case 的每个已观测事件。"""
    numericAmount = pd.to_numeric(dataFrame["case:Amount"], errors="coerce")
    amountByCase: dict[str, float] = {}

    groupedAmounts = numericAmount.groupby(dataFrame["case:concept:name"])
    for caseId, values in groupedAmounts:
        availableValues = values.dropna().unique()
        if len(availableValues) > 1:
            raise ValueError(f"case {caseId!r} 内存在多个金额，不能作为 case 级特征")
        if len(availableValues) == 0:
            amountByCase[str(caseId)] = 0.0
        else:
            amountByCase[str(caseId)] = float(availableValues[0])

    normalizedAmount = dataFrame["case:concept:name"].map(amountByCase)
    dataFrame["case:Amount"] = normalizedAmount.fillna(0.0).astype(float)


def loadEventLog(datasetConfig: DatasetConfig) -> pd.DataFrame:
    """根据数据集配置找到日志，并统一为 PM4Py 标准列名。"""
    logPath = datasetConfig.logPath
    if not logPath.exists():
        raise FileNotFoundError(f"数据集文件不存在: {logPath}")

    dataFrame = readRawLog(str(logPath))
    return normalizeEventLog(dataFrame, datasetConfig)


def normalizeEventLog(dataFrame: pd.DataFrame, datasetConfig: DatasetConfig) -> pd.DataFrame:
    """将 CSV 或 XES 的字段转换为统一事件表示。"""
    if datasetConfig.name in {"bpic12a", "bpic12o"} and "case:concept:name" in dataFrame.columns:
        datasetConfig = replace(
            datasetConfig, caseColumn="case:concept:name", amountColumn="case:AMOUNT_REQ",
        )
    caseColumn = resolveColumn(
        dataFrame, "case:concept:name", CASE_ALIASES, datasetConfig.caseColumn, True,
    )
    activityColumn = resolveColumn(
        dataFrame, "concept:name", ACTIVITY_ALIASES, datasetConfig.activityColumn, True,
    )
    timestampColumn = resolveColumn(
        dataFrame, "time:timestamp", TIMESTAMP_ALIASES, datasetConfig.timestampColumn, True,
    )
    resourceColumn = resolveColumn(
        dataFrame, "org:resource", RESOURCE_ALIASES, datasetConfig.resourceColumn, False,
    )
    roleColumn = resolveColumn(
        dataFrame, "org:role", ROLE_ALIASES, datasetConfig.roleColumn, False,
    )
    amountColumn = resolveColumn(
        dataFrame, "case:Amount", AMOUNT_ALIASES, datasetConfig.amountColumn, False,
    )

    if "start" in dataFrame.columns and timestampColumn == "end":
        starts = pd.to_datetime(
            dataFrame["start"], format=datasetConfig.timestampFormat,
            utc=True, errors="coerce",
        )
        ends = pd.to_datetime(
            dataFrame["end"], format=datasetConfig.timestampFormat,
            utc=True, errors="coerce",
        )
        dataFrame["event:duration"] = (ends - starts).dt.total_seconds().clip(lower=0)
    if "travel_start" in dataFrame.columns and "travel_end" in dataFrame.columns:
        travelFormat = (
            datasetConfig.timestampFormat.split(" ", 1)[0]
            if datasetConfig.timestampFormat else "mixed"
        )
        travelStarts = pd.to_datetime(
            dataFrame["travel_start"], format=travelFormat, utc=True, errors="coerce",
        )
        travelEnds = pd.to_datetime(
            dataFrame["travel_end"], format=travelFormat, utc=True, errors="coerce",
        )
        dataFrame["event:travel_duration"] = (
            travelEnds - travelStarts
        ).dt.total_seconds().clip(lower=0)

    amountTarget = (
        "event:amount" if datasetConfig.amountLevel == "event" else "case:Amount"
    )
    renameMap: dict[str, str] = {}
    sourceAndTargetColumns = (
        (caseColumn, "case:concept:name"),
        (activityColumn, "concept:name"),
        (timestampColumn, "time:timestamp"),
        (resourceColumn, "org:resource"),
        (roleColumn, "org:role"),
        (amountColumn, amountTarget),
    )
    for sourceColumn, targetColumn in sourceAndTargetColumns:
        if sourceColumn is not None and sourceColumn != targetColumn:
            renameMap[sourceColumn] = targetColumn
    if renameMap:
        dataFrame = dataFrame.rename(columns=renameMap)

    dataFrame["case:concept:name"] = dataFrame["case:concept:name"].astype(str)
    dataFrame["concept:name"] = dataFrame["concept:name"].astype(str)
    dataFrame["time:timestamp"] = pd.to_datetime(
        dataFrame["time:timestamp"],
        format=datasetConfig.timestampFormat,
        utc=True,
        errors="raise",
    )

    if "org:resource" in dataFrame.columns:
        dataFrame["org:resource"] = dataFrame["org:resource"].where(
            dataFrame["org:resource"].notna(), MISSING_TOKEN,
        ).astype(str)
    if "org:role" in dataFrame.columns:
        dataFrame["org:role"] = dataFrame["org:role"].where(
            dataFrame["org:role"].notna(), MISSING_TOKEN,
        ).astype(str)
    if "case:Amount" in dataFrame.columns:
        normalizeCaseAmount(dataFrame)
    if "event:amount" in dataFrame.columns:
        dataFrame["event:amount"] = pd.to_numeric(
            dataFrame["event:amount"], errors="coerce",
        )

    lifecycleValue = datasetConfig.lifecycleValue
    if lifecycleValue is not None and "lifecycle:transition" in dataFrame.columns:
        lifecycleMatches = (
            dataFrame["lifecycle:transition"].astype(str).str.casefold() == lifecycleValue.casefold()
        )
        dataFrame = dataFrame[lifecycleMatches].copy()

    activityPrefix = datasetConfig.activityPrefix
    if activityPrefix is not None:
        prefixMatches = dataFrame["concept:name"].str.startswith(activityPrefix)
        dataFrame = dataFrame[prefixMatches].copy()

    if dataFrame.empty:
        raise ValueError(f"数据集 {datasetConfig.name} 在字段过滤后没有事件")
    return dataFrame


def summarizeDataset(dataFrame: pd.DataFrame) -> dict[str, int | float]:
    traceLengths = dataFrame.groupby("case:concept:name").size()
    return {
        "caseCount": int(len(traceLengths)),
        "eventCount": int(len(dataFrame)),
        "activityCount": int(dataFrame["concept:name"].nunique()),
        "minimumTraceLength": int(traceLengths.min()),
        "medianTraceLength": float(traceLengths.median()),
        "meanTraceLength": round(float(traceLengths.mean()), 2),
        "maximumTraceLength": int(traceLengths.max()),
        "traceLengthP90": float(traceLengths.quantile(0.90)),
        "traceLengthP95": float(traceLengths.quantile(0.95)),
        "traceLengthP99": float(traceLengths.quantile(0.99)),
    }


def buildCaseEvents(
        dataFrame: pd.DataFrame,
        selectedAttributeColumns: set[str] | None = None,
) -> dict[str, list[dict]]:
    """沿原日志 case 内顺序生成事件，与 alignment 生成器的事件位置保持一致。"""
    hasLifecycle = "lifecycle:transition" in dataFrame.columns
    hasResource = "org:resource" in dataFrame.columns
    hasRole = "org:role" in dataFrame.columns
    amountColumn = next(
        (column for column in ("case:Amount", "event:amount")
         if column in dataFrame.columns),
        None,
    )
    attributeColumns = sorted(
        column for column in dataFrame.columns
        if column not in {"case:concept:name", "concept:name", "time:timestamp"}
        and (
            selectedAttributeColumns is None
            or column in selectedAttributeColumns
        )
    )
    eventsByCase: dict[str, list[dict]] = {}

    for caseId, caseFrame in dataFrame.groupby("case:concept:name", sort=True):
        # 时间戳可以并列或回退；重排会破坏 alignment 的位置语义。
        firstTimestamp = caseFrame["time:timestamp"].iloc[0]
        previousTimestamp = firstTimestamp
        caseEvents: list[dict] = []

        for _, row in caseFrame.iterrows():
            timestamp = row["time:timestamp"]
            elapsedSeconds = max((timestamp - firstTimestamp).total_seconds(), 0.0)
            gapSeconds = max((timestamp - previousTimestamp).total_seconds(), 0.0)
            event = {
                "activity": row["concept:name"],
                "timestampEpoch": float(timestamp.timestamp()),
                "hour": int(timestamp.hour),
                "monthYear": f"{int(timestamp.month)}_{int(timestamp.year)}",
                "elapsedLog": float(math.log1p(elapsedSeconds)),
                "gapLog": float(math.log1p(gapSeconds)),
                "dayOfWeek": int(timestamp.weekday()),
                "attributes": {
                    column: normalizeAttributeValue(row[column])
                    for column in attributeColumns
                },
            }
            if hasLifecycle:
                event["lifecycle"] = str(row["lifecycle:transition"])
            if hasResource:
                event["resource"] = row["org:resource"]
            if hasRole:
                event["role"] = row["org:role"]
            if amountColumn is not None:
                amount = pd.to_numeric(row[amountColumn], errors="coerce")
                event["amount"] = 0.0 if pd.isna(amount) else float(amount)

            caseEvents.append(event)
            previousTimestamp = timestamp
        eventsByCase[str(caseId)] = caseEvents
    return eventsByCase


def normalizeAttributeValue(value):
    if pd.isna(value):
        return MISSING_TOKEN
    if hasattr(value, "item"):
        value = value.item()
    return value


def calculateTimeFeatureStats(
        eventsByCase: dict[str, list[dict]],
        trainIds: list[str],
) -> dict[str, tuple[float, float]]:
    """仅从训练 case 拟合连续时序特征的均值和标准差。"""
    statistics: dict[str, tuple[float, float]] = {}
    for featureName in ("elapsedLog", "gapLog"):
        values: list[float] = []
        for caseId in trainIds:
            for event in eventsByCase[caseId]:
                values.append(float(event[featureName]))
        if not values:
            raise ValueError("无法从空训练集计算时序特征统计量")

        valueCount = len(values)
        meanValue = sum(values) / valueCount
        squaredDifferenceSum = 0.0
        for value in values:
            squaredDifferenceSum += (value - meanValue) ** 2
        standardDeviation = math.sqrt(squaredDifferenceSum / valueCount)
        if standardDeviation <= 1e-8:
            standardDeviation = 1.0
        statistics[featureName] = (meanValue, standardDeviation)
    return statistics


def convertToEventLog(dataFrame: pd.DataFrame):
    return pm4py.convert_to_event_log(dataFrame)


def _is_xes(path: Path) -> bool:
    return str(path).lower().endswith((".xes", ".xes.gz"))


def _xes_components(path: Path):
    opener = gzip.open if str(path).lower().endswith(".gz") else open
    with opener(path, "rb") as stream:
        depth = 0
        root = None
        for action, element in ET.iterparse(stream, events=("start", "end")):
            if action == "start":
                depth += 1
                if root is None:
                    root = element
                    if root.tag.startswith("{"):
                        ET.register_namespace("", root.tag[1:].split("}", 1)[0])
                continue
            if depth == 2:
                yield element
                root.remove(element)
            depth -= 1


def _trace_case_id(trace):
    return next((item.attrib.get("value") for item in trace
                 if item.attrib.get("key") == "concept:name"), None)


def _csv_case_column(header, explicit):
    return resolveColumn(pd.DataFrame(columns=header), "case:concept:name", CASE_ALIASES, explicit, True)


def _in_projection(activity, lifecycle, dataset: DatasetConfig) -> bool:
    return ((dataset.activityPrefix is None or activity.startswith(dataset.activityPrefix))
            and (dataset.lifecycleValue is None or lifecycle is None
                 or lifecycle.casefold() == dataset.lifecycleValue.casefold()))


def _trace_has_projected_events(trace, dataset: DatasetConfig) -> bool:
    for event in trace:
        if event.tag.rsplit("}", 1)[-1] != "event":
            continue
        if dataset.activityPrefix is None:
            return True
        attributes = {item.attrib.get("key"): item.attrib.get("value", "") for item in event}
        if _in_projection(attributes.get("concept:name", ""), attributes.get("lifecycle:transition"), dataset):
            return True
    return False


def listCaseIds(dataset: DatasetConfig) -> list[str]:
    """Collect cases with events in the selected subprocess."""
    path = dataset.logPath
    if _is_xes(path):
        cases = []
        for element in _xes_components(path):
            if element.tag.rsplit("}", 1)[-1] == "trace":
                case = _trace_case_id(element)
                if not case:
                    raise ValueError("Every XES trace needs a concept:name case identifier.")
                if _trace_has_projected_events(element, dataset):
                    cases.append(case)
        if len(set(cases)) != len(cases):
            raise ValueError("XES trace identifiers must be unique.")
        return sorted(cases)

    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader, [])
        index = header.index(_csv_case_column(header, dataset.caseColumn))
        activityIndex = header.index(dataset.activityColumn) if dataset.activityPrefix is not None else None
        lifecycleIndex = header.index("lifecycle:transition") if "lifecycle:transition" in header else None
        cases = set()
        for row in reader:
            if row:
                if len(row) <= index or not row[index]:
                    raise ValueError("A CSV row is missing its case identifier.")
                if activityIndex is None or _in_projection(
                    row[activityIndex], row[lifecycleIndex] if lifecycleIndex is not None else None, dataset,
                ):
                    cases.add(row[index])
        return sorted(cases)


def readSelectedRawLog(dataset: DatasetConfig, allowedIds):
    """Scan case identifiers and send only the selected cases to the event parser."""
    allowedIds = set(allowedIds)
    if not allowedIds:
        raise ValueError("No cases were selected.")
    path = dataset.logPath
    isXes = _is_xes(path)
    with tempfile.TemporaryDirectory(prefix="graph_case_filter_") as folder:
        selected = Path(folder) / ("selected.xes" if isXes else "selected.csv")
        if isXes:
            with selected.open("wb") as target:
                target.write(b'<log xmlns="http://www.xes-standard.org/">\n')
                for element in _xes_components(path):
                    isTrace = element.tag.rsplit("}", 1)[-1] == "trace"
                    if not isTrace or _trace_case_id(element) in allowedIds:
                        target.write(ET.tostring(element, encoding="utf-8"))
                target.write(b"\n</log>")
            frame = readRawLog(str(selected))
        else:
            with path.open("r", encoding="utf-8-sig", newline="") as source, \
                    selected.open("w", encoding="utf-8", newline="") as target:
                reader, writer = csv.reader(source), csv.writer(target)
                header = next(reader, [])
                caseColumn = _csv_case_column(header, dataset.caseColumn)
                caseIndex = header.index(caseColumn)
                writer.writerow(header)
                for row in reader:
                    if row and row[caseIndex] in allowedIds:
                        writer.writerow(row)
            frame = pd.read_csv(selected, dtype={caseColumn: str})
    caseColumn = resolveColumn(
        frame, "case:concept:name", CASE_ALIASES, None if isXes else dataset.caseColumn, True,
    )
    if set(frame[caseColumn].astype(str)) != allowedIds:
        raise ValueError("The event log does not contain all selected cases. Use the same input for both stages.")
    return frame
