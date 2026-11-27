"""Prepare event-log splits, labels, and model inputs for a new run."""
from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DATASET_EXCLUDED_ATTRIBUTE_COLUMNS, ExperimentConfig

from .alignments import labelCases
from .deviation_policy import DeviationPolicy
from .log_parser import (
    MISSING_TOKEN,
    buildCaseEvents,
    calculateTimeFeatureStats,
    listCaseIds,
    normalizeEventLog,
    readSelectedRawLog,
    summarizeDataset,
)
from .reference_model import ReferenceModelSummary, loadReferenceModel, prepareReferenceModel
from .splitter import (
    CaseSplit,
    buildPrefixSamples,
    createSplitMap,
    splitCases,
    validateCaseSplit,
)


UNKNOWN_TOKEN = "<UNK>"


@dataclass(frozen=True)
class CategoricalAttributeSpec:
    nodeType: str
    columns: tuple[str, ...]
    level: str
    vocabulary: dict[str, int]


@dataclass(frozen=True)
class NumericAttributeSpec:
    name: str
    columns: tuple[str, ...]
    level: str
    statistics: tuple[tuple[float, float, float], ...]
    isBoolean: bool = False
    aggregateFamily: bool = False

    @property
    def dimension(self) -> int:
        return len(self.statistics)


@dataclass(frozen=True)
class FeatureMetadata:
    activityToIndex: dict[str, int]
    resourceToIndex: dict[str, int]
    roleToIndex: dict[str, int]
    hasResource: bool
    hasRole: bool
    hasAmount: bool
    timeFeatureStats: dict[str, tuple[float, float]] | None
    maximumTraceLength: int
    positionClassCount: int
    categoricalAttributes: tuple[CategoricalAttributeSpec, ...] | None = None
    numericAttributes: tuple[NumericAttributeSpec, ...] = ()


@dataclass(frozen=True)
class PreparedData:
    datasetSummary: dict[str, int | float]
    caseSplit: CaseSplit
    trainSamples: list[dict]
    validationSamples: list[dict]
    testSamples: list[dict]
    featureMetadata: FeatureMetadata
    positionsByCase: dict[str, list[int]]
    deviationsByCase: dict[str, list[dict]]
    deviationTypes: tuple[str, ...]
    deviationTypeDetails: dict[str, dict]
    referenceModelSummary: ReferenceModelSummary
    policyId: str
    positiveWeightValue: float
    pgtnetInput: dict | None = None


def buildVocabulary(values: pd.Series) -> dict[str, int]:
    vocabulary = sorted({
        MISSING_TOKEN if pd.isna(value) else str(value)
        for value in values.unique()
    })
    for token in (MISSING_TOKEN, UNKNOWN_TOKEN):
        if token not in vocabulary:
            vocabulary.append(token)
    return {value: index for index, value in enumerate(vocabulary)}


CORE_COLUMNS = frozenset({
    "case:concept:name", "concept:name", "time:timestamp",
})
TEMPORAL_SOURCE_NAMES = frozenset({
    "start", "end", "travel_start", "travel_end", "reg_date",
})
BOOLEAN_VALUES = {
    "true": 1.0, "false": 0.0, "yes": 1.0, "no": 0.0,
    "1": 1.0, "0": 0.0,
}
NUMERIC_NAME_HINTS = (
    "amount", "cost", "duration", "age", "score", "terms", "crp",
    "lactic", "leucocyte", "declared", "budget", "overspentamount",
)


def safeNodeTypeName(column: str, *, family: bool = False) -> str:
    name = re.sub(r"^(case|event|org):", "", column, flags=re.IGNORECASE)
    if name.lower() == "lifecycle:transition":
        name = "lifecycle"
    name = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", name)
    name = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
    name = re.sub(r"[^0-9A-Za-z]+", "_", name).strip("_").lower()
    if family:
        name = f"case_{name}"
    if not name or name[0].isdigit():
        name = f"attribute_{name}"
    return name


def normalizeCategoryValue(value) -> str:
    if value is None or pd.isna(value) or value == MISSING_TOKEN:
        return MISSING_TOKEN
    return str(value)


def parseBoolean(value) -> float | None:
    if value is None or pd.isna(value) or value == MISSING_TOKEN:
        return None
    if isinstance(value, (bool, np.bool_)):
        return float(value)
    return BOOLEAN_VALUES.get(str(value).strip().lower())


def aggregateNumericValues(values: list[float]) -> list[float]:
    if not values:
        return [0.0] * 6
    array = np.asarray(values, dtype=float)
    return [
        float(array.size), float(array.mean()), float(array.std()),
        float(array.min()), float(array.max()), float(array.sum()),
    ]


def _familyGroups(columns: list[str]) -> list[tuple[str, tuple[str, ...], bool]]:
    grouped: dict[str, list[str]] = {}
    singles: list[str] = []
    for column in columns:
        match = re.match(r"^(.*)_\d+$", column)
        if match:
            grouped.setdefault(match.group(1), []).append(column)
        else:
            singles.append(column)
    groups = [(column, (column,), False) for column in singles]
    groups.extend(
        (base, tuple(sorted(members)), True)
        for base, members in sorted(grouped.items())
    )
    # 固定真实属性/特征布局，不能让读取后端的列序决定模块初始化顺序。
    return sorted(groups, key=lambda group: group[0])


def _isIdLike(name: str) -> bool:
    normalized = safeNodeTypeName(name)
    return normalized == "id" or normalized.endswith("_id") or normalized.endswith("_number")


def _isNumericGroup(frame: pd.DataFrame, columns: tuple[str, ...], name: str) -> bool:
    normalizedName = safeNodeTypeName(name).replace("_", "")
    if "costtype" in normalizedName:
        return False
    available = pd.concat([frame[column] for column in columns], ignore_index=True).dropna()
    if available.empty:
        return False
    if any(hint in normalizedName for hint in NUMERIC_NAME_HINTS):
        return True
    converted = pd.to_numeric(available, errors="coerce")
    return float(converted.notna().mean()) >= 0.95


def _isBooleanGroup(frame: pd.DataFrame, columns: tuple[str, ...]) -> bool:
    values = {
        str(value).strip().lower()
        for column in columns for value in frame[column].dropna().unique()
    }
    return bool(values) and values.issubset(BOOLEAN_VALUES)


def _nodeTypeForAttribute(
        name: str,
        config: ExperimentConfig,
        *,
        family: bool,
        relational: bool,
) -> str:
    if name == "org:resource":
        return config.dataset.resourceNodeType
    if name == "org:role":
        return config.dataset.roleNodeType
    nodeType = safeNodeTypeName(
        name,
        family=family or name.lower() == "case:activity",
    )
    if relational and nodeType.endswith("_id"):
        nodeType = nodeType[:-3]
    return nodeType


def _categoryVocabulary(
        frame: pd.DataFrame,
        columns: tuple[str, ...],
) -> dict[str, int]:
    values = {
        normalizeCategoryValue(value)
        for column in columns for value in frame[column].unique()
    }
    values.update({MISSING_TOKEN, UNKNOWN_TOKEN})
    return {value: index for index, value in enumerate(sorted(values))}


def _numericRows(
        frame: pd.DataFrame,
        columns: tuple[str, ...],
        *,
        level: str,
        isBoolean: bool,
        aggregateFamily: bool,
) -> list[list[float | None]]:
    source = frame
    if level == "case":
        source = frame.groupby("case:concept:name", sort=False).first().reset_index()
    rows: list[list[float | None]] = []
    for _, row in source.iterrows():
        values: list[float] = []
        scalarValues: list[float | None] = []
        for column in columns:
            if isBoolean:
                parsed = parseBoolean(row[column])
            else:
                parsedValue = pd.to_numeric(row[column], errors="coerce")
                parsed = None if pd.isna(parsedValue) else float(parsedValue)
            scalarValues.append(parsed)
            if parsed is not None:
                values.append(parsed)
        rows.append(
            aggregateNumericValues(values) if aggregateFamily else scalarValues
        )
    return rows


def _numericStatistics(rows: list[list[float | None]]) -> tuple[tuple[float, float, float], ...]:
    if not rows:
        return ()
    statistics: list[tuple[float, float, float]] = []
    for columnIndex in range(len(rows[0])):
        values = [row[columnIndex] for row in rows if row[columnIndex] is not None]
        fillValue = float(np.median(values)) if values else 0.0
        completed = np.asarray([
            fillValue if row[columnIndex] is None else row[columnIndex]
            for row in rows
        ], dtype=float)
        mean = float(completed.mean())
        standardDeviation = float(completed.std())
        statistics.append((fillValue, mean, standardDeviation or 1.0))
    return tuple(statistics)


def inferDynamicAttributes(
        trainFrame: pd.DataFrame,
        config: ExperimentConfig,
) -> tuple[tuple[CategoricalAttributeSpec, ...], tuple[NumericAttributeSpec, ...]]:
    """只用训练 case 拟合属性类型、词表和数值归一化统计量。"""
    excluded = set(CORE_COLUMNS)
    excluded.update(DATASET_EXCLUDED_ATTRIBUTE_COLUMNS.get(config.dataset.name, ()))
    excluded.update(
        column for column in trainFrame.columns
        if column.lower() in TEMPORAL_SOURCE_NAMES
        or "timestamp" in column.lower()
        or column.lower().startswith("unnamed:")
    )
    if not config.model.useRoleFeature:
        excluded.add("org:role")
    if not config.model.useAmountFeature:
        excluded.update({"case:Amount", "event:amount"})
    columns = [column for column in trainFrame.columns if column not in excluded]
    relationalColumns = set(config.dataset.relationalEntityColumns)
    categorical: list[CategoricalAttributeSpec] = []
    numeric: list[NumericAttributeSpec] = []
    usedNodeTypes = {"event", "activity", "global", "time"}

    for name, sourceColumns, family in _familyGroups(columns):
        if all(trainFrame[column].isna().all() for column in sourceColumns):
            continue
        relational = any(column in relationalColumns for column in sourceColumns)
        level = "entity" if relational else (
            "case" if all(column.startswith("case:") for column in sourceColumns)
            else "event"
        )
        if (
            config.dataset.name in {"bpic17a", "bpic17o", "bpic17w"}
            and name in {"Action", "EventOrigin", "lifecycle:transition"}
            and trainFrame.groupby("concept:name")[name].nunique(dropna=False).le(1).all()
        ):
            # 活动已唯一确定该取值，属性节点及双向边不提供新信息。
            continue
        uniqueCount = len({
            normalizeCategoryValue(value)
            for column in sourceColumns
            for value in trainFrame[column].dropna().unique()
        })
        lowCardinalityCode = False
        if _isIdLike(name) and not relational:
            # ponytail: 256 keeps code nodes bounded; configure it only if a
            # dataset proves that a wider low-cardinality codebook is useful.
            lowCardinalityCode = (
                level == "case"
                and safeNodeTypeName(name).endswith("_number")
                and uniqueCount <= 256
            )
            if not lowCardinalityCode:
                continue

        forcedCategory = (
            relational
            or lowCardinalityCode
            or "cost_type" in safeNodeTypeName(name)
            or name in {
            "org:resource", "org:role", "lifecycle:transition",
            }
        )
        isBoolean = not forcedCategory and _isBooleanGroup(trainFrame, sourceColumns)
        isNumeric = not forcedCategory and not isBoolean and _isNumericGroup(
            trainFrame, sourceColumns, name,
        )
        if isBoolean or isNumeric:
            aggregateFamily = family and level == "case" and not isBoolean
            rows = _numericRows(
                trainFrame, sourceColumns, level=level,
                isBoolean=isBoolean, aggregateFamily=aggregateFamily,
            )
            numeric.append(NumericAttributeSpec(
                name=(
                    config.dataset.amountFeatureName
                    if name == "event:amount"
                    else safeNodeTypeName(name, family=family)
                ),
                columns=sourceColumns,
                level=level,
                statistics=_numericStatistics(rows),
                isBoolean=isBoolean,
                aggregateFamily=aggregateFamily,
            ))
            continue

        nodeType = _nodeTypeForAttribute(
            name, config, family=family, relational=relational,
        )
        if nodeType in usedNodeTypes:
            raise ValueError(f"动态属性节点名冲突: {name!r} -> {nodeType!r}")
        usedNodeTypes.add(nodeType)
        categorical.append(CategoricalAttributeSpec(
            nodeType=nodeType,
            columns=sourceColumns,
            level=level,
            vocabulary=_categoryVocabulary(trainFrame, sourceColumns),
        ))
    return tuple(categorical), tuple(numeric)


def createCaseSplit(caseIds: list[str], config: ExperimentConfig) -> CaseSplit:
    splitConfig = config.split
    caseSplit = splitCases(
        caseIds=caseIds,
        validationRatio=splitConfig.validationRatio,
        testRatio=splitConfig.testRatio,
        seed=splitConfig.dataSeed,
    )
    validateCaseSplit(caseIds, caseSplit)
    return caseSplit


def calculatePositiveWeight(trainSamples: list[dict], config: ExperimentConfig) -> float:
    deviantCount = 0
    for sample in trainSamples:
        if sample["relativeTarget"] > 0:
            deviantCount += 1
    normalCount = len(trainSamples) - deviantCount
    if deviantCount == 0 or normalCount == 0:
        raise ValueError("Training prefixes contain only one class. Try a different reference process or adjust --noise-threshold.")

    if config.training.classWeightMode == "none":
        return 1.0
    if config.training.classWeightMode == "fixed":
        if config.training.fixedPositiveWeight <= 0:
            raise ValueError("fixedPositiveWeight 必须大于 0")
        return config.training.fixedPositiveWeight
    if config.training.classWeightMode not in {"balanced", "balanced_full"}:
        raise ValueError("classWeightMode 必须是 'balanced'、'balanced_full'、'fixed' 或 'none'")
    balancedWeight = normalCount / deviantCount
    if config.training.classWeightMode == "balanced_full":
        return balancedWeight * config.training.positiveWeightFactor
    return math.sqrt(balancedWeight) * config.training.positiveWeightFactor


def underSampleTrainingSamplesWithOss(
        trainSamples: list[dict],
        validationSamples: list[dict],
        testSamples: list[dict],
) -> list[dict]:
    """仅用训练前缀构造 OSS 特征，再映射回原始前缀样本。"""
    from src.baselines.bpdp.encoding import OssFeatureEncoder
    from src.baselines.bpdp.sampling import oneSidedSelectionIndices

    y_train = np.asarray(
        [sample["relativeTarget"] > 0 for sample in trainSamples],
        dtype=np.int64,
    ).reshape(-1)
    X_train_oss = OssFeatureEncoder().fitTransform(trainSamples)
    selectedIndices = oneSidedSelectionIndices(
        X_train_oss, y_train, "anyDeviation",
    )
    train_original_indices = np.arange(len(trainSamples), dtype=np.int64)
    x_train_idx = train_original_indices[selectedIndices].tolist()
    y_resampled = y_train[selectedIndices]

    assert X_train_oss[selectedIndices].shape[0] == len(y_resampled)
    assert len(x_train_idx) == len(y_resampled)
    selectedTrainCaseIds = {trainSamples[index]["caseId"] for index in x_train_idx}
    x_validation_idx = {sample["caseId"] for sample in validationSamples}
    x_test_idx = {sample["caseId"] for sample in testSamples}
    assert selectedTrainCaseIds.isdisjoint(x_test_idx)
    assert selectedTrainCaseIds.isdisjoint(x_validation_idx)
    assert x_validation_idx.isdisjoint(x_test_idx)
    return [trainSamples[index] for index in x_train_idx]


def _event_frame(config: ExperimentConfig, caseIds: list[str]) -> tuple[pd.DataFrame, dict | None]:
    raw = readSelectedRawLog(config.dataset, caseIds)
    excluded = list(DATASET_EXCLUDED_ATTRIBUTE_COLUMNS.get(config.dataset.name, ()))
    if excluded:
        raw = raw.drop(columns=excluded, errors="ignore")
    if config.model.backend == "pgtnet":
        from src.baselines.pgtnet.input import prepareAuthorFrame

        return prepareAuthorFrame(raw, config)
    return normalizeEventLog(raw, config.dataset), None


def _training_author_schema(schema: dict, frame: pd.DataFrame) -> dict:
    from src.baselines.pgtnet.input import ATTRIBUTE_PREFIX

    fields = [
        field for field in schema["fields"]
        if frame[ATTRIBUTE_PREFIX + field["name"]].notna().any()
    ]
    names = {field["name"] for field in fields}
    return {
        **schema,
        "fields": fields,
        "fieldBindings": {name: column for name, column in schema["fieldBindings"].items()
                          if name in names},
        "missingFields": sorted(set(schema["missingFields"]) | (schema["fieldBindings"].keys() - names)),
    }


def _case_events(frame, categorical, numeric, authorSchema):
    if authorSchema is not None:
        from src.baselines.pgtnet.input import ATTRIBUTE_PREFIX, buildAuthorCaseEvents

        for name in authorSchema["fieldBindings"]:
            column = ATTRIBUTE_PREFIX + name
            if column not in frame:
                frame[column] = MISSING_TOKEN
        return buildAuthorCaseEvents(frame, authorSchema)
    columns = {column for spec in (*categorical, *numeric) for column in spec.columns}
    return buildCaseEvents(frame, columns)


def _prefixes(config, events, positions, deviations, split, allowedTypes=None):
    samples = buildPrefixSamples(
        events, positions, split,
        deviationsByCase=deviations if config.model.backend == "bpdp" else None,
        allowedDeviationTypes=allowedTypes,
        predictionHorizon=config.label.predictionHorizon,
    )
    if config.model.backend == "pgtnet":
        from src.baselines.pgtnet.input import selectAuthorPrefixes

        samples = selectAuthorPrefixes(samples)
    return [sample for sample in samples if sample["prefixLength"] >= config.training.minimumPrefixLength]


def _learned_types(config, trainSamples, trainDeviations):
    if config.model.backend != "bpdp":
        return (), {}
    trainingTypes = {name for sample in trainSamples for name in sample["futureDeviationTypes"]}
    details = {
        change["type"]: {key: change.get(key) for key in ("kind", "logLabel", "modelLabel")}
        for case in trainDeviations for change in case if change["type"] in trainingTypes
    }
    if not details:
        raise ValueError("The training prefixes contain no learnable structural deviation types.")
    return tuple(sorted(trainingTypes)), details


def _metadata(config, trainFrame, categorical, numeric, trainEvents, trainSamples):
    hasResource = "org:resource" in trainFrame
    hasRole = "org:role" in trainFrame and config.model.useRoleFeature
    hasAmount = config.model.useAmountFeature and (
        "case:Amount" in trainFrame or "event:amount" in trainFrame
    )
    return FeatureMetadata(
        activityToIndex=buildVocabulary(trainFrame["concept:name"]),
        resourceToIndex=buildVocabulary(trainFrame["org:resource"]) if hasResource else {},
        roleToIndex=buildVocabulary(trainFrame["org:role"]) if hasRole else {},
        hasResource=hasResource,
        hasRole=hasRole,
        hasAmount=hasAmount,
        timeFeatureStats=calculateTimeFeatureStats(trainEvents, list(trainEvents)) if config.model.useTimeFeatures else None,
        maximumTraceLength=max(sample["traceLength"] for sample in trainSamples),
        positionClassCount=max(sample["relativeTarget"] for sample in trainSamples),
        categoricalAttributes=categorical,
        numericAttributes=numeric,
    )


def _restore_metadata(value: dict) -> FeatureMetadata:
    categories = tuple(
        CategoricalAttributeSpec(**{**item, "columns": tuple(item["columns"])})
        for item in value["categoricalAttributes"] or ()
    )
    numbers = tuple(
        NumericAttributeSpec(**{
            **item,
            "columns": tuple(item["columns"]),
            "statistics": tuple(tuple(statistic) for statistic in item["statistics"]),
        })
        for item in value["numericAttributes"]
    )
    time = value["timeFeatureStats"]
    return FeatureMetadata(**{
        **value,
        "categoricalAttributes": categories,
        "numericAttributes": numbers,
        "timeFeatureStats": None if time is None else {key: tuple(pair) for key, pair in time.items()},
    })


def prepare_training(
        config: ExperimentConfig, run_dir: Path, *,
        reference_path: Path | None = None, noise_threshold: float = 0.2,
) -> PreparedData:
    """Fit a reference and features from train, then label the validation cases."""
    run_dir = Path(run_dir)
    statePath = run_dir / "data_state.json"
    if statePath.exists():
        raise FileExistsError(statePath)

    split = createCaseSplit(listCaseIds(config.dataset), config)
    frame, authorSchema = _event_frame(config, [*split.trainIds, *split.validationIds])
    trainingFrame = frame[frame["case:concept:name"].isin(split.trainIds)]
    validationFrame = frame[frame["case:concept:name"].isin(split.validationIds)]
    if trainingFrame.empty or validationFrame.empty:
        raise ValueError("Train and validation each need cases with events after filtering.")

    if authorSchema is None:
        categorical, numeric = inferDynamicAttributes(trainingFrame, config)
    else:
        categorical, numeric = (), ()
        authorSchema = _training_author_schema(authorSchema, trainingFrame)

    trainEvents = _case_events(trainingFrame.copy(), categorical, numeric, authorSchema)
    validationEvents = _case_events(validationFrame.copy(), categorical, numeric, authorSchema)
    split = replace(split, trainIds=[case for case in split.trainIds if case in trainEvents],
                    validationIds=[case for case in split.validationIds if case in validationEvents])
    reference = prepareReferenceModel(trainEvents, run_dir / "reference.pnml", reference_path, noise_threshold)
    policy = DeviationPolicy.fromConfig(config.label)
    trainPositions, trainDeviations = labelCases(trainEvents, reference, policy)
    validationPositions, validationDeviations = labelCases(validationEvents, reference, policy)

    trainSamples = _prefixes(config, trainEvents, trainPositions, trainDeviations, dict.fromkeys(split.trainIds, "train"))
    if not trainSamples:
        raise ValueError("No training prefixes remain under the configured prefix and deviation rules.")
    calculatePositiveWeight(trainSamples, config)
    types, details = _learned_types(config, trainSamples, trainDeviations.values())
    validationSamples = _prefixes(
        config, validationEvents, validationPositions, validationDeviations,
        dict.fromkeys(split.validationIds, "validation"), set(types),
    )
    if not validationSamples:
        raise ValueError("No validation prefixes remain under the configured prefix and deviation rules.")

    if config.training.underSamplingMethod == "one_sided" and config.model.backend != "bpdp":
        trainSamples = underSampleTrainingSamplesWithOss(trainSamples, validationSamples, [])
    weight = calculatePositiveWeight(trainSamples, config)
    metadata = _metadata(config, trainingFrame, categorical, numeric, trainEvents, trainSamples)
    datasetSummary = summarizeDataset(trainingFrame)
    with statePath.open("x", encoding="utf-8") as stream:
        json.dump({
            "dataset": config.dataset.name,
            "caseSplit": asdict(split),
            "featureMetadata": asdict(metadata),
            "datasetSummary": datasetSummary,
            "deviationTypes": types,
            "deviationTypeDetails": details,
            "positiveWeightValue": weight,
            "pgtnetInput": authorSchema,
        }, stream, indent=2, ensure_ascii=False, allow_nan=False)

    pgtnetInput = None if authorSchema is None else {**authorSchema, "fullTrainingCaseEvents": trainEvents}
    return PreparedData(
        datasetSummary=datasetSummary, caseSplit=split, trainSamples=trainSamples,
        validationSamples=validationSamples, testSamples=[], featureMetadata=metadata,
        positionsByCase={**trainPositions, **validationPositions},
        deviationsByCase={**trainDeviations, **validationDeviations}, deviationTypes=types,
        deviationTypeDetails=details, referenceModelSummary=reference.summary,
        policyId=policy.policyId, positiveWeightValue=weight, pgtnetInput=pgtnetInput,
    )


def prepare_testing(config: ExperimentConfig, run_dir: Path) -> PreparedData:
    """Prepare only test cases using the training run's reference and features."""
    run_dir = Path(run_dir)
    with (run_dir / "data_state.json").open(encoding="utf-8") as stream:
        state = json.load(stream)
    if state["dataset"] != config.dataset.name:
        raise ValueError("The dataset does not match the training run.")

    split = CaseSplit(**state["caseSplit"])
    metadata = _restore_metadata(state["featureMetadata"])
    frame, _ = _event_frame(config, split.testIds)
    authorSchema = state["pgtnetInput"]
    events = _case_events(frame, metadata.categoricalAttributes, metadata.numericAttributes, authorSchema)
    split = replace(split, testIds=[case for case in split.testIds if case in events])
    reference = loadReferenceModel(run_dir / "reference.pnml")
    policy = DeviationPolicy.fromConfig(config.label)
    positions, deviations = labelCases(events, reference, policy)
    types = tuple(state["deviationTypes"])
    samples = _prefixes(config, events, positions, deviations, dict.fromkeys(split.testIds, "test"), set(types))
    if not samples:
        raise ValueError("No test prefixes remain under the configured prefix and deviation rules.")
    return PreparedData(
        datasetSummary=state["datasetSummary"], caseSplit=split, trainSamples=[], validationSamples=[],
        testSamples=samples, featureMetadata=metadata, positionsByCase=positions,
        deviationsByCase=deviations, deviationTypes=types, deviationTypeDetails=state["deviationTypeDetails"],
        referenceModelSummary=reference.summary, policyId=policy.policyId,
        positiveWeightValue=state["positiveWeightValue"], pgtnetInput=authorSchema,
    )
