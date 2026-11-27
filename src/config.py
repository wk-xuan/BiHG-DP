"""项目唯一参数入口。

数据集位置、数据划分、标签规则、图结构、模型结构和训练超参数都集中在本文件。
公开训练与测试入口见 README.md。
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVENT_DATA_ROOT = PROJECT_ROOT / "EventData"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "runs"

EVENT_CENTRIC_SCHEMA = "event_centric_a1"
BIDIRECTIONAL_SCHEMA = "bidirectional_hetero_b1"
DUAL_PETRI_SCHEMA = "execution_normative_dual_cdgt"


@dataclass(frozen=True)
class DatasetConfig:
    """一个数据集的路径和原始字段映射，不包含模型或训练参数。"""

    name: str
    displayName: str
    relativePath: Path
    caseColumn: str | None = None
    activityColumn: str | None = None
    timestampColumn: str | None = None
    timestampFormat: str | None = None
    resourceColumn: str | None = None
    roleColumn: str | None = None
    amountColumn: str | None = None
    amountLevel: str = "case"
    amountFeatureName: str = "amount"
    resourceNodeType: str = "resource"
    roleNodeType: str = "role"
    relationalEntityColumns: tuple[str, ...] = ()
    activityPrefix: str | None = None
    lifecycleValue: str | None = None

    def __post_init__(self):
        if self.amountLevel not in {"case", "event"}:
            raise ValueError("amountLevel 必须是 'case' 或 'event'")

    @property
    def logPath(self) -> Path:
        """返回统一 EventData 根目录下的绝对日志路径。"""
        return EVENT_DATA_ROOT / self.relativePath


DATASET_EXCLUDED_ATTRIBUTE_COLUMNS = {
    "bpic20per": ("case:Overspent", "case:OverspentAmount", "case:TotalDeclared"),
}


DATASET_CONFIGS: dict[str, DatasetConfig] = {
    "helpdesk": DatasetConfig(
        name="helpdesk",
        displayName="Helpdesk",
        relativePath=Path("Helpdesk") / "helpdesk.csv",
        caseColumn="CaseID",
        activityColumn="ActivityID",
        timestampColumn="CompleteTimestamp",
    ),
    "mobis": DatasetConfig(
        name="mobis",
        displayName="MobIS",
        relativePath=Path("MobIS") / "mobis_challenge_log_2019_only_complete_cases.csv",
        caseColumn="case",
        activityColumn="activity",
        timestampColumn="end",
        timestampFormat="%d.%m.%y %H:%M",
        resourceColumn="user",
        roleColumn="type",
        amountColumn="cost",
        amountLevel="event",
        amountFeatureName="cost",
        resourceNodeType="user",
        roleNodeType="type",
    ),
    "bpic12a": DatasetConfig(
        name="bpic12a",
        displayName="BPIC12A",
        relativePath=Path("BPIC12") / "BPI_Challenge_2012.xes.gz",
        caseColumn="case_id",
        activityColumn="concept:name",
        timestampColumn="time:timestamp",
        resourceColumn="org:resource",
        amountColumn="AMOUNT_REQ",
        activityPrefix="A_",
        lifecycleValue="COMPLETE",
    ),
    "bpic12o": DatasetConfig(
        name="bpic12o",
        displayName="BPIC12O",
        relativePath=Path("BPIC12") / "BPI_Challenge_2012.xes.gz",
        caseColumn="case_id",
        activityColumn="concept:name",
        timestampColumn="time:timestamp",
        resourceColumn="org:resource",
        amountColumn="AMOUNT_REQ",
        activityPrefix="O_",
        lifecycleValue="COMPLETE",
    ),
    "bpic17a": DatasetConfig(
        name="bpic17a",
        displayName="BPIC17A",
        relativePath=Path("BPIC17") / "BPI Challenge 2017.xes.gz",
        caseColumn="case:concept:name",
        activityColumn="concept:name",
        timestampColumn="time:timestamp",
        resourceColumn="org:resource",
        amountColumn="case:RequestedAmount",
        relationalEntityColumns=("OfferID",),
        activityPrefix="A_",
        lifecycleValue="complete",
    ),
    "bpic17o": DatasetConfig(
        name="bpic17o",
        displayName="BPIC17O",
        relativePath=Path("BPIC17") / "BPI Challenge 2017.xes.gz",
        caseColumn="case:concept:name",
        activityColumn="concept:name",
        timestampColumn="time:timestamp",
        resourceColumn="org:resource",
        amountColumn="case:RequestedAmount",
        relationalEntityColumns=("OfferID",),
        activityPrefix="O_",
        lifecycleValue="complete",
    ),
    "bpic20dom": DatasetConfig(
        name="bpic20dom",
        displayName="BPIC20 Domestic Declarations",
        relativePath=Path("BPIC20") / "DomesticDeclarations.xes",
        caseColumn="case:concept:name",
        activityColumn="concept:name",
        timestampColumn="time:timestamp",
        resourceColumn="org:resource",
        roleColumn="org:role",
        amountColumn="case:Amount",
    ),
    "bpic20int": DatasetConfig(
        name="bpic20int",
        displayName="BPIC20 International Declarations",
        relativePath=Path("BPIC20") / "InternationalDeclarations.xes",
        caseColumn="case:concept:name",
        activityColumn="concept:name",
        timestampColumn="time:timestamp",
        resourceColumn="org:resource",
        roleColumn="org:role",
        amountColumn="case:Amount",
    ),
    "bpic20per": DatasetConfig(
        name="bpic20per",
        displayName="BPIC20 Permit Log",
        relativePath=Path("BPIC20") / "PermitLog.xes",
        caseColumn="case:concept:name",
        activityColumn="concept:name",
        timestampColumn="time:timestamp",
        resourceColumn="org:resource",
        roleColumn="org:role",
        # 仅使用流程开始时已知的申请预算，避免结果字段造成未来泄漏。
        amountColumn="case:RequestedBudget",
    ),
    "bpic20pre": DatasetConfig(
        name="bpic20pre",
        displayName="BPIC20 Prepaid Travel Cost",
        relativePath=Path("BPIC20") / "PrepaidTravelCost.xes",
        caseColumn="case:concept:name",
        activityColumn="concept:name",
        timestampColumn="time:timestamp",
        resourceColumn="org:resource",
        roleColumn="org:role",
        amountColumn="case:RequestedAmount",
    ),
    "bpic20req": DatasetConfig(
        name="bpic20req",
        displayName="BPIC20 Request For Payment",
        relativePath=Path("BPIC20") / "RequestForPayment.xes",
        caseColumn="case:concept:name",
        activityColumn="concept:name",
        timestampColumn="time:timestamp",
        resourceColumn="org:resource",
        roleColumn="org:role",
        amountColumn="case:RequestedAmount",
    ),
    "sepsis": DatasetConfig(
        name="sepsis",
        displayName="Sepsis Cases",
        relativePath=Path("Sepsis") / "Sepsis Cases - Event Log.xes",
        caseColumn="case:concept:name",
        activityColumn="concept:name",
        timestampColumn="time:timestamp",
        resourceColumn="org:group",
        resourceNodeType="group",
    ),
}


@dataclass(frozen=True)
class SplitConfig:
    """按 case 划分数据，防止同一轨迹的前缀跨集合。"""

    validationRatio: float = 0.15
    testRatio: float = 0.15
    dataSeed: int = 42


@dataclass(frozen=True)
class LabelConfig:
    """从流程对齐提取结构偏差标签的规则。"""

    policyId: str = "structuralDeviationV1"
    countLogMoves: bool = True
    countModelMoves: bool = True
    countReplacements: bool = True
    ignoredLogActivities: tuple[str, ...] = ()
    ignoredModelActivities: tuple[str, ...] = ()
    # None 保留任意未来偏差目标；正整数限制到未来对齐位置数。
    predictionHorizon: int | None = None


@dataclass(frozen=True)
class ModelConfig:
    """模型分支参数。group 用于把主模型、基线和消融结果分目录保存。"""

    name: str
    group: str
    backend: str = "native"
    variant: str | None = None
    graphMode: str = BIDIRECTIONAL_SCHEMA
    convolutionType: str = "sage"
    graphLayerCount: int = 2
    hiddenDimension: int = 64
    attentionHeadCount: int = 4
    dropoutRate: float = 0.20
    aggregation: str = "mean"
    useResidualConnection: bool = True
    eventReadout: str = "attention"
    temporalReadout: str = "last"
    useTimeFeatures: bool = True
    eventSelfLoopMode: str = "auto"
    useRoleFeature: bool = True
    useAmountFeature: bool = True
    classificationLoss: str = "bce"
    focalGamma: float = 2.0
    focalAlpha: float | None = None
    positionLossWeight: float = 0.0
    taskWeighting: str = "fixed"
    useNormativeGraph: bool = False
    predictDeviationTypes: bool = False
    useKnowledgeDistillation: bool = False
    normativeGraphLayerCount: int = 2
    crossGraphLayerCount: int = 2
    deviationTypeLossWeight: float = 1.0
    hazardLossWeight: float = 1.0
    distillationLossWeight: float = 0.50
    distillationTemperature: float = 2.0
    # 0 表示使用训练集中可见的最大首次偏差距离；正数用于显式截断。
    hazardHorizon: int = 0
    # 教师是每类一个 CDGT 图神经网络，不使用 BPDP 的 CIBE/FFN。
    teacherMaximumEpochs: int = 30
    teacherLearningRate: float = 0.0001
    teacherEarlyStopPatience: int = 5
    # 专家保留全部本类阳性前缀；每个负 case 至多贡献以下数量的代表前缀。
    specialistSamplingStrategy: str = "allPositiveCaseBalancedNegativeV1"
    specialistNegativePrefixesPerCase: int = 1
    # 第一阶段统一融合骨架：B0 仅 B1，C0 仅 CIBE，F0 两者同时有效。
    cibeFusionMode: str | None = None
    # None 为原 CIBE；off/on 均构造日历扩展列空间，off 在模型输入处屏蔽新列。
    cibeCalendarMode: str | None = None
    cibeResourceMode: str | None = None
    learnedCategoricalNodeEmbeddings: bool = False
    concatenateEventTimeEncoding: bool = False
    homogeneousMessagePassing: bool = False
    graphDirection: str = "bidirectional"
    useGru: bool = True

    def __post_init__(self):
        if self.graphDirection not in {"bidirectional", "forward"}:
            raise ValueError("graphDirection 必须为 bidirectional 或 forward")
        if (self.homogeneousMessagePassing or self.graphDirection != "bidirectional") and (
            self.graphMode != BIDIRECTIONAL_SCHEMA or self.convolutionType != "sage"
        ):
            raise ValueError("图结构消融仅支持 B1 SAGE 骨架")
        if not self.useGru and self.temporalReadout != "last":
            raise ValueError("无 GRU 消融使用最后事件表示，不支持 temporal attention")
        if self.cibeResourceMode not in {None, "off", "on"}:
            raise ValueError(f"未知 cibeResourceMode: {self.cibeResourceMode}")
        if self.cibeResourceMode is not None and (
            self.cibeFusionMode is None or self.cibeCalendarMode is not None
        ):
            raise ValueError("资源交互使用 CIBE 融合骨架，且与独立日历块分开消融")
        if self.cibeCalendarMode not in {None, "off", "on"}:
            raise ValueError(f"未知 cibeCalendarMode: {self.cibeCalendarMode}")
        if self.cibeCalendarMode is not None and self.cibeFusionMode is None:
            raise ValueError("日历消融需要 CIBE 融合骨架")
        if self.cibeFusionMode not in {None, "b1", "cibe", "both"}:
            raise ValueError(f"未知 cibeFusionMode: {self.cibeFusionMode}")
        if self.cibeFusionMode is not None and (
            self.backend != "native"
            or self.graphMode != BIDIRECTIONAL_SCHEMA
            or self.variant != "sharedBackboneGatedSpecialistExperts"
            or not self.predictDeviationTypes
            or self.useNormativeGraph
            or self.useKnowledgeDistillation
        ):
            raise ValueError("CIBE 融合仅支持原生 B1 门控逐类型专家模型")


@dataclass(frozen=True)
class TrainingConfig:
    """所有训练超参数；模型间公平比较时保持本配置不变。"""

    maximumEpochs: int = 60
    batchSize: int = 64
    learningRate: float = 0.001
    weightDecay: float = 0.0001
    earlyStopPatience: int = 10
    earlyStopWarmupEpochs: int = 0
    earlyStopMinimumDelta: float = 0.0
    logEveryEpochs: int = 10
    preferredDevice: str = "cuda"
    classWeightMode: str = "balanced"
    positiveWeightFactor: float = 1.0
    fixedPositiveWeight: float = 16.0
    underSamplingMethod: str = "none"
    modelSeed: int = 42
    # 主分类固定 score >= 0.5；验证集搜索阈值只作为补充比较。
    thresholdObjective: str = "fixed_0_5"
    # Applies to all prefix splits; case assignments and deviation labels stay fixed.
    minimumPrefixLength: int = 1
    hardNegativeLossWeight: float = 0.0
    hardNegativeFraction: float = 0.25
    hardNegativeWarmupEpochs: int = 5
    hardNegativeRampEpochs: int = 5
    hardNegativeLossMode: str = "additive"

    def __post_init__(self):
        if type(self.minimumPrefixLength) is not int or self.minimumPrefixLength < 1:
            raise ValueError("minimumPrefixLength 必须是正整数")
        if (type(self.hardNegativeLossWeight) not in (int, float)
                or not math.isfinite(self.hardNegativeLossWeight) or self.hardNegativeLossWeight < 0):
            raise ValueError("hardNegativeLossWeight 必须是有限非负数")
        if (type(self.hardNegativeFraction) not in (int, float)
                or not math.isfinite(self.hardNegativeFraction) or not 0 < self.hardNegativeFraction <= 1):
            raise ValueError("hardNegativeFraction 必须位于 (0, 1]")
        if type(self.hardNegativeWarmupEpochs) is not int or self.hardNegativeWarmupEpochs < 0:
            raise ValueError("hardNegativeWarmupEpochs 必须是非负整数")
        if type(self.hardNegativeRampEpochs) is not int or self.hardNegativeRampEpochs < 1:
            raise ValueError("hardNegativeRampEpochs 必须是正整数")
        if type(self.hardNegativeLossMode) is not str or self.hardNegativeLossMode not in {"additive", "normalized_reweight"}:
            raise ValueError("未知 hardNegativeLossMode")
        if self.hardNegativeLossMode == "normalized_reweight":
            if self.hardNegativeLossWeight <= 0 or self.hardNegativeFraction >= 1:
                raise ValueError("归一化难负重加权要求正系数及小于1的选取比例")
            if self.maximumEpochs < self.hardNegativeWarmupEpochs + self.hardNegativeRampEpochs:
                raise ValueError("训练轮数不足以完整启用难负重加权，禁止回退预热模型")
            if self.thresholdObjective not in {"fixed_0_5", "epoch_max_recall"}:
                raise ValueError("归一化难负版本只支持fixed_0_5或epoch_max_recall")
            if self.minimumPrefixLength < 2 or self.classWeightMode != "balanced_full":
                raise ValueError("归一化难负版本要求前缀>=2及balanced_full正类权重")


@dataclass(frozen=True)
class OutputConfig:
    """结果保存参数。"""

    runMode: str = "validation"
    outputRoot: Path = DEFAULT_OUTPUT_ROOT
    overwriteExisting: bool = False
    saveCheckpoint: bool = True


@dataclass(frozen=True)
class ExperimentConfig:
    dataset: DatasetConfig
    model: ModelConfig
    split: SplitConfig = field(default_factory=SplitConfig)
    label: LabelConfig = field(default_factory=LabelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    @property
    def runDirectory(self) -> Path:
        return (
            self.output.outputRoot
            / self.model.group
            / self.model.name
            / self.dataset.name
        )


MAIN_MODEL_NAME = "BiHG-DP"

BASELINE_NAMES = (
    "bpdpSeparate",
    "bpdpCollective",
    "prophet",
    "pgtnet",
)

MODEL_NAMES = (MAIN_MODEL_NAME,) + BASELINE_NAMES


def getDatasetConfig(datasetName: str) -> DatasetConfig:
    """按主函数给出的名称返回数据集位置和字段变量。"""
    if datasetName not in DATASET_CONFIGS:
        availableNames = ", ".join(DATASET_CONFIGS)
        raise KeyError(f"未知数据集 {datasetName!r}；可选值: {availableNames}")
    return DATASET_CONFIGS[datasetName]


def getModelConfig(modelName: str) -> ModelConfig:
    """统一模型选择分支；新增基线或消融实验时只在这里增加一个分支。"""

    if modelName == MAIN_MODEL_NAME:
        return ModelConfig(
            name=modelName,
            group="main",
            variant="binaryDeviationOnly",
            learnedCategoricalNodeEmbeddings=True,
            concatenateEventTimeEncoding=True,
        )

    if modelName == "bpdpSeparate":
        return ModelConfig(
            name=modelName,
            group="baseline",
            backend="bpdp",
            variant="separate",
            hiddenDimension=256,
            dropoutRate=0.10,
            positionLossWeight=0.0,
        )

    if modelName == "bpdpCollective":
        return ModelConfig(
            name=modelName,
            group="baseline",
            backend="bpdp",
            variant="collective",
            hiddenDimension=256,
            dropoutRate=0.10,
            positionLossWeight=0.0,
        )

    if modelName == "prophet":
        return ModelConfig(
            name=modelName,
            group="baseline",
            backend="prophet",
            variant="heterogeneousGatv2FixedWord2Vec",
            graphMode="prophetMultiView",
            convolutionType="gatv2",
            graphLayerCount=2,
            hiddenDimension=64,
            attentionHeadCount=4,
            dropoutRate=0.20,
            aggregation="sum",
            eventReadout="sum",
        )

    if modelName == "pgtnet":
        return ModelConfig(
            name=modelName,
            group="baseline",
            backend="pgtnet",
            variant="gpsGineTransformerAdapted",
            graphMode="pgtnetProcessGraph",
            convolutionType="gineTransformer",
            graphLayerCount=5,
            hiddenDimension=64,
            attentionHeadCount=8,
            dropoutRate=0.50,
            aggregation="mean",
            eventReadout="mean",
        )

    availableNames = ", ".join(MODEL_NAMES)
    raise KeyError(f"未知模型 {modelName!r}；可选值: {availableNames}")


ABLATIONS = {
    "homogeneous": {"homogeneousMessagePassing": True},
    "unidirectional": {"graphDirection": "forward"},
    "no_hard_negative": {},
    "no_gru": {"useGru": False},
    "no_attention": {"eventReadout": "mean"},
}


def createExperimentConfig(
    datasetName: str,
    modelName: str,
    *,
    ablation: str | None = None,
    dataPath: Path | None = None,
    outputRoot: Path = DEFAULT_OUTPUT_ROOT,
    splitConfig: SplitConfig | None = None,
) -> ExperimentConfig:
    dataset = getDatasetConfig(datasetName)
    if dataPath is not None:
        dataset = replace(dataset, relativePath=dataPath)
    model = getModelConfig(modelName)
    if ablation is not None and model.backend != "native":
        raise ValueError(f"Ablations apply to {MAIN_MODEL_NAME}.")

    if model.backend == "native":
        hard_negative = ablation != "no_hard_negative"
        training = TrainingConfig(
            maximumEpochs=300,
            earlyStopPatience=15,
            earlyStopWarmupEpochs=10,
            earlyStopMinimumDelta=0.002,
            logEveryEpochs=1,
            underSamplingMethod="one_sided",
            minimumPrefixLength=2,
            classWeightMode="balanced_full",
            hardNegativeLossWeight=0.25 if hard_negative else 0.0,
            hardNegativeLossMode="normalized_reweight" if hard_negative else "additive",
        )
        if ablation:
            model = replace(
                model, name=f"{MAIN_MODEL_NAME}-{ablation}", group="ablation", **ABLATIONS[ablation],
            )
    elif model.backend == "pgtnet":
        from src.baselines.pgtnet.author_config import loadAuthorProfile, modelSettings, trainingSettings

        profile = loadAuthorProfile(datasetName)
        model = replace(model, **modelSettings(profile))
        training = TrainingConfig(**(trainingSettings(profile) | {"minimumPrefixLength": 2}))
    elif model.backend == "bpdp":
        training = TrainingConfig(
            maximumEpochs=50,
            batchSize=128,
            learningRate=0.0001,
            weightDecay=0.0,
            classWeightMode="fixed" if model.variant == "separate" else "balanced",
            underSamplingMethod="one_sided",
            minimumPrefixLength=2,
        )
    else:
        training = TrainingConfig(minimumPrefixLength=2)

    return ExperimentConfig(
        dataset=dataset,
        model=model,
        split=splitConfig or SplitConfig(),
        training=training,
        output=OutputConfig(outputRoot=outputRoot),
    )
