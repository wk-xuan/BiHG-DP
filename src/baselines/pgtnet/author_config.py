"""PGTNet architecture and encoder settings bundled with the release."""
from __future__ import annotations

import json
import re
from pathlib import Path


PROFILE_PATH = Path(__file__).with_name("author_profiles.json")
INPUT_PROFILE_PATH = Path(__file__).with_name("input_profiles.json")
AUTHOR_PROTOCOL = "pgtnetAuthorInputBinaryV2"
DIRECT_CONFIGS = {
    "helpdesk": "helpdesk-GPSwGraphormer-ckptbest.yaml",
    "bpic12a": "bpic2012a-GPS+SNMLP-ckptbest.yaml",
    "bpic12o": "bpic2012o-GPS+SNMLP+RWSE-ckptbest.yaml",
    "bpic20dom": "bpic2020d-GPS+SNMLP+RWSE-ckptbest.yaml",
    "bpic20int": "bpic2020i-GPS+LapPE+RWSE-ckptbest.yaml",
    "sepsis": "sepsis-GPS+SNMLP-ckptbest.yaml",
}
# User-specified borrowing; these are not original per-log author settings.
BORROWED_CONFIGS = dict.fromkeys(
    ("mobis", "bpic17a", "bpic17o", "bpic20per", "bpic20pre", "bpic20req"),
    DIRECT_CONFIGS["bpic20int"],
)
INPUT_CONFIGS = {
    "helpdesk": "helpdesk.yaml", "bpic12a": "bpic12a.yaml",
    "bpic12o": "bpic12o.yaml",
    "bpic20dom": "bpic20d.yaml", "bpic20int": "bpic20i.yaml",
    "sepsis": "sepsis.yaml",
}


def loadInputProfile(datasetName: str) -> dict:
    name = "bpic20int" if datasetName in BORROWED_CONFIGS else datasetName
    filename = INPUT_CONFIGS.get(name)
    if filename is None:
        raise ValueError(f"PGTNet没有输入配置映射: {datasetName}")
    bundle = json.loads(INPUT_PROFILE_PATH.read_text(encoding="utf-8"))
    profile = bundle["profiles"][filename]
    return {**profile, "statisticsFitSplit": "trainCasesOnly",
            "missingFieldPolicy": "useAvailableAuthorFieldsAndRecordMissing",
            "minimumPrefixLength": 2, "minimumCaseLength": 3}


def loadAuthorProfile(datasetName: str) -> dict:
    filename = DIRECT_CONFIGS.get(datasetName) or BORROWED_CONFIGS.get(datasetName)
    if filename is None:
        raise ValueError(f"PGTNet没有已授权的作者配置映射: {datasetName}")
    bundle = json.loads(PROFILE_PATH.read_text(encoding="utf-8"))
    profile = bundle["profiles"][filename]
    inputProfile = loadInputProfile(datasetName)
    return {
        **profile,
        "protocol": AUTHOR_PROTOCOL,
        "inputProfile": inputProfile,
        "upstream": bundle["upstream"],
        "datasetName": datasetName,
        "mapping": "direct" if datasetName in DIRECT_CONFIGS else "borrowed",
        "borrowedFrom": None if datasetName in DIRECT_CONFIGS else "bpic20int",
    }


def modelSettings(profile: dict) -> dict:
    config = profile["configuration"]
    gt = config["gt"]
    return dict(
        variant="binaryDeviationOnly", graphLayerCount=gt["layers"],
        hiddenDimension=gt["dim_hidden"], attentionHeadCount=gt["n_heads"],
        dropoutRate=gt["attn_dropout"], eventReadout=config["model"]["graph_pooling"],
        classificationLoss="bce", positionLossWeight=0.0, taskWeighting="fixed",
    )


def trainingSettings(profile: dict) -> dict:
    config = profile["configuration"]
    optimizer = config["optim"]
    return dict(
        maximumEpochs=optimizer["max_epoch"], batchSize=config["train"]["batch_size"],
        learningRate=optimizer["base_lr"], weightDecay=optimizer["weight_decay"],
        earlyStopPatience=0, earlyStopWarmupEpochs=0, earlyStopMinimumDelta=0.0,
        classWeightMode="none", positiveWeightFactor=1.0, underSamplingMethod="none",
        thresholdObjective="fixed_0_5",
    )


def validateAuthorConfig(config) -> dict:
    profile = loadAuthorProfile(config.dataset.name)
    for field, expected in modelSettings(profile).items():
        if getattr(config.model, field) != expected:
            raise ValueError(f"PGTNet {field} must match its architecture setting {expected!r}")
    return profile


def randomWalkSteps(profile: dict) -> list[int]:
    kernel = profile["configuration"].get("posenc_RWSE", {}).get("kernel", {})
    expression = kernel.get("times_func", "")
    match = re.fullmatch(r"range\((\d+),\s*(\d+)\)", expression)
    if match is None:
        raise ValueError(f"未支持的作者RWSE步数配置: {expression!r}")
    steps = list(range(*map(int, match.groups())))
    if not steps or steps[0] < 1:
        raise ValueError("RWSE步数必须为正整数")
    return steps
