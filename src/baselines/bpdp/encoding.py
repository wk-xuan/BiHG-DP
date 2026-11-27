"""BPDP 的 CIBE 及受控编码消融，所有特征只读取已观察前缀。"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import json
import math

import numpy as np
from scipy import sparse
from sklearn.impute import SimpleImputer
from sklearn.feature_extraction import DictVectorizer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch.utils.data import Dataset
import torch


OSS_NUMERIC_COLUMNS = (
    "prefix_length",
    "distinct_activity_count",
    "case_amount",
    "last_elapsed_log",
    "last_gap_log",
    "mean_gap_log",
)
OSS_CATEGORICAL_COLUMNS = (
    "first_activity",
    "last_activity",
    "first_resource",
    "last_resource",
    "first_role",
    "last_role",
    "first_weekday",
    "last_weekday",
)


def createCibeFeatureDictionary(
        sample: dict,
        includeMonthYear: bool = True,
) -> dict[str, str | float]:
    """把一个轨迹前缀转换为按事件位置展开的 CIBE 特征。"""
    prefixEvents = sample["prefixEvents"]
    features: dict[str, str | float] = {}
    if not prefixEvents:
        return features

    firstEvent = prefixEvents[0]
    features["weekday_start"] = str(firstEvent["dayOfWeek"])
    if "amount" in firstEvent:
        features["case_amount"] = float(firstEvent["amount"])

    for eventIndex, event in enumerate(prefixEvents, start=1):
        features[f"event_{eventIndex}"] = str(event["activity"])
        if "resource" in event:
            features[f"resource_{eventIndex}"] = str(event["resource"])
        if "role" in event:
            features[f"role_{eventIndex}"] = str(event["role"])
        if includeMonthYear and "monthYear" in event:
            features[f"month_{eventIndex}"] = str(event["monthYear"])
    return features


def createRecentHistoryFeatureDictionary(
        sample: dict,
        recentWindow: int = 5,
) -> dict[str, str | float]:
    """近期位置从前缀末尾倒数；历史频率以全部前缀事件数为分母。"""
    if type(recentWindow) is not int or recentWindow < 1:
        raise ValueError("recentWindow 必须为正整数")
    prefixEvents = sample["prefixEvents"]
    features: dict[str, str | float] = {
        "prefix_length": float(len(prefixEvents)),
        "distinctActivityCount": 0.0,
    }
    if not prefixEvents:
        return features

    firstEvent = prefixEvents[0]
    features["weekday_start"] = str(firstEvent["dayOfWeek"])
    if "amount" in firstEvent:
        amount = float(firstEvent["amount"])
        if not math.isfinite(amount):
            raise ValueError("case_amount 必须为有限数值")
        features["case_amount"] = amount

    for relativeIndex, event in enumerate(reversed(prefixEvents[-recentWindow:]), start=1):
        features[f"recent_activity_{relativeIndex}"] = str(event["activity"])
        for attribute in ("resource", "role"):
            if attribute in event:
                features[f"recent_{attribute}_{relativeIndex}"] = str(event[attribute])

    for attribute in ("activity", "resource", "role"):
        counts = Counter(
            str(event[attribute]) for event in prefixEvents
            if attribute == "activity" or attribute in event
        )
        if attribute == "activity":
            features["distinctActivityCount"] = float(len(counts))
        for value, count in counts.items():
            category = json.dumps(value, ensure_ascii=False)
            features[f"history_{attribute}_count:{category}"] = float(count)
            features[f"history_{attribute}_frequency:{category}"] = count / len(prefixEvents)
    return features


def createCalendarCibeFeatureDictionary(sample: dict) -> dict[str, str | float]:
    """从已观察事件的 UTC 时间戳派生位置日历；保留原 CIBE 全部字段。"""
    features = createCibeFeatureDictionary(sample)
    for position, event in enumerate(sample["prefixEvents"], start=1):
        timestamp = float(event["timestampEpoch"])
        if not math.isfinite(timestamp):
            raise ValueError("日历编码要求有限 timestampEpoch")
        observed = datetime.fromtimestamp(timestamp, timezone.utc)
        features[f"calendar_weekday_{position}"] = str(observed.weekday())
        features[f"calendar_hour_bin_{position}"] = str(observed.hour // 6)
        angle = 2 * math.pi * (observed.month - 1) / 12
        features[f"calendar_month_sin_{position}"] = math.sin(angle)
        features[f"calendar_month_cos_{position}"] = math.cos(angle)
    return features


def createResourceCibeFeatureDictionary(sample: dict) -> dict[str, str | float]:
    """原 CIBE 加三个位置绑定交互；缺失资源不参与联合类别。"""
    features = createCibeFeatureDictionary(sample)
    for position, event in enumerate(sample["prefixEvents"], start=1):
        resource = event.get("resource")
        if resource is None or str(resource).strip().casefold() in {"", "unknown", "<unk>", "nan", "none"}:
            continue
        timestamp = float(event["timestampEpoch"])
        if not math.isfinite(timestamp):
            raise ValueError("资源交互要求有限 timestampEpoch")
        observed = datetime.fromtimestamp(timestamp, timezone.utc)
        for family, pair in (
            ("activity_resource", [str(event["activity"]), str(resource)]),
            ("resource_weekday", [str(resource), str(observed.weekday())]),
            ("resource_hour_bin", [str(resource), str(observed.hour // 6)]),
        ):
            features[f"interaction_{family}_{position}"] = json.dumps(pair, ensure_ascii=False, separators=(",", ":"))
    return features


class CibeEncoder:
    """只在训练前缀上拟合列空间，未知验证/测试类别自然编码为全零。"""

    def __init__(self, encoding: str = "cibe", recentWindow: int = 5):
        if encoding not in ("cibe", "cibeNoMonth", "recentHistory", "cibeCalendar", "cibeResource"):
            raise ValueError(f"未知 BPDP 编码: {encoding}")
        if type(recentWindow) is not int or recentWindow < 1:
            raise ValueError("recentWindow 必须为正整数")
        self.encoding = encoding
        self.recentWindow = recentWindow
        self.vectorizer = DictVectorizer(sparse=True, sort=True)
        self.scaler = StandardScaler(with_mean=False)

    def createFeatureDictionary(self, sample: dict) -> dict[str, str | float]:
        if self.encoding == "cibeResource":
            return createResourceCibeFeatureDictionary(sample)
        if self.encoding == "cibeCalendar":
            return createCalendarCibeFeatureDictionary(sample)
        if self.encoding == "recentHistory":
            return createRecentHistoryFeatureDictionary(sample, self.recentWindow)
        return createCibeFeatureDictionary(sample, includeMonthYear=self.encoding == "cibe")

    def fitTransform(self, samples: list[dict]):
        dictionaries = [self.createFeatureDictionary(sample) for sample in samples]
        featureMatrix = self.vectorizer.fit_transform(dictionaries)
        return self.scaler.fit_transform(featureMatrix).astype(np.float32)

    def transform(self, samples: list[dict]):
        dictionaries = [self.createFeatureDictionary(sample) for sample in samples]
        featureMatrix = self.vectorizer.transform(dictionaries)
        return self.scaler.transform(featureMatrix).astype(np.float32)

    def resourceDiagnostics(self, samples: list[dict]) -> dict:
        """按前缀中的事件出现次数计数（同一事件在不同前缀中重复计数）。"""
        families = {name: {"occurrences": 0, "oov": 0} for name in
                    ("activity_resource", "resource_weekday", "resource_hour_bin")}
        eventCount = sum(len(sample["prefixEvents"]) for sample in samples)
        for sample in samples:
            for key, value in createResourceCibeFeatureDictionary(sample).items():
                if key.startswith("interaction_"):
                    family = key[len("interaction_"):].rsplit("_", 1)[0]
                    families[family]["occurrences"] += 1
                    families[family]["oov"] += f"{key}={value}" not in self.vectorizer.vocabulary_
        for name, stats in families.items():
            stats["oovRate"] = stats["oov"] / stats["occurrences"] if stats["occurrences"] else None
            stats["columnCount"] = sum(key.startswith(f"interaction_{name}_") for key in self.featureNames)
        eligible = families["activity_resource"]["occurrences"]
        return {"prefixCount": len(samples), "eventOccurrences": eventCount,
                "resourceEventOccurrences": eligible, "missingResourceEventOccurrences": eventCount - eligible,
                "families": families}

    @property
    def featureCount(self) -> int:
        return len(self.vectorizer.feature_names_)

    @property
    def featureNames(self) -> list[str]:
        return list(self.vectorizer.feature_names_)


class OssFeatureEncoder:
    """只用训练前缀拟合 OSS 的标准化数值与 one-hot 类别特征。"""

    def __init__(self):
        self.numericImputer = SimpleImputer(strategy="median", keep_empty_features=True)
        self.numericScaler = StandardScaler()
        self.categoricalEncoder = OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=True,
            dtype=np.float32,
        )
        self.featureNames: list[str] = []

    @staticmethod
    def _finiteOrMissing(value) -> float:
        if value is None:
            return np.nan
        number = float(value)
        return number if math.isfinite(number) else np.nan

    def fitTransform(self, trainSamples: list[dict]):
        if not trainSamples:
            raise ValueError("OSS 特征编码要求非空训练集")
        numericRows = []
        categoricalRows = []
        for sample in trainSamples:
            events = sample["prefixEvents"]
            if not events:
                raise ValueError("OSS 不接受空轨迹前缀")
            firstEvent, lastEvent = events[0], events[-1]
            gaps = [
                self._finiteOrMissing(event.get("gapLog"))
                for event in events
            ]
            finiteGaps = [value for value in gaps if math.isfinite(value)]
            numericRows.append([
                float(len(events)),
                float(len({str(event["activity"]) for event in events})),
                self._finiteOrMissing(firstEvent.get("amount")),
                self._finiteOrMissing(lastEvent.get("elapsedLog")),
                self._finiteOrMissing(lastEvent.get("gapLog")),
                float(np.mean(finiteGaps)) if finiteGaps else np.nan,
            ])
            categoricalRows.append([
                str(firstEvent["activity"]),
                str(lastEvent["activity"]),
                str(firstEvent.get("resource", "<MISSING>")),
                str(lastEvent.get("resource", "<MISSING>")),
                str(firstEvent.get("role", "<MISSING>")),
                str(lastEvent.get("role", "<MISSING>")),
                str(firstEvent.get("dayOfWeek", "<MISSING>")),
                str(lastEvent.get("dayOfWeek", "<MISSING>")),
            ])

        numeric = self.numericImputer.fit_transform(
            np.asarray(numericRows, dtype=np.float64)
        )
        numeric = self.numericScaler.fit_transform(numeric).astype(np.float32)
        categorical = self.categoricalEncoder.fit_transform(
            np.asarray(categoricalRows, dtype=object)
        )
        self.featureNames = [
            *OSS_NUMERIC_COLUMNS,
            *self.categoricalEncoder.get_feature_names_out(
                OSS_CATEGORICAL_COLUMNS
            ).tolist(),
        ]
        assert "ind" not in self.featureNames
        assert not any(
            identifier in name.casefold()
            for name in self.featureNames
            for identifier in ("caseid", "case_id", "traceid", "trace_id", "label", "target")
        )
        print(
            "OSS特征检查: 不包含 ind/case/trace/label；"
            "类别特征使用 handle_unknown='ignore' 的 one-hot 编码"
        )
        return sparse.hstack(
            [sparse.csr_matrix(numeric), categorical],
            format="csr",
            dtype=np.float32,
        )


def createDeviationTargets(
        samples: list[dict],
        deviationTypes: tuple[str, ...],
) -> np.ndarray:
    typeToIndex = {
        deviationType: typeIndex
        for typeIndex, deviationType in enumerate(deviationTypes)
    }
    targets = np.zeros((len(samples), len(deviationTypes)), dtype=np.float32)
    for sampleIndex, sample in enumerate(samples):
        for deviationType in sample.get("futureDeviationTypes", ()):
            typeIndex = typeToIndex.get(deviationType)
            if typeIndex is not None:
                targets[sampleIndex, typeIndex] = 1.0
    return targets


class BpdpDataset(Dataset):
    def __init__(self, featureMatrix, samples: list[dict], typeTargets: np.ndarray):
        if featureMatrix.shape[0] != len(samples) or len(samples) != len(typeTargets):
            raise ValueError("BPDP 特征、样本与标签数量不一致")
        self.featureMatrix = featureMatrix.tocsr()
        self.relativeTargets = np.asarray(
            [sample["relativeTarget"] for sample in samples],
            dtype=np.int64,
        )
        self.typeTargets = np.asarray(typeTargets, dtype=np.float32)

    def __len__(self) -> int:
        return self.featureMatrix.shape[0]

    def __getitem__(self, index: int):
        denseFeatures = self.featureMatrix.getrow(index).toarray().reshape(-1)
        return (
            torch.from_numpy(denseFeatures),
            torch.tensor(self.relativeTargets[index], dtype=torch.long),
            torch.from_numpy(self.typeTargets[index]),
        )
