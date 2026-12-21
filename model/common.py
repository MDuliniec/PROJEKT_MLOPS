import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier

ENGINE = "fastparquet"
DAY_ORDER = ["mon", "tue", "wed", "thu_web", "thu_inf", "fri_morn", "fri_scan", "fri_ddos"]


def load_data(data_path, features_path):
    features = json.loads(Path(features_path).read_text(encoding="utf-8"))
    df = pd.read_parquet(data_path, engine=ENGINE)
    missing = [f for f in features if f not in df.columns]
    if missing:
        raise ValueError(f"Brakuje cech w danych: {missing[:5]}...")
    return df, features


def parse_days(text, available):
    days = [d.strip() for d in text.split(",") if d.strip()]
    unknown = [d for d in days if d not in available]
    if unknown:
        raise ValueError(f"Nieznane dni: {unknown}. Dostępne: {sorted(available)}")
    return days


def sanitize(label):
    return re.sub(r"[^0-9a-zA-Z]+", "_", label).strip("_")


def subsample_benign(df, max_benign, seed):
    benign = df[df["is_attack"] == 0]
    if len(benign) > max_benign:
        benign = benign.sample(max_benign, random_state=seed)
    return pd.concat([benign, df[df["is_attack"] == 1]])


class RFDetector:
    name = "rf"

    def __init__(self, seed=42, n_estimators=50, max_depth=20, min_samples_leaf=5):
        self.model = RandomForestClassifier(
            n_estimators=n_estimators, max_depth=max_depth,
            min_samples_leaf=min_samples_leaf, class_weight="balanced",
            n_jobs=-1, random_state=seed,
        )

    def fit(self, train, features):
        if train["is_attack"].nunique() < 2:
            raise ValueError("Zbiór treningowy RF musi zawierać i ruch normalny, i ataki")
        self.features = features
        self.model.fit(train[features], train["is_attack"])
        return self

    def predict_attack(self, df):
        return self.model.predict(df[self.features]) == 1


class IForestDetector:
    name = "iforest"

    def __init__(self, seed=42, n_estimators=100, fpr_target=0.01):
        self.model = IsolationForest(n_estimators=n_estimators, random_state=seed, n_jobs=-1)
        self.fpr_target = fpr_target

    def fit(self, train, features):
        self.features = features
        benign = train.loc[train["is_attack"] == 0, features]
        if benign.empty:
            raise ValueError("Zbiór treningowy nie zawiera ruchu normalnego")
        self.model.fit(benign)
        self.threshold = float(np.quantile(-self.model.score_samples(benign), 1 - self.fpr_target))
        return self

    def predict_attack(self, df):
        return -self.model.score_samples(df[self.features]) > self.threshold


def make_detector(name, seed=42, fpr_target=0.01):
    if name == "rf":
        return RFDetector(seed=seed)
    if name == "iforest":
        return IForestDetector(seed=seed, fpr_target=fpr_target)
    raise ValueError(f"Nieznany model: {name} (dostępne: rf, iforest)")


def flag(detector, df, chunk=200_000):
    parts = [detector.predict_attack(df.iloc[i:i + chunk]) for i in range(0, len(df), chunk)]
    return np.concatenate(parts) if parts else np.zeros(0, dtype=bool)


def window_metrics(is_attack, flagged):
    is_attack = np.asarray(is_attack, dtype=bool)
    flagged = np.asarray(flagged, dtype=bool)
    tp = int((is_attack & flagged).sum())
    fp = int((~is_attack & flagged).sum())
    fn = int((is_attack & ~flagged).sum())
    tn = int((~is_attack & ~flagged).sum())

    def ratio(a, b):
        return a / b if b else float("nan")

    return {
        "recall_attack": ratio(tp, tp + fn),
        "precision_attack": ratio(tp, tp + fp),
        "f1_attack": 2 * tp / (2 * tp + fp + fn) if tp + fn else float("nan"),
        "fpr": ratio(fp, fp + tn),
    }


def finite_only(metrics):
    return {k: float(v) for k, v in metrics.items() if v is not None and math.isfinite(v)}
