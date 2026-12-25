"""Train, compare and evaluate models without looking into the future."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from .features import FEATURE_LABELS, build_dataset

SEED = 42


def candidate_models() -> dict:
    """Small, strongly regularised models, because daily returns are mostly noise."""
    return {
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(C=0.1, max_iter=1000)
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=4, min_samples_leaf=20, random_state=SEED, n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=150, max_depth=3, learning_rate=0.03, subsample=0.8,
            colsample_bytree=0.8, reg_lambda=5, eval_metric="logloss",
            random_state=SEED, n_jobs=2,
        ),
    }


@dataclass
class Result:
    model_name: str
    kind: str
    horizon: int
    cv_scores: pd.DataFrame
    metrics: dict
    confusion: np.ndarray
    test: pd.DataFrame
    importance: pd.Series
    train_rows: int
    latest_date: pd.Timestamp
    latest_probability: float


def time_split(n_rows: int, test_size: float, horizon: int) -> tuple[slice, slice]:
    """Oldest rows train, newest rows test. The gap stops training labels using test prices."""
    cut = int(n_rows * (1 - test_size))
    return slice(0, cut - horizon), slice(cut, n_rows)


def wilson_interval(p: float, total: float, z: float = 1.96) -> tuple[float, float]:
    """95% confidence interval for an accuracy."""
    denom = 1 + z**2 / total
    centre = (p + z**2 / (2 * total)) / denom
    half = z * np.sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / denom
    return centre - half, centre + half


def compare_models(X: pd.DataFrame, y: pd.Series, horizon: int) -> pd.DataFrame:
    """Walk-forward cross-validation: each fold trains on the past and scores the next block."""
    splitter, rows = TimeSeriesSplit(n_splits=5, gap=horizon), []
    for name, model in candidate_models().items():
        accuracy, auc = [], []
        for train, valid in splitter.split(X):
            if y.iloc[train].nunique() < 2 or y.iloc[valid].nunique() < 2:
                continue
            fitted = clone(model).fit(X.iloc[train], y.iloc[train])
            prob = fitted.predict_proba(X.iloc[valid])[:, 1]
            accuracy.append(accuracy_score(y.iloc[valid], prob >= 0.5))
            auc.append(roc_auc_score(y.iloc[valid], prob))
        if auc:
            rows.append({"model": name, "cv_accuracy": np.mean(accuracy), "cv_auc": np.mean(auc)})
    if not rows:
        raise ValueError("The price barely moves in this data, so no model can be trained.")
    return pd.DataFrame(rows).sort_values("cv_auc", ascending=False).reset_index(drop=True)


def accuracy_by_confidence(test: pd.DataFrame) -> pd.DataFrame:
    """Accuracy when only predictions above fixed confidence levels are counted."""
    confidence = np.maximum(test["probability_up"], 1 - test["probability_up"])
    correct, rows = test["actual"] == test["predicted"], []
    for level in (0.5, 0.6, 0.7, 0.8, 0.9):
        used = confidence >= level
        if used.any():
            rows.append({"confidence": level, "days": int(used.sum()),
                         "coverage": used.mean(), "accuracy": correct[used].mean()})
    return pd.DataFrame(rows)


def train_and_evaluate(prices: pd.DataFrame, horizon: int = 1, model_name: str | None = None,
                       test_size: float = 0.2, kind: str = "direction") -> Result:
    """Choose a model on the training period, then score it once on the unseen test period."""
    X, y, latest = build_dataset(prices, horizon, kind)
    train, test = time_split(len(X), test_size, horizon)
    X_train, y_train, X_test, y_test = X.iloc[train], y.iloc[train], X.iloc[test], y.iloc[test]

    cv_scores = compare_models(X_train, y_train, horizon)
    name = model_name or cv_scores.loc[0, "model"]
    model = candidate_models()[name].fit(X_train, y_train)
    prob = model.predict_proba(X_test)[:, 1]
    pred = (prob >= 0.5).astype(int)

    # Direction baseline: always predict whichever direction was more common in training.
    # Trend baseline: assume today's trend simply continues. Trends persist, so this is
    # a much tougher and fairer comparison.
    if kind == "trend":
        guess = (X_test["price_vs_sma50"] > 0).astype(int)
    else:
        guess = int(y_train.mean() >= 0.5)
    accuracy = accuracy_score(y_test, pred)
    # Outcomes over several days overlap, so they carry less independent evidence.
    low, high = wilson_interval(accuracy, len(y_test) / horizon)
    metrics = {
        "accuracy": accuracy,
        "accuracy_low": low,
        "accuracy_high": high,
        "baseline": float((y_test == guess).mean()),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred, zero_division=0),
        "f1": f1_score(y_test, pred, zero_division=0),
        "auc": roc_auc_score(y_test, prob) if y_test.nunique() == 2 else float("nan"),
    }
    drop = permutation_importance(
        model, X_test, y_test, scoring="roc_auc", n_repeats=10, random_state=SEED
    ) if y_test.nunique() == 2 else None
    importance = pd.Series(
        drop.importances_mean if drop is not None else 0.0, index=X.columns
    ).rename(index=FEATURE_LABELS).sort_values(ascending=False)

    # The live prediction may use every labelled day, because its outcome is still unknown.
    final = candidate_models()[name].fit(X, y)
    return Result(
        model_name=name, kind=kind, horizon=horizon, cv_scores=cv_scores, metrics=metrics,
        confusion=confusion_matrix(y_test, pred, labels=[0, 1]),
        test=pd.DataFrame({"close": prices["close"].reindex(X_test.index), "actual": y_test,
                           "predicted": pred, "probability_up": prob}),
        importance=importance, train_rows=len(X_train), latest_date=latest.index[0],
        latest_probability=float(final.predict_proba(latest)[0, 1]),
    )
