"""Predict which stocks will swing more than most over the next 20 trading days.

Run: python -m predictor.risk      Downloads prices for about 500 US stocks, trains and tests.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

URL = "https://raw.githubusercontent.com/plotly/datasets/master/all_stocks_5yr.csv"
FOLDER = Path(__file__).parent.parent / "data" / "risk"
HORIZON = 20
TEST_START = "2017-01-01"
WINDOWS = (5, 20, 60, 120)
FEATURES = [f"{kind}_{w}" for w in WINDOWS for kind in ("swing_rank", "range_rank")] + ["return_rank_20"]


def add_features(prices: pd.DataFrame) -> pd.DataFrame:
    """Rank every stock against the others each day. Uses only that day and earlier."""
    prices = prices.sort_values(["Name", "date"]).reset_index(drop=True)
    names = prices["Name"]
    change = np.log(prices["close"]).groupby(names).diff()
    day_range = np.log(prices["high"] / prices["low"])
    raw = pd.DataFrame(index=prices.index)
    for w in WINDOWS:
        raw[f"swing_rank_{w}"] = change.groupby(names).transform(lambda s: s.rolling(w).std())
        raw[f"range_rank_{w}"] = day_range.groupby(names).transform(lambda s: s.rolling(w).mean())
    raw["return_rank_20"] = change.groupby(names).transform(lambda s: s.rolling(20).sum())
    ranks = raw.groupby(prices["date"]).rank(pct=True)
    return pd.concat([prices[["date", "Name"]], ranks], axis=1)


def add_target(prices: pd.DataFrame) -> pd.Series:
    """1 if the stock swings more than the middle stock over the next 20 trading days."""
    prices = prices.sort_values(["Name", "date"]).reset_index(drop=True)
    change = np.log(prices["close"]).groupby(prices["Name"]).diff()
    future = change.groupby(prices["Name"]).transform(lambda s: s.rolling(HORIZON).std().shift(-HORIZON))
    middle = future.groupby(prices["date"]).transform("median")
    return (future > middle).astype(float).where(future.notna())


def scores(actual, predicted, probability=None) -> dict:
    out = {"rows": len(actual), "accuracy": accuracy_score(actual, predicted),
           "precision": precision_score(actual, predicted), "recall": recall_score(actual, predicted)}
    if probability is not None:
        out["auc"] = roc_auc_score(actual, probability)
    return out


def main():
    prices = pd.read_csv(URL, parse_dates=["date"]).dropna()
    data = add_features(prices)
    data["actual"] = add_target(prices)
    data = data.dropna()

    # Leave a gap of 20 trading days so that no training answer uses test-period prices.
    days = np.sort(data["date"].unique())
    first_test = np.searchsorted(days, np.datetime64(TEST_START))
    train = data[data["date"] < days[first_test - HORIZON]]
    test = data[data["date"] >= TEST_START].copy()

    def fit(rows):
        model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=500))
        return model.fit(rows[FEATURES], rows["actual"])

    test["probability"] = fit(train).predict_proba(test[FEATURES])[:, 1]
    test["predicted"] = (test["probability"] >= 0.5).astype(int)
    simple = (test["swing_rank_20"] > 0.5).astype(int)
    sure = test[(test["probability"] - 0.5).abs() >= 0.2]

    # Harder check: hide a quarter of the companies from training completely.
    names = np.sort(data["Name"].unique())
    hidden = set(np.random.default_rng(42).choice(names, len(names) // 4, replace=False))
    new = test[test["Name"].isin(hidden)]
    new_predicted = fit(train[~train["Name"].isin(hidden)]).predict(new[FEATURES])

    monthly = (test["predicted"] == test["actual"]).groupby(test["date"].dt.to_period("M")).mean()
    results = {
        "stocks": int(test["Name"].nunique()), "test_from": str(test["date"].min().date()),
        "test_to": str(test["date"].max().date()), "model": scores(test["actual"], test["predicted"], test["probability"]),
        "simple_rule": scores(test["actual"], simple),
        "always_guess_common_answer": float(max(test["actual"].mean(), 1 - test["actual"].mean())),
        "hidden_companies": scores(new["actual"], new_predicted),
        "when_sure": {"share_of_predictions": len(sure) / len(test), **scores(sure["actual"], sure["predicted"])},
        "worst_month": float(monthly.min()), "best_month": float(monthly.max()),
    }
    FOLDER.mkdir(parents=True, exist_ok=True)
    (FOLDER / "results.json").write_text(json.dumps(results, indent=2))
    first_days = test.groupby(test["date"].dt.to_period("M"))["date"].transform("min")
    month = test.loc[test["date"] == first_days, ["date", "Name", "probability", "actual"]]
    month.assign(actual=month["actual"].astype(int)).round({"probability": 3}).to_csv(
        FOLDER / "monthly_predictions.csv", index=False)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
