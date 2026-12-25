import numpy as np
import pandas as pd
import pytest

from predictor import data
from predictor.backtest import run_backtest
from predictor.features import FEATURES, build_dataset, build_features, build_target
from predictor import risk
from predictor.model import accuracy_by_confidence, time_split, train_and_evaluate, wilson_interval


@pytest.fixture(scope="module")
def prices():
    return data.load_sample("AAPL")


def test_features_never_use_future_prices(prices):
    """Changing later prices must not change earlier features."""
    changed = prices.copy()
    changed.iloc[800:] *= 3
    pd.testing.assert_frame_equal(
        build_features(prices).iloc[:800], build_features(changed).iloc[:800])


@pytest.mark.parametrize("horizon", [1, 5])
def test_target_matches_future_close(prices, horizon):
    target, close = build_target(prices, horizon), prices["close"]
    assert target.iloc[100] == float(close.iloc[100 + horizon] > close.iloc[100])
    assert target.iloc[-horizon:].isna().all()


@pytest.mark.parametrize("horizon", [1, 5])
def test_training_labels_end_before_test(horizon):
    train, test = time_split(1000, 0.2, horizon)
    assert (train.stop - 1) + horizon < test.start


def test_latest_row_is_last_trading_day(prices):
    X, y, latest = build_dataset(prices, 5)
    assert list(X.columns) == FEATURES and X.notna().all().all()
    assert len(X) == len(y) and latest.index[0] == prices.index[-1]


def test_cleaning_fixes_common_problems(prices):
    messy = prices.reset_index()
    messy.columns = [c.title() for c in messy.columns]
    messy = pd.concat([messy, messy.iloc[[5]]]).sample(frac=1, random_state=0)
    messy.loc[messy.index[3], "Close"] = np.nan
    clean = data.clean_prices(messy)
    assert clean.index.is_monotonic_increasing and clean.index.is_unique
    assert clean.notna().all().all()


def test_bad_data_gives_clear_errors(prices):
    with pytest.raises(data.DataError, match="Missing columns"):
        data.clean_prices(prices.drop(columns="volume"))
    with pytest.raises(data.DataError, match="usable trading days"):
        data.clean_prices(prices.head(50))


def test_yahoo_shape_and_unfinished_day(prices, monkeypatch):
    """Uses a stand-in for Yahoo, so the test runs offline."""
    raw = prices.rename(columns=str.title).assign(Dividends=0.0)
    raw.index = raw.index.tz_localize("Asia/Kolkata")
    day = raw.index[-1]
    assert len(data.drop_unfinished_day(raw, day + pd.Timedelta(hours=11))) == len(raw) - 1
    assert len(data.drop_unfinished_day(raw, day + pd.Timedelta(hours=18))) == len(raw)

    class FakeTicker:
        def __init__(self, symbol): ...
        def history(self, **kwargs): return raw

    monkeypatch.setattr("yfinance.Ticker", FakeTicker)
    assert data.load_yahoo("tcs.ns").index.tz is None


def test_backtest_acts_after_the_prediction():
    index = pd.bdate_range("2024-01-01", periods=5)
    prices = pd.DataFrame({"close": [100, 110, 121, 60.5, 60.5]}, index=index, dtype=float)
    test = pd.DataFrame({"predicted": [1, 1, 0, 0]}, index=index[:4])
    curve = run_backtest(prices, test, horizon=1, cost=0)
    assert curve["strategy"].iloc[-1] == pytest.approx(1.21)
    assert curve["buy_and_hold"].iloc[-1] == pytest.approx(0.605)


def test_full_pipeline(prices):
    result = train_and_evaluate(prices, horizon=1)
    assert 0 <= result.latest_probability <= 1
    assert result.confusion.sum() == len(result.test)
    # A very high score on daily prices would mean that future data has leaked in.
    assert 0.35 < result.metrics["accuracy"] < 0.70


def test_trend_target_and_baseline(prices):
    """The trend label and its baseline must match the 50-day average rule."""
    close = prices["close"]
    target = build_target(prices, 5, "trend")
    assert target.iloc[300] == float(close.iloc[305] > close.iloc[256:306].mean())
    result = train_and_evaluate(prices, horizon=5, kind="trend")
    today = (close > close.rolling(50).mean()).astype(int).reindex(result.test.index)
    assert result.metrics["baseline"] == pytest.approx((today == result.test["actual"]).mean())
    levels = accuracy_by_confidence(result.test)
    assert levels["days"].is_monotonic_decreasing and levels["days"].iloc[0] == len(result.test)


def test_wilson_interval_contains_accuracy():
    low, high = wilson_interval(0.55, 100)
    assert low < 0.55 < high


@pytest.fixture(scope="module")
def market():
    rows = []
    for number, name in enumerate("ABCDEF"):
        rng = np.random.default_rng(number)
        close = 100 * np.exp(np.cumsum(rng.normal(0, 0.005 * (number + 1), 260)))
        rows.append(pd.DataFrame({"date": pd.bdate_range("2020-01-01", periods=260), "high": close * 1.01,
                                  "low": close * 0.99, "close": close, "Name": name}))
    return pd.concat(rows, ignore_index=True)


def test_risk_features_never_use_future_prices(market):
    changed, cutoff = market.copy(), market["date"].unique()[200]
    later = changed["date"] >= cutoff
    changed.loc[later, ["high", "low", "close"]] *= np.random.default_rng(1).uniform(0.5, 2, (later.sum(), 1))
    before, after = risk.add_features(market), risk.add_features(changed)
    pd.testing.assert_frame_equal(before[before["date"] < cutoff], after[after["date"] < cutoff])


def test_risk_target_uses_the_next_20_days(market):
    ordered = market.sort_values(["Name", "date"]).reset_index(drop=True)
    target = risk.add_target(market)
    assert target[ordered["Name"] == "A"].dropna().mean() < 0.1  # calmest stock
    assert target[ordered["Name"] == "F"].dropna().mean() > 0.9  # wildest stock
    assert target[ordered["Name"] == "A"].tail(risk.HORIZON).isna().all()
