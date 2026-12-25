"""Simulate acting on the predictions during the test period."""
import numpy as np
import pandas as pd


def run_backtest(prices: pd.DataFrame, test: pd.DataFrame, horizon: int,
                 cost: float = 0.001) -> pd.DataFrame:
    """Hold the stock after an 'up' prediction and cash after a 'down' prediction.

    A new decision is made every `horizon` days, so holding periods never overlap. A
    prediction made at one close earns returns only from the next day. `cost` is the
    fraction paid each time the position changes.
    """
    daily = prices["close"].pct_change()
    start = prices.index.get_loc(test.index[0])
    window = prices.index[start : start + len(test) + horizon]
    decisions = test["predicted"].iloc[::horizon]
    position = decisions.reindex(window).ffill().shift(1).fillna(0)
    returns = daily.reindex(window).fillna(0)
    returns.iloc[0] = 0
    trades = position.diff().abs().fillna(0)
    strategy = position * returns - trades * cost
    return pd.DataFrame({
        "strategy": (1 + strategy).cumprod(),
        "buy_and_hold": (1 + returns).cumprod(),
        "position": position, "trade": trades,
    })


def summarise(curve: pd.Series) -> dict:
    returns = curve.pct_change().dropna()
    std = returns.std()
    return {
        "total_return": float(curve.iloc[-1] - 1),
        "max_drawdown": float((curve / curve.cummax() - 1).min()),
        "sharpe": float(np.sqrt(252) * returns.mean() / std) if std > 0 else 0.0,
    }
