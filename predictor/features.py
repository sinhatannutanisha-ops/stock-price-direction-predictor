"""Turn prices into model inputs. Every feature on day t uses only data up to day t."""
import numpy as np
import pandas as pd

FEATURE_LABELS = {
    "return_1d": "1-day return",
    "return_5d": "5-day return",
    "return_10d": "10-day return",
    "return_20d": "20-day return",
    "price_vs_sma10": "Price vs 10-day average",
    "price_vs_sma50": "Price vs 50-day average",
    "sma10_vs_sma50": "10-day vs 50-day average",
    "rsi_14": "RSI (14)",
    "macd_hist": "MACD histogram",
    "bollinger_position": "Bollinger band position",
    "volatility_10d": "10-day volatility",
    "volatility_ratio": "Short vs long volatility",
    "range_pct": "Day's high-low range",
    "close_position": "Close within day's range",
    "volume_ratio": "Volume vs 20-day average",
}
FEATURES = list(FEATURE_LABELS)


def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """Relative Strength Index with Wilder smoothing (0 to 100)."""
    change = close.diff()
    gain = change.clip(lower=0).ewm(alpha=1 / window, min_periods=window).mean()
    loss = (-change.clip(upper=0)).ewm(alpha=1 / window, min_periods=window).mean()
    total = gain + loss
    return (100 * gain / total.where(total > 0)).where(total.isna() | (total > 0), 50.0)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    close, high, low, volume = df["close"], df["high"], df["low"], df["volume"]
    returns = close.pct_change()
    sma10, sma50 = close.rolling(10).mean(), close.rolling(50).mean()
    sma20, std20 = close.rolling(20).mean(), close.rolling(20).std()
    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    signal = macd.ewm(span=9, adjust=False).mean()
    day_range = high - low

    out = pd.DataFrame(index=df.index)
    for days in (1, 5, 10, 20):
        out[f"return_{days}d"] = close.pct_change(days)
    out["price_vs_sma10"] = close / sma10 - 1
    out["price_vs_sma50"] = close / sma50 - 1
    out["sma10_vs_sma50"] = sma10 / sma50 - 1
    out["rsi_14"] = rsi(close)
    out["macd_hist"] = (macd - signal) / close
    out["bollinger_position"] = (close - sma20) / (2 * std20)
    out["volatility_10d"] = returns.rolling(10).std()
    out["volatility_ratio"] = returns.rolling(10).std() / returns.rolling(50).std()
    out["range_pct"] = day_range / close
    # A day with no price range, or a stretch with no volume, is treated as neutral.
    out["close_position"] = ((close - low) / day_range.where(day_range > 0)).fillna(0.5)
    average_volume = volume.rolling(20).mean()
    out["volume_ratio"] = (volume / average_volume.where(average_volume > 0)).where(
        average_volume.isna() | (average_volume > 0), 1.0
    )
    return out[FEATURES].replace([np.inf, -np.inf], np.nan)


def build_target(df: pd.DataFrame, horizon: int, kind: str = "direction") -> pd.Series:
    """Label each day by what happens `horizon` trading days later. Unknown days are NaN.

    direction: 1 if the future close is above today's close.
    trend: 1 if the future close is above its own 50-day average on that future day.
    """
    future = df["close"].shift(-horizon)
    level = df["close"] if kind == "direction" else df["close"].rolling(50).mean().shift(-horizon)
    return (future > level).astype(float).where(future.notna()).rename("target")


def build_dataset(
    df: pd.DataFrame, horizon: int, kind: str = "direction"
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Return X and y for days with a known outcome, plus the most recent feature row."""
    features = build_features(df).dropna()
    target = build_target(df, horizon, kind).reindex(features.index)
    known = target.notna()
    return features[known], target[known].astype(int), features.iloc[[-1]]
