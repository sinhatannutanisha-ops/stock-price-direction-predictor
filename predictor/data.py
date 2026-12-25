"""Load and clean daily OHLCV price data from Yahoo Finance, a CSV file or the samples."""
from pathlib import Path

import pandas as pd

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "data" / "sample"
COLUMNS = ["open", "high", "low", "close", "volume"]
MIN_ROWS = 400


class DataError(ValueError):
    """Raised when price data is missing or unusable. The message is safe to show users."""


def clean_prices(raw: pd.DataFrame) -> pd.DataFrame:
    """Return a date-indexed OHLCV frame: sorted, de-duplicated, without invalid rows."""
    df = raw.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df.dropna(subset=["date"]).set_index("date")
    if not isinstance(df.index, pd.DatetimeIndex):
        raise DataError("The data needs a 'date' column.")
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise DataError(f"Missing columns: {', '.join(missing)}.")

    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df.index = df.index.normalize()
    df.index.name = "date"

    df = df[COLUMNS].apply(pd.to_numeric, errors="coerce").sort_index()
    df = df[~df.index.duplicated(keep="last")]
    # Only fill from the past. Back-filling would leak future prices into earlier rows.
    df = df.ffill(limit=3).dropna()
    df = df[(df[["open", "high", "low", "close"]] > 0).all(axis=1)]
    if len(df) < MIN_ROWS:
        raise DataError(
            f"Only {len(df)} usable trading days found; at least {MIN_ROWS} are needed. "
            "Try a longer period."
        )
    return df


def drop_unfinished_day(raw: pd.DataFrame, now: pd.Timestamp | None = None) -> pd.DataFrame:
    """Drop today's bar while the market may still be open, because its close is not final."""
    if raw.empty or raw.index.tz is None:
        return raw
    now = now or pd.Timestamp.now(tz=raw.index.tz)
    if raw.index[-1].date() == now.date() and now.hour < 17:
        return raw.iloc[:-1]
    return raw


def load_yahoo(ticker: str, period: str = "5y") -> pd.DataFrame:
    """Download daily prices, adjusted for splits and dividends."""
    import yfinance as yf

    ticker = ticker.strip().upper()
    if not ticker:
        raise DataError("Enter a ticker symbol.")
    try:
        raw = yf.Ticker(ticker).history(period=period, auto_adjust=True)
    except Exception as exc:
        raise DataError(f"Could not download {ticker} from Yahoo Finance: {exc}") from exc
    if raw is None or raw.empty:
        raise DataError(
            f"Yahoo Finance returned no data for '{ticker}'. Check the symbol "
            "(NSE stocks end in .NS, for example TCS.NS) and your internet connection."
        )
    return clean_prices(drop_unfinished_day(raw))


def list_samples() -> list[str]:
    return sorted(p.stem for p in SAMPLE_DIR.glob("*.csv"))


def load_sample(name: str) -> pd.DataFrame:
    if name not in list_samples():
        raise DataError(f"Unknown sample '{name}'.")
    return clean_prices(pd.read_csv(SAMPLE_DIR / f"{name}.csv"))


def load_csv(file) -> pd.DataFrame:
    try:
        raw = pd.read_csv(file)
    except Exception as exc:
        raise DataError(f"Could not read that CSV file: {exc}") from exc
    return clean_prices(raw)
