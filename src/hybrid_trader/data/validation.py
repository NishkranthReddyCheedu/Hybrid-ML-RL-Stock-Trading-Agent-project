"""Sanity checks on OHLCV data. Fail loudly rather than train on garbage."""

from __future__ import annotations

import pandas as pd

REQUIRED_COLUMNS = ("open", "high", "low", "close", "volume")


class DataValidationError(ValueError):
    """Raised when price data is missing, malformed or implausible."""


def validate_prices(df: pd.DataFrame, min_rows: int = 50) -> pd.DataFrame:
    """Return ``df`` unchanged if it is usable, otherwise raise ``DataValidationError``."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DataValidationError(f"missing columns: {missing}")
    if not isinstance(df.index, pd.DatetimeIndex):
        raise DataValidationError("index must be a DatetimeIndex")
    if len(df) < min_rows:
        raise DataValidationError(f"only {len(df)} rows, need at least {min_rows}")
    if not df.index.is_monotonic_increasing:
        raise DataValidationError("index is not sorted ascending")
    if df.index.has_duplicates:
        raise DataValidationError("index has duplicate timestamps")
    prices = df[["open", "high", "low", "close"]]
    if prices.isna().any().any():
        raise DataValidationError(f"{int(prices.isna().sum().sum())} missing price values")
    if (prices <= 0).any().any():
        raise DataValidationError("non-positive prices found")
    if (df["high"] < df["low"]).any():
        raise DataValidationError("high < low on some bars")
    return df
