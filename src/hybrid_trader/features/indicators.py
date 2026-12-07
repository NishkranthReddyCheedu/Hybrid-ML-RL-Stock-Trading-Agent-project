"""Causal technical features: the value at row t uses only bars <= t.

``tests/test_features.py`` enforces this by perturbing future prices and checking
that past feature values do not change.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from hybrid_trader.config import FeatureConfig


def rsi(close: pd.Series, window: int) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    rs = gain / loss.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(100.0).where(gain.notna())


def compute_features(prices: pd.DataFrame, cfg: FeatureConfig) -> pd.DataFrame:
    """Return a feature frame aligned with ``prices``; warm-up rows are NaN."""
    close, open_ = prices["close"], prices["open"]
    log_close = np.log(close)
    ret1 = log_close.diff()
    f: dict[str, pd.Series] = {}

    for w in cfg.return_windows:
        f[f"ret_{w}"] = log_close.diff(w)
    f[f"vol_{cfg.vol_window}"] = ret1.rolling(cfg.vol_window).std()
    f[f"rsi_{cfg.rsi_window}"] = rsi(close, cfg.rsi_window) / 100 - 0.5

    sma_fast = close.rolling(cfg.sma_fast).mean()
    sma_slow = close.rolling(cfg.sma_slow).mean()
    f["px_sma_fast"] = close / sma_fast - 1
    f["px_sma_slow"] = close / sma_slow - 1
    f["sma_fast_slow"] = sma_fast / sma_slow - 1

    ema12 = close.ewm(span=12, adjust=False, min_periods=12).mean()
    ema26 = close.ewm(span=26, adjust=False, min_periods=26).mean()
    macd = ema12 - ema26
    f["macd_hist"] = (macd - macd.ewm(span=9, adjust=False, min_periods=9).mean()) / close

    mid = close.rolling(cfg.bb_window).mean()
    sd = close.rolling(cfg.bb_window).std()
    f["bb_pctb"] = (close - (mid - 2 * sd)) / (4 * sd) - 0.5

    log_vol = np.log1p(prices["volume"])
    vol_sd = log_vol.rolling(cfg.volume_window).std().replace(0, np.nan)
    f["volume_z"] = (log_vol - log_vol.rolling(cfg.volume_window).mean()) / vol_sd
    f["range"] = (prices["high"] - prices["low"]) / close
    f["gap"] = np.log(open_ / close.shift(1))

    return pd.DataFrame(f, index=prices.index)


def make_labels(close: pd.Series, horizon: int) -> pd.Series:
    """Binary target: 1 if close[t+horizon] > close[t]. Uses the FUTURE by design.

    Only ever used as a training target. The last ``horizon`` rows are NaN.
    """
    fwd = close.shift(-horizon) / close - 1
    return (fwd > 0).astype("float64").where(fwd.notna())
