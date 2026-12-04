"""Seeded synthetic OHLCV (geometric Brownian motion) for tests and offline runs.

A random walk has no exploitable structure, so anything "learned" on it is noise.
Use it to test plumbing, never to judge a strategy.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd


def make_synthetic_prices(
    n_days: int,
    seed: int,
    start: date = date(2010, 1, 1),
    mu: float = 0.0003,
    sigma: float = 0.012,
    start_price: float = 100.0,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    index = pd.bdate_range(start=start, periods=n_days, name="date")
    log_ret = rng.normal(mu - 0.5 * sigma**2, sigma, size=n_days)
    close = start_price * np.exp(np.cumsum(log_ret))
    prev_close = np.concatenate([[start_price], close[:-1]])
    gap = rng.normal(0.0, sigma / 4, size=n_days)
    open_ = prev_close * np.exp(gap)
    wiggle = np.abs(rng.normal(0.0, sigma / 2, size=n_days))
    high = np.maximum(open_, close) * np.exp(wiggle)
    low = np.minimum(open_, close) * np.exp(-wiggle)
    volume = rng.lognormal(mean=15, sigma=0.3, size=n_days).round()
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=index
    )
