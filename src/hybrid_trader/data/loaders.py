"""Load daily OHLCV from yfinance (cached to CSV), a local CSV, or the synthetic generator."""

from __future__ import annotations

import time
from datetime import timedelta
from pathlib import Path

import pandas as pd

from hybrid_trader.config import Config
from hybrid_trader.data.synthetic import make_synthetic_prices
from hybrid_trader.data.validation import REQUIRED_COLUMNS, DataValidationError, validate_prices
from hybrid_trader.utils.logging import get_logger

log = get_logger(__name__)


def _normalise(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):  # yfinance returns (field, ticker) columns
        df = df.droplevel(-1, axis=1) if df.columns.nlevels > 1 else df
    df = df.rename(columns=lambda c: str(c).strip().lower().replace(" ", "_"))
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df.index.name = "date"
    return df[list(REQUIRED_COLUMNS)].astype("float64").sort_index()


def _download_yfinance(cfg: Config, retries: int = 3) -> pd.DataFrame:
    import yfinance as yf

    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            raw = yf.download(
                cfg.data.ticker,
                start=cfg.data.start.isoformat(),
                # yfinance's `end` is exclusive
                end=(cfg.data.end + timedelta(days=1)).isoformat(),
                interval=cfg.data.interval,
                auto_adjust=True,  # split/dividend-adjusted OHLC
                progress=False,
                threads=False,
            )
            if raw is None or raw.empty:
                raise DataValidationError(f"yfinance returned no rows for {cfg.data.ticker}")
            return _normalise(raw)
        except Exception as exc:  # network errors, rate limits, empty frames
            last_error = exc
            log.warning("yfinance attempt %d/%d failed: %s", attempt, retries, exc)
            time.sleep(2**attempt)
    raise RuntimeError(f"could not download {cfg.data.ticker} from yfinance") from last_error


def cache_path(cfg: Config) -> Path:
    d = cfg.data
    name = f"{d.ticker}_{d.interval}_{d.start.isoformat()}_{d.end.isoformat()}.csv"
    return cfg.paths.data_dir / "raw" / name


def load_prices(cfg: Config, refresh: bool = False) -> pd.DataFrame:
    """Return validated OHLCV indexed by date, using the on-disk cache when possible."""
    source = cfg.data.source
    if source == "synthetic":
        s = cfg.data.synthetic
        df = make_synthetic_prices(s.n_days, cfg.seed, s.start, s.mu, s.sigma, s.start_price)
    elif source == "csv":
        assert cfg.data.csv_path is not None
        df = _normalise(pd.read_csv(cfg.data.csv_path, index_col=0, parse_dates=True))
    else:
        path = cache_path(cfg)
        if path.exists() and not refresh:
            log.info("loading cached prices from %s", path)
            df = pd.read_csv(path, index_col="date", parse_dates=True)
        else:
            log.info("downloading %s from yfinance", cfg.data.ticker)
            df = _download_yfinance(cfg)
            path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(path)
            log.info("cached %d rows to %s", len(df), path)
    return validate_prices(df, min_rows=cfg.data.min_rows)
