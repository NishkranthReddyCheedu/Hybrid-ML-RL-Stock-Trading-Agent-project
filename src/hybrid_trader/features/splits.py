"""Chronological train / validation / test splits. Never shuffled.

Purging: a label at row t looks ``horizon`` bars ahead, so the last ``horizon`` training
rows have labels that overlap the validation period; they are dropped from ML fitting.
Embargo: an extra gap of ``embargo_days`` rows after each boundary.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from hybrid_trader.config import SplitConfig


@dataclass(frozen=True)
class Splits:
    """Integer row positions (half-open ranges) into the feature frame."""

    train: tuple[int, int]
    val: tuple[int, int]
    test: tuple[int, int]
    purge: int

    def rows(self, name: str) -> np.ndarray:
        lo, hi = getattr(self, name)
        return np.arange(lo, hi)

    def ml_rows(self, name: str) -> np.ndarray:
        """Rows usable for fitting / scoring the ML model (tail purged)."""
        lo, hi = getattr(self, name)
        return np.arange(lo, max(lo, hi - self.purge))


def make_splits(index: pd.DatetimeIndex, cfg: SplitConfig, horizon: int) -> Splits:
    n = len(index)
    if cfg.train_end is not None and cfg.val_end is not None:
        train_hi = int(index.searchsorted(pd.Timestamp(cfg.train_end), side="right"))
        val_hi = int(index.searchsorted(pd.Timestamp(cfg.val_end), side="right"))
    else:
        train_hi = int(n * cfg.train_frac)
        val_hi = int(n * (cfg.train_frac + cfg.val_frac))
    gap = cfg.embargo_days
    val_lo, test_lo = train_hi + gap, val_hi + gap
    if not (0 < train_hi <= val_lo < val_hi <= test_lo < n):
        raise ValueError(
            f"bad split for {n} rows: train<{train_hi}, val {val_lo}-{val_hi}, test {test_lo}-{n}"
        )
    return Splits((0, train_hi), (val_lo, val_hi), (test_lo, n), purge=horizon)


def expanding_folds(
    rows: np.ndarray, n_folds: int, purge: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Walk-forward folds over ``rows``: fit on everything before a block, predict the block.

    The first block has no history and is skipped (callers fill it with a neutral value).
    """
    blocks = np.array_split(rows, n_folds)
    folds = []
    for k in range(1, n_folds):
        fit = np.concatenate(blocks[:k])
        fit = fit[: max(0, len(fit) - purge)]
        if len(fit) and len(blocks[k]):
            folds.append((fit, blocks[k]))
    return folds
