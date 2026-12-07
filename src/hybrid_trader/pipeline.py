"""Glue: prices -> features -> splits -> signal model -> RL environments.

Leakage rules enforced here:
* the feature scaler and the final signal model are fitted on TRAIN rows only;
* labels whose horizon crosses a split boundary are purged before fitting;
* RL-training signals are out-of-fold (walk-forward) predictions, so the agent does not learn
  to trust an over-fitted in-sample signal that will be weaker on unseen data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score

from hybrid_trader.config import Config
from hybrid_trader.data import load_prices
from hybrid_trader.envs import TradingEnv
from hybrid_trader.features import (
    FeatureScaler,
    FeatureTable,
    Splits,
    build_feature_table,
    expanding_folds,
    make_splits,
)
from hybrid_trader.models import SignalModel, SMACrossoverModel, build_signal_model
from hybrid_trader.utils.logging import get_logger

log = get_logger(__name__)
SPLITS = ("train", "val", "test")


@dataclass
class Fitted:
    """Everything learned from training data that inference needs."""

    scaler: FeatureScaler
    signal_model: SignalModel

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, directory / "fitted.joblib")

    @staticmethod
    def load(directory: Path) -> Fitted:
        obj = joblib.load(directory / "fitted.joblib")  # trusted, self-written file only
        if not isinstance(obj, Fitted):
            raise TypeError("fitted.joblib has unexpected contents")
        return obj


@dataclass
class Prepared:
    table: FeatureTable
    splits: Splits
    fitted: Fitted
    scaled: pd.DataFrame
    signal: np.ndarray
    ml_metrics: dict[str, dict[str, float]] = field(default_factory=dict)

    def make_env(self, cfg: Config, split: str, random_start: bool = False) -> TradingEnv:
        lo, hi = getattr(self.splits, split)
        return TradingEnv(
            features=self.scaled.to_numpy(),
            signal=self.signal,
            open_=self.table.prices["open"].to_numpy(),
            close=self.table.prices["close"].to_numpy(),
            dates=pd.DatetimeIndex(self.table.prices.index),
            cfg=cfg.env,
            start=lo,
            end=hi,
            random_start=random_start,
        )


def classification_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    out = {"n": float(len(y)), "base_rate": float(np.mean(y)) if len(y) else float("nan")}
    if len(y) == 0:
        return out
    p = np.clip(p, 1e-6, 1 - 1e-6)
    out["accuracy"] = float(accuracy_score(y, p > 0.5))
    out["brier"] = float(brier_score_loss(y, p))
    if len(np.unique(y)) == 2:
        out["auc"] = float(roc_auc_score(y, p))
        out["log_loss"] = float(log_loss(y, p))
    return out


def _oof_train_signal(cfg: Config, table: FeatureTable, splits: Splits, signal: np.ndarray) -> None:
    X, y = table.features, table.labels
    folds = expanding_folds(splits.rows("train"), cfg.split.oof_folds, purge=splits.purge)
    for fit_rows, pred_rows in folds:
        fit_rows = fit_rows[y.iloc[fit_rows].notna().to_numpy()]
        model = build_signal_model(cfg.signal, cfg.seed).fit(X.iloc[fit_rows], y.iloc[fit_rows])
        signal[pred_rows] = model.predict_proba(X.iloc[pred_rows])


def prepare(
    cfg: Config, fitted: Fitted | None = None, prices: pd.DataFrame | None = None
) -> Prepared:
    """Build features, splits and signals. Fit scaler + signal model unless ``fitted`` is given."""
    prices = load_prices(cfg) if prices is None else prices
    table = build_feature_table(prices, cfg.features, cfg.signal.horizon)
    splits = make_splits(pd.DatetimeIndex(table.features.index), cfg.split, cfg.signal.horizon)
    X, y = table.features, table.labels
    train_lo, train_hi = splits.train
    signal = np.full(len(X), 0.5)

    if fitted is None:
        scaler = FeatureScaler().fit(X.iloc[train_lo:train_hi])
        fit_rows = splits.ml_rows("train")
        fit_rows = fit_rows[y.iloc[fit_rows].notna().to_numpy()]
        model = build_signal_model(cfg.signal, cfg.seed).fit(X.iloc[fit_rows], y.iloc[fit_rows])
        fitted = Fitted(scaler, model)
        if isinstance(model, SMACrossoverModel):  # a fixed rule has no in-sample bias
            signal[:] = model.predict_proba(X)
        else:
            _oof_train_signal(cfg, table, splits, signal)
            signal[train_hi:] = model.predict_proba(X.iloc[train_hi:])
    else:
        signal[:] = fitted.signal_model.predict_proba(X)

    metrics: dict[str, dict[str, Any]] = {}
    for name in SPLITS:
        rows = splits.ml_rows(name)
        rows = rows[y.iloc[rows].notna().to_numpy()]
        metrics[name] = classification_metrics(y.iloc[rows].to_numpy(), signal[rows])
    metrics["train"]["note"] = (
        "out-of-fold" if not isinstance(fitted.signal_model, SMACrossoverModel) else "rule"
    )  # type: ignore[assignment]

    scaled = fitted.scaler.transform(X)
    log.info(
        "prepared %d rows (%s → %s); train/val/test = %d/%d/%d",
        len(X),
        X.index[0].date(),
        X.index[-1].date(),
        *(len(splits.rows(s)) for s in SPLITS),
    )
    return Prepared(table, splits, fitted, scaled, signal, metrics)
