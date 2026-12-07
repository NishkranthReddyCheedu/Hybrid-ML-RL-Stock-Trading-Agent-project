"""Concrete signal models. Add a new one by subclassing ``SignalModel`` and registering it."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from hybrid_trader.config import SignalConfig
from hybrid_trader.models.base import SignalModel


class SMACrossoverModel(SignalModel):
    """The original notebook's rule: long when SMA-fast > SMA-slow. Nothing is learned."""

    name = "sma"

    def fit(self, X: pd.DataFrame, y: pd.Series) -> SMACrossoverModel:
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return (X["sma_fast_slow"].to_numpy() > 0).astype("float64")


class SklearnSignalModel(SignalModel):
    """Wraps any sklearn-style binary classifier with ``predict_proba``."""

    def __init__(self, name: str, estimator: Any) -> None:
        self.name = name
        self.estimator = estimator
        self._constant: float | None = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> SklearnSignalModel:
        y_arr = y.to_numpy().astype(int)
        if len(np.unique(y_arr)) < 2:  # degenerate fold: predict the base rate
            self._constant = float(y_arr.mean()) if len(y_arr) else 0.5
            return self
        self._constant = None
        self.estimator.fit(X.to_numpy(), y_arr)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self._constant is not None:
            return np.full(len(X), self._constant)
        return self.estimator.predict_proba(X.to_numpy())[:, 1]


def build_signal_model(cfg: SignalConfig, seed: int) -> SignalModel:
    p: dict[str, Any] = dict(cfg.params)
    if cfg.model == "sma":
        return SMACrossoverModel()
    if cfg.model == "logistic":
        lr = LogisticRegression(C=p.get("C", 0.1), max_iter=1000)
        return SklearnSignalModel("logistic", make_pipeline(StandardScaler(), lr))
    if cfg.model == "gbm":
        allowed = {
            "max_depth",
            "learning_rate",
            "max_iter",
            "min_samples_leaf",
            "l2_regularization",
        }
        kwargs = {k: v for k, v in p.items() if k in allowed}
        return SklearnSignalModel(
            "gbm", HistGradientBoostingClassifier(random_state=seed, **kwargs)
        )
    if cfg.model == "xgboost":
        try:
            from xgboost import XGBClassifier
        except ImportError as exc:  # pragma: no cover
            raise ImportError("install the extra: uv sync --extra xgboost") from exc
        kwargs = {"n_estimators": p.pop("max_iter", 200), **p}
        return SklearnSignalModel("xgboost", XGBClassifier(random_state=seed, **kwargs))
    raise ValueError(f"unknown signal model {cfg.model!r}")
