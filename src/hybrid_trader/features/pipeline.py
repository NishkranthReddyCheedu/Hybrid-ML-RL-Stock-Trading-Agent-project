"""Turn prices into a model-ready feature table, and scale it without leakage."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from hybrid_trader.config import FeatureConfig
from hybrid_trader.features.indicators import compute_features, make_labels


@dataclass
class FeatureTable:
    prices: pd.DataFrame  # OHLCV aligned with features
    features: pd.DataFrame  # raw (unscaled) causal features, no NaN
    labels: pd.Series  # NaN where the future is unknown (tail)


def build_feature_table(prices: pd.DataFrame, cfg: FeatureConfig, horizon: int) -> FeatureTable:
    feats = compute_features(prices, cfg)
    feats = feats.replace([np.inf, -np.inf], np.nan)
    valid = feats.notna().all(axis=1)
    first = int(np.argmax(valid.to_numpy())) if valid.any() else len(feats)
    feats = feats.iloc[first:]
    if feats.isna().any().any():  # gaps after warm-up are a data problem, not warm-up
        feats = feats.ffill()
    prices = prices.loc[feats.index]
    labels = make_labels(prices["close"], horizon)
    return FeatureTable(prices=prices, features=feats, labels=labels)


class FeatureScaler:
    """StandardScaler that must be fitted on training rows only, with clipping of outliers."""

    def __init__(self, clip: float = 5.0) -> None:
        self.clip = clip
        self._scaler = StandardScaler()
        self.columns: list[str] = []

    def fit(self, train_features: pd.DataFrame) -> FeatureScaler:
        self.columns = list(train_features.columns)
        self._scaler.fit(train_features.to_numpy())
        return self

    def transform(self, features: pd.DataFrame) -> pd.DataFrame:
        if list(features.columns) != self.columns:
            raise ValueError("feature columns differ from those the scaler was fitted on")
        z = np.clip(self._scaler.transform(features.to_numpy()), -self.clip, self.clip)
        return pd.DataFrame(z, index=features.index, columns=self.columns)
