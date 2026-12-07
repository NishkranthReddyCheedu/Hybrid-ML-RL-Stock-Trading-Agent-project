"""Common interface for signal models (rules or learned classifiers).

A signal model maps the causal feature table to P(next-``horizon`` return > 0).
The RL agent receives this probability in its observation, which is the hybrid link.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


class SignalModel(ABC):
    name: str = "base"

    @abstractmethod
    def fit(self, X: pd.DataFrame, y: pd.Series) -> SignalModel:
        """Fit on training rows only."""

    @abstractmethod
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return P(up) for each row, shape (n,), values in [0, 1]."""

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path) -> SignalModel:
        # joblib/pickle executes code on load: only load files this project wrote.
        model = joblib.load(path)
        if not isinstance(model, SignalModel):
            raise TypeError(f"{path} does not contain a SignalModel")
        return model
