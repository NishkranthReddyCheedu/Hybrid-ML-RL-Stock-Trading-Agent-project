"""Policies share one interface: ``policy(obs) -> action index``.

Baselines are what every RL result must beat on the same test data and costs:
buy-and-hold, flat (cash), random, and signal-only (the ML model without RL).
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

Policy = Callable[[np.ndarray], int]

# Index of the centred signal in the observation, counted from the end (see TradingEnv._obs).
SIGNAL_OBS_INDEX = -3


def buy_and_hold(levels: list[float]) -> Policy:
    best = int(np.argmax(levels))
    return lambda obs: best


def flat(levels: list[float]) -> Policy:
    zero = int(np.argmin(np.abs(levels)))
    return lambda obs: zero


def random_policy(levels: list[float], seed: int) -> Policy:
    rng = np.random.default_rng(seed)
    return lambda obs: int(rng.integers(len(levels)))


def signal_only(levels: list[float], threshold: float = 0.0) -> Policy:
    """Fully invested when P(up) > 0.5 + threshold/2, otherwise the lowest exposure level."""
    hi, lo = int(np.argmax(levels)), int(np.argmin(levels))
    return lambda obs: hi if obs[SIGNAL_OBS_INDEX] > threshold else lo


def sb3_policy(model_path: Path, algo: str) -> Policy:
    from hybrid_trader.agents.sb3 import ALGOS

    model = ALGOS[algo].load(model_path, device="cpu")
    return lambda obs: int(model.predict(obs, deterministic=True)[0])


def baseline_policies(levels: list[float], seed: int) -> dict[str, Policy]:
    return {
        "buy_and_hold": buy_and_hold(levels),
        "cash": flat(levels),
        "random": random_policy(levels, seed),
        "signal_only": signal_only(levels),
    }
