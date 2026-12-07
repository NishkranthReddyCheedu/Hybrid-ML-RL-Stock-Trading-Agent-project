"""Run any policy through the environment. The env is the single source of truth for
execution timing, costs and accounting, so RL agents and baselines are scored identically."""

from __future__ import annotations

import pandas as pd

from hybrid_trader.agents.policies import Policy
from hybrid_trader.envs import TradingEnv


def run_backtest(env: TradingEnv, policy: Policy) -> pd.DataFrame:
    """Play one full deterministic episode. Returns one row per bar (first row = start state)."""
    obs, info = env.reset(seed=0)
    rows = [{**info, "action": None, "reward": 0.0}]
    done = False
    while not done:
        action = policy(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        rows.append({**info, "action": action, "reward": reward})
        done = terminated or truncated
    return pd.DataFrame(rows).set_index("date")
