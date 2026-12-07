"""Gymnasium single-asset trading environment.

Timing (no look-ahead): at row t the agent sees features/signal computed from bars <= t,
chooses a target exposure, the order fills at the OPEN of bar t+1 (with slippage and fees),
and the portfolio is marked at the CLOSE of bar t+1 to compute the reward.

Reward (default): scaled one-step log return of equity, so the episode's summed reward equals
the scaled log of total return (minus optional penalties). Optional: differential Sharpe ratio.
"""

from __future__ import annotations

from typing import Any, ClassVar

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

from hybrid_trader.config import EnvConfig
from hybrid_trader.envs.portfolio import CostModel, Portfolio


def build_observation(
    features_row: np.ndarray, signal: float, weight: float, drawdown: float
) -> np.ndarray:
    """Observation = scaled features + [centred signal, current exposure, drawdown (<= 0)].

    Shared by the env and the paper-trading loop so both see identical inputs.
    """
    extra = np.array([2.0 * signal - 1.0, weight, drawdown], dtype=np.float32)
    return np.concatenate([np.asarray(features_row, dtype=np.float32), extra])


class TradingEnv(gym.Env[np.ndarray, np.int64]):
    metadata: ClassVar[dict[str, Any]] = {"render_modes": []}

    def __init__(
        self,
        features: np.ndarray,
        signal: np.ndarray,
        open_: np.ndarray,
        close: np.ndarray,
        dates: pd.DatetimeIndex,
        cfg: EnvConfig,
        start: int = 0,
        end: int | None = None,
        random_start: bool = False,
    ) -> None:
        super().__init__()
        n = len(close)
        if not (len(features) == len(signal) == len(open_) == n == len(dates)):
            raise ValueError("features, signal, open, close and dates must have equal length")
        if not (np.isfinite(features).all() and np.isfinite(signal).all()):
            raise ValueError("features and signal must be finite")
        self.features = features.astype(np.float32)
        self.signal = signal.astype(np.float32)
        self.open = open_.astype(np.float64)
        self.close = close.astype(np.float64)
        self.dates = dates
        self.cfg = cfg
        self.start = start
        self.end = n if end is None else end
        if self.end - self.start < 3:
            raise ValueError("need at least 3 rows in the episode range")
        self.random_start = random_start
        self.levels = np.asarray(cfg.position_levels, dtype=np.float64)
        self.costs = CostModel(cfg.cost_bps, cfg.slippage_bps)

        self.action_space = spaces.Discrete(len(self.levels))
        n_obs = self.features.shape[1] + 3
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(n_obs,), dtype=np.float32)

        self.portfolio = Portfolio(cfg.initial_cash)
        self.t = self.t_stop = start
        self.peak = self.prev_equity = cfg.initial_cash
        self._dsr_a = self._dsr_b = 0.0

    # ------------------------------------------------------------------ helpers
    def _obs(self) -> np.ndarray:
        price = self.close[self.t]
        return build_observation(
            self.features[self.t],
            float(self.signal[self.t]),
            self.portfolio.weight(price),
            self.portfolio.equity(price) / self.peak - 1.0,
        )

    def _info(self, fill_fee: float = 0.0, turnover: float = 0.0) -> dict[str, Any]:
        price = self.close[self.t]
        return {
            "date": self.dates[self.t],
            "price": price,
            "equity": self.portfolio.equity(price),
            "weight": self.portfolio.weight(price),
            "fee": fill_fee,
            "turnover": turnover,
        }

    def _dsr(self, ret: float) -> float:
        """Differential Sharpe ratio (Moody & Saffell, 2001)."""
        eta, a, b = self.cfg.dsr_eta, self._dsr_a, self._dsr_b
        da, db = ret - a, ret * ret - b
        denom = (b - a * a) ** 1.5
        d = (b * da - 0.5 * a * db) / denom if denom > 1e-12 else 0.0
        self._dsr_a, self._dsr_b = a + eta * da, b + eta * db
        return float(d)

    # ------------------------------------------------------------------ gym API
    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        last_decision = self.end - 1  # the final row is only used to mark the last trade
        length = self.cfg.episode_length
        if self.random_start and length and last_decision - self.start > length:
            self.t = int(self.np_random.integers(self.start, last_decision - length + 1))
            self.t_stop = self.t + length
        else:
            self.t, self.t_stop = self.start, last_decision
        self.portfolio = Portfolio(self.cfg.initial_cash)
        self.peak = self.prev_equity = self.cfg.initial_cash
        self._dsr_a = self._dsr_b = 0.0
        return self._obs(), self._info()

    def step(self, action: Any) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if not self.action_space.contains(int(action)):
            raise ValueError(f"invalid action {action!r}")
        target = float(self.levels[int(action)])
        w_before = self.portfolio.weight(self.open[self.t + 1])
        fill = self.portfolio.rebalance(target, self.open[self.t + 1], self.costs)
        turnover = abs(self.portfolio.weight(self.open[self.t + 1]) - w_before)

        self.t += 1
        equity = self.portfolio.equity(self.close[self.t])
        prev_dd = 1.0 - self.prev_equity / self.peak
        self.peak = max(self.peak, equity)
        dd = 1.0 - equity / self.peak

        if equity <= 0:
            reward, terminated = -10.0, True
        else:
            if self.cfg.reward == "log_return":
                reward = float(np.log(equity / self.prev_equity))
            else:
                reward = self._dsr(equity / self.prev_equity - 1.0)
            reward -= self.cfg.turnover_penalty * turnover
            reward -= self.cfg.drawdown_penalty * max(0.0, dd - prev_dd)
            reward *= self.cfg.reward_scale
            terminated = bool(dd >= self.cfg.stop_drawdown)
        self.prev_equity = equity
        truncated = bool(self.t >= self.t_stop and not terminated)
        return self._obs(), reward, terminated, truncated, self._info(fill.fee, turnover)
