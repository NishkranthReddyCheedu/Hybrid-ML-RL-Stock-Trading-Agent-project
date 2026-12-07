"""Stable-Baselines3 training with validation-based checkpoint selection."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from stable_baselines3 import A2C, DQN, PPO
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from hybrid_trader.config import AgentConfig
from hybrid_trader.envs import TradingEnv
from hybrid_trader.utils.logging import get_logger

log = get_logger(__name__)

ALGOS: dict[str, type[BaseAlgorithm]] = {"ppo": PPO, "a2c": A2C, "dqn": DQN}


def _algo_kwargs(algo: str, cfg: AgentConfig) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "learning_rate": cfg.learning_rate,
        "gamma": cfg.gamma,
        "policy_kwargs": {"net_arch": list(cfg.net_arch)},
    }
    if algo == "ppo":
        kwargs |= {"n_steps": cfg.n_steps, "batch_size": cfg.batch_size, "ent_coef": cfg.ent_coef}
    elif algo == "a2c":
        kwargs |= {"ent_coef": cfg.ent_coef}
    elif algo == "dqn":
        kwargs |= {
            "batch_size": cfg.batch_size,
            "learning_starts": min(1000, cfg.total_timesteps // 4),
        }
    return kwargs | cfg.algo_kwargs.get(algo, {})


def train_agent(
    algo: str,
    make_train_env: Callable[[], TradingEnv],
    make_val_env: Callable[[], TradingEnv],
    cfg: AgentConfig,
    seed: int,
    out_dir: Path,
) -> Path:
    """Train one algorithm; keep the checkpoint with the best validation return.

    Returns the path of the selected model (best on validation, else final).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    train_env = DummyVecEnv([lambda: Monitor(make_train_env())])
    train_env.seed(seed)
    eval_cb = EvalCallback(
        Monitor(make_val_env()),
        best_model_save_path=str(out_dir),
        log_path=str(out_dir),
        eval_freq=cfg.eval_freq,
        n_eval_episodes=1,  # the validation episode is deterministic (full period)
        deterministic=True,
        verbose=0,
    )
    model = ALGOS[algo](
        cfg.policy, train_env, seed=seed, device="cpu", verbose=0, **_algo_kwargs(algo, cfg)
    )
    log.info("training %s for %d timesteps", algo.upper(), cfg.total_timesteps)
    model.learn(total_timesteps=cfg.total_timesteps, callback=eval_cb, progress_bar=False)
    model.save(out_dir / "final_model")
    best = out_dir / "best_model.zip"
    chosen = best if best.exists() else out_dir / "final_model.zip"
    log.info("%s: selected %s (best val reward %.3f)", algo, chosen.name, eval_cb.best_mean_reward)
    return chosen
