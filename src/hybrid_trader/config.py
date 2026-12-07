"""Typed, validated configuration loaded from YAML.

Every tunable number in the project lives here (with defaults) or in ``configs/*.yaml``.
A YAML file may ``extends:`` another file; values are deep-merged, child wins.
Command-line overrides use dotted keys: ``--set agent.total_timesteps=5000``.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PathsConfig(_Strict):
    data_dir: Path = Path("data")
    artifacts_dir: Path = Path("artifacts")


class SyntheticConfig(_Strict):
    n_days: int = Field(2500, ge=300)
    start: date = date(2010, 1, 1)
    mu: float = 0.0003
    sigma: float = Field(0.012, gt=0)
    start_price: float = Field(100.0, gt=0)


class DataConfig(_Strict):
    source: Literal["yfinance", "synthetic", "csv"] = "yfinance"
    ticker: str = "SPY"
    start: date = date(2010, 1, 1)
    end: date = date(2024, 12, 31)
    interval: Literal["1d"] = "1d"
    csv_path: Path | None = None
    min_rows: int = Field(300, ge=50)
    synthetic: SyntheticConfig = SyntheticConfig()

    @field_validator("end", mode="before")
    @classmethod
    def _resolve_today(cls, v: Any) -> Any:
        # `end: today` -> latest available data (the cache is keyed by date, so it refreshes daily)
        return date.today() if isinstance(v, str) and v.strip().lower() == "today" else v

    @model_validator(mode="after")
    def _check(self) -> DataConfig:
        if self.end <= self.start:
            raise ValueError("data.end must be after data.start")
        if self.source == "csv" and self.csv_path is None:
            raise ValueError("data.csv_path is required when data.source == 'csv'")
        return self


class FeatureConfig(_Strict):
    return_windows: list[int] = [1, 5, 20]
    vol_window: int = 20
    rsi_window: int = 14
    sma_fast: int = 50
    sma_slow: int = 200
    bb_window: int = 20
    volume_window: int = 20


class SplitConfig(_Strict):
    """Chronological split. Dates win over fractions when given."""

    train_end: date | None = None
    val_end: date | None = None
    train_frac: float = Field(0.6, gt=0, lt=1)
    val_frac: float = Field(0.2, gt=0, lt=1)
    embargo_days: int = Field(5, ge=0)
    oof_folds: int = Field(5, ge=2, description="Expanding folds for out-of-fold train signals")

    @model_validator(mode="after")
    def _check(self) -> SplitConfig:
        if (self.train_end is None) != (self.val_end is None):
            raise ValueError("set both split.train_end and split.val_end, or neither")
        if self.train_end and self.val_end and self.val_end <= self.train_end:
            raise ValueError("split.val_end must be after split.train_end")
        if self.train_frac + self.val_frac >= 1:
            raise ValueError("train_frac + val_frac must leave room for a test set")
        return self


class SignalConfig(_Strict):
    model: Literal["sma", "logistic", "gbm", "xgboost"] = "gbm"
    horizon: int = Field(5, ge=1, description="Label: sign of the forward return over N bars")
    params: dict[str, Any] = {}


class EnvConfig(_Strict):
    initial_cash: float = Field(10_000.0, gt=0)
    cost_bps: float = Field(5.0, ge=0, description="Commission + fees per traded notional")
    slippage_bps: float = Field(2.0, ge=0)
    position_levels: list[float] = [0.0, 0.5, 1.0]
    reward: Literal["log_return", "differential_sharpe"] = "log_return"
    reward_scale: float = 100.0
    turnover_penalty: float = Field(0.0, ge=0)
    drawdown_penalty: float = Field(0.0, ge=0)
    dsr_eta: float = Field(0.01, gt=0, lt=1)
    episode_length: int | None = Field(252, ge=20, description="None = full split per episode")
    stop_drawdown: float = Field(0.5, gt=0, le=1, description="End episode below this drawdown")

    @model_validator(mode="after")
    def _check(self) -> EnvConfig:
        if not self.position_levels or any(not -1 <= w <= 1 for w in self.position_levels):
            raise ValueError("position_levels must be non-empty and within [-1, 1]")
        return self


class AgentConfig(_Strict):
    algos: list[Literal["ppo", "a2c", "dqn"]] = ["ppo"]
    policy: str = "MlpPolicy"
    total_timesteps: int = Field(100_000, ge=64)
    learning_rate: float = 3e-4
    gamma: float = Field(0.99, gt=0, le=1)
    net_arch: list[int] = [64, 64]
    n_steps: int = 1024
    batch_size: int = 64
    ent_coef: float = 0.01
    eval_freq: int = Field(5_000, ge=1)
    algo_kwargs: dict[str, dict[str, Any]] = {}


class TrackingConfig(_Strict):
    mlflow: bool = False
    experiment: str = "hybrid-trader"


class RiskConfig(_Strict):
    """Guardrails for the paper-trading loop. See docs/PRODUCTION_READINESS.md."""

    max_position_fraction: float = Field(1.0, gt=0, le=1)
    max_order_notional: float = Field(10_000.0, gt=0)
    max_orders_per_day: int = Field(2, ge=1)
    max_daily_loss_fraction: float = Field(0.03, gt=0, le=1)
    max_drawdown_halt: float = Field(0.20, gt=0, le=1)
    max_price_move_fraction: float = Field(0.15, gt=0, description="Reject on suspicious prices")
    max_data_staleness_days: int = Field(5, ge=1)
    kill_switch_file: Path = Path("artifacts/KILL_SWITCH")


class Config(_Strict):
    name: str = "default"
    seed: int = 42
    paths: PathsConfig = PathsConfig()
    data: DataConfig = DataConfig()
    features: FeatureConfig = FeatureConfig()
    split: SplitConfig = SplitConfig()
    signal: SignalConfig = SignalConfig()
    env: EnvConfig = EnvConfig()
    agent: AgentConfig = AgentConfig()
    tracking: TrackingConfig = TrackingConfig()
    risk: RiskConfig = RiskConfig()

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open() as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    parent = raw.pop("extends", None)
    if parent:
        raw = _deep_merge(_read_yaml((path.parent / parent).resolve()), raw)
    return raw


def _apply_override(tree: dict[str, Any], dotted: str) -> None:
    if "=" not in dotted:
        raise ValueError(f"override must look like key.sub=value, got {dotted!r}")
    key, raw_value = dotted.split("=", 1)
    value = yaml.safe_load(raw_value)  # "5000" -> int, "[1,2]" -> list, "null" -> None
    node = tree
    *parents, leaf = key.strip().split(".")
    for part in parents:
        node = node.setdefault(part, {})
    node[leaf] = value


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> Config:
    """Load a YAML config (or defaults when ``path`` is None) and apply dotted overrides."""
    tree: dict[str, Any] = _read_yaml(Path(path)) if path else {}
    for item in overrides or []:
        _apply_override(tree, item)
    return Config.model_validate(tree)
