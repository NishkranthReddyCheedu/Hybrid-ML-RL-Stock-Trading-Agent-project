from pathlib import Path

import pytest
from pydantic import ValidationError

from hybrid_trader.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def test_default_config_loads():
    cfg = load_config(ROOT / "configs" / "default.yaml")
    assert cfg.data.ticker == "SPY"
    assert cfg.split.train_end is not None


def test_extends_and_overrides():
    cfg = load_config(
        ROOT / "configs" / "smoke.yaml", ["agent.total_timesteps=999", "env.cost_bps=1.5"]
    )
    assert cfg.data.source == "synthetic"  # from smoke.yaml
    assert cfg.features.sma_slow == 200  # inherited from default.yaml
    assert cfg.agent.total_timesteps == 999
    assert cfg.env.cost_bps == 1.5


def test_unknown_keys_are_rejected():
    with pytest.raises(ValidationError):
        load_config(None, ["agent.totl_timesteps=5"])


def test_invalid_values_are_rejected():
    with pytest.raises(ValidationError):
        load_config(None, ["env.position_levels=[0, 2]"])
    with pytest.raises(ValidationError):
        load_config(None, ["data.start=2020-01-01", "data.end=2019-01-01"])


def test_end_today_resolves_to_current_date():
    from datetime import date

    cfg = load_config(ROOT / "configs" / "live.yaml")
    assert cfg.data.source == "yfinance"
    assert cfg.data.end == date.today()
