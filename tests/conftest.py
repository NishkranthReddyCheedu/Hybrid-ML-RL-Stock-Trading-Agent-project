from __future__ import annotations

from pathlib import Path

import pytest

from hybrid_trader.config import Config, load_config
from hybrid_trader.data import make_synthetic_prices

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def smoke_cfg(tmp_path: Path) -> Config:
    return load_config(
        ROOT / "configs" / "smoke.yaml",
        [
            f"paths.data_dir={tmp_path / 'data'}",
            f"paths.artifacts_dir={tmp_path / 'artifacts'}",
            f"risk.kill_switch_file={tmp_path / 'KILL_SWITCH'}",
        ],
    )


@pytest.fixture
def prices():
    return make_synthetic_prices(n_days=600, seed=7)
