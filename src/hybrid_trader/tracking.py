"""Per-run directories with the resolved config, environment info and metrics.

Optional MLflow mirroring when ``tracking.mlflow: true`` (install the ``tracking`` extra).
"""

from __future__ import annotations

import json
import platform
import subprocess
from datetime import datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import yaml

from hybrid_trader.config import Config
from hybrid_trader.utils.logging import get_logger

log = get_logger(__name__)
_PACKAGES = (
    "numpy",
    "pandas",
    "scikit-learn",
    "gymnasium",
    "stable-baselines3",
    "torch",
    "yfinance",
)


def _flatten(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out |= _flatten(v, key + ".")
        else:
            out[key] = v
    return out


def _git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


class RunTracker:
    def __init__(self, cfg: Config, run_dir: Path | None = None) -> None:
        self.cfg = cfg
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.dir = run_dir or cfg.paths.artifacts_dir / "runs" / f"{stamp}_{cfg.name}"
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "config.yaml").write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False))
        env = {
            "python": platform.python_version(),
            "git_commit": _git_commit(),
            "packages": {p: _version(p) for p in _PACKAGES},
        }
        (self.dir / "environment.json").write_text(json.dumps(env, indent=2))
        self._mlflow = None
        if cfg.tracking.mlflow:
            import mlflow

            mlflow.set_experiment(cfg.tracking.experiment)
            mlflow.start_run(run_name=self.dir.name)
            mlflow.log_params({k: str(v)[:250] for k, v in _flatten(cfg.to_dict()).items()})
            self._mlflow = mlflow

    def log_json(self, name: str, data: dict[str, Any]) -> None:
        (self.dir / f"{name}.json").write_text(json.dumps(data, indent=2, default=float))
        if self._mlflow:
            numeric = {
                f"{name}.{k}": float(v)
                for k, v in _flatten(data).items()
                if isinstance(v, int | float) and v == v  # skip NaN
            }
            self._mlflow.log_metrics(numeric)

    def finish(self) -> None:
        latest = self.cfg.paths.artifacts_dir / "runs" / "LATEST"
        latest.write_text(str(self.dir))
        if self._mlflow:
            self._mlflow.log_artifacts(str(self.dir))
            self._mlflow.end_run()
        log.info("run saved to %s", self.dir)


def _version(pkg: str) -> str | None:
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return None


def latest_run(artifacts_dir: Path) -> Path:
    pointer = artifacts_dir / "runs" / "LATEST"
    if not pointer.exists():
        raise FileNotFoundError("no training run found; run `hybrid-trader train` first")
    return Path(pointer.read_text().strip())
