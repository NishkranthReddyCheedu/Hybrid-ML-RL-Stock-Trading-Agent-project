"""Command-line entry point: ``hybrid-trader <command> [--config FILE] [--set key=value ...]``.

Commands
  download     fetch and cache prices
  features     build the feature table (data/processed/)
  train-ml     fit and score the signal model only
  train        fit signal model + RL agent(s); select by validation Sharpe
  backtest     score a trained run against baselines on a split (default: test)
  run          train, then backtest on validation and test (one-command reproduction)
  paper-trade  one simulated paper-trading step on the latest bar (never live)
  export-app   copy a run's test report into app/data/ for the dashboard
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from hybrid_trader.config import Config, load_config
from hybrid_trader.utils import get_logger, seed_everything, setup_logging

log = get_logger("hybrid_trader")
DISCLAIMER = (
    "Simulated results on historical data. Not financial advice; not indicative of future returns."
)


def _instrument(cfg: Config) -> str:
    return "synthetic random walk" if cfg.data.source == "synthetic" else cfg.data.ticker


def _load_run_config(run_dir: Path, overrides: list[str]) -> Config:
    return load_config(run_dir / "config.yaml", overrides)


def cmd_download(cfg: Config, args: argparse.Namespace) -> None:
    from hybrid_trader.data import load_prices

    df = load_prices(cfg, refresh=args.refresh)
    log.info(
        "%s: %d rows %s → %s", cfg.data.ticker, len(df), df.index[0].date(), df.index[-1].date()
    )


def cmd_features(cfg: Config, args: argparse.Namespace) -> None:
    from hybrid_trader.data import load_prices
    from hybrid_trader.features import build_feature_table

    table = build_feature_table(load_prices(cfg), cfg.features, cfg.signal.horizon)
    out = cfg.paths.data_dir / "processed" / f"{cfg.data.ticker}_features.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.features.assign(label=table.labels).to_csv(out)
    log.info("wrote %d rows x %d features to %s", *table.features.shape, out)


def cmd_train_ml(cfg: Config, args: argparse.Namespace) -> None:
    from hybrid_trader.pipeline import prepare

    prep = prepare(cfg)
    print(json.dumps(prep.ml_metrics, indent=2, default=float))


def train(cfg: Config) -> Path:
    from hybrid_trader.agents.policies import sb3_policy
    from hybrid_trader.agents.sb3 import train_agent
    from hybrid_trader.backtest import run_backtest
    from hybrid_trader.evaluation import compute_metrics
    from hybrid_trader.pipeline import prepare
    from hybrid_trader.tracking import RunTracker

    seed_everything(cfg.seed)
    tracker = RunTracker(cfg)
    prep = prepare(cfg)
    prep.fitted.save(tracker.dir)
    tracker.log_json("ml_metrics", prep.ml_metrics)

    candidates: dict[str, dict[str, float]] = {}
    for algo in cfg.agent.algos:
        seed_everything(cfg.seed)
        path = train_agent(
            algo,
            lambda: prep.make_env(cfg, "train", random_start=True),
            lambda: prep.make_env(cfg, "val"),
            cfg.agent,
            cfg.seed,
            tracker.dir / algo,
        )
        bt = run_backtest(prep.make_env(cfg, "val"), sb3_policy(path, algo))
        candidates[algo] = {"path": str(path), **compute_metrics(bt)}  # type: ignore[dict-item]
        log.info("%s validation Sharpe %.2f", algo, candidates[algo]["sharpe"])

    best = max(candidates, key=lambda a: candidates[a]["sharpe"])
    shutil.copy(candidates[best]["path"], tracker.dir / "agent.zip")  # type: ignore[arg-type]
    tracker.log_json(
        "run", {"algo": best, "selection": "validation sharpe", "candidates": candidates}
    )
    tracker.finish()
    return tracker.dir


def backtest(cfg: Config, run_dir: Path, split: str) -> None:
    from hybrid_trader.agents import baseline_policies, sb3_policy
    from hybrid_trader.backtest import run_backtest
    from hybrid_trader.evaluation import save_report, to_markdown
    from hybrid_trader.pipeline import Fitted, prepare

    seed_everything(cfg.seed)
    algo = json.loads((run_dir / "run.json").read_text())["algo"]
    prep = prepare(cfg, fitted=Fitted.load(run_dir))
    policies = {f"hybrid_{algo}": sb3_policy(run_dir / "agent.zip", algo)}
    policies |= baseline_policies(cfg.env.position_levels, cfg.seed)
    backtests = {
        name: run_backtest(prep.make_env(cfg, split), pol) for name, pol in policies.items()
    }
    lo, hi = getattr(prep.splits, split)
    dates = prep.table.prices.index
    title = f"{_instrument(cfg)} · {split} {dates[lo].date()} → {dates[hi - 1].date()}"
    table = save_report(backtests, run_dir / f"backtest_{split}", title)
    print(f"\n{title}  (costs {cfg.env.cost_bps} bps + slippage {cfg.env.slippage_bps} bps)\n")
    print(to_markdown(table))
    print(f"\n{DISCLAIMER}\nReport: {run_dir / f'backtest_{split}'}\n")


def cmd_train(cfg: Config, args: argparse.Namespace) -> None:
    print(f"Run saved to {train(cfg)}")


def _resolve_run(cfg: Config, args: argparse.Namespace) -> tuple[Config, Path]:
    from hybrid_trader.tracking import latest_run

    run_dir = Path(args.run) if args.run else latest_run(cfg.paths.artifacts_dir)
    return _load_run_config(run_dir, args.set), run_dir


def cmd_backtest(cfg: Config, args: argparse.Namespace) -> None:
    run_cfg, run_dir = _resolve_run(cfg, args)
    backtest(run_cfg, run_dir, args.split)


def cmd_run(cfg: Config, args: argparse.Namespace) -> None:
    run_dir = train(cfg)
    for split in ("val", "test"):
        backtest(cfg, run_dir, split)


def cmd_paper_trade(cfg: Config, args: argparse.Namespace) -> None:
    from datetime import date

    from hybrid_trader.trading.paper import run_paper_step

    run_cfg, run_dir = _resolve_run(cfg, args)
    if run_cfg.data.source == "yfinance":  # extend data to today; cache keyed by end date
        run_cfg = run_cfg.model_copy(
            update={"data": run_cfg.data.model_copy(update={"end": date.today()})}
        )
    algo = json.loads((run_dir / "run.json").read_text())["algo"]
    state_dir = Path(args.state_dir) if args.state_dir else run_dir / "paper"
    result = run_paper_step(run_cfg, run_dir, algo, state_dir)
    print(json.dumps(result.__dict__, default=str, indent=2))


def cmd_export_app(cfg: Config, args: argparse.Namespace) -> None:
    run_cfg, run_dir = _resolve_run(cfg, args)
    src = run_dir / "backtest_test"
    if not src.exists():
        sys.exit(f"{src} not found: run `hybrid-trader backtest --run {run_dir}` first")
    dst = Path(args.out)
    dst.mkdir(parents=True, exist_ok=True)
    for name in ("metrics.csv", "equity.csv", "weights.csv"):
        shutil.copy(src / name, dst / name)
    meta = {
        "run": run_dir.name,
        "ticker": _instrument(run_cfg),
        "data_source": run_cfg.data.source,
        "signal_model": run_cfg.signal.model,
        "algo": json.loads((run_dir / "run.json").read_text())["algo"],
        "cost_bps": run_cfg.env.cost_bps,
        "slippage_bps": run_cfg.env.slippage_bps,
        "split": {"train_end": str(run_cfg.split.train_end), "val_end": str(run_cfg.split.val_end)},
        "ml_metrics": json.loads((run_dir / "ml_metrics.json").read_text()),
    }
    (dst / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"exported {run_dir.name} to {dst}")


COMMANDS = {
    "download": cmd_download,
    "features": cmd_features,
    "train-ml": cmd_train_ml,
    "train": cmd_train,
    "backtest": cmd_backtest,
    "run": cmd_run,
    "paper-trade": cmd_paper_trade,
    "export-app": cmd_export_app,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hybrid-trader",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", "-c", default="configs/default.yaml")
    common.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a config value, e.g. --set agent.total_timesteps=5000",
    )
    common.add_argument("--log-level", default="INFO")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in COMMANDS:
        p = sub.add_parser(name, parents=[common])
        if name == "download":
            p.add_argument("--refresh", action="store_true", help="ignore the cache")
        if name in {"backtest", "paper-trade", "export-app"}:
            p.add_argument("--run", help="run directory (default: latest)")
        if name == "backtest":
            p.add_argument("--split", choices=["train", "val", "test"], default="test")
        if name == "paper-trade":
            p.add_argument("--state-dir", help="paper account directory (default: <run>/paper)")
        if name == "export-app":
            p.add_argument("--out", default="app/data")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level)
    cfg = load_config(args.config, args.set)
    COMMANDS[args.command](cfg, args)


if __name__ == "__main__":
    main()
