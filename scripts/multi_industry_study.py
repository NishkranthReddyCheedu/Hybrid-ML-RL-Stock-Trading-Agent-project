"""Robustness study: run the full hybrid pipeline on one large stock per GICS sector, several seeds.

Usage:
    python scripts/multi_industry_study.py                    # run all (resumes), then summarise
    python scripts/multi_industry_study.py --summarise-only   # just rebuild the report
    python scripts/multi_industry_study.py --tickers AAPL JPM --seeds 42 1 --jobs 2

Every run is `hybrid-trader run -c configs/live.yaml` with the ticker and seed overridden, so the
training/validation/test periods, costs and agent settings are exactly the live config's.
Outputs go to artifacts/study/ (runs/, results.csv, summary.md).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "study"
END: str | None = None  # --end YYYY-MM-DD freezes the data instead of `today`

# One liquid, long-history large cap per GICS sector, plus the broad market.
UNIVERSE = {
    "SPY": "Broad market (S&P 500 ETF)",
    "AAPL": "Information Technology",
    "JPM": "Financials",
    "XOM": "Energy",
    "JNJ": "Health Care",
    "AMZN": "Consumer Discretionary",
    "PG": "Consumer Staples",
    "CAT": "Industrials",
    "NEE": "Utilities",
    "LIN": "Materials",
    "GOOGL": "Communication Services",
    "AMT": "Real Estate",
}
SEEDS = [42, 1, 2]
BASELINES = ["buy_and_hold", "signal_only", "random", "cash"]


def run_name(ticker: str, seed: int) -> str:
    return f"study_{ticker}_s{seed}"


def find_run(ticker: str, seed: int) -> Path | None:
    hits = sorted((OUT / "runs").glob(f"*_{run_name(ticker, seed)}"))
    done = [h for h in hits if (h / "backtest_test" / "metrics.csv").exists()]
    return done[-1] if done else None


def cli(*args: str) -> list[str]:
    return [sys.executable, "-m", "hybrid_trader.cli", *args]


def common_sets(ticker: str) -> list[str]:
    return [
        "-c",
        "configs/live.yaml",
        "--set",
        f"data.ticker={ticker}",
        "--set",
        f"paths.artifacts_dir={OUT}",
        *(["--set", f"data.end={END}"] if END else []),
    ]


def run_one(ticker: str, seed: int) -> str:
    if find_run(ticker, seed):
        return f"{ticker} s{seed}: cached"
    log = OUT / "logs" / f"{run_name(ticker, seed)}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ | {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    cmd = cli(
        "run",
        *common_sets(ticker),
        "--set",
        f"seed={seed}",
        "--set",
        f"name={run_name(ticker, seed)}",
    )
    with log.open("w") as fh:
        code = subprocess.run(
            cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, env=env
        ).returncode
    return f"{ticker} s{seed}: {'ok' if code == 0 else f'FAILED (see {log})'}"


def exposure_matched(bt_dir: Path, agent_col: str, exposure: float) -> dict[str, float]:
    """Hold a FIXED fraction of the stock (the agent's average exposure), rebalanced daily, rest
    in cash. Same average risk budget as the agent but no timing, so it isolates timing skill.
    Rebalancing costs are ignored (they are tiny for a fixed weight), which flatters it slightly.
    """
    eq = pd.read_csv(bt_dir / "equity.csv", index_col=0, parse_dates=True)
    eq = eq[eq[agent_col].notna()]  # same dates as the agent (its episode can stop early)
    rets = exposure * eq["buy_and_hold"].pct_change().dropna()
    equity = (1 + rets).cumprod()
    return {
        "total_return": float(equity.iloc[-1] - 1),
        "sharpe": float(rets.mean() / rets.std(ddof=1) * np.sqrt(252)),
        "max_drawdown": float((1 - equity / equity.cummax().clip(lower=1.0)).max()),
        "exposure": exposure,
    }


def collect() -> pd.DataFrame:
    rows = []
    for ticker in UNIVERSE:
        for seed in SEEDS:
            rd = find_run(ticker, seed)
            if rd is None:
                continue
            ml = json.loads((rd / "ml_metrics.json").read_text())
            algo = json.loads((rd / "run.json").read_text())["algo"]
            for split in ("val", "test"):
                m = pd.read_csv(rd / f"backtest_{split}" / "metrics.csv", index_col=0)
                for strat, r in m.iterrows():
                    rows.append(
                        {
                            "ticker": ticker,
                            "sector": UNIVERSE[ticker],
                            "seed": seed,
                            "split": split,
                            "strategy": "agent" if strat == f"hybrid_{algo}" else strat,
                            **r.to_dict(),
                            "signal_auc": ml[split]["auc"],
                            "signal_acc": ml[split]["accuracy"],
                            "base_rate": ml[split]["base_rate"],
                        }
                    )
                if split == "test":
                    rows.append(
                        {
                            "ticker": ticker,
                            "sector": UNIVERSE[ticker],
                            "seed": seed,
                            "split": split,
                            "strategy": "exposure_matched",
                            **exposure_matched(
                                rd / "backtest_test",
                                f"hybrid_{algo}",
                                float(m.loc[f"hybrid_{algo}", "exposure"]),
                            ),
                        }
                    )
    return pd.DataFrame(rows)


def sign_test_p(wins: int, n: int) -> float:
    """Two-sided exact binomial test of wins vs 50 %."""
    if n == 0:
        return float("nan")
    k = min(wins, n - wins)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * p)


def bootstrap_ci(x: np.ndarray, n_boot: int = 10_000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def pct(x: float) -> str:
    return f"{x * 100:.1f} %"


def summarise(df: pd.DataFrame) -> str:
    test = df[df.split == "test"]
    piv = test.pivot_table(
        index=["ticker", "seed"],
        columns="strategy",
        values=["total_return", "sharpe", "max_drawdown"],
    )
    # average the seeds per ticker (one observation per stock for the cross-sectional tests)
    agent_t = test[test.strategy == "agent"].groupby("ticker", sort=False)
    per_ticker = pd.DataFrame(
        {
            "sector": agent_t.sector.first(),
            "signal AUC": agent_t.signal_auc.mean(),
            "agent return": agent_t.total_return.mean(),
            "agent return (seed min-max)": agent_t.total_return.agg(
                lambda s: f"{pct(s.min())} - {pct(s.max())}"
            ),
            "B&H return": test[test.strategy == "buy_and_hold"]
            .groupby("ticker")
            .total_return.mean(),
            "agent Sharpe": agent_t.sharpe.mean(),
            "B&H Sharpe": test[test.strategy == "buy_and_hold"].groupby("ticker").sharpe.mean(),
            "signal-only Sharpe": test[test.strategy == "signal_only"]
            .groupby("ticker")
            .sharpe.mean(),
            "agent MaxDD": agent_t.max_drawdown.mean(),
            "B&H MaxDD": test[test.strategy == "buy_and_hold"]
            .groupby("ticker")
            .max_drawdown.mean(),
            "agent exposure": agent_t.exposure.mean(),
        }
    ).reindex(list(UNIVERSE))
    per_ticker = per_ticker.dropna(subset=["agent return"])

    lines = [
        "## Per stock (test period, mean of seeds)",
        "",
        "| Ticker | Sector | Signal AUC | Agent return (seed range) | B&H return | Agent Sharpe "
        "| B&H Sharpe | Signal-only Sharpe | Agent MaxDD | B&H MaxDD | Agent exposure |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for t, r in per_ticker.iterrows():
        lines.append(
            f"| {t} | {r['sector']} | {r['signal AUC']:.3f} | {pct(r['agent return'])} "
            f"({r['agent return (seed min-max)']}) | {pct(r['B&H return'])} "
            f"| {r['agent Sharpe']:.2f} "
            f"| {r['B&H Sharpe']:.2f} | {r['signal-only Sharpe']:.2f} | {pct(r['agent MaxDD'])} "
            f"| {pct(r['B&H MaxDD'])} | {pct(r['agent exposure'])} |"
        )

    lines += [
        "",
        "## Head-to-head (test period)",
        "",
        "Run level = every (stock, seed) pair. Stock level = seeds averaged first, so each stock "
        "counts once; the p-value is a two-sided sign test and the CI is a bootstrap over stocks.",
        "",
        "| Agent vs | Metric | Agent better (runs) | Agent better (stocks) | p (stocks) "
        "| Mean difference per stock [95 % CI] |",
        "|---|---|---|---|---|---|",
    ]
    for base in ("buy_and_hold", "exposure_matched", "signal_only", "random"):
        for metric, higher_better in (
            ("sharpe", True),
            ("total_return", True),
            ("max_drawdown", False),
        ):
            a, b = piv[(metric, "agent")], piv[(metric, base)]
            diff = (a - b) if higher_better else (b - a)
            run_wins = int((diff > 0).sum())
            stock_diff = diff.groupby(level="ticker").mean()
            wins, n = int((stock_diff > 0).sum()), len(stock_diff)
            lo, hi = bootstrap_ci(stock_diff.to_numpy())
            fmt = (
                (lambda v: f"{v:+.2f}") if metric == "sharpe" else (lambda v: f"{v * 100:+.1f} pp")
            )
            label = {
                "sharpe": "Sharpe",
                "total_return": "Total return",
                "max_drawdown": "Max drawdown (smaller)",
            }[metric]
            lines.append(
                f"| {base} | {label} | {run_wins}/{len(diff)} | {wins}/{n} "
                f"| {sign_test_p(wins, n):.3f} | {fmt(stock_diff.mean())} "
                f"[{fmt(lo)}, {fmt(hi)}] |"
            )

    sig = test[test.strategy == "agent"].groupby("ticker").first()
    val = df[(df.split == "val") & (df.strategy == "agent")]
    val_bh = df[(df.split == "val") & (df.strategy == "buy_and_hold")]
    lines += [
        "",
        "## Signal quality and overfitting check",
        "",
        f"- Mean test AUC of the signal model across stocks: **{sig.signal_auc.mean():.3f}** "
        f"(range {sig.signal_auc.min():.3f}-{sig.signal_auc.max():.3f}; 0.5 = coin flip).",
        f"- Stocks with test AUC > 0.55: {int((sig.signal_auc > 0.55).sum())}/{len(sig)}.",
        f"- Mean agent Sharpe: validation **{val.sharpe.mean():.2f}** "
        f"(B&H {val_bh.sharpe.mean():.2f}) "
        f"vs test **{test[test.strategy == 'agent'].sharpe.mean():.2f}** "
        f"(B&H {test[test.strategy == 'buy_and_hold'].sharpe.mean():.2f}). The checkpoint is "
        "picked on validation, so validation is optimistic by construction.",
    ]
    corr = per_ticker[["signal AUC"]].join(
        (per_ticker["agent Sharpe"] - per_ticker["B&H Sharpe"]).rename("excess")
    )
    lines.append(
        f"- Correlation between signal AUC and agent-minus-B&H Sharpe across stocks: "
        f"{corr.corr().iloc[0, 1]:+.2f}."
    )
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--tickers", nargs="+", default=list(UNIVERSE))
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2)))
    p.add_argument("--summarise-only", action="store_true")
    p.add_argument("--end", help="freeze the last data date (YYYY-MM-DD); default: today")
    args = p.parse_args()
    global END
    END = args.end

    if not args.summarise_only:
        for t in args.tickers:  # download sequentially to avoid cache races and rate limits
            subprocess.run(cli("download", *common_sets(t)), cwd=ROOT, check=True)
        jobs = [(t, s) for t in args.tickers for s in args.seeds]
        with ThreadPoolExecutor(args.jobs) as pool:
            for msg in pool.map(lambda ts: run_one(*ts), jobs):
                print(msg, flush=True)

    results = collect()
    OUT.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUT / "results.csv", index=False)
    report = summarise(results)
    (OUT / "summary.md").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
