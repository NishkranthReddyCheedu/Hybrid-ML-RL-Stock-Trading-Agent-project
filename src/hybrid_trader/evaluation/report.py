"""Comparison tables and charts for a set of backtests."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from hybrid_trader.evaluation.metrics import compute_metrics

PCT_COLS = ("total_return", "cagr", "ann_volatility", "max_drawdown", "win_rate", "exposure")


def metrics_table(backtests: dict[str, pd.DataFrame]) -> pd.DataFrame:
    return pd.DataFrame({name: compute_metrics(bt) for name, bt in backtests.items()}).T


def to_markdown(table: pd.DataFrame) -> str:
    cols = [
        "total_return",
        "cagr",
        "sharpe",
        "sortino",
        "max_drawdown",
        "psr",
        "win_rate",
        "exposure",
        "turnover_annual",
        "fees_paid",
    ]
    header = "| strategy | " + " | ".join(cols) + " |"
    lines = [header, "|" + "---|" * (len(cols) + 1)]
    for name, row in table[cols].iterrows():
        cells = [f"{row[c]:.1%}" if c in PCT_COLS else f"{row[c]:.2f}" for c in cols]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def save_report(backtests: dict[str, pd.DataFrame], out_dir: Path, title: str) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    table = metrics_table(backtests)
    table.to_csv(out_dir / "metrics.csv")
    equity = pd.DataFrame({k: v["equity"] for k, v in backtests.items()})
    equity.to_csv(out_dir / "equity.csv")
    weights = pd.DataFrame({k: v["weight"] for k, v in backtests.items()})
    weights.to_csv(out_dir / "weights.csv")
    (out_dir / "metrics.md").write_text(f"## {title}\n\n{to_markdown(table)}\n")

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True, height_ratios=[3, 1])
    (equity / equity.iloc[0]).plot(ax=axes[0], lw=1.2)
    axes[0].set_ylabel("growth of 1")
    axes[0].set_title(title)
    axes[0].grid(alpha=0.3)
    drawdown = 1 - equity / equity.cummax()
    (-drawdown).plot(ax=axes[1], lw=0.8, legend=False)
    axes[1].set_ylabel("drawdown")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "equity.png", dpi=120)
    plt.close(fig)
    return table
