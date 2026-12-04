"""Performance metrics from an equity curve. Daily bars, zero risk-free rate."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

PERIODS_PER_YEAR = 252


def max_drawdown(equity: pd.Series) -> float:
    """Largest peak-to-trough fall, as a positive fraction."""
    return float((1 - equity / equity.cummax()).max())


def probabilistic_sharpe_ratio(returns: pd.Series, benchmark_sr: float = 0.0) -> float:
    """P(true Sharpe > benchmark) given sample length, skew and kurtosis
    (Bailey & López de Prado, 2012). Per-period (not annualised) Sharpe inside."""
    r = returns.dropna()
    n = len(r)
    if n < 3 or r.std(ddof=1) == 0:
        return float("nan")
    sr = r.mean() / r.std(ddof=1)
    skew = stats.skew(r)
    kurt = stats.kurtosis(r, fisher=False)
    denom = np.sqrt(max(1e-12, 1 - skew * sr + (kurt - 1) / 4 * sr**2))
    return float(stats.norm.cdf((sr - benchmark_sr) * np.sqrt(n - 1) / denom))


def compute_metrics(bt: pd.DataFrame) -> dict[str, float]:
    """``bt`` is the frame from ``run_backtest`` (needs equity, weight, fee, turnover)."""
    equity = bt["equity"].astype(float)
    rets = equity.pct_change().dropna()
    n = len(rets)
    years = n / PERIODS_PER_YEAR if n else float("nan")
    total = float(equity.iloc[-1] / equity.iloc[0] - 1)
    std = rets.std(ddof=1)
    downside = np.sqrt(np.mean(np.minimum(rets, 0.0) ** 2)) if n else float("nan")
    held = bt["weight"].shift(1).iloc[1:].abs() > 1e-9  # exposure during each return period
    active = rets[held.to_numpy()]
    mdd = max_drawdown(equity)
    cagr = (1 + total) ** (1 / years) - 1 if years and total > -1 else float("nan")
    return {
        "total_return": total,
        "cagr": float(cagr),
        "ann_volatility": float(std * np.sqrt(PERIODS_PER_YEAR)) if n > 1 else float("nan"),
        "sharpe": float(rets.mean() / std * np.sqrt(PERIODS_PER_YEAR))
        if n > 1 and std > 0
        else 0.0,
        "sortino": float(rets.mean() / downside * np.sqrt(PERIODS_PER_YEAR))
        if downside > 0
        else 0.0,
        "max_drawdown": mdd,
        "calmar": float(cagr / mdd) if mdd > 0 else float("nan"),
        "psr": probabilistic_sharpe_ratio(rets),
        "win_rate": float((active > 0).mean()) if len(active) else float("nan"),
        "exposure": float(bt["weight"].abs().mean()),
        "turnover_annual": float(bt["turnover"].sum() / years) if years else float("nan"),
        "fees_paid": float(bt["fee"].sum()),
        "n_days": float(n),
    }
