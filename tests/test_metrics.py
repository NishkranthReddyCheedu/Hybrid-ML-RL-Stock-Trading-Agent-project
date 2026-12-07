import numpy as np
import pandas as pd
import pytest

from hybrid_trader.evaluation import compute_metrics, max_drawdown, probabilistic_sharpe_ratio


def _bt(equity, weight=1.0):
    idx = pd.bdate_range("2020-01-01", periods=len(equity))
    n = len(equity)
    return pd.DataFrame(
        {"equity": equity, "weight": [weight] * n, "fee": [0.0] * n, "turnover": [0.0] * n},
        index=idx,
    )


def test_max_drawdown_known_series():
    assert max_drawdown(pd.Series([100, 120, 90, 130, 65])) == pytest.approx(0.5)


def test_constant_growth_metrics():
    equity = 100 * 1.001 ** np.arange(253)  # 252 returns of +0.1%
    m = compute_metrics(_bt(equity))
    assert m["total_return"] == pytest.approx(1.001**252 - 1)
    assert m["cagr"] == pytest.approx(m["total_return"])
    assert m["max_drawdown"] == pytest.approx(0)
    assert m["win_rate"] == 1.0


def test_flat_equity_has_zero_sharpe():
    m = compute_metrics(_bt([100.0] * 50, weight=0.0))
    assert m["sharpe"] == 0 and m["total_return"] == 0 and np.isnan(m["win_rate"])


def test_psr_increases_with_sample_size():
    """Same return distribution (same Sharpe), more observations -> more confidence."""
    rng = np.random.default_rng(0)
    pattern = rng.normal(0.0005, 0.01, 100)
    pattern += 0.0005 - pattern.mean()  # exact positive mean
    short, long = pd.Series(pattern), pd.Series(np.tile(pattern, 20))
    assert probabilistic_sharpe_ratio(short) < probabilistic_sharpe_ratio(long) <= 1
    assert probabilistic_sharpe_ratio(-long) < 0.5
