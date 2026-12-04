import numpy as np
import pandas as pd
import pytest
from stable_baselines3.common.env_checker import check_env

from hybrid_trader.config import EnvConfig
from hybrid_trader.envs import CostModel, Portfolio, TradingEnv


def _env(n=60, cost=0.0, slip=0.0, **kw):
    rng = np.random.default_rng(0)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    open_ = np.concatenate([[100.0], close[:-1]]) * np.exp(rng.normal(0, 0.002, n))
    cfg = EnvConfig(cost_bps=cost, slippage_bps=slip, episode_length=None, **kw)
    return TradingEnv(
        features=rng.normal(size=(n, 4)),
        signal=rng.uniform(size=n),
        open_=open_,
        close=close,
        dates=pd.bdate_range("2020-01-01", periods=n),
        cfg=cfg,
    )


def test_gymnasium_api_compliance():
    check_env(_env(), warn=True, skip_render_check=True)


def test_sum_of_log_rewards_equals_log_total_return():
    env = _env(cost=5, slip=2)
    env.reset(seed=0)
    total, done, rng = 0.0, False, np.random.default_rng(1)
    while not done:
        _obs, r, term, trunc, info = env.step(int(rng.integers(3)))
        total += r
        done = term or trunc
    expected = np.log(info["equity"] / env.cfg.initial_cash) * env.cfg.reward_scale
    assert total == pytest.approx(expected, rel=1e-9)


def test_next_bar_execution_and_buy_and_hold_value():
    env = _env()
    env.reset(seed=0)
    _, _, _, _, info = env.step(2)  # go fully long at the OPEN of bar 1
    shares = env.cfg.initial_cash / env.open[1]
    assert info["equity"] == pytest.approx(shares * env.close[1])
    done = False
    while not done:
        _, _, term, trunc, info = env.step(2)
        done = term or trunc
    assert info["equity"] == pytest.approx(shares * env.close[-1])
    assert env.t == len(env.close) - 1


def test_costs_are_charged():
    free, costly = _env(), _env(cost=10, slip=5)
    for env in (free, costly):
        env.reset(seed=0)
        for a in [2, 0, 2, 0, 2, 0]:
            *_, _info = env.step(a)
    assert costly.portfolio.equity(costly.close[costly.t]) < free.portfolio.equity(
        free.close[free.t]
    )


def test_observation_has_no_future_information():
    env = _env()
    obs0, _ = env.reset(seed=0)
    np.testing.assert_allclose(obs0[:4], env.features[0])
    assert obs0[4] == pytest.approx(2 * env.signal[0] - 1)
    obs1, *_ = env.step(0)
    np.testing.assert_allclose(obs1[:4], env.features[1])


def test_random_start_respects_episode_length():
    env = _env(n=300)
    env.random_start = True
    env.cfg = env.cfg.model_copy(update={"episode_length": 50})
    env.reset(seed=3)
    steps, done = 0, False
    while not done:
        *_, term, trunc, _ = env.step(0)
        steps += 1
        done = term or trunc
    assert steps == 50


def test_portfolio_never_borrows_cash():
    pf = Portfolio(cash=1000.0)
    fill = pf.rebalance(1.0, 50.0, CostModel(cost_bps=10, slippage_bps=10))
    assert pf.cash >= -1e-9 and fill.shares > 0 and fill.fee > 0
    pf.rebalance(0.0, 55.0, CostModel())
    assert pf.shares == pytest.approx(0.0)
