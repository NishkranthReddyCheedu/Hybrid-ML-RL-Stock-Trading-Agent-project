"""End-to-end smoke tests on synthetic data (offline, ~1 minute)."""

import json
from datetime import date, timedelta

import numpy as np
import pytest

from hybrid_trader.cli import main
from hybrid_trader.data import load_prices
from hybrid_trader.models import build_signal_model
from hybrid_trader.pipeline import prepare


@pytest.mark.parametrize("model", ["sma", "logistic", "gbm"])
def test_prepare_with_each_signal_model(smoke_cfg, model):
    cfg = smoke_cfg.model_copy(
        update={"signal": smoke_cfg.signal.model_copy(update={"model": model})}
    )
    prep = prepare(cfg)
    assert prep.signal.shape == (len(prep.scaled),)
    assert ((prep.signal >= 0) & (prep.signal <= 1)).all()
    assert {"train", "val", "test"} <= set(prep.ml_metrics)
    env = prep.make_env(cfg, "test")
    obs, _ = env.reset(seed=0)
    assert obs.shape == env.observation_space.shape


def test_val_test_signal_independent_of_future_training_data(smoke_cfg):
    """Signals on val/test come from a model fitted on train rows only."""
    prices = load_prices(smoke_cfg)
    a = prepare(smoke_cfg, prices=prices)
    shocked = prices.copy()
    shocked.iloc[-50:, :4] *= 2  # change only the end of the test period
    b = prepare(smoke_cfg, prices=shocked)
    lo = a.splits.val[0]
    np.testing.assert_allclose(a.signal[lo : lo + 100], b.signal[lo : lo + 100])


def test_signal_model_is_deterministic(smoke_cfg):
    prep = prepare(smoke_cfg)
    X, y = prep.table.features.iloc[:300], prep.table.labels.iloc[:300]
    p1 = build_signal_model(smoke_cfg.signal, 1).fit(X, y).predict_proba(X)
    p2 = build_signal_model(smoke_cfg.signal, 1).fit(X, y).predict_proba(X)
    np.testing.assert_array_equal(p1, p2)


@pytest.mark.slow
def test_cli_end_to_end(smoke_cfg, tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("HYBRID_TRADER_MODE", "simulation")
    sets = [
        f"paths.data_dir={tmp_path / 'data'}",
        f"paths.artifacts_dir={tmp_path / 'artifacts'}",
        f"risk.kill_switch_file={tmp_path / 'KILL'}",
    ]
    args = ["--config", "configs/smoke.yaml"] + [x for s in sets for x in ("--set", s)]
    main(["run", *args])
    out = capsys.readouterr().out
    assert "buy_and_hold" in out and "hybrid_ppo" in out and "Not financial advice" in out

    run_dir = next((tmp_path / "artifacts" / "runs").glob("*_smoke"))
    for f in [
        "config.yaml",
        "environment.json",
        "fitted.joblib",
        "agent.zip",
        "run.json",
        "backtest_test/metrics.csv",
        "backtest_test/equity.png",
    ]:
        assert (run_dir / f).exists(), f

    # paper trading: two consecutive bars, then an idempotent re-run
    from hybrid_trader.config import load_config
    from hybrid_trader.trading.paper import run_paper_step

    cfg = load_config(run_dir / "config.yaml")
    prices = load_prices(cfg)
    state = tmp_path / "paper"
    today = prices.index[-1].date() + timedelta(days=1)  # last bar is complete
    r1 = run_paper_step(cfg, run_dir, "ppo", state, prices=prices.iloc[:-1], today=today)
    r2 = run_paper_step(cfg, run_dir, "ppo", state, prices=prices, today=today)
    r3 = run_paper_step(cfg, run_dir, "ppo", state, prices=prices, today=today)
    assert (r1.status, r2.status, r3.status) == ("ok", "ok", "skipped")
    events = [
        json.loads(line)["event"] for line in (state / "audit.jsonl").read_text().splitlines()
    ]
    assert events.count("decision") == 2 and "risk_check" in events

    monkeypatch.setenv("HYBRID_TRADER_MODE", "live")
    from hybrid_trader.trading import LiveTradingForbiddenError

    with pytest.raises(LiveTradingForbiddenError):
        run_paper_step(cfg, run_dir, "ppo", state, prices=prices, today=date.today())
