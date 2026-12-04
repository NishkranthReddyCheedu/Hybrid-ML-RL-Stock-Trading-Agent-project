from datetime import date
from pathlib import Path

import pytest

from hybrid_trader.config import RiskConfig
from hybrid_trader.trading import (
    AccountState,
    LiveTradingForbiddenError,
    RiskManager,
    assert_paper_endpoint,
    get_trading_mode,
)

TODAY = date(2025, 6, 2)


@pytest.mark.parametrize("mode", ["live", "LIVE", "real", "production", ""])
def test_live_mode_is_refused(monkeypatch, mode):
    monkeypatch.setenv("HYBRID_TRADER_MODE", mode)
    with pytest.raises(LiveTradingForbiddenError):
        get_trading_mode()


def test_default_mode_is_simulation(monkeypatch):
    monkeypatch.delenv("HYBRID_TRADER_MODE", raising=False)
    assert get_trading_mode() == "simulation"


def test_only_paper_endpoints_allowed():
    assert_paper_endpoint("https://paper-api.alpaca.markets/v2")
    for url in [
        "https://api.alpaca.markets/v2",
        "http://paper-api.alpaca.markets",
        "https://paper-api.alpaca.markets.evil.com",
        "https://example.com",
    ]:
        with pytest.raises(LiveTradingForbiddenError):
            assert_paper_endpoint(url)


def _state(**kw):
    base = dict(
        equity=10_000,
        peak_equity=10_000,
        day_start_equity=10_000,
        orders_today=0,
        current_weight=0.0,
    )
    return AccountState(**(base | kw))


def _rm(tmp_path: Path, **kw):
    return RiskManager(RiskConfig(kill_switch_file=tmp_path / "KILL", **kw))


def test_normal_order_passes(tmp_path):
    d = _rm(tmp_path).check(1.0, _state(), 100, 99, TODAY, TODAY)
    assert d.approved and d.target_weight == 1.0 and not d.reasons


def test_kill_switch_blocks_everything(tmp_path):
    (tmp_path / "KILL").touch()
    d = _rm(tmp_path).check(1.0, _state(), 100, 99, TODAY, TODAY)
    assert not d.approved and d.halted


def test_drawdown_and_daily_loss_force_flat(tmp_path):
    rm = _rm(tmp_path)
    d = rm.check(1.0, _state(equity=7_500, current_weight=1.0), 100, 99, TODAY, TODAY)
    assert d.approved and d.halted and d.target_weight == 0.0
    d = rm.check(
        1.0, _state(equity=9_600, peak_equity=9_600, current_weight=1.0), 100, 99, TODAY, TODAY
    )
    assert d.halted and d.target_weight == 0.0


def test_suspicious_price_and_stale_data_rejected(tmp_path):
    rm = _rm(tmp_path)
    assert not rm.check(1.0, _state(), 150, 100, TODAY, TODAY).approved
    assert not rm.check(1.0, _state(), 100, 99, date(2025, 5, 1), TODAY).approved
    assert not rm.check(float("nan"), _state(), 100, 99, TODAY, TODAY).approved


def test_order_limits(tmp_path):
    rm = _rm(tmp_path, max_order_notional=2_500, max_position_fraction=0.8, max_orders_per_day=1)
    d = rm.check(1.0, _state(), 100, 99, TODAY, TODAY)
    assert d.target_weight == pytest.approx(0.25)  # 2,500 / 10,000
    assert not rm.check(1.0, _state(orders_today=1), 100, 99, TODAY, TODAY).approved
    d = _rm(tmp_path, max_position_fraction=0.8).check(1.0, _state(), 100, 99, TODAY, TODAY)
    assert d.target_weight == pytest.approx(0.8)


def test_redaction_filter():
    import logging

    from hybrid_trader.utils.logging import RedactSecretsFilter

    rec = logging.LogRecord("x", logging.INFO, "", 0, "api_key=ABC123 token: xyz", None, None)
    RedactSecretsFilter().filter(rec)
    assert "ABC123" not in rec.msg and "xyz" not in rec.msg
