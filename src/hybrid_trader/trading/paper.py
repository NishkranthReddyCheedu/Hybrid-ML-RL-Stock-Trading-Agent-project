"""One paper-trading step, designed to run once per trading day (e.g. from cron).

Mirrors the backtest timing exactly:
1. if yesterday's decision is pending, fill it at today's OPEN (new bar), via risk checks;
2. mark the account at today's CLOSE;
3. decide the next target from today's observation and store it as pending.
Only completed bars (dated before ``today``) are used.
Re-running on the same bar does nothing (idempotent).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd

from hybrid_trader.agents.policies import sb3_policy
from hybrid_trader.config import Config
from hybrid_trader.data import load_prices
from hybrid_trader.envs import CostModel, build_observation
from hybrid_trader.pipeline import Fitted, prepare
from hybrid_trader.trading.broker import SimulatedBroker
from hybrid_trader.trading.risk import AccountState, RiskManager
from hybrid_trader.trading.safety import get_trading_mode
from hybrid_trader.utils.logging import get_logger

log = get_logger(__name__)


@dataclass
class PaperResult:
    bar: date
    status: str
    equity: float
    weight: float
    next_target: float | None


def run_paper_step(
    cfg: Config,
    run_dir: Path,
    algo: str,
    state_dir: Path,
    prices: pd.DataFrame | None = None,
    today: date | None = None,
) -> PaperResult:
    mode = get_trading_mode()  # raises unless simulation/paper
    today = today or date.today()
    fitted = Fitted.load(run_dir)
    prices = load_prices(cfg) if prices is None else prices
    # Only completed bars: a bar dated today may still be forming during market hours.
    prices = prices[prices.index.date < today]
    prep = prepare(cfg, fitted=fitted, prices=prices)
    px = prep.table.prices
    bar = px.index[-1].date()
    broker = SimulatedBroker(
        state_dir, cfg.env.initial_cash, CostModel(cfg.env.cost_bps, cfg.env.slippage_bps)
    )
    st = broker.state

    if st.last_bar == bar.isoformat():
        log.info("bar %s already processed; nothing to do", bar)
        close = float(px["close"].iloc[-1])
        return PaperResult(
            bar, "skipped", broker.equity(close), broker.weight(close), st.pending_target
        )

    if st.day != bar.isoformat():  # new trading day: reset daily counters
        st.day = bar.isoformat()
        st.orders_today = 0
        st.day_start_equity = broker.equity(float(px["open"].iloc[-1]))

    # 1) execute yesterday's decision at today's open, through the risk manager
    open_px, close_px = float(px["open"].iloc[-1]), float(px["close"].iloc[-1])
    if st.pending_target is not None:
        state = AccountState(
            broker.equity(open_px),
            st.peak_equity,
            st.day_start_equity,
            st.orders_today,
            broker.weight(open_px),
        )
        decision = RiskManager(cfg.risk).check(
            st.pending_target, state, open_px, st.last_close, bar, today
        )
        broker.audit(
            "risk_check",
            mode=mode,
            bar=bar,
            requested=st.pending_target,
            approved=decision.approved,
            target=decision.target_weight,
            reasons=decision.reasons,
        )
        if decision.approved:
            fill = broker.rebalance(decision.target_weight, open_px)
            broker.audit(
                "fill", mode=mode, bar=bar, shares=fill.shares, price=fill.price, fee=fill.fee
            )

    # 2) mark to market at the close
    equity = broker.equity(close_px)
    st.peak_equity = max(st.peak_equity, equity)

    # 3) decide the next target from today's information only
    t = len(px) - 1
    obs = build_observation(
        prep.scaled.iloc[t].to_numpy(),
        float(prep.signal[t]),
        broker.weight(close_px),
        equity / st.peak_equity - 1.0,
    )
    action = sb3_policy(run_dir / "agent.zip", algo)(obs)
    st.pending_target = float(cfg.env.position_levels[action])
    st.last_bar, st.last_close = bar.isoformat(), close_px
    broker.audit(
        "decision",
        mode=mode,
        bar=bar,
        signal=float(prep.signal[t]),
        action=action,
        next_target=st.pending_target,
        equity=equity,
    )
    broker.save()
    log.info(
        "[%s] %s equity=%.2f weight=%.2f next_target=%.2f",
        mode.upper(),
        bar,
        equity,
        broker.weight(close_px),
        st.pending_target,
    )
    return PaperResult(bar, "ok", equity, broker.weight(close_px), st.pending_target)
