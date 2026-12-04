"""Pre-trade risk checks. Every order passes through ``RiskManager.check``.

Rejections never raise; they return a decision with reasons, which is audit-logged.
Loss limits de-risk (force the target to flat) rather than merely blocking trades.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date

from hybrid_trader.config import RiskConfig


@dataclass(frozen=True)
class AccountState:
    equity: float
    peak_equity: float
    day_start_equity: float
    orders_today: int
    current_weight: float


@dataclass
class RiskDecision:
    approved: bool
    target_weight: float
    reasons: list[str] = field(default_factory=list)
    halted: bool = False


class RiskManager:
    def __init__(self, limits: RiskConfig) -> None:
        self.limits = limits

    def check(
        self,
        target_weight: float,
        state: AccountState,
        price: float,
        prev_price: float | None,
        data_date: date,
        today: date,
    ) -> RiskDecision:
        lim = self.limits
        reasons: list[str] = []

        # -- hard stops: no order at all
        if lim.kill_switch_file.exists():
            return RiskDecision(
                False, state.current_weight, [f"kill switch {lim.kill_switch_file}"], True
            )
        if not (math.isfinite(price) and price > 0 and math.isfinite(target_weight)):
            return RiskDecision(False, state.current_weight, ["invalid price or target"])
        if prev_price and abs(price / prev_price - 1) > lim.max_price_move_fraction:
            return RiskDecision(False, state.current_weight, ["suspicious price move; check data"])
        if (today - data_date).days > lim.max_data_staleness_days:
            return RiskDecision(False, state.current_weight, [f"stale data ({data_date})"])
        if state.orders_today >= lim.max_orders_per_day:
            return RiskDecision(False, state.current_weight, ["daily order limit reached"])

        # -- loss limits: only de-risking is allowed
        halted = False
        if state.peak_equity > 0 and 1 - state.equity / state.peak_equity >= lim.max_drawdown_halt:
            reasons.append("max drawdown breached: flattening")
            halted = True
        if state.day_start_equity > 0 and (
            state.equity / state.day_start_equity - 1 <= -lim.max_daily_loss_fraction
        ):
            reasons.append("daily loss limit breached: flattening")
            halted = True
        target = 0.0 if halted else target_weight

        # -- sizing limits
        cap = lim.max_position_fraction
        if abs(target) > cap:
            reasons.append(f"position clipped to {cap:.0%}")
            target = math.copysign(cap, target)
        delta_notional = abs(target - state.current_weight) * state.equity
        if delta_notional > lim.max_order_notional and not halted:
            step = lim.max_order_notional / state.equity
            target = state.current_weight + math.copysign(step, target - state.current_weight)
            reasons.append(f"order clipped to notional {lim.max_order_notional:,.0f}")
        return RiskDecision(True, target, reasons, halted)
