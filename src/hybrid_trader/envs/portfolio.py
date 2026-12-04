"""Single-asset portfolio accounting, shared by the env, backtests and the paper broker."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CostModel:
    cost_bps: float = 0.0  # commission + fees on traded notional
    slippage_bps: float = 0.0  # adverse price move on each fill

    @property
    def fee_rate(self) -> float:
        return self.cost_bps / 1e4

    def fill_price(self, price: float, buying: bool) -> float:
        slip = self.slippage_bps / 1e4
        return price * (1 + slip) if buying else price * (1 - slip)


@dataclass(frozen=True)
class Fill:
    shares: float  # signed: + bought, - sold
    price: float  # execution price incl. slippage
    fee: float

    @property
    def notional(self) -> float:
        return abs(self.shares) * self.price


@dataclass
class Portfolio:
    cash: float
    shares: float = 0.0

    def equity(self, price: float) -> float:
        return self.cash + self.shares * price

    def weight(self, price: float) -> float:
        eq = self.equity(price)
        return self.shares * price / eq if eq > 0 else 0.0

    def rebalance(self, target_weight: float, price: float, costs: CostModel) -> Fill:
        """Trade towards ``target_weight`` of equity at ``price``. Cash never goes negative
        when buying (long positions are capped by available cash after fees)."""
        equity = self.equity(price)
        delta_value = target_weight * equity - self.shares * price
        if equity <= 0 or abs(delta_value) < 1e-9 * max(equity, 1.0):
            return Fill(0.0, price, 0.0)
        buying = delta_value > 0
        px = costs.fill_price(price, buying)
        qty = delta_value / price
        if buying:
            qty = min(qty, max(self.cash, 0.0) / (px * (1 + costs.fee_rate)))
        fee = abs(qty) * px * costs.fee_rate
        self.cash -= qty * px + fee
        self.shares += qty
        return Fill(qty, px, fee)
