"""Broker interface and an offline simulated broker with persistent state and an audit log.

A real paper-trading adapter (e.g. Alpaca paper) would implement ``Broker`` and must call
``assert_paper_endpoint`` on its base URL. None is shipped: see docs/PRODUCTION_READINESS.md.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from hybrid_trader.envs.portfolio import CostModel, Fill, Portfolio


class Broker(Protocol):
    def equity(self, price: float) -> float: ...
    def weight(self, price: float) -> float: ...
    def rebalance(self, target_weight: float, price: float) -> Fill: ...


@dataclass
class SimState:
    cash: float
    shares: float = 0.0
    peak_equity: float = 0.0
    day: str = ""
    day_start_equity: float = 0.0
    orders_today: int = 0
    last_bar: str = ""  # last bar date processed (idempotency)
    pending_target: float | None = None  # decided at close, filled at next open
    last_close: float | None = None


class SimulatedBroker:
    """Paper account kept in a JSON file. Fills use the same CostModel as the backtests."""

    def __init__(self, state_dir: Path, initial_cash: float, costs: CostModel) -> None:
        self.state_dir = state_dir
        self.state_path = state_dir / "state.json"
        self.audit_path = state_dir / "audit.jsonl"
        self.costs = costs
        if self.state_path.exists():
            self.state = SimState(**json.loads(self.state_path.read_text()))
        else:
            self.state = SimState(
                cash=initial_cash, peak_equity=initial_cash, day_start_equity=initial_cash
            )

    @property
    def _portfolio(self) -> Portfolio:
        return Portfolio(self.state.cash, self.state.shares)

    def equity(self, price: float) -> float:
        return self._portfolio.equity(price)

    def weight(self, price: float) -> float:
        return self._portfolio.weight(price)

    def rebalance(self, target_weight: float, price: float) -> Fill:
        pf = self._portfolio
        fill = pf.rebalance(target_weight, price, self.costs)
        self.state.cash, self.state.shares = pf.cash, pf.shares
        if fill.shares:
            self.state.orders_today += 1
        return fill

    def save(self) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(self.state), indent=2))
        tmp.replace(self.state_path)  # atomic

    def audit(self, event: str, **data: Any) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        record = {"ts": datetime.now(UTC).isoformat(), "event": event, **data}
        with self.audit_path.open("a") as fh:
            fh.write(json.dumps(record, default=str) + "\n")
