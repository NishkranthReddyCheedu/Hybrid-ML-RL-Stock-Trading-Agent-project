"""Hard gate against live trading.

This project is for simulation and paper trading only. The mode comes from the
``HYBRID_TRADER_MODE`` environment variable and anything other than ``simulation`` or
``paper`` raises. There is deliberately no configuration switch that enables live trading:
doing so for customers needs regulatory authorisation (see docs/PRODUCTION_READINESS.md).
"""

from __future__ import annotations

import os
from typing import Literal
from urllib.parse import urlparse

Mode = Literal["simulation", "paper"]
ALLOWED_MODES: frozenset[str] = frozenset({"simulation", "paper"})

# Only explicitly listed paper-trading hosts may ever be contacted by a broker adapter.
PAPER_HOSTS: frozenset[str] = frozenset({"paper-api.alpaca.markets"})


class LiveTradingForbiddenError(RuntimeError):
    """Raised whenever anything would lead to real-money trading."""


def get_trading_mode() -> Mode:
    mode = os.environ.get("HYBRID_TRADER_MODE", "simulation").strip().lower()
    if mode not in ALLOWED_MODES:
        raise LiveTradingForbiddenError(
            f"HYBRID_TRADER_MODE={mode!r} is not allowed; use 'simulation' or 'paper'. "
            "Live trading is not supported by this project."
        )
    return mode  # type: ignore[return-value]


def assert_paper_endpoint(url: str) -> None:
    """Refuse any broker endpoint that is not an allow-listed paper-trading host."""
    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.hostname not in PAPER_HOSTS:
        raise LiveTradingForbiddenError(f"endpoint host {parsed.hostname!r} is not a paper host")
