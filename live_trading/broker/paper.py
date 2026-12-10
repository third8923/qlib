"""Local paper broker: applies fills to the risk ledger, never sends orders."""
from __future__ import annotations

from datetime import datetime
from typing import Any

from live_trading.broker.base import Broker, Order


class PaperBroker(Broker):
    name = "paper"

    def __init__(self, ledger: Any) -> None:
        self.ledger = ledger

    def submit(self, order: Order) -> dict[str, Any]:
        trade_date = str(order.meta.get("trade_date") or datetime.now().strftime("%Y-%m-%d"))
        return self.ledger.apply_fill(order, trade_date)

    def account(self) -> dict[str, Any]:
        return {"cash": round(self.ledger.cash, 2),
                "equity": round(self.ledger.equity(), 2)}

    def positions(self) -> dict[str, Any]:
        return self.ledger.positions
