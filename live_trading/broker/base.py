"""Broker abstraction shared by paper, sandbox-export and direct adapters."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Order:
    symbol: str
    side: str                      # BUY | SELL
    quantity: int                  # shares, always a multiple of 100 for A-shares
    price: float
    reason: str = ""
    signal_date: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class Broker(ABC):
    name = "base"

    def connect(self) -> None:
        return None

    def close(self) -> None:
        return None

    @abstractmethod
    def submit(self, order: Order) -> dict[str, Any]:
        """Submit an order. Implementations must return a status dict."""

    def account(self) -> dict[str, Any]:
        return {}

    def positions(self) -> dict[str, Any]:
        return {}
