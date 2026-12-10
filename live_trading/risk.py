"""Local ledger and pre-trade risk controls.

The ledger is always maintained locally: even when real orders are exported to
a broker sandbox, the engine needs a consistent view of intended positions to
avoid duplicate or oversized orders.
"""
from __future__ import annotations

import time
from typing import Any

from live_trading.broker.base import Order


def _fees(side: str, amount: float) -> float:
    commission = max(5.0, amount * 0.0003)
    transfer = amount * 0.00002
    stamp = amount * 0.0005 if side == "SELL" else 0.0
    return commission + transfer + stamp


class Ledger:
    def __init__(self, cash: float = 1_000_000.0, *, t_plus_1: bool = True) -> None:
        self.cash = float(cash)
        self.initial_cash = float(cash)
        self.t_plus_1 = t_plus_1
        self.positions: dict[str, dict[str, Any]] = {}
        self.orders: list[dict[str, Any]] = []

    def refresh_available(self, trade_date: str) -> None:
        for pos in self.positions.values():
            if not self.t_plus_1 or str(pos.get("buy_date", "")) < str(trade_date):
                pos["available"] = pos["quantity"]

    def equity(self, prices: dict[str, float] | None = None) -> float:
        prices = prices or {}
        total = self.cash
        for symbol, pos in self.positions.items():
            price = float(prices.get(symbol, pos.get("avg_cost", 0.0)) or 0.0)
            total += price * pos["quantity"]
        return total

    def apply_fill(self, order: Order, trade_date: str) -> dict[str, Any]:
        amount = order.price * order.quantity
        fee = _fees(order.side, amount)
        if order.side == "BUY":
            if self.cash < amount + fee:
                return {"filled": False, "reason": "insufficient cash"}
            self.cash -= amount + fee
            pos = self.positions.setdefault(order.symbol, {
                "quantity": 0, "available": 0, "avg_cost": 0.0, "buy_date": trade_date,
            })
            old_qty = pos["quantity"]
            pos["avg_cost"] = (pos["avg_cost"] * old_qty + amount) / (old_qty + order.quantity)
            pos["quantity"] = old_qty + order.quantity
            pos["available"] = 0 if self.t_plus_1 else pos["quantity"]
            pos["buy_date"] = trade_date
        elif order.side == "SELL":
            pos = self.positions.get(order.symbol)
            if not pos or pos.get("available", 0) < order.quantity:
                return {"filled": False, "reason": "no available shares (T+1)"}
            self.cash += amount - fee
            pos["quantity"] -= order.quantity
            pos["available"] -= order.quantity
            if pos["quantity"] <= 0:
                self.positions.pop(order.symbol, None)
        else:
            return {"filled": False, "reason": f"unknown side {order.side}"}
        record = {**order.as_dict(), "trade_date": trade_date, "fee": round(fee, 2)}
        self.orders.append(record)
        return {"filled": True, "order": record}


class RiskManager:
    def __init__(self, cfg: dict[str, Any], ledger: Ledger) -> None:
        self.cfg = cfg
        self.ledger = ledger
        self._last_order: dict[str, float] = {}

    def size_order(self, price: float, symbol: str) -> int:
        if price <= 0:
            return 0
        equity = self.ledger.equity()
        pct = float(self.cfg.get("position_pct", 0.15))
        cap = float(self.cfg.get("max_order_value", 50000))
        target = min(equity * pct, cap, self.ledger.cash * 0.98)
        qty = int(target / price // 100 * 100)
        return max(0, qty)

    def check(self, order: Order, *, trade_date: str, name: str = "",
              prev_close: float | None = None) -> tuple[bool, str]:
        if self.cfg.get("reject_st", True) and "ST" in str(name).upper():
            return False, "ST stock rejected"
        if self.cfg.get("reject_bse", True) and order.symbol.startswith(("4", "8")):
            return False, "BSE stock rejected"
        limit = float(self.cfg.get("price_limit_pct", 0.098))
        if prev_close and prev_close > 0:
            if abs(order.price / float(prev_close) - 1.0) > limit:
                return False, "price beyond daily limit"
        if order.quantity <= 0 or order.quantity % 100:
            return False, "quantity must be a positive multiple of 100"
        cooldown = float(self.cfg.get("order_cooldown_seconds", 60))
        last = self._last_order.get(order.symbol, 0.0)
        if time.time() - last < cooldown:
            return False, "order cooldown active"
        if order.side == "BUY":
            if len(self.ledger.positions) >= int(self.cfg.get("max_positions", 5)):
                return False, "max positions reached"
            need = order.price * order.quantity * 1.001
            if need > self.ledger.cash:
                return False, "insufficient cash"
        elif order.side == "SELL":
            pos = self.ledger.positions.get(order.symbol)
            if not pos or pos.get("available", 0) < order.quantity:
                return False, "no available shares (T+1)"
        else:
            return False, f"unknown side {order.side}"
        return True, "ok"

    def mark_ordered(self, symbol: str) -> None:
        self._last_order[symbol] = time.time()

    def exit_reason(self, symbol: str, price: float) -> str | None:
        pos = self.ledger.positions.get(symbol)
        if not pos or price <= 0:
            return None
        change = price / float(pos["avg_cost"]) - 1.0
        if change <= float(self.cfg.get("stop_loss_pct", -0.05)):
            return "stop_loss"
        if change >= float(self.cfg.get("take_profit_pct", 0.08)):
            return "take_profit"
        return None
