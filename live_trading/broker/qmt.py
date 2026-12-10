"""Optional direct miniQMT adapter.

COMPLIANCE WARNING
------------------
In China, 2026 programmatic-trading rules distinguish broker-controlled
terminals (QMT/PTrade sandbox) from external systems that generate orders and
forward them through miniQMT.  The latter is treated as an external connection
("外接") and requires separate broker approval and exchange filing.  This
adapter is therefore disabled unless ``allow_external_qmt=true`` and the
broker profile explicitly requests ``mode: direct``.

Use the sandbox-export adapter for normal live trading.
"""
from __future__ import annotations

from typing import Any

from live_trading.broker.base import Broker, Order


def qmt_code(symbol: str) -> str:
    code = str(symbol).zfill(6)
    suffix = "SH" if code.startswith(("6", "9")) else (
        "BJ" if code.startswith(("4", "8")) else "SZ")
    return f"{code}.{suffix}"


class QMTDirectBroker(Broker):
    name = "qmt_direct"

    def __init__(self, cfg: dict[str, Any], profile: dict[str, Any]) -> None:
        if not cfg["broker"].get("allow_external_qmt"):
            raise PermissionError(
                "external QMT access is disabled; set allow_external_qmt=true "
                "only with written broker approval"
            )
        if profile.get("mode") != "direct":
            raise ValueError("QMTDirectBroker requires mode=direct profile")
        self.cfg = cfg
        self.profile = profile
        self.account_id = str(profile.get("account", ""))
        self.userdata = str(profile.get("qmt_userdata_path", ""))
        if not self.account_id or not self.userdata:
            raise ValueError("external QMT profile needs account and qmt_userdata_path")
        self._xtconstant = None
        self._trader = None
        self._account = None

    def connect(self) -> None:
        from xtquant import xtconstant
        from xtquant.xttrader import XtQuantTrader
        from xtquant.xttype import StockAccount

        self._xtconstant = xtconstant
        self._trader = XtQuantTrader(self.userdata, int(self.profile.get("session_id", 20261209)))
        self._trader.start()
        result = self._trader.connect()
        if result != 0:
            raise RuntimeError(f"QMT connect failed: {result}")
        self._account = StockAccount(self.account_id)
        subscribed = self._trader.subscribe(self._account)
        if subscribed != 0:
            raise RuntimeError(f"QMT account subscribe failed: {subscribed}")

    def submit(self, order: Order) -> dict[str, Any]:
        if self._trader is None:
            self.connect()
        xt = self._xtconstant
        side = xt.STOCK_BUY if order.side == "BUY" else xt.STOCK_SELL
        order_id = self._trader.order_stock(
            self._account, qmt_code(order.symbol), side, int(order.quantity),
            xt.FIX_PRICE, float(order.price), "quant_desk", order.reason[:20],
        )
        return {"status": "submitted", "order_id": order_id,
                "broker": self.profile.get("broker", "")}

    def close(self) -> None:
        if self._trader is not None:
            try:
                self._trader.stop()
            finally:
                self._trader = None
