"""Broker adapters and factory."""
from __future__ import annotations

from typing import Any

from live_trading.broker.base import Broker, Order
from live_trading.broker.paper import PaperBroker
from live_trading.broker.qmt import QMTDirectBroker
from live_trading.broker.sandbox import SandboxExportBroker

__all__ = ["Broker", "Order", "PaperBroker", "SandboxExportBroker",
           "QMTDirectBroker", "build_broker"]


def build_broker(cfg: dict[str, Any], profile: dict[str, Any], ledger: Any) -> Broker:
    mode = profile.get("mode", "local")
    if mode == "local":
        return PaperBroker(ledger)
    if mode == "sandbox_export":
        return SandboxExportBroker(cfg["execution"]["broker_signal_dir"], profile)
    if mode == "direct":
        return QMTDirectBroker(cfg, profile)
    raise ValueError(f"unsupported broker mode: {mode}")
