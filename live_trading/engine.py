"""Orchestration: consensus candidates -> minute resonance -> risk -> broker."""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from live_trading import resonance
from live_trading.broker import Order, build_broker
from live_trading.config import load_broker_profile
from live_trading.datafeed import get_feed
from live_trading.risk import Ledger, RiskManager
from live_trading.signals import load_candidates


def load_ledger(cfg: dict[str, Any]) -> Ledger:
    """Restore the local ledger from disk so UI refresh / process restart is safe."""
    risk = cfg.get("risk", {})
    ledger = Ledger(
        cash=float(risk.get("initial_cash", 1_000_000)),
        t_plus_1=bool(risk.get("t_plus_1", True)),
    )
    path = Path(cfg["execution"]["ledger_file"])
    if path.exists():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            ledger.cash = float(raw.get("cash", ledger.cash))
            ledger.initial_cash = float(raw.get("initial_cash", ledger.initial_cash))
            ledger.t_plus_1 = bool(raw.get("t_plus_1", ledger.t_plus_1))
            ledger.positions = dict(raw.get("positions") or {})
            ledger.orders = list(raw.get("orders") or [])
        except Exception:  # noqa: BLE001 - a corrupt ledger must not stop a scan
            pass
    return ledger


def save_ledger(cfg: dict[str, Any], ledger: Ledger) -> str:
    path = Path(cfg["execution"]["ledger_file"])
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "cash": round(ledger.cash, 2),
        "initial_cash": round(ledger.initial_cash, 2),
        "t_plus_1": ledger.t_plus_1,
        "positions": ledger.positions,
        "orders": ledger.orders,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return str(path)


class LiveTradingEngine:
    def __init__(self, cfg: dict[str, Any], *, feed: Any = None,
                 ledger: Ledger | None = None) -> None:
        self.cfg = cfg
        self.feed = feed or get_feed(cfg)
        self.ledger = ledger or load_ledger(cfg)
        self.risk = RiskManager(cfg["risk"], self.ledger)
        self.profile = load_broker_profile(cfg)
        self.broker = build_broker(cfg, self.profile, self.ledger)

    def _periods(self) -> list[int]:
        periods: set[int] = set()
        for side in ("buy", "sell"):
            for rule in self.cfg["resonance"].get(side, {}).get("rules", []):
                periods.update(int(p) for p in rule.get("periods", []))
        return sorted(periods) or list(self.cfg["data"].get("periods", [1, 5, 60]))

    def scan(self, candidate: dict[str, Any]) -> dict[str, Any]:
        bars = int(self.cfg["data"].get("history_bars", 160))
        frames: dict[int, Any] = {}
        for period in self._periods():
            frames[period] = self.feed.fetch(candidate["symbol"], period, bars)
        min_p = min(frames)
        frame = frames[min_p]
        price = float(frame["close"].iloc[-1])
        prev_close = float(frame["close"].iloc[-2]) if len(frame) > 1 else price
        min_periods = int(self.cfg["resonance"].get("min_periods", 3))
        buy = resonance.evaluate(frames, self.cfg["resonance"].get("buy", {}), min_periods)
        sell = resonance.evaluate(frames, self.cfg["resonance"].get("sell", {}), min_periods)
        return {"candidate": candidate, "price": round(price, 4),
                "prev_close": round(prev_close, 4),
                "buy": buy, "sell": sell,
                "exit_reason": self.risk.exit_reason(candidate["symbol"], price)}

    def decide(self, scanned: dict[str, Any], *, trade_date: str) -> dict[str, Any]:
        candidate = scanned["candidate"]
        symbol = candidate["symbol"]
        price = scanned["price"]
        held = self.ledger.positions.get(symbol)
        side = ""
        qty = 0
        reason = ""
        if held and (scanned["sell"]["confirmed"] or scanned["exit_reason"]):
            side = "SELL"
            qty = int(held["quantity"])
            reason = scanned["exit_reason"] or "multi-period death-cross resonance"
        elif not held and scanned["buy"]["confirmed"]:
            side = "BUY"
            qty = self.risk.size_order(price, symbol)
            reason = "multi-period golden-cross resonance"

        result: dict[str, Any] = {
            "symbol": symbol, "name": candidate.get("name", ""),
            "price": price, "side": side, "quantity": qty,
            "reason": reason, "votes": candidate.get("votes", 0),
            "buy_confirmed": scanned["buy"]["confirmed"],
            "sell_confirmed": scanned["sell"]["confirmed"],
            "buy_periods": scanned["buy"].get("fired_periods", []),
            "sell_periods": scanned["sell"].get("fired_periods", []),
            "status": "no_signal",
        }
        if not side or qty <= 0:
            return result

        order = Order(symbol=symbol, side=side, quantity=qty, price=price,
                      reason=reason, signal_date=trade_date,
                      meta={"trade_date": trade_date, "votes": candidate.get("votes", 0)})
        ok, why = self.risk.check(order, trade_date=trade_date,
                                  name=candidate.get("name", ""),
                                  prev_close=scanned["prev_close"])
        if not ok:
            result.update({"status": "rejected", "reason": why})
            return result
        submitted = self.broker.submit(order)
        result["submitted"] = submitted
        result["status"] = "submitted" if submitted.get("status") != "rejected" else "rejected"
        # PaperBroker already updated the ledger; other adapters track intent here.
        if not submitted.get("filled"):
            self.ledger.apply_fill(order, trade_date)
        self.risk.mark_ordered(symbol)
        return result

    def run_once(self) -> dict[str, Any]:
        trade_date = datetime.now().strftime("%Y-%m-%d")
        payload = load_candidates(self.cfg)
        self.ledger.refresh_available(trade_date)
        results = [self.decide(self.scan(item), trade_date=trade_date)
                   for item in payload["candidates"]]
        summary = {
            "run_at": datetime.now().isoformat(timespec="seconds"),
            "signal_date": payload.get("date", ""),
            "trade_date": trade_date,
            "broker": self.profile.get("name", self.profile.get("broker", "")),
            "channel": self.profile.get("channel", ""),
            "dry_run": self.profile.get("dry_run", True),
            "candidates": len(payload["candidates"]),
            "submitted": sum(1 for r in results if r["status"] == "submitted"),
            "rejected": sum(1 for r in results if r["status"] == "rejected"),
            "results": results,
            "account": self.broker.account(),
        }
        self._write(self.cfg["execution"]["signal_export"], {
            "date": payload.get("date", ""),
            "models": payload.get("models", []),
            "candidates": payload["candidates"],
        })
        self._write(self.cfg["execution"]["order_export"], summary)
        summary["ledger_file"] = save_ledger(self.cfg, self.ledger)
        return summary

    @staticmethod
    def _write(path: str, payload: Any) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                          encoding="utf-8")

    def run_loop(self) -> None:
        interval = int(self.cfg["execution"].get("loop_interval_seconds", 30))
        while True:
            summary = self.run_once()
            print(f"[{summary['run_at']}] scanned={summary['candidates']} "
                  f"submitted={summary['submitted']} rejected={summary['rejected']}")
            time.sleep(max(5, interval))
