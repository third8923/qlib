"""Compliant broker-sandbox export adapter.

The local engine writes orders to a JSON file.  A strategy uploaded into the
broker's QMT/PTrade sandbox reads that file (via the broker's research
directory upload) and places the real order inside the regulated environment.
No external process sends orders directly.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from live_trading.broker.base import Broker, Order


class SandboxExportBroker(Broker):
    name = "sandbox_export"

    def __init__(self, export_dir: str | Path, profile: dict[str, Any]) -> None:
        self.export_dir = Path(export_dir)
        self.export_dir.mkdir(parents=True, exist_ok=True)
        self.profile = profile
        self.path = self.export_dir / "signal.json"

    def submit(self, order: Order) -> dict[str, Any]:
        payload = {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "broker": self.profile.get("broker", ""),
            "channel": self.profile.get("channel", ""),
            "account": self.profile.get("account", ""),
            "dry_run": self.profile.get("dry_run", True),
            "order": order.as_dict(),
        }
        if self.path.exists():
            try:
                history = json.loads(self.path.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001 - start fresh on corrupt state
                history = {"orders": []}
        else:
            history = {"orders": []}
        history.setdefault("orders", []).append(payload)
        history["latest"] = payload
        self.path.write_text(json.dumps(history, ensure_ascii=False, indent=2),
                             encoding="utf-8")
        return {"status": "exported", "file": str(self.path),
                "order_id": len(history["orders"])}

    def info(self) -> dict[str, Any]:
        return {"profile": self.profile.get("name", ""),
                "note": self.profile.get("upload_note", ""),
                "signal_file": str(self.path)}
