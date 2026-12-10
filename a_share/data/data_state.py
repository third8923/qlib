"""Live data-state marker for an installed qlib dataset.

``_a_share_baseline.json`` is immutable provenance written by the full
installer.  Incremental updates must NOT overwrite it.  Instead this module
maintains a separate ``data_state.json`` next to it so the workbench can show
the real trade date and update mode after either full or incremental writes.
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

STATE_NAME = "data_state.json"


def state_path(qlib_dir: str | Path) -> Path:
    return Path(qlib_dir).expanduser().resolve() / STATE_NAME


def read_state(qlib_dir: str | Path) -> dict[str, Any]:
    path = state_path(qlib_dir)
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def calendar_info(qlib_dir: str | Path) -> dict[str, Any]:
    cal = Path(qlib_dir).expanduser().resolve() / "calendars" / "day.txt"
    if not cal.exists():
        return {"calendar_start": None, "calendar_end": None, "calendar_days": 0}
    lines = [x.strip() for x in cal.read_text(encoding="utf-8").splitlines() if x.strip()]
    return {
        "calendar_start": lines[0] if lines else None,
        "calendar_end": lines[-1] if lines else None,
        "calendar_days": len(lines),
    }


def write_state(qlib_dir: str | Path, payload: dict[str, Any]) -> dict[str, Any]:
    """Merge payload into the live state and append one compact history row."""
    path = state_path(qlib_dir)
    state = read_state(qlib_dir)
    state.update(payload)
    state["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    state.update(calendar_info(qlib_dir))
    history = state.get("history") or []
    row = {
        k: v
        for k, v in payload.items()
        if k
        in {
            "mode",
            "source",
            "last_trade_date",
            "baseline_tag",
            "rows",
            "ok",
            "failed",
            "status",
        }
    }
    row["updated_at"] = state["updated_at"]
    history.append(row)
    state["history"] = history[-60:]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return state
