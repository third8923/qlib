"""Idle-time scheduler for per-model retrain tasks.

The signal board's "生成最新信号" action is deliberately cheap: it regenerates
watchlists from the runs that already exist.  Training is the expensive part,
so models that the planner marks as due are *queued* here and retrained one at
a time only while the task centre is otherwise idle.  This keeps signal
generation responsive and prevents several 10 GB sliding-window jobs from
fighting over RAM.

The queue lives in ``a_share/retrain_queue.json`` so pending work survives a
workbench restart.  The scheduler thread is started explicitly by
``workbench.app.main`` (not at import time), which keeps tests deterministic.
"""
from __future__ import annotations

import json
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from a_share._core import paths

from workbench import paths as wb_paths
from workbench.api import runner

QUEUE_PATH = wb_paths.RETRAIN_QUEUE
_POLL_SECONDS = 15

STATE: dict[str, Any] = {
    "enabled": True,
    "running": False,
    "last_tick": None,
    "last_error": None,
}
_LOCK = threading.RLock()
_THREAD: threading.Thread | None = None
_STOP = threading.Event()

_TERMINAL = {"ok", "failed"}


# ---------------------------------------------------------------------------
# queue persistence
# ---------------------------------------------------------------------------
def _read() -> dict[str, Any]:
    path = Path(QUEUE_PATH)
    if not path.exists():
        return {"items": [], "state": dict(STATE)}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"items": [], "state": dict(STATE)}
    if not isinstance(data, dict):
        return {"items": [], "state": dict(STATE)}
    data.setdefault("items", [])
    return data


def _write(data: dict[str, Any]) -> None:
    path = Path(QUEUE_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def list_queue() -> dict[str, Any]:
    """Queue snapshot with a live scheduler state overlay."""
    data = _read()
    with _LOCK:
        state = {**STATE}
    state["thread_alive"] = bool(_THREAD and _THREAD.is_alive())
    data["state"] = state
    items = data.get("items", [])
    data["counts"] = {
        s: sum(1 for it in items if it.get("status") == s)
        for s in ("pending", "running", "ok", "failed", "cancelled")
    }
    return data


def enqueue(plans: list[dict[str, Any]], topk: int = 30) -> dict[str, Any]:
    """Queue the given model decisions; dedupe models still pending/running.

    ``plans`` items look like the per-model rows from ``build_plan`` (with at
    least ``model_id``, ``scheme`` and ``reasons``).  Re-queueing a failed or
    done model is allowed and creates a fresh item.
    """
    if not isinstance(plans, list):
        raise ValueError("plans must be a list")
    data = _read()
    items = data.setdefault("items", [])
    active = {str(it.get("model_id")) for it in items
              if it.get("status") in {"pending", "running"}}
    added: list[str] = []
    skipped: list[str] = []
    for plan in plans:
        mid = str(plan.get("model_id", ""))
        if not mid:
            continue
        if mid in active:
            skipped.append(mid)
            continue
        items.append({
            "id": uuid.uuid4().hex[:12],
            "model_id": mid,
            "scheme": plan.get("scheme", ""),
            "reasons": plan.get("reasons", []),
            "status": "pending",
            "topk": int(topk),
            "task_id": None,
            "created": datetime.now().isoformat(timespec="seconds"),
            "started": None,
            "finished": None,
        })
        active.add(mid)
        added.append(mid)
    _write(data)
    return {"added": added, "skipped": skipped, "queue": list_queue()}


def cancel(item_id: str) -> dict[str, Any]:
    """Cancel a pending queue item.  A running task cannot be un-submitted."""
    data = _read()
    for item in data.get("items", []):
        if item.get("id") == item_id:
            if item.get("status") != "pending":
                raise ValueError("只能取消等待中的任务；执行中的任务请在任务中心处理")
            item["status"] = "cancelled"
            item["finished"] = datetime.now().isoformat(timespec="seconds")
            _write(data)
            return {"status": "cancelled", "model_id": item.get("model_id")}
    raise ValueError(f"队列项不存在: {item_id}")


def clear_done() -> dict[str, Any]:
    data = _read()
    data["items"] = [it for it in data.get("items", [])
                     if it.get("status") in {"pending", "running"}]
    _write(data)
    return {"kept": len(data["items"])}


def set_enabled(enabled: bool) -> dict[str, Any]:
    with _LOCK:
        STATE["enabled"] = bool(enabled)
    data = _read()
    data["state"] = dict(STATE)
    _write(data)
    return {"enabled": bool(enabled)}


# ---------------------------------------------------------------------------
# scheduler tick
# ---------------------------------------------------------------------------
def _reconcile(data: dict[str, Any]) -> None:
    """Reflect finished runner tasks back into their queue items."""
    changed = False
    for item in data.get("items", []):
        if item.get("status") != "running" or not item.get("task_id"):
            continue
        task = runner.get_task(item["task_id"])
        if task is None:
            # In-memory task handle is gone (workbench restarted).  Fall back to
            # the persisted task log so the item cannot hang forever.
            task = next((t for t in runner.list_tasks(limit=100)
                         if t.get("id") == item["task_id"]), None)
        if not task or task.get("status") not in _TERMINAL:
            continue
        item["status"] = "ok" if task.get("status") == "ok" else "failed"
        item["finished"] = datetime.now().isoformat(timespec="seconds")
        item["returncode"] = task.get("returncode")
        changed = True
    if changed:
        _write(data)


def tick() -> dict[str, Any]:
    """One scheduler pass: reconcile, then start at most one pending retrain."""
    with _LOCK:
        if STATE["running"]:
            return {"skipped": "tick already running"}
        STATE["running"] = True
    try:
        data = _read()
        _reconcile(data)
        with _LOCK:
            enabled = STATE["enabled"]
        with runner._LOCK:
            busy = any(t.get("status") == "running" for t in runner.TASKS.values())
        # A queue item already running also means busy: after a workbench
        # restart runner.TASKS is empty even though a retrain task is in flight.
        queue_running = any(it.get("status") == "running"
                            for it in data.get("items", []))
        busy = busy or queue_running
        if not enabled or busy:
            return {"enabled": enabled, "busy": busy, "started": None}
        pending = next((it for it in data.get("items", [])
                        if it.get("status") == "pending"), None)
        if pending is None:
            return {"enabled": enabled, "busy": busy, "started": None}
        params = {"models": pending["model_id"], "topk": int(pending.get("topk") or 30)}
        task = runner.run_task("refresh_signals", params)
        pending["status"] = "running"
        pending["task_id"] = task["id"]
        pending["started"] = datetime.now().isoformat(timespec="seconds")
        _write(data)
        return {"enabled": enabled, "busy": False,
                "started": {"model_id": pending["model_id"], "task_id": task["id"]}}
    except Exception as exc:  # noqa: BLE001 - keep the scheduler thread alive
        with _LOCK:
            STATE["last_error"] = f"{type(exc).__name__}: {exc}"
        return {"error": str(exc)}
    finally:
        with _LOCK:
            STATE["running"] = False
            STATE["last_tick"] = datetime.now().isoformat(timespec="seconds")


def _loop() -> None:
    while not _STOP.wait(_POLL_SECONDS):
        tick()


def start() -> None:
    """Start the background scheduler thread (idempotent)."""
    global _THREAD
    with _LOCK:
        if _THREAD and _THREAD.is_alive():
            return
        _STOP.clear()
        _THREAD = threading.Thread(target=_loop, name="retrain-scheduler", daemon=True)
        _THREAD.start()


def stop() -> None:
    _STOP.set()
