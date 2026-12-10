"""Idle retrain scheduler: queue persistence, dedupe, cancel, reconciliation."""
from __future__ import annotations

import json

import pytest

from workbench.api import scheduler as sched


@pytest.fixture
def queue(tmp_path, monkeypatch):
    path = tmp_path / "retrain_queue.json"
    monkeypatch.setattr(sched, "QUEUE_PATH", path)
    # Isolate scheduler state between tests (STATE is a dict).
    monkeypatch.setitem(sched.STATE, "enabled", True)
    monkeypatch.setitem(sched.STATE, "running", False)
    return path


def _plan(mid, reasons=None):
    return {"model_id": mid, "scheme": "balanced", "reasons": reasons or []}


def test_enqueue_dedupes_pending(queue):
    r = sched.enqueue([_plan("m1")])
    assert r["added"] == ["m1"]
    r2 = sched.enqueue([_plan("m1")])
    assert r2["skipped"] == ["m1"]
    assert sched.list_queue()["counts"]["pending"] == 1


def test_enqueue_skips_running(queue):
    sched.enqueue([_plan("m1")])
    data = sched._read()
    data["items"][0]["status"] = "running"
    sched._write(data)
    r = sched.enqueue([_plan("m1")])
    assert r["skipped"] == ["m1"]


def test_enqueue_allows_retry_after_failed(queue):
    sched.enqueue([_plan("m1")])
    data = sched._read()
    data["items"][0]["status"] = "failed"
    sched._write(data)
    r = sched.enqueue([_plan("m1")])
    assert r["added"] == ["m1"]


def test_cancel_only_pending(queue):
    r = sched.enqueue([_plan("m1")])
    item_id = json.loads(queue.read_text())["items"][0]["id"]
    assert sched.cancel(item_id)["status"] == "cancelled"
    data = sched._read()
    data["items"][0]["status"] = "running"
    sched._write(data)
    with pytest.raises(ValueError):
        sched.cancel(item_id)


def test_clear_done_keeps_active(queue):
    sched.enqueue([_plan("m1"), _plan("m2")])
    data = sched._read()
    data["items"][0]["status"] = "ok"
    sched._write(data)
    r = sched.clear_done()
    assert r["kept"] == 1
    assert sched.list_queue()["counts"]["pending"] == 1


def test_tick_starts_one_task_when_idle(queue, monkeypatch):
    from workbench.api import runner

    sched.enqueue([_plan("m1"), _plan("m2")])
    monkeypatch.setattr(runner, "TASKS", {})
    monkeypatch.setattr(sched, "_reconcile", lambda data: None)
    started = []

    def fake_run(kind, params):
        started.append((kind, params))
        return {"id": "task123"}

    monkeypatch.setattr(sched.runner, "run_task", fake_run)
    out = sched.tick()
    assert out["started"]["model_id"] == "m1"
    assert started == [("refresh_signals", {"models": "m1", "topk": 30})]
    data = sched._read()
    assert data["items"][0]["status"] == "running"
    assert data["items"][0]["task_id"] == "task123"
    # second tick while the first task is "running" in the queue does nothing
    assert sched.tick()["started"] is None


def test_tick_respects_disabled_and_busy(queue, monkeypatch):
    from workbench.api import runner

    sched.enqueue([_plan("m1")])
    monkeypatch.setattr(sched, "_reconcile", lambda data: None)
    monkeypatch.setattr(runner, "TASKS", {"x": {"status": "running"}})
    assert sched.tick()["busy"] is True
    monkeypatch.setattr(runner, "TASKS", {})
    sched.set_enabled(False)
    assert sched.tick()["enabled"] is False


def test_reconcile_marks_finished_tasks(queue, monkeypatch):
    from workbench.api import runner

    sched.enqueue([_plan("m1")])
    data = sched._read()
    data["items"][0].update({"status": "running", "task_id": "t1"})
    sched._write(data)
    monkeypatch.setattr(runner, "get_task", lambda tid: {"id": tid, "status": "ok", "returncode": 0})
    sched._reconcile(sched._read())
    item = sched._read()["items"][0]
    assert item["status"] == "ok"
    assert item["returncode"] == 0
