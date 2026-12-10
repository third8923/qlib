"""Tests for the parallel signal-refresh path.

The refresh used to train 7 models strictly one after another.  Each model's
cost is dominated by qlib's single-threaded feature construction, so on a
multi-core machine that serialization wasted most of the CPU.  These tests pin
the concurrency contract without training anything.
"""
from __future__ import annotations

import time
from typing import Any

import pytest

from a_share import refresh_signals as rs


def test_default_jobs_is_above_one():
    # Serial is the bug; the default must actually overlap work.
    assert rs.DEFAULT_JOBS > 1


def test_parallel_runs_models_concurrently(monkeypatch):
    """With jobs>1 the trainings must overlap, not queue up."""
    active = {"now": 0, "peak": 0}
    import threading

    lock = threading.Lock()

    def fake_train(model_id: str, *, test_end: str, **kwargs: Any):
        with lock:
            active["now"] += 1
            active["peak"] = max(active["peak"], active["now"])
        time.sleep(0.15)
        with lock:
            active["now"] -= 1
        return {"model_id": model_id, "run_id": f"run_{model_id}"}

    monkeypatch.setattr(rs.zoo, "train_model", fake_train)
    monkeypatch.setattr(rs, "generate_signal", _fake_generate, raising=False)
    import a_share.model_signals as ms
    monkeypatch.setattr(ms, "generate_signal", _fake_generate)

    results = rs.refresh_parallel(["m1", "m2", "m3"], "2026-12-04", 10, jobs=3)
    assert len(results) == 3
    assert active["peak"] > 1, "trainings did not overlap"
    assert all("error" not in r for r in results)


def _fake_generate(run_id: str, *, model_id: str = "", topk: int = 30, **kwargs):
    return {"date": "2026-12-04", "file": f"{model_id}_2026-12-04.csv",
            "rows": topk, "run_id": run_id}


def test_jobs_one_stays_serial(monkeypatch):
    order: list[str] = []

    def fake_train(model_id: str, *, test_end: str, **kwargs: Any):
        order.append(model_id)
        return {"model_id": model_id, "run_id": f"run_{model_id}"}

    monkeypatch.setattr(rs.zoo, "train_model", fake_train)
    import a_share.model_signals as ms
    monkeypatch.setattr(ms, "generate_signal", _fake_generate)

    rs.refresh_parallel(["a", "b"], "2026-12-04", 5, jobs=1)
    assert order == ["a", "b"]


def test_parallel_caps_jobs_at_model_count(monkeypatch):
    def fake_train(model_id: str, *, test_end: str, **kwargs: Any):
        return {"model_id": model_id, "run_id": f"run_{model_id}"}

    monkeypatch.setattr(rs.zoo, "train_model", fake_train)
    import a_share.model_signals as ms
    monkeypatch.setattr(ms, "generate_signal", _fake_generate)

    # jobs=8 with 2 models must not blow up or spin up 8 workers.
    results = rs.refresh_parallel(["a", "b"], "2026-12-04", 5, jobs=8)
    assert len(results) == 2


def test_one_failed_model_does_not_abort_the_batch(monkeypatch):
    def fake_train(model_id: str, *, test_end: str, **kwargs: Any):
        if model_id == "bad":
            raise RuntimeError("boom")
        return {"model_id": model_id, "run_id": f"run_{model_id}"}

    monkeypatch.setattr(rs.zoo, "train_model", fake_train)
    import a_share.model_signals as ms
    monkeypatch.setattr(ms, "generate_signal", _fake_generate)

    results = rs.refresh_parallel(["good", "bad", "also_good"], "2026-12-04", 5, jobs=2)
    by_id = {r["model_id"]: r for r in results}
    assert "error" in by_id["bad"]
    assert "error" not in by_id["good"]
    assert "error" not in by_id["also_good"]


def test_signal_generation_failure_is_reported_per_model(monkeypatch):
    def fake_train(model_id: str, *, test_end: str, **kwargs: Any):
        return {"model_id": model_id, "run_id": f"run_{model_id}"}

    def boom_generate(run_id: str, **kwargs: Any):
        if kwargs.get("model_id") == "bad":
            raise RuntimeError("no pred.pkl")
        return {"date": "2026-12-04", "file": "x.csv", "rows": 1}

    monkeypatch.setattr(rs.zoo, "train_model", fake_train)
    import a_share.model_signals as ms
    monkeypatch.setattr(ms, "generate_signal", boom_generate)

    results = rs.refresh_parallel(["good", "bad"], "2026-12-04", 5, jobs=1)
    by_id = {r["model_id"]: r for r in results}
    assert "error" in by_id["bad"]
    assert "error" not in by_id["good"]


def test_train_one_never_raises(monkeypatch):
    def fake_train(*args: Any, **kwargs: Any):
        raise FileNotFoundError("dataset missing")

    monkeypatch.setattr(rs.zoo, "train_model", fake_train)
    result = rs._train_one("m", "2026-12-04", 10)
    assert "error" in result
    assert "dataset missing" in result["error"]


def test_train_one_reports_a_missing_run_id(monkeypatch):
    monkeypatch.setattr(rs.zoo, "train_model",
                        lambda *a, **k: {"model_id": "m"})  # no run_id
    result = rs._train_one("m", "2026-12-04", 10)
    assert "error" in result


# ---------------------------------------------------------------------------
# memory-aware concurrency cap
# ---------------------------------------------------------------------------
def test_is_ts_model():
    assert rs.is_ts_model("gru_alpha158_ts") is True
    assert rs.is_ts_model("transformer_alpha158_ts") is True
    assert rs.is_ts_model("mgt_dee") is True
    assert rs.is_ts_model("lgbm_alpha158") is False
    assert rs.is_ts_model("does_not_exist") is False


def test_all_ts_batch_is_capped():
    """Three sliding-window models would need ~10 GB each; cap them to serial."""
    models = ["gru_alpha158_ts", "transformer_alpha158_ts", "mgt_dee"]
    jobs, note = rs.effective_jobs(models, 3)
    assert jobs == rs.TS_MODEL_MAX_JOBS
    assert note and "TSDatasetH" in note


def test_mixed_batch_keeps_requested_concurrency():
    """Cheap DatasetH models can fill the free slots, so do not throttle."""
    models = ["lgbm_alpha158", "xgb_alpha158", "gru_alpha158_ts"]
    jobs, note = rs.effective_jobs(models, 3)
    assert jobs == 3
    assert note is None


def test_all_dataset_h_batch_keeps_requested_concurrency():
    jobs, note = rs.effective_jobs(["lgbm_alpha158", "xgb_alpha158"], 2)
    assert jobs == 2
    assert note is None


def test_jobs_one_is_never_flagged():
    jobs, note = rs.effective_jobs(["gru_alpha158_ts"], 1)
    assert jobs == 1
    assert note is None


def test_ts_cap_is_configurable(monkeypatch):
    monkeypatch.setattr(rs, "TS_MODEL_MAX_JOBS", 2)
    jobs, note = rs.effective_jobs(["gru_alpha158_ts", "mgt_dee"], 4)
    assert jobs == 2
    assert note is not None


# ---------------------------------------------------------------------------
# epoch budgets
# ---------------------------------------------------------------------------
def test_neural_models_get_capped_epoch_budgets():
    """The registry defaults to 80 epochs; a refresh must not inherit that."""
    for model_id in ("gru_alpha158_ts", "transformer_alpha158_ts", "mgt_dee"):
        overrides = rs.refresh_overrides(model_id)
        assert overrides is not None
        assert overrides["n_epochs"] <= 12
        assert overrides["early_stop"] <= 4


def test_tree_and_linear_models_keep_registry_defaults():
    for model_id in ("lgbm_alpha158", "xgb_alpha158", "catboost_alpha158",
                     "linear_alpha158"):
        assert rs.refresh_overrides(model_id) is None


def test_unknown_model_has_no_overrides():
    assert rs.refresh_overrides("does_not_exist") is None


def test_train_one_passes_overrides_to_the_runner(monkeypatch):
    captured: dict[str, Any] = {}

    def fake_train(model_id: str, *, test_end: str, overrides=None, **kwargs: Any):
        captured["model_id"] = model_id
        captured["overrides"] = overrides
        return {"model_id": model_id, "run_id": "run1"}

    monkeypatch.setattr(rs.zoo, "train_model", fake_train)
    import a_share.model_signals as ms
    monkeypatch.setattr(ms, "generate_signal", _fake_generate)

    rs._train_one("mgt_dee", "2026-12-04", 10)
    assert captured["overrides"] == rs.NEURAL_REFRESH_OVERRIDES["mgt_dee"]
    assert captured["overrides"]["n_epochs"] == 12


# ---------------------------------------------------------------------------
# signal date resolution
# ---------------------------------------------------------------------------
class _FixedDatetime:
    @staticmethod
    def now():
        class _Value:
            @staticmethod
            def strftime(fmt: str) -> str:
                return "2026-12-10"
        return _Value()


def _patch_calendar(monkeypatch, days: list[str], marker: str) -> None:
    monkeypatch.setattr(rs.dates, "read_calendar", lambda *a, **k: days)
    monkeypatch.setattr(rs.dates, "latest_trade_date", lambda *a, **k: marker)
    monkeypatch.setattr(rs, "datetime", _FixedDatetime)


def test_latest_trade_date_prefers_marker_when_calendar_has_the_bar(monkeypatch):
    _patch_calendar(monkeypatch,
                    ["2026-12-08", "2026-12-09", "2026-12-10"],
                    "2026-12-10")
    assert rs.latest_trade_date() == "2026-12-10"


def test_latest_trade_date_caps_stale_marker_at_calendar_end(monkeypatch):
    _patch_calendar(monkeypatch, ["2026-12-08", "2026-12-09"], "2026-12-10")
    assert rs.latest_trade_date() == "2026-12-09"


def test_latest_trade_date_ignores_future_marker(monkeypatch):
    _patch_calendar(monkeypatch,
                    ["2026-12-09", "2026-12-10", "2026-12-11"],
                    "2026-12-11")
    assert rs.latest_trade_date() == "2026-12-10"


def test_resolve_signal_end_defaults_to_latest_data_date(monkeypatch):
    _patch_calendar(monkeypatch,
                    ["2026-12-08", "2026-12-09", "2026-12-10"],
                    "2026-12-10")
    end, note = rs.resolve_signal_end("")
    assert end == "2026-12-10"
    assert "默认" in note


def test_resolve_signal_end_caps_requested_future_date(monkeypatch):
    _patch_calendar(monkeypatch,
                    ["2026-12-08", "2026-12-09", "2026-12-10"],
                    "2026-12-10")
    end, note = rs.resolve_signal_end("2026-12-11")
    assert end == "2026-12-10"
    assert "尚无行情" in note


def test_resolve_signal_end_keeps_an_available_requested_date(monkeypatch):
    _patch_calendar(monkeypatch,
                    ["2026-12-08", "2026-12-09", "2026-12-10"],
                    "2026-12-10")
    assert rs.resolve_signal_end("2026-12-09") == ("2026-12-09", "")
