"""Tests for the retrain decision state machine.

``evaluate`` is a pure function: it reads the calendar and the persisted state
but writes nothing.  These tests pin the trigger semantics described in the
module docstring and in ``a_share/config/retrain_policy.yaml``.
"""
from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from a_share import auto_retrain as ar


@pytest.fixture
def policy():
    return {
        "quarterly": True,
        "min_new_days": 20,
        "degrade_window": 2,
        "ic_floor": 0.02,
        "cooldown_days": 0,          # disabled unless a test opts in
        "provider_uri": "",          # filled per test with the fake dataset
        "base_config": "a_share/config/generated/label5d_rank_lgbm.yaml",
    }


@pytest.fixture
def state():
    return {"last_train": None, "last_run_id": None, "train_history": []}


def _evaluate(policy, state, dataset):
    policy = {**policy, "provider_uri": str(dataset)}
    return ar.evaluate(policy, state)


# ---------------------------------------------------------------------------
# quarterly trigger
# ---------------------------------------------------------------------------
def test_first_ever_run_does_not_fire_the_quarterly_trigger(policy, state, calendar_dataset):
    decision = _evaluate(policy, state, calendar_dataset)
    assert decision["quarter"] == "2026Q4"
    assert decision["due"] is False
    assert decision["reasons"] == []


def test_quarter_change_fires(policy, state, calendar_dataset):
    state["last_quarter"] = "2026Q3"
    state["data_end_at_train"] = "2026-12-01"
    decision = _evaluate(policy, state, calendar_dataset)
    triggers = [r["trigger"] for r in decision["reasons"]]
    assert "quarterly" in triggers
    assert decision["due"] is True


def test_quarterly_trigger_can_be_disabled(policy, state, calendar_dataset):
    policy["quarterly"] = False
    policy["min_new_days"] = 0
    state["last_quarter"] = "2026Q3"
    decision = _evaluate(policy, state, calendar_dataset)
    assert decision["due"] is False


# ---------------------------------------------------------------------------
# data accumulation trigger
# ---------------------------------------------------------------------------
def test_data_trigger_fires_at_the_threshold(policy, state, calendar_dataset):
    state["last_quarter"] = "2026Q4"
    policy["min_new_days"] = 3
    state["data_end_at_train"] = "2026-10-08"   # 2 newer days in the fixture
    decision = _evaluate(policy, state, calendar_dataset)
    assert decision["new_days"] == 2
    assert all(r["trigger"] != "data" for r in decision["reasons"])

    policy["min_new_days"] = 2
    decision = _evaluate(policy, state, calendar_dataset)
    assert any(r["trigger"] == "data" for r in decision["reasons"])


def test_data_trigger_is_disabled_at_zero(policy, state, calendar_dataset):
    state["last_quarter"] = "2026Q4"
    state["data_end_at_train"] = "2020-01-01"
    policy["min_new_days"] = 0
    decision = _evaluate(policy, state, calendar_dataset)
    assert all(r["trigger"] != "data" for r in decision["reasons"])


# ---------------------------------------------------------------------------
# performance triggers
# ---------------------------------------------------------------------------
def test_declining_ic_fires_the_degradation_trigger(policy, state, calendar_dataset):
    state["last_quarter"] = "2026Q4"
    policy["min_new_days"] = 0
    state["train_history"] = [{"IC": 0.05}, {"IC": 0.04}, {"IC": 0.03}]
    decision = _evaluate(policy, state, calendar_dataset)
    assert any(r["trigger"] == "degradation" for r in decision["reasons"])


def test_a_recovery_does_not_fire_degradation(policy, state, calendar_dataset):
    """The check looks at the last ``degrade_window`` folds only.

    A dip followed by a recovery must not fire it, even though an earlier fold
    was higher than a later one.
    """
    state["last_quarter"] = "2026Q4"
    policy["min_new_days"] = 0
    policy["ic_floor"] = 0.0
    state["train_history"] = [{"IC": 0.06}, {"IC": 0.04}, {"IC": 0.05}]
    decision = _evaluate(policy, state, calendar_dataset)
    assert all(r["trigger"] != "degradation" for r in decision["reasons"])


def test_ic_floor_fires(policy, state, calendar_dataset):
    state["last_quarter"] = "2026Q4"
    policy["min_new_days"] = 0
    state["train_history"] = [{"IC": 0.01}]
    decision = _evaluate(policy, state, calendar_dataset)
    assert any(r["trigger"] == "ic_floor" for r in decision["reasons"])


# ---------------------------------------------------------------------------
# cooldown veto
# ---------------------------------------------------------------------------
def test_cooldown_vetoes_a_non_forced_trigger(policy, state, calendar_dataset):
    state["last_quarter"] = "2026Q3"
    state["data_end_at_train"] = "2026-12-01"
    state["last_train"] = (datetime.now() - timedelta(days=1)).isoformat()
    policy["cooldown_days"] = 14
    decision = _evaluate(policy, state, calendar_dataset)
    assert decision["cooldown_vetoed"] is True
    assert decision["due"] is False
    assert any(r["trigger"] == "cooldown" for r in decision["reasons"])


def test_cooldown_expiry_allows_the_retrain(policy, state, calendar_dataset):
    state["last_quarter"] = "2026Q3"
    state["data_end_at_train"] = "2026-12-01"
    state["last_train"] = (datetime.now() - timedelta(days=30)).isoformat()
    policy["cooldown_days"] = 14
    decision = _evaluate(policy, state, calendar_dataset)
    assert decision["cooldown_vetoed"] is False
    assert decision["due"] is True


# ---------------------------------------------------------------------------
# policy / state persistence
# ---------------------------------------------------------------------------
def test_load_policy_merges_defaults(tmp_path, monkeypatch):
    path = tmp_path / "policy.yaml"
    path.write_text("min_new_days: 5\nquarterly: false\n", encoding="utf-8")
    policy = ar.load_policy(path)
    assert policy["min_new_days"] == 5
    assert policy["quarterly"] is False
    # Unspecified keys fall back to the documented defaults.
    assert policy["cooldown_days"] == ar.DEFAULT_POLICY["cooldown_days"]
    assert policy["watchlist_topk"] == ar.DEFAULT_POLICY["watchlist_topk"]


def test_load_policy_missing_file_returns_defaults(tmp_path):
    assert ar.load_policy(tmp_path / "absent.yaml") == ar.DEFAULT_POLICY


def test_load_state_defaults_and_roundtrip(tmp_path):
    state_path = tmp_path / "state.json"
    assert ar.load_state(state_path) == {
        "last_train": None, "last_run_id": None, "train_history": [],
    }
    ar.save_state({"last_train": "2026-01-01T00:00:00"}, state_path)
    assert ar.load_state(state_path)["last_train"] == "2026-01-01T00:00:00"


def test_load_state_tolerates_corrupt_json(tmp_path):
    state_path = tmp_path / "state.json"
    state_path.write_text("{oops", encoding="utf-8")
    assert ar.load_state(state_path)["train_history"] == []


def test_append_history_adds_a_timestamp(tmp_path):
    import json

    history = tmp_path / "history.jsonl"
    ar.append_history({"action": "check"}, history)
    ar.append_history({"action": "check", "timestamp": "fixed"}, history)
    lines = [json.loads(x) for x in history.read_text(encoding="utf-8").splitlines()]
    assert lines[0]["action"] == "check"
    assert lines[0]["timestamp"]
    assert lines[1]["timestamp"] == "fixed"


def test_current_quarter_alias():
    assert ar.current_quarter("2026-11-27") == "2026Q4"


def test_latest_fold_metrics_picks_the_newest_successful_row(tmp_path, monkeypatch):
    ledger = tmp_path / "walkforward_results.csv"
    ledger.write_text(
        "timestamp,fold,model_id,status,IC\n"
        "2026-01-01 00:00:00,live_2026Q4,lgbm_alpha158,failed(),\n"
        "2026-01-02 00:00:00,live_2026Q4,lgbm_alpha158,ok,0.03\n"
        "2026-01-03 00:00:00,live_2026Q4,lgbm_alpha158,ok,0.05\n"
        "2026-01-04 00:00:00,wf_2024,lgbm_alpha158,ok,0.09\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(ar.walk_forward, "RESULTS", ledger)
    row = ar.latest_fold_metrics("live_2026Q4")
    assert row["IC"] == "0.05"
    assert ar.latest_fold_metrics("missing_fold") == {}
