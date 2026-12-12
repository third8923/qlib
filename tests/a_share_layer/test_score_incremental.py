"""Tests for incremental (no-retrain) scoring.

These pin the parts that can be tested without loading qlib's heavy Alpha158
feature engine: date windows, pred.pkl merging, model predict dispatch, run
discovery and the batch orchestration.  The numerical equivalence with a full
training run is validated separately against real artifacts.
"""
from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

from a_share import score_incremental as si


# ---------------------------------------------------------------------------
# date windows
# ---------------------------------------------------------------------------
def test_window_start_returns_lookback_trading_days(monkeypatch):
    cal = [f"2026-12-{d:02d}" for d in range(1, 20)]
    assert si._window_start("2026-12-15", cal) == "2026-12-01"  # 15 days <= 80


def test_window_start_clamps_to_first_day(monkeypatch):
    cal = ["2026-12-01", "2026-12-02"]
    assert si._window_start("2026-12-02", cal) == "2026-12-01"


def test_pred_max_date():
    idx = pd.MultiIndex.from_product(
        [["2026-12-09", "2026-12-10"], ["SH600000", "SH600001"]],
        names=["datetime", "instrument"],
    )
    pred = pd.DataFrame({"score": [0.1, 0.2, 0.3, 0.4]}, index=idx)
    assert si._pred_max_date(pred) == "2026-12-10"


# ---------------------------------------------------------------------------
# merge_pred
# ---------------------------------------------------------------------------
def _pred(dates_: list[str], codes: list[str], vals: list[float]) -> pd.DataFrame:
    idx = pd.MultiIndex.from_product([dates_, codes], names=["datetime", "instrument"])
    return pd.DataFrame({"score": vals}, index=idx)


def test_merge_pred_appends_new_date():
    pred = _pred(["2026-12-10"], ["SH600000", "SH600001"], [0.1, 0.2])
    new_idx = pd.MultiIndex.from_product([["2026-12-11"], ["SH600000", "SH600001"]],
                                         names=["datetime", "instrument"])
    new = pd.DataFrame({"score": [0.5, 0.6]}, index=new_idx)
    merged = si.merge_pred(pred, new)
    dates_ = pd.to_datetime(merged.index.get_level_values(0)).strftime("%Y-%m-%d")
    assert set(dates_) == {"2026-12-10", "2026-12-11"}
    assert len(merged) == 4


def test_merge_pred_overwrites_existing_date_not_duplicate():
    pred = _pred(["2026-12-10"], ["SH600000"], [0.1])
    new_idx = pd.MultiIndex.from_product([["2026-12-10"], ["SH600000"]],
                                         names=["datetime", "instrument"])
    new = pd.DataFrame({"score": [0.9]}, index=new_idx)
    merged = si.merge_pred(pred, new)
    assert len(merged) == 1
    assert merged["score"].iloc[0] == pytest.approx(0.9)


def test_merge_pred_normalizes_score_dtype_and_name():
    pred = _pred(["2026-12-10"], ["SH600000"], [0.1])
    new_idx = pd.MultiIndex.from_product([["2026-12-11"], ["SH600000"]],
                                         names=["datetime", "instrument"])
    new = pd.DataFrame({"prediction": [0.7]}, index=new_idx)
    merged = si.merge_pred(pred, new)
    assert list(merged.columns) == ["score"]
    assert merged["score"].iloc[-1] == pytest.approx(0.7)


def test_merge_pred_empty_pred():
    new_idx = pd.MultiIndex.from_product([["2026-12-11"], ["SH600000"]],
                                         names=["datetime", "instrument"])
    new = pd.DataFrame({"score": [0.7]}, index=new_idx)
    merged = si.merge_pred(pd.DataFrame(), new)
    assert len(merged) == 1


# ---------------------------------------------------------------------------
# predict dispatch
# ---------------------------------------------------------------------------
class _TreeLike:
    def predict(self, dataset, segment="test"):
        return f"tree:{segment}"


class _TSLike:
    def predict(self, dataset):
        return "ts"


def test_predict_passes_segment_for_tree_models():
    assert si._predict(_TreeLike(), object()) == "tree:test"


def test_predict_omits_segment_for_ts_models():
    assert si._predict(_TSLike(), object()) == "ts"


# ---------------------------------------------------------------------------
# score_all orchestration
# ---------------------------------------------------------------------------
def _fake_run(run_id: str):
    return SimpleNamespace(run_id=run_id, experiment_name="a_share_model_x_topk50_drop5",
                           pred_path=pd.NaT)


def test_score_all_skips_up_to_date_and_reports(monkeypatch, capsys):
    run = _fake_run("run1")
    pred = _pred(["2026-12-11"], ["SH600000"], [0.1])
    monkeypatch.setattr(si, "latest_data_date", lambda *a, **k: "2026-12-11")
    monkeypatch.setattr(si, "_model_runs", lambda *a, **k: {"lgbm_alpha158": run})
    monkeypatch.setattr(si, "_load_artifacts", lambda *a, **k: (None, None, pred))

    payload = si.score_all(models=["lgbm_alpha158"], end="2026-12-11")
    assert payload["ok"] == 1 and payload["failed"] == 0
    assert payload["results"][0]["status"] == "up_to_date"


def test_ts_models_are_skipped_as_needs_retrain(monkeypatch):
    """TS models cannot be scored incrementally (5-day future label at edge)."""
    run = _fake_run("r1")
    monkeypatch.setattr(si, "_model_runs", lambda *a, **k: {"gru_alpha158_ts": run})
    called = {"n": 0}
    monkeypatch.setattr(si, "_load_artifacts",
                        lambda *a, **k: (_ for _ in ()).throw(
                            AssertionError("should not load artifacts for TS")))

    payload = si.score_all(models=["gru_alpha158_ts"], end="2026-12-11")
    assert payload["ok"] == 0 and payload["failed"] == 0 and payload["skipped"] == 1
    r = payload["results"][0]
    assert r["status"] == "needs_retrain"
    assert "重训" in r["reason"]


def test_score_all_dry_run_does_not_write(monkeypatch):
    run = _fake_run("run1")
    pred = _pred(["2026-12-10"], ["SH600000"], [0.1])
    monkeypatch.setattr(si, "_model_runs", lambda *a, **k: {"lgbm_alpha158": run})
    monkeypatch.setattr(si, "_load_artifacts", lambda *a, **k: (None, None, pred))
    called = {"n": 0}
    monkeypatch.setattr(si, "score_one", lambda *a, **k: called.update(n=called["n"] + 1))

    payload = si.score_all(models=["lgbm_alpha158"], end="2026-12-11", dry_run=True)
    assert payload["results"][0]["status"] == "would_score"
    assert called["n"] == 0


def test_score_all_reports_per_model_failure(monkeypatch):
    runs = {"lgbm_alpha158": _fake_run("r1"), "xgb_alpha158": _fake_run("r2")}
    old = _pred(["2026-12-10"], ["SH600000"], [0.1])
    monkeypatch.setattr(si, "_model_runs", lambda *a, **k: runs)
    monkeypatch.setattr(si, "_load_artifacts", lambda *a, **k: (None, None, old.copy()))

    def fake_score(run, mid, target, provider=None):
        if mid == "xgb_alpha158":
            raise RuntimeError("boom")
        idx = pd.MultiIndex.from_product([[target], ["SH600000"]],
                                         names=["datetime", "instrument"])
        return pd.DataFrame({"score": [0.5]}, index=idx)

    monkeypatch.setattr(si, "score_one", fake_score)
    monkeypatch.setattr(si, "save_pred_and_return", lambda run, pred, new: si.merge_pred(pred, new))
    monkeypatch.setattr(si, "save_pred", lambda *a, **k: None)
    import a_share.model_signals as ms
    monkeypatch.setattr(ms, "generate_signal",
                        lambda *a, **k: {"date": "2026-12-11", "rows": 1})

    payload = si.score_all(models=list(runs), end="2026-12-11")
    by_id = {r["model_id"]: r for r in payload["results"]}
    assert by_id["lgbm_alpha158"]["status"] == "scored"
    assert by_id["xgb_alpha158"]["status"] == "error"
    assert "boom" in by_id["xgb_alpha158"]["error"]
