"""Per-model retrain strategy engine: pure decisions + market presets."""
from __future__ import annotations

import pytest

from a_share import retrain_planner as rp


CAL = ["2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04",
       "2026-12-07", "2026-12-08", "2026-12-09", "2026-12-10"]


# ---- market regime --------------------------------------------------------
def test_classify_bull_bear_range_volatile():
    up = [10 * (1.01 ** i) for i in range(30)]
    down = [10 * (0.99 ** i) for i in range(30)]
    flat = [10 + (0.1 if i % 2 else -0.1) for i in range(30)]
    wild = [10, 8, 12, 7, 13, 6, 14, 5] * 4
    assert rp.classify_market(up)["regime"] == "bull"
    assert rp.classify_market(down)["regime"] == "bear"
    assert rp.classify_market(flat)["regime"] == "range"
    assert rp.classify_market(wild)["regime"] == "volatile"


def test_classify_market_short_series_is_unknown():
    assert rp.classify_market([1, 2])["regime"] == "unknown"


def test_regime_maps_to_preset():
    assert rp.REGIME_SCHEME["bull"] == "momentum"
    assert rp.REGIME_SCHEME["bear"] == "defensive"
    assert rp.REGIME_SCHEME["range"] == "balanced"
    assert rp.REGIME_SCHEME["volatile"] == "event"


# ---- scheme resolution ----------------------------------------------------
def test_effective_scheme_explicit_beats_auto():
    cfg = {"model_strategies": {"lgbm_alpha158": "defensive"}}
    assert rp.effective_scheme("lgbm_alpha158", cfg, "momentum") == "defensive"
    assert rp.effective_scheme("xgb_alpha158", cfg, "momentum") == "momentum"


def test_effective_scheme_auto_without_market_uses_default():
    cfg = {"follow_market": False, "auto_scheme": "event"}
    assert rp.effective_scheme("any", cfg, "momentum") == "event"


def test_model_overrides_apply_on_top_of_scheme():
    cfg = {"model_overrides": {"m": {"min_new_days": 3}}}
    th = rp.scheme_thresholds("m", "defensive", cfg)
    assert th["min_new_days"] == 3
    assert th["cooldown_days"] == rp.SCHEMES["defensive"]["cooldown_days"]


def test_save_config_rejects_unknown_scheme(tmp_path):
    with pytest.raises(ValueError):
        rp.save_config({"model_strategies": {"m": "bogus"}}, tmp_path / "s.yaml")


def test_save_config_roundtrip(tmp_path):
    path = tmp_path / "s.yaml"
    rp.save_config({"auto_scheme": "event", "model_strategies": {"m": "defensive"}}, path)
    cfg = rp.load_config(path)
    assert cfg["auto_scheme"] == "event"
    assert cfg["model_strategies"]["m"] == "defensive"


# ---- per-model decision ---------------------------------------------------
def _decide(signal_date, *, scheme="balanced", signal="2026-12-10", ics=None,
            last_train="2026-11-29T01:36:54"):
    return rp.compare_one(
        "m", signal_date=signal_date, data_end=signal, calendar=CAL,
        last_train=last_train, scheme_id=scheme,
        thresholds=rp.scheme_thresholds("m", scheme, rp.load_config()),
        ics=ics or [0.05],
    )


def test_fresh_signal_not_due():
    d = _decide("2026-12-10")
    assert d["needs_retrain"] is False
    assert d["signal_lag_days"] == 0


def test_stale_signal_due_even_in_cooldown():
    """The exact bug: a stale signal must not be suppressed by cooldown."""
    d = _decide("2026-12-04")
    assert d["signal_stale"] is True
    assert d["needs_retrain"] is True
    assert d["cooldown_vetoed"] is False
    assert any("落后" in r for r in d["reasons"])


def test_no_signal_due():
    d = _decide("")
    assert d["needs_retrain"] is True
    assert d["signal_stale"] is True


def test_ic_drift_vetoed_by_cooldown():
    """IC-only drift within cooldown is deferred (signal itself is fresh)."""
    d = _decide("2026-12-10", ics=[0.01, 0.01])
    assert d["signal_stale"] is False
    assert d["needs_retrain"] is False
    assert d["cooldown_vetoed"] is True


def test_manual_scheme_freezes_automatic_retrain():
    d = _decide("2026-12-01", scheme="manual", last_train=None)
    assert d["needs_retrain"] is False


# ---- full plan ------------------------------------------------------------
def test_build_plan_flags_only_stale_models():
    signals = [
        {"model_id": "lgbm_alpha158", "date": "2026-12-10"},
        {"model_id": "xgb_alpha158", "date": "2026-12-04"},
    ]
    runs = [
        {"model_id": "lgbm_alpha158", "IC": 0.05, "timestamp": "2026-12-10T00:00:00"},
        {"model_id": "xgb_alpha158", "IC": 0.05, "timestamp": "2026-12-10T00:00:00"},
    ]
    plan = rp.build_plan(
        config=rp.load_config(),
        market={"recommended_scheme": "balanced", "regime": "range"},
        calendar=CAL, signal_rows=signals, run_rows=runs,
        last_train="2026-11-29T01:36:54",
        model_ids=["lgbm_alpha158", "xgb_alpha158"],
    )
    assert plan["due"] == ["xgb_alpha158"]
    assert plan["due_count"] == 1
    assert plan["data_end"] == "2026-12-10"
