"""The live demo must use a real consensus candidate and a realistic price."""
from __future__ import annotations

import pytest

from live_trading.datafeed import SyntheticFeed
from workbench.api import live as live_api


@pytest.fixture
def consensus_env(monkeypatch):
    candidate = {
        "symbol": "600703", "code": "600703", "market": "SH",
        "qlib_code": "sh600703", "name": "三安光电", "votes": 6,
        "model_count": 7, "vote_ratio": 0.857, "score": 0.9, "rank": 1,
        "close": 7.88, "models": ["lgbm_alpha158"], "is_st": "0", "is_bse": "0",
    }
    monkeypatch.setattr(
        live_api, "load_candidates",
        lambda cfg: {"date": "2026-12-10", "models": ["lgbm_alpha158"],
                     "candidates": [candidate]},
    )
    return candidate


def test_synthetic_feed_is_anchored_to_signal_close():
    for price in (3.71, 7.88, 147.33):
        frame = SyntheticFeed(seed=86, base_price=price).fetch("600703", 1, 160)
        assert frame["close"].iloc[-1] == pytest.approx(price, rel=1e-6)
        assert frame["close"].min() > 0


def test_demo_uses_consensus_candidate_and_price(monkeypatch, consensus_env, tmp_path):
    monkeypatch.setattr(live_api, "OUT", tmp_path)
    summary = live_api.demo()
    assert summary["status"] == "ok"
    assert summary["signal_date"] == "2026-12-10"
    assert len(summary["results"]) == 1
    result = summary["results"][0]
    assert result["symbol"] == "600703"
    assert result["price"] == pytest.approx(7.88, abs=0.001)
    assert result["votes"] == 6


def test_demo_skips_cleanly_when_there_is_no_candidate(monkeypatch, tmp_path):
    monkeypatch.setattr(live_api, "OUT", tmp_path)
    monkeypatch.setattr(live_api, "load_candidates",
                        lambda cfg: {"date": "2026-12-10", "models": [], "candidates": []})
    summary = live_api.demo()
    assert summary["status"] == "skipped"
    assert summary["results"] == []
    assert summary["message"]
