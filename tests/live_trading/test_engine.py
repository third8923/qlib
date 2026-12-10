from live_trading import engine as engine_module
from live_trading.config import load_config
from live_trading.engine import LiveTradingEngine
from live_trading.risk import Ledger


def _cfg():
    cfg = load_config()
    cfg["data"]["provider"] = "synthetic"
    cfg["signal"]["source"] = "synthetic"
    cfg["broker"]["profile"] = "paper"
    cfg["data"]["periods"] = [1, 5, 60]
    return cfg


def _candidate():
    return {"symbol": "600519", "code": "600519", "market": "SH",
            "qlib_code": "sh600519", "name": "测试标的", "votes": 6,
            "model_count": 7, "vote_ratio": 0.857, "score": 0.9,
            "rank": 1, "close": "", "models": [], "is_st": "0", "is_bse": "0"}


def test_engine_buy_then_sell_respects_t_plus_1(monkeypatch):
    monkeypatch.setattr(
        engine_module, "load_candidates",
        lambda cfg: {"date": "2026-12-09", "models": [], "candidates": [_candidate()]},
    )
    monkeypatch.setattr(
        engine_module.resonance, "evaluate",
        lambda frames, side_cfg, min_periods: {
            "confirmed": side_cfg.get("rules", [{}])[0].get("direction") == "golden",
            "fired_periods": [1, 5, 60], "period_count": 3,
        },
    )
    ledger = Ledger(cash=1_000_000.0)
    eng = LiveTradingEngine(_cfg(), ledger=ledger)
    scanned = eng.scan(_candidate())
    buy = eng.decide(scanned, trade_date="2026-12-09")
    assert buy["status"] == "submitted"
    assert buy["side"] == "BUY"
    assert buy["quantity"] > 0
    assert ledger.positions["600519"]["quantity"] == buy["quantity"]
    assert ledger.positions["600519"]["available"] == 0

    same_day_scan = eng.scan(_candidate())
    same_day_scan["sell"]["confirmed"] = True
    eng.risk._last_order.clear()   # isolate the T+1 check from the cooldown
    sell_same_day = eng.decide(same_day_scan, trade_date="2026-12-09")
    assert sell_same_day["status"] == "rejected"
    assert "T+1" in sell_same_day["reason"]

    ledger.refresh_available("2026-12-10")
    next_day_scan = eng.scan(_candidate())
    next_day_scan["sell"]["confirmed"] = True
    eng.risk._last_order.clear()
    sell = eng.decide(next_day_scan, trade_date="2026-12-10")
    assert sell["status"] == "submitted"
    assert sell["side"] == "SELL"
    assert "600519" not in ledger.positions


def test_engine_rejects_st_stock(monkeypatch):
    monkeypatch.setattr(
        engine_module.resonance, "evaluate",
        lambda frames, side_cfg, min_periods: {
            "confirmed": True, "fired_periods": [1, 5, 60], "period_count": 3,
        },
    )
    cand = _candidate()
    cand["name"] = "*ST 测试"
    eng = LiveTradingEngine(_cfg())
    decision = eng.decide(eng.scan(cand), trade_date="2026-12-09")
    assert decision["status"] == "rejected"
    assert "ST" in decision["reason"]
