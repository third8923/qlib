import pandas as pd

from live_trading import resonance


def _frames(periods):
    frame = pd.DataFrame({"close": [1.0] * 40, "high": [1.1] * 40,
                          "low": [0.9] * 40, "volume": [100] * 40})
    return {p: frame for p in periods}


def _rule(periods, indicator="macd", direction="golden"):
    return {"indicator": indicator, "direction": direction, "periods": periods}


def test_three_period_resonance_confirmed(monkeypatch):
    monkeypatch.setattr(resonance, "indicator_cross",
                        lambda frame, name, direction, params=None: {
                            "name": name, "direction": direction,
                            "fired": True, "values": {},
                        })
    frames = _frames([1, 5, 60])
    cfg = {"require_all_rules": True, "rules": [
        _rule([1, 5, 60]),
        _rule([1, 5, 60], "kdj"),
        _rule([1, 5, 60], "rsi"),
    ]}
    result = resonance.evaluate(frames, cfg, min_periods=3)
    assert result["confirmed"] is True
    assert result["period_count"] == 3
    assert result["fired_periods"] == [1, 5, 60]


def test_two_period_rule_fails_min_periods(monkeypatch):
    monkeypatch.setattr(resonance, "indicator_cross",
                        lambda frame, name, direction, params=None: {
                            "name": name, "direction": direction,
                            "fired": True, "values": {},
                        })
    cfg = {"require_all_rules": True, "rules": [_rule([1, 5]), _rule([1, 5], "kdj")]}
    result = resonance.evaluate(_frames([1, 5]), cfg, min_periods=3)
    assert result["confirmed"] is False
    assert "not all rules passed" in result["reason"]


def test_any_rule_mode(monkeypatch):
    calls = {"n": 0}

    def fake(frame, name, direction, params=None):
        calls["n"] += 1
        fired = name == "macd"
        return {"name": name, "direction": direction, "fired": fired, "values": {}}

    monkeypatch.setattr(resonance, "indicator_cross", fake)
    cfg = {"require_all_rules": False, "rules": [_rule([1, 5, 60]),
                                                 _rule([1, 5, 60], "kdj")]}
    result = resonance.evaluate(_frames([1, 5, 60]), cfg, min_periods=3)
    assert result["confirmed"] is True
    assert result["fired_periods"] == [1, 5, 60]
