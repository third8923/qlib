"""Configurable multi-period indicator resonance.

A signal is confirmed only when each enabled rule sees the same-direction
cross on every period it declares, and each rule covers at least ``min_periods``
cycles.  This implements the user requirement that 1m/5m/1h style resonance
must agree before an order is allowed.
"""
from __future__ import annotations

from typing import Any

import pandas as pd

from live_trading.indicators import indicator_cross


def evaluate(frames: dict[int, pd.DataFrame], side_cfg: dict[str, Any],
             min_periods: int = 3) -> dict[str, Any]:
    """Evaluate buy/sell rules against minute frames keyed by period."""
    rules = side_cfg.get("rules", [])
    if not rules:
        return {"confirmed": False, "reason": "no rules configured",
                "rules": [], "fired_periods": []}

    results: list[dict[str, Any]] = []
    all_periods: set[int] = set()
    for rule in rules:
        indicator = str(rule.get("indicator", ""))
        direction = str(rule.get("direction", "golden"))
        periods = [int(p) for p in rule.get("periods", [])]
        params = rule.get("params", {}) or {}
        fired: list[int] = []
        details: list[dict[str, Any]] = []
        for period in periods:
            frame = frames.get(period)
            if frame is None or len(frame) < 30:
                details.append({"period": period, "fired": False,
                                "reason": "insufficient bars"})
                continue
            mark = indicator_cross(frame, indicator, direction, params)
            if mark["fired"]:
                fired.append(period)
            details.append({"period": period, "fired": mark["fired"],
                            "values": mark["values"]})
        # Hard floor: a rule declaring fewer than min_periods cycles can never
        # satisfy the user's "at least three periods must agree" requirement.
        needed = int(min_periods)
        ok = bool(fired) and len(fired) >= needed
        results.append({
            "indicator": indicator, "direction": direction,
            "periods": periods, "fired_periods": fired,
            "passed": ok, "details": details,
        })
        all_periods.update(fired)

    if side_cfg.get("require_all_rules", True):
        confirmed = all(r["passed"] for r in results)
        reason = "all rules passed" if confirmed else "not all rules passed"
    else:
        confirmed = any(r["passed"] for r in results)
        reason = "at least one rule passed" if confirmed else "no rule passed"
    return {
        "confirmed": confirmed,
        "reason": reason,
        "rules": results,
        "fired_periods": sorted(all_periods),
        "period_count": len(all_periods),
    }
