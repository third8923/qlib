"""API adapter for the per-model retrain planner and scheduler.

Keeps ``workbench.app`` thin: request-shaped operations (merge a partial config,
queue only the currently-due models, etc.) live here, while the pure logic stays
in :mod:`a_share.retrain_planner`.
"""
from __future__ import annotations

from typing import Any

from a_share import retrain_planner as planner

from workbench.api import scheduler


def strategies() -> dict[str, Any]:
    cfg = planner.load_config()
    return {
        "config": cfg,
        "schemes": planner.SCHEMES,
        "model_strategies": cfg.get("model_strategies", {}),
        "market": planner.market_snapshot(cfg),
    }


def save_strategies(body: dict[str, Any]) -> dict[str, Any]:
    """Merge a partial UI payload onto the persisted strategy config."""
    cfg = planner.load_config()
    for key in ("auto_scheme", "follow_market", "market_index", "market_lookback", "topk"):
        if key in body:
            cfg[key] = body[key]
    for key in ("model_strategies", "model_overrides"):
        if key in body and isinstance(body[key], dict):
            cfg.setdefault(key, {}).update(body[key])
    return planner.save_config(cfg)


def plan() -> dict[str, Any]:
    """Recompute the needs-retrain plan and merge in the current queue state."""
    result = planner.build_plan()
    result["queue"] = scheduler.list_queue()
    return result


def enqueue(body: dict[str, Any]) -> dict[str, Any]:
    """Queue models: explicit list wins, otherwise the current due list."""
    cfg = planner.load_config()
    topk = int(body.get("topk") or cfg.get("topk") or 30)
    only_due = bool(body.get("only_due", True))
    explicit = body.get("models")
    if explicit:
        ids = [str(x) for x in (explicit if isinstance(explicit, list)
                                else str(explicit).split(",")) if str(x).strip()]
        # Use the plan rows for reasons/scheme so the queue explains itself.
        full = planner.build_plan(cfg)
        by_id = {m["model_id"]: m for m in full["models"]}
        plans = [by_id.get(mid, {"model_id": mid, "scheme": "", "reasons": []})
                 for mid in ids]
    else:
        full = planner.build_plan(cfg)
        plans = [m for m in full["models"] if m["needs_retrain"]] if only_due else full["models"]
    return scheduler.enqueue(plans, topk=topk)
