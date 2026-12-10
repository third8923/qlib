"""Per-model retrain strategies, market-regime presets and needs-retrain plan.

The old ``auto_retrain`` module owns a *single* global state machine for one
production model.  The workbench, however, runs seven registry models and each
one drifts at its own pace: after a partial refresh a tree model may already be
on 12-10 while a sliding-window model is still on 12-04.  Retraining all seven
on every click is wasteful, and skipping the stale ones leaves the consensus
board showing an old signal day.

This module answers two questions independently:

1. **Which models need retraining?**  ``compare_models`` folds each model's
   newest signal date and latest walk-forward IC into a per-model decision,
   using that model's *effective scheme* thresholds and a cooldown veto.
2. **Which scheme should be active now?**  ``recommend_scheme`` classifies the
   market trend from the CSI-300 index and picks a preset (bull / bear / range
   / volatile), so the user can switch all "auto" models with one choice.

Decisions are pure functions of the facts + policy passed in; only the
``load_*`` helpers touch disk.  Nothing here trains a model or starts a task —
the workbench scheduler consumes the plan and queues the actual work.

State files:
  ``a_share/config/retrain_strategies.yaml``  (per-model scheme + overrides)
  ``a_share/retrain_queue.json``              (scheduler queue, managed by workbench)
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from a_share._core import dates, paths, yamlio

REPO_ROOT = paths.REPO_ROOT
STRATEGIES_PATH = paths.RETRAIN_STRATEGIES
QUEUE_PATH = paths.RETRAIN_QUEUE

#: Market regimes the planner can classify, and the preset each maps to.
#: Thresholds are intentionally conservative: a retrain is expensive, so the
#: default (``range``) only fires after a real data/IC drift, while a strong
#: trend tightens the leash and a volatile tape loosens it to avoid churn.
SCHEMES: dict[str, dict[str, Any]] = {
    "balanced": {
        "label": "均衡（默认）",
        "market": "震荡 / 常态",
        "min_new_days": 20,
        "ic_floor": 0.02,
        "degrade_window": 2,
        "cooldown_days": 14,
        "max_signal_lag": 1,
        "quarterly": True,
        "description": "信号落后数据 ≥1 日或 IC 跌破 0.02 触发；14 天冷却只约束 IC/数据漂移，不阻挡过期信号。",
    },
    "momentum": {
        "label": "趋势跟随",
        "market": "单边上涨",
        "min_new_days": 10,
        "ic_floor": 0.03,
        "degrade_window": 2,
        "cooldown_days": 7,
        "max_signal_lag": 1,
        "quarterly": True,
        "description": "趋势行情下更快跟上：10 个新交易日即触发，冷却缩短到 7 天。",
    },
    "defensive": {
        "label": "防守稳健",
        "market": "单边下跌",
        "min_new_days": 40,
        "ic_floor": 0.01,
        "degrade_window": 3,
        "cooldown_days": 30,
        "max_signal_lag": 2,
        "quarterly": False,
        "description": "下跌行情减少无效重训：40 个交易日 / 30 天冷却，只保留 IC 硬下限；信号落后 2 日仍会排队。",
    },
    "event": {
        "label": "事件驱动",
        "market": "高波动 / 急变",
        "min_new_days": 12,
        "ic_floor": 0.025,
        "degrade_window": 2,
        "cooldown_days": 10,
        "max_signal_lag": 1,
        "quarterly": True,
        "description": "高波动下平衡灵敏度与稳定性：12 个新交易日 / 10 天冷却。",
    },
    "manual": {
        "label": "仅手动",
        "market": "冻结自动重训",
        "min_new_days": 0,
        "ic_floor": 0.0,
        "degrade_window": 0,
        "cooldown_days": 365,
        "max_signal_lag": 0,
        "quarterly": False,
        "description": "关闭自动触发，只在任务中心手动排队重训。",
    },
}

#: regime -> recommended preset.  ``classify_market`` emits these labels.
REGIME_SCHEME: dict[str, str] = {
    "bull": "momentum",
    "bear": "defensive",
    "range": "balanced",
    "volatile": "event",
    "unknown": "balanced",
}

DEFAULT_CONFIG: dict[str, Any] = {
    "auto_scheme": "balanced",       # applied to models whose strategy == "auto"
    "follow_market": True,           # recommend_scheme may override auto_scheme
    "model_strategies": {},          # model_id -> scheme id or "auto" (default auto)
    "model_overrides": {},           # model_id -> {min_new_days, ic_floor, ...}
    "market_index": "SH000300",
    "market_lookback": 60,
    "topk": 30,
}

VALID_SCHEMES = set(SCHEMES) | {"auto"}


# ---------------------------------------------------------------------------
# config / persistence
# ---------------------------------------------------------------------------
def load_config(path: Path = STRATEGIES_PATH) -> dict[str, Any]:
    data = yamlio.load_safe(path, default={}) or {}
    if not isinstance(data, dict):
        data = {}
    cfg = {**DEFAULT_CONFIG, **{k: v for k, v in data.items() if v is not None}}
    # Merge nested maps so a partial on-disk config never drops defaults.
    for key in ("model_strategies", "model_overrides"):
        merged = dict(DEFAULT_CONFIG[key])
        value = data.get(key)
        if isinstance(value, dict):
            merged.update(value)
        cfg[key] = merged
    return cfg


def save_config(config: dict[str, Any], path: Path = STRATEGIES_PATH) -> dict[str, Any]:
    """Validate and persist a strategy config (round-trip YAML, sorted keys)."""
    strategies = config.get("model_strategies") or {}
    overrides = config.get("model_overrides") or {}
    if not isinstance(strategies, dict) or not isinstance(overrides, dict):
        raise ValueError("model_strategies / model_overrides must be mappings")
    bad = {k: v for k, v in strategies.items() if v not in VALID_SCHEMES}
    if bad:
        raise ValueError(f"未知方案: {bad}；可选: {sorted(VALID_SCHEMES)}")
    auto = str(config.get("auto_scheme", "balanced"))
    if auto not in SCHEMES:
        raise ValueError(f"未知自动方案: {auto}；可选: {sorted(SCHEMES)}")
    out = {**DEFAULT_CONFIG, **config,
           "model_strategies": strategies, "model_overrides": overrides,
           "auto_scheme": auto}
    yaml = yamlio.roundtrip_yaml()
    from io import StringIO
    stream = StringIO()
    yaml.dump(out, stream)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(stream.getvalue(), encoding="utf-8")
    return out


def effective_scheme(model_id: str, config: dict[str, Any],
                     recommended: str | None = None) -> str:
    """Resolve a model's scheme: explicit > auto (market-aware) > default."""
    chosen = (config.get("model_strategies") or {}).get(model_id, "auto")
    if chosen != "auto":
        return chosen
    if config.get("follow_market", True) and recommended:
        return recommended
    return str(config.get("auto_scheme", "balanced"))


def scheme_thresholds(model_id: str, scheme_id: str,
                      config: dict[str, Any]) -> dict[str, Any]:
    base = dict(SCHEMES.get(scheme_id, SCHEMES["balanced"]))
    for key in ("min_new_days", "ic_floor", "degrade_window", "cooldown_days", "quarterly"):
        base.pop(key, None)  # keep display fields only; numeric fields merged below
    numeric = {k: SCHEMES.get(scheme_id, SCHEMES["balanced"]).get(k)
               for k in ("min_new_days", "ic_floor", "degrade_window",
                         "cooldown_days", "quarterly", "max_signal_lag")}
    numeric.update((config.get("model_overrides") or {}).get(model_id, {}) or {})
    base.update(numeric)
    return base


# ---------------------------------------------------------------------------
# market regime (pure classification + data fetch)
# ---------------------------------------------------------------------------
def classify_market(prices: list[float]) -> dict[str, Any]:
    """Classify a price series into bull / bear / range / volatile.

    Uses total return over the window, the split into two halves, and realised
    volatility of daily returns.  Pure so it can be unit-tested with any list.
    """
    series = [float(p) for p in prices if p and p > 0]
    if len(series) < 6:
        return {"regime": "unknown", "return_pct": 0.0, "volatility": 0.0,
                "note": "指数样本不足"}
    first, last = series[0], series[-1]
    ret = last / first - 1.0
    rets = [series[i] / series[i - 1] - 1.0 for i in range(1, len(series)) if series[i - 1]]
    mean = sum(rets) / len(rets) if rets else 0.0
    var = sum((r - mean) ** 2 for r in rets) / len(rets) if rets else 0.0
    vol = var ** 0.5
    half = len(series) // 2
    first_half = series[half] / series[0] - 1.0 if series[0] else 0.0
    second_half = last / series[half] - 1.0 if series[half] else 0.0

    regime = "range"
    if vol >= 0.02:
        regime = "volatile"
    # Require the second half to keep the same direction (not necessarily a
    # larger move): a steady compounding rise has a slightly smaller second
    # half purely from having one fewer step, and must still count as bull.
    elif ret >= 0.06 and second_half > 0:
        regime = "bull"
    elif ret <= -0.06 and second_half < 0:
        regime = "bear"
    note = {
        "bull": "指数中期上行且后半段更强",
        "bear": "指数中期下行且后半段更弱",
        "range": "指数区间震荡，无明确趋势",
        "volatile": "波动率偏高，需降低调仓频率",
    }[regime]
    return {
        "regime": regime,
        "return_pct": round(ret * 100, 2),
        "volatility": round(vol * 100, 2),
        "first_half_pct": round(first_half * 100, 2),
        "second_half_pct": round(second_half * 100, 2),
        "note": note,
    }


def load_index_prices(config: dict[str, Any],
                      provider_uri: str | None = None) -> list[float]:
    """Read index closes for market classification (trimmed to ``lookback``)."""
    index = str(config.get("market_index", "SH000300"))
    lookback = int(config.get("market_lookback", 60) or 60)
    from qlib.data import D

    from a_share._core import dataset

    dataset.init_qlib(provider_uri)
    cal = dates.read_calendar(provider_uri)
    start = cal[max(0, len(cal) - lookback - 5)]
    feats = D.features([index], ["$close"], start_time=start, end_time=cal[-1])
    if feats is None or feats.empty:
        return []
    series = feats["$close"]
    if hasattr(series, "droplevel"):
        try:
            series = series.droplevel("instrument")
        except (KeyError, ValueError):
            pass
    values = [float(x) for x in series.tolist() if x and x > 0]
    return values[-lookback:]


def market_snapshot(config: dict[str, Any],
                    provider_uri: str | None = None) -> dict[str, Any]:
    """Full market context: classification + recommended scheme + as-of date."""
    try:
        prices = load_index_prices(config, provider_uri)
    except Exception as exc:  # noqa: BLE001 - market view is advisory
        return {"regime": "unknown", "note": f"指数行情读取失败: {exc}",
                "recommended_scheme": REGIME_SCHEME["unknown"], "samples": 0}
    info = classify_market(prices)
    regime = info["regime"]
    info.update({
        "index": config.get("market_index", "SH000300"),
        "samples": len(prices),
        "recommended_scheme": REGIME_SCHEME.get(regime, "balanced"),
        "recommended_label": SCHEMES[REGIME_SCHEME.get(regime, "balanced")]["label"],
    })
    return info


# ---------------------------------------------------------------------------
# per-model comparison (pure)
# ---------------------------------------------------------------------------
def _as_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _degradation(ics: list[float], window: int, floor: float) -> list[str]:
    reasons: list[str] = []
    if floor > 0 and ics and ics[-1] < floor:
        reasons.append(f"最新 IC {ics[-1]:.4f} 低于下限 {floor:.4f}")
    if window >= 2 and len(ics) >= window:
        recent = ics[-window:]
        if all(recent[i] > recent[i + 1] for i in range(len(recent) - 1)):
            reasons.append(f"连续 {window} 次 IC 下滑: " + ", ".join(f"{v:.4f}" for v in recent))
    return reasons


def compare_one(model_id: str, *, signal_date: str, data_end: str,
                calendar: list[str], last_train: str | None,
                scheme_id: str, thresholds: dict[str, Any],
                ics: list[float]) -> dict[str, Any]:
    """Decide whether one model needs retraining.  Pure; no I/O."""
    min_new = int(thresholds.get("min_new_days", 0) or 0)
    ic_floor = float(thresholds.get("ic_floor", 0) or 0)
    window = int(thresholds.get("degrade_window", 0) or 0)
    cooldown = int(thresholds.get("cooldown_days", 0) or 0)
    max_lag = int(thresholds.get("max_signal_lag", 1) or 0)
    lag = dates.count_days_since(calendar, signal_date or None)

    # "Signal stale" is a correctness issue: the board would show an old day.
    # It is kept separate so the cooldown veto (designed to stop churn from IC
    # noise) can never suppress it.
    stale = not signal_date or (max_lag > 0 and lag >= max_lag)
    stale_reasons: list[str] = []
    if not signal_date:
        stale_reasons.append("尚无该模型的信号文件")
    elif max_lag > 0 and lag >= max_lag:
        stale_reasons.append(f"信号落后数据 {lag} 个交易日（阈值 {max_lag}）")

    drift_reasons: list[str] = []
    if min_new > 0 and lag >= min_new:
        drift_reasons.append(f"数据累计 {lag} 个交易日 ≥ {min_new}")
    drift_reasons.extend(_degradation(ics, window, ic_floor))
    quarter = dates.quarter_label(data_end) if data_end else ""
    signal_quarter = dates.quarter_label(signal_date) if signal_date else ""
    quarterly = bool(thresholds.get("quarterly", False))
    if quarterly and signal_quarter and quarter and quarter != signal_quarter:
        drift_reasons.append(f"跨季度 {signal_quarter} → {quarter}")

    vetoed = False
    if drift_reasons and last_train and cooldown > 0:
        try:
            elapsed = (datetime.now() - datetime.fromisoformat(last_train)).days
        except ValueError:
            elapsed = 0
        if elapsed < cooldown:
            vetoed = True
            drift_reasons.append(f"冷却期内（{elapsed}/{cooldown} 天），漂移触发本次不排队")

    reasons = stale_reasons + drift_reasons
    needs = stale or (bool(drift_reasons) and not vetoed)
    return {
        "model_id": model_id,
        "scheme": scheme_id,
        "signal_date": signal_date,
        "data_end": data_end,
        "signal_lag_days": lag,
        "latest_ic": round(ics[-1], 4) if ics else 0.0,
        "signal_stale": stale,
        "reasons": reasons,
        "needs_retrain": needs,
        "cooldown_vetoed": vetoed and not stale,
        "decided_at": datetime.now().isoformat(timespec="seconds"),
    }


def _latest_signal_dates(index_rows: list[dict[str, Any]]) -> dict[str, str]:
    out: dict[str, str] = {}
    for row in index_rows:
        mid = str(row.get("model_id", ""))
        day = str(row.get("date", ""))
        if mid and day and day > out.get(mid, ""):
            out[mid] = day
    return out


def _model_ics(runs: list[dict[str, Any]]) -> dict[str, list[float]]:
    out: dict[str, list[tuple[str, float]]] = {}
    for row in runs:
        mid = str(row.get("model_id", ""))
        value = _as_float(row.get("IC"))
        if mid and value is not None:
            out.setdefault(mid, []).append((str(row.get("timestamp", "")), value))
    return {mid: [v for _, v in sorted(rows)] for mid, rows in out.items()}


def build_plan(config: dict[str, Any] | None = None,
               market: dict[str, Any] | None = None,
               provider_uri: str | None = None,
               *, signal_rows: list[dict[str, Any]] | None = None,
               run_rows: list[dict[str, Any]] | None = None,
               calendar: list[str] | None = None,
               model_ids: list[str] | None = None,
               last_train: str | None = None) -> dict[str, Any]:
    """Build the full needs-retrain plan for every registered model.

    Optional keyword arguments let tests inject facts without touching disk.
    """
    from a_share._core import tabular
    from a_share.models.registry import MODEL_SPECS

    config = config or load_config()
    if market is None:
        market = market_snapshot(config, provider_uri)
    recommended = market.get("recommended_scheme", "balanced")
    if signal_rows is None:
        signal_rows = tabular.read_rows(paths.MODEL_SIGNAL_INDEX)
    if run_rows is None:
        run_rows = tabular.read_rows(paths.MODEL_RUNS)
    if calendar is None:
        try:
            calendar = dates.read_calendar(provider_uri)
        except (FileNotFoundError, RuntimeError):
            calendar = []
    if last_train is None:
        try:
            last_train = json.loads(paths.RETRAIN_STATE.read_text(encoding="utf-8")).get("last_train")
        except (OSError, ValueError):
            last_train = None
    model_ids = model_ids or list(MODEL_SPECS)

    sig_dates = _latest_signal_dates(signal_rows)
    ics_by_model = _model_ics(run_rows)
    data_end = dates.latest_trade_date(provider_uri) or (calendar[-1] if calendar else "")

    models: list[dict[str, Any]] = []
    for mid in model_ids:
        scheme = effective_scheme(mid, config, recommended)
        thresholds = scheme_thresholds(mid, scheme, config)
        models.append(compare_one(
            mid,
            signal_date=sig_dates.get(mid, ""),
            data_end=data_end,
            calendar=calendar,
            last_train=last_train,
            scheme_id=scheme,
            thresholds=thresholds,
            ics=ics_by_model.get(mid, []),
        ))
    due = [m for m in models if m["needs_retrain"]]
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "data_end": data_end,
        "market": market,
        "recommended_scheme": recommended,
        "schemes": SCHEMES,
        "config": config,
        "models": models,
        "due_count": len(due),
        "due": [m["model_id"] for m in due],
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true", help="print the needs-retrain plan")
    parser.add_argument("--market", action="store_true", help="print market regime only")
    args = parser.parse_args()
    cfg = load_config()
    if args.market:
        print(json.dumps(market_snapshot(cfg), ensure_ascii=False, indent=2))
        return
    print(json.dumps(build_plan(cfg), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
