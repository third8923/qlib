"""Workbench service layer for the live-trading subsystem.

The web UI owns configuration, candidate preview, one-shot scans, the in-process
loop, ledger state and exported signal files.  All heavy work still happens in
``live_trading``; this module only adapts it to the control plane.
"""
from __future__ import annotations

import copy
import importlib.util
import json
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from live_trading.config import DEFAULT_CONFIG, UI_OVERLAY, load_broker_profile, load_config, load_yaml
from live_trading.datafeed import SyntheticFeed
from live_trading.engine import LiveTradingEngine, load_ledger
from live_trading.risk import Ledger
from live_trading.signals import load_candidates

from workbench import paths

ROOT = paths.REPO_ROOT
OUT = ROOT / "live_trading" / "out"

PERIODS = (1, 5, 15, 30, 60)
INDICATORS = ("macd", "kdj", "rsi")
DIRECTIONS = ("golden", "death")
PROVIDERS = ("akshare", "synthetic")

_STATE_LOCK = threading.RLock()
_LOOP_STOP = threading.Event()
_LOOP_THREAD: threading.Thread | None = None
_LOOP_INFO: dict[str, Any] = {
    "running": False, "started_at": "", "stopped_at": "",
    "runs": 0, "last_run_at": "", "last_error": "",
    "last_summary": None,
}

#: The demo deliberately uses the top name from the current consensus board.
#: A hardcoded ticker used to put 600519 (votes=6, price=14.65) in front of
#: users even though it was not a consensus candidate at all.
DEMO_CANDIDATE_SOURCE = "latest_consensus"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _relative(path: str | Path) -> str:
    p = Path(path)
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:
        return str(p)


def _public_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Strip resolved absolute paths / internals before sending config to UI."""
    out = {k: copy.deepcopy(v) for k, v in cfg.items() if not k.startswith("_")}
    out["data"]["cache_dir"] = _relative(out["data"]["cache_dir"])
    for key in ("log_dir", "ledger_file", "signal_export", "order_export",
                "broker_signal_dir"):
        out["execution"][key] = _relative(out["execution"][key])
    out["broker"]["profiles_file"] = _relative(out["broker"]["profiles_file"])
    return out


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:  # noqa: BLE001 - stale/broken exports must not break the page
        return None


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _loop_info() -> dict[str, Any]:
    with _STATE_LOCK:
        return dict(_LOOP_INFO)


def _deps() -> dict[str, Any]:
    try:
        import akshare  # noqa: F401 - import is the probe
        return {"akshare": True, "note": "分时行情可用（AKShare 东方财富源）"}
    except Exception:  # noqa: BLE001 - optional dependency
        return {"akshare": False,
                "note": "未安装 akshare：真实分时扫描不可用；可先用合成数据源演示。安装：pip install akshare"}


def _display_name(key: str, value: dict[str, Any]) -> str:
    name = value.get("name")
    if name:
        return str(name)
    return {"ping_an": "平安证券", "guoxin": "国信证券", "paper": "模拟盘"}.get(
        str(value.get("broker", "")), key)


def _profile_summary(cfg: dict[str, Any]) -> dict[str, Any]:
    try:
        p = load_broker_profile(cfg)
        return {
            "id": cfg["broker"]["profile"],
            "name": _display_name(cfg["broker"]["profile"], p),
            "broker": p.get("broker", ""), "channel": p.get("channel", ""),
            "mode": p.get("mode", ""), "dry_run": p.get("dry_run", True),
            "upload_note": p.get("upload_note", ""),
            "description": p.get("description", ""),
        }
    except Exception as exc:  # noqa: BLE001 - show the config error in the UI
        return {"id": cfg["broker"]["profile"], "error": str(exc)}


# ---------------------------------------------------------------------------
# config / profiles
# ---------------------------------------------------------------------------
def config() -> dict[str, Any]:
    cfg = load_config()
    data = load_yaml(cfg["broker"]["profiles_file"])
    profiles = [
        {
            "id": key,
            "name": _display_name(key, value),
            "broker": value.get("broker", ""),
            "channel": value.get("channel", ""),
            "mode": value.get("mode", ""),
            "description": value.get("description", ""),
            "upload_note": value.get("upload_note", ""),
        }
        for key, value in (data.get("profiles") or {}).items()
    ]
    return {
        "config": _public_config(cfg),
        "profiles": profiles,
        "overlay_exists": UI_OVERLAY.exists(),
        "profile": _profile_summary(cfg),
        "loop": _loop_info(),
        "dependencies": _deps(),
        "periods": list(PERIODS),
        "indicators": list(INDICATORS),
    }


def _number(value: Any, default: float, lo: float, hi: float, *, integer: bool = False) -> float | int:
    try:
        v = int(value) if integer else float(value)
    except (TypeError, ValueError):
        v = default
    v = max(lo, min(hi, v))
    return int(v) if integer else round(v, 6)


def _choice(value: Any, allowed: tuple[str, ...], default: str) -> str:
    text = str(value or "").strip().lower()
    return text if text in allowed else default


def _clean_rules(raw: Any, min_periods: int, side: str) -> list[dict[str, Any]]:
    rules: list[dict[str, Any]] = []
    for item in raw if isinstance(raw, list) else []:
        if not isinstance(item, dict):
            continue
        indicator = _choice(item.get("indicator"), INDICATORS, "")
        direction = _choice(item.get("direction"), DIRECTIONS, "golden")
        periods = sorted({int(p) for p in (item.get("periods") or []) if str(p).isdigit() and int(p) in PERIODS})
        if not indicator:
            continue
        if len(periods) < min_periods:
            raise ValueError(
                f"{'买入' if side == 'buy' else '卖出'} · {indicator.upper()} 规则至少需要 "
                f"{min_periods} 个共振周期（当前 {len(periods)} 个）"
            )
        rules.append({"indicator": indicator, "direction": direction,
                      "periods": periods, "params": item.get("params") or {}})
    if not rules:
        raise ValueError(f"{'买入' if side == 'buy' else '卖出'}规则不能为空")
    return rules


def save_config(body: dict[str, Any]) -> dict[str, Any]:
    """Validate UI input and persist it as the optional config overlay."""
    body = body or {}
    base = load_yaml(DEFAULT_CONFIG)
    sig = body.get("signal") or {}
    dat = body.get("data") or {}
    res = body.get("resonance") or {}
    brk = body.get("broker") or {}
    rsk = body.get("risk") or {}
    exe = body.get("execution") or {}

    min_periods = int(_number(res.get("min_periods"), 3, 3, 5, integer=True))
    buy = res.get("buy") or {}
    sell = res.get("sell") or {}
    profiles = load_yaml(base["broker"]["profiles_file"]).get("profiles") or {}
    profile = str(brk.get("profile") or base["broker"]["profile"])
    if profile == "external_qmt" or profile not in profiles:
        raise ValueError("券商档案无效；外部直连 QMT 不能在界面启用")

    source = _choice(sig.get("source"), ("consensus", "csv"), "consensus")
    csv_path = str(sig.get("csv_path") or "").strip()
    if source == "csv":
        p = Path(csv_path).expanduser()
        if not p.is_absolute():
            p = ROOT / p
        if not p.exists():
            raise ValueError(f"CSV 信号文件不存在：{csv_path}")
        csv_path = _relative(p)

    overlay: dict[str, Any] = {
        "signal": {
            "source": source,
            "min_votes": _number(sig.get("min_votes"), 4, 1, 20, integer=True),
            "min_vote_ratio": _number(sig.get("min_vote_ratio"), 0.6, 0.0, 1.0),
            "top_n": _number(sig.get("top_n"), 20, 1, 200, integer=True),
            "signal_date": str(sig.get("signal_date") or "latest"),
            "csv_path": csv_path,
        },
        "data": {
            "provider": _choice(dat.get("provider"), PROVIDERS, "akshare"),
            "seed": _number(dat.get("seed"), 7, 0, 999999, integer=True),
            "periods": list(PERIODS),
            "history_bars": _number(dat.get("history_bars"), 160, 60, 1000, integer=True),
            "adjust": str(dat.get("adjust") or "qfq"),
        },
        "resonance": {
            "min_periods": min_periods,
            "buy": {
                "require_all_rules": bool(buy.get("require_all_rules", True)),
                "rules": _clean_rules(buy.get("rules"), min_periods, "buy"),
            },
            "sell": {
                "require_all_rules": bool(sell.get("require_all_rules", True)),
                "rules": _clean_rules(sell.get("rules"), min_periods, "sell"),
            },
        },
        "broker": {
            "profile": profile,
            "dry_run": bool(brk.get("dry_run", True)),
            "allow_external_qmt": False,
        },
        "risk": {
            "initial_cash": _number(rsk.get("initial_cash"), 1_000_000, 10_000, 100_000_000),
            "max_positions": _number(rsk.get("max_positions"), 5, 1, 50, integer=True),
            "position_pct": _number(rsk.get("position_pct"), 0.15, 0.01, 1.0),
            "max_order_value": _number(rsk.get("max_order_value"), 50_000, 1_000, 10_000_000),
            "stop_loss_pct": _number(rsk.get("stop_loss_pct"), -0.05, -0.5, 0.0),
            "take_profit_pct": _number(rsk.get("take_profit_pct"), 0.08, 0.0, 2.0),
            "t_plus_1": bool(rsk.get("t_plus_1", True)),
            "price_limit_pct": _number(rsk.get("price_limit_pct"), 0.098, 0.01, 0.5),
            "order_cooldown_seconds": _number(rsk.get("order_cooldown_seconds"), 60, 0, 86400, integer=True),
            "reject_st": bool(rsk.get("reject_st", True)),
            "reject_bse": bool(rsk.get("reject_bse", True)),
        },
        "execution": {
            "loop_interval_seconds": _number(exe.get("loop_interval_seconds"), 30, 5, 3600, integer=True),
        },
    }
    UI_OVERLAY.parent.mkdir(parents=True, exist_ok=True)
    UI_OVERLAY.write_text(
        yaml.safe_dump(overlay, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return {"status": "saved", "overlay": _relative(UI_OVERLAY), "config": config()}


def brokers() -> dict[str, Any]:
    data = load_yaml(load_config()["broker"]["profiles_file"])
    return {
        "profiles": data.get("profiles") or {},
        "selected": load_config()["broker"]["profile"],
        "external": data.get("external_qmt") or {},
        "note": "外部 Python 直连 QMT 属于受监管的“外接”模式，界面不提供开关。",
    }


# ---------------------------------------------------------------------------
# runtime
# ---------------------------------------------------------------------------
def candidates() -> dict[str, Any]:
    payload = load_candidates(load_config())
    return {
        "date": payload.get("date", ""),
        "models": payload.get("models", []),
        "candidates": payload.get("candidates", []),
    }


def demo() -> dict[str, Any]:
    """Synthetic end-to-end run on an isolated ledger; never touches real state.

    The candidate and its price anchor both come from the latest consensus
    board.  Only the minute bars are synthetic, so the demo demonstrates the
    resonance/risk/broker pipeline without inventing a stock or a price.
    """
    cfg = copy.deepcopy(load_config())
    payload = load_candidates(cfg)
    candidates = payload.get("candidates", [])
    if not candidates:
        summary = {
            "run_at": datetime.now().isoformat(timespec="seconds"),
            "demo": True, "status": "skipped", "candidates": 0,
            "signal_date": payload.get("date", ""), "results": [],
            "message": "最新信号日没有满足共识阈值的候选，先在「共振配置」降低票数门槛或生成新信号。",
        }
        _write_json(OUT / "demo.json", summary)
        return summary

    candidate = candidates[0]
    try:
        base_price = float(str(candidate.get("close") or "").replace(",", ""))
        if base_price <= 0:
            raise ValueError("signal close missing")
    except (TypeError, ValueError):
        summary = {
            "run_at": datetime.now().isoformat(timespec="seconds"),
            "demo": True, "status": "skipped", "candidates": 0,
            "signal_date": payload.get("date", ""), "results": [],
            "message": f"{candidate.get('code')} 的共识信号缺少有效收盘价，无法演示。",
        }
        _write_json(OUT / "demo.json", summary)
        return summary

    seed = 86              # deterministic golden-cross demo
    cfg["data"]["provider"] = "synthetic"
    cfg["data"]["seed"] = seed
    cfg["broker"]["profile"] = "paper"
    risk = cfg.get("risk", {})
    ledger = Ledger(
        cash=float(risk.get("initial_cash", 1_000_000)),
        t_plus_1=bool(risk.get("t_plus_1", True)),
    )
    engine = LiveTradingEngine(
        cfg, ledger=ledger,
        feed=SyntheticFeed(seed=seed, base_price=base_price),
    )
    scanned = engine.scan(candidate)
    decision = engine.decide(scanned, trade_date=datetime.now().strftime("%Y-%m-%d"))
    summary = {
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "demo": True, "status": "ok",
        "demo_source": DEMO_CANDIDATE_SOURCE,
        "signal_date": payload.get("date", ""),
        "candidates": 1,
        "submitted": 1 if decision["status"] == "submitted" else 0,
        "rejected": 1 if decision["status"] == "rejected" else 0,
        "results": [decision],
        "buy": scanned["buy"],
        "sell": scanned["sell"],
        "account": engine.broker.account(),
    }
    _write_json(OUT / "demo.json", summary)
    return summary


def _loop_worker() -> None:
    while not _LOOP_STOP.is_set():
        cfg = load_config()
        interval = max(5, int(cfg["execution"].get("loop_interval_seconds", 30)))
        try:
            engine = LiveTradingEngine(cfg)
            summary = engine.run_once()
            with _STATE_LOCK:
                _LOOP_INFO["runs"] += 1
                _LOOP_INFO["last_run_at"] = summary["run_at"]
                _LOOP_INFO["last_error"] = ""
                _LOOP_INFO["last_summary"] = {
                    k: summary.get(k) for k in
                    ("run_at", "signal_date", "trade_date", "broker", "channel",
                     "dry_run", "candidates", "submitted", "rejected")
                }
        except Exception as exc:  # noqa: BLE001 - keep the loop alive, surface the error
            with _STATE_LOCK:
                _LOOP_INFO["last_run_at"] = datetime.now().isoformat(timespec="seconds")
                _LOOP_INFO["last_error"] = f"{type(exc).__name__}: {exc}"
        _LOOP_STOP.wait(interval)
    with _STATE_LOCK:
        _LOOP_INFO["running"] = False
        _LOOP_INFO["stopped_at"] = datetime.now().isoformat(timespec="seconds")


def loop_start() -> dict[str, Any]:
    with _STATE_LOCK:
        if _LOOP_THREAD and _LOOP_THREAD.is_alive():
            return dict(_LOOP_INFO)
        _LOOP_STOP.clear()
        _LOOP_INFO.update({
            "running": True, "started_at": datetime.now().isoformat(timespec="seconds"),
            "stopped_at": "", "runs": 0, "last_error": "", "last_summary": None,
        })
        _LOOP_THREAD = threading.Thread(target=_loop_worker, name="quant-live-loop", daemon=True)
        _LOOP_THREAD.start()
        return dict(_LOOP_INFO)


def loop_stop() -> dict[str, Any]:
    _LOOP_STOP.set()
    with _STATE_LOCK:
        info = dict(_LOOP_INFO)
        info["running"] = False
        info["stopped_at"] = datetime.now().isoformat(timespec="seconds")
        _LOOP_INFO.update(info)
        return info


def reset_ledger() -> dict[str, Any]:
    """Clear the simulated ledger so a fresh paper run can start from scratch."""
    with _STATE_LOCK:
        if _LOOP_THREAD and _LOOP_THREAD.is_alive():
            raise RuntimeError("请先停止盘中循环，再重置账本")
        cfg = load_config()
        ledger_file = Path(cfg["execution"]["ledger_file"])
        if ledger_file.exists():
            ledger_file.unlink()
        _write_json(Path(cfg["execution"]["order_export"]), {"results": [], "reset_at": datetime.now().isoformat(timespec="seconds")})
        return {"status": "reset", "ledger_file": _relative(ledger_file)}


def status() -> dict[str, Any]:
    cfg = load_config()
    ledger = load_ledger(cfg)
    prices: dict[str, float] = {}
    positions = []
    for symbol, pos in ledger.positions.items():
        qty = int(pos.get("quantity", 0))
        cost = float(pos.get("avg_cost", 0.0))
        positions.append({
            "symbol": symbol, "quantity": qty,
            "available": int(pos.get("available", 0)),
            "avg_cost": round(cost, 4),
            "market_value": round(cost * qty, 2),
            "buy_date": pos.get("buy_date", ""),
        })
    last = _read_json(Path(cfg["execution"]["order_export"]))
    if not last or not last.get("run_at"):
        # A reset payload has no run metadata; fall back to the isolated demo
        # result so a UI demo is immediately visible in the results panel.
        last = None
    if last:
        for row in last.get("results") or []:
            if row.get("symbol") and row.get("price"):
                try:
                    prices[str(row["symbol"])] = float(row["price"])
                except (TypeError, ValueError):
                    pass
    else:
        demo = _read_json(OUT / "demo.json")
        if demo and demo.get("run_at"):
            last = {**demo, "demo": True}
    files = []
    if OUT.exists():
        for p in sorted(OUT.rglob("*")):
            if p.is_file() and p.suffix.lower() in (".json",):
                st = p.stat()
                files.append({
                    "name": p.relative_to(OUT).as_posix(),
                    "size_bytes": st.st_size,
                    "mtime": datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
                })
    return {
        "loop": _loop_info(),
        "profile": _profile_summary(cfg),
        "signal": {"source": cfg["signal"].get("source"), "date": (last or {}).get("signal_date", "")},
        "account": {
            "cash": round(ledger.cash, 2),
            "initial_cash": round(ledger.initial_cash, 2),
            "equity": round(ledger.equity(prices), 2),
        },
        "positions": positions,
        "orders": list(reversed(ledger.orders))[:50],
        "last_run": last,
        "files": files,
        "dependencies": _deps(),
    }


def export_path(name: str) -> Path:
    """Resolve a download name, constrained to the live_trading/out directory."""
    target = (OUT / name).resolve()
    if OUT.resolve() not in target.parents and target != OUT.resolve():
        raise ValueError("invalid export path")
    if not target.is_file():
        raise FileNotFoundError(name)
    return target
