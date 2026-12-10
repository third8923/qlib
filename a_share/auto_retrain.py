"""Automatic, condition-driven retraining for the live A-share model.

Four independent triggers (any one fires a retrain):

1. **Quarterly schedule** -- the data's current quarter differs from the
   quarter used by the last trained model.  This is the normal "retrain at the
   start of each quarter" cadence.
2. **Data accumulation** -- at least ``min_new_days`` new trading days have
   been appended since the last training data cut-off.
3. **Performance degradation** -- the last ``degrade_window`` completed folds
   have monotonically declining IC, or the latest IC is below ``ic_floor``.
4. **Manual force** -- ``--force`` always retrains, bypassing cooldown.

A ``cooldown_days`` window vetoes non-forced triggers so repeated checks on the
same quarter do not retrain over and over.

State lives in ``a_share/retrain_state.json``; every decision and run is
appended to ``a_share/retrain_history.jsonl`` for auditability.

Usage:
    python -m a_share.auto_retrain --check          # evaluate triggers only
    python -m a_share.auto_retrain --run            # evaluate + retrain if due
    python -m a_share.auto_retrain --force --run    # retrain unconditionally
    python -m a_share.auto_retrain --run --notify   # also write a status report
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from a_share import tune, walk_forward
from a_share._core import dates, metrics as metric_vocab, paths, proc, tabular, yamlio

# Re-exported for callers that used the old module-level names.
REPO_ROOT = paths.REPO_ROOT
POLICY_PATH = paths.RETRAIN_POLICY
STATE_PATH = paths.RETRAIN_STATE
HISTORY_PATH = paths.RETRAIN_HISTORY
REPORT_PATH = paths.RETRAIN_STATUS

DEFAULT_POLICY: dict[str, Any] = {
    "quarterly": True,
    "min_new_days": 20,
    "degrade_window": 2,
    "ic_floor": 0.0,
    "cooldown_days": 14,
    "provider_uri": paths.DEFAULT_PROVIDER_URI,
    "base_config": "a_share/config/generated/label5d_rank_lgbm.yaml",
    "export_watchlist": True,
    "watchlist_topk": 50,
}


# ---------------------------------------------------------------------------
# persistence
# ---------------------------------------------------------------------------
def load_policy(path: Path = POLICY_PATH) -> dict[str, Any]:
    """Load the retrain policy, falling back to saner defaults when absent."""
    data = yamlio.load_safe(path, default={}) or {}
    return {**DEFAULT_POLICY, **{k: v for k, v in data.items() if v is not None}}


def load_state(path: Path = STATE_PATH) -> dict[str, Any]:
    if not path.exists():
        return {"last_train": None, "last_run_id": None, "train_history": []}
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"last_train": None, "last_run_id": None, "train_history": []}
    return state if isinstance(state, dict) else {}


def save_state(state: dict[str, Any], path: Path = STATE_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def append_history(event: dict[str, Any], path: Path = HISTORY_PATH) -> None:
    event.setdefault("timestamp", dates.now_stamp())
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fp:
        fp.write(json.dumps(event, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# trigger evaluation (pure)
# ---------------------------------------------------------------------------
def current_quarter(end_date: str) -> str:
    """Map a YYYY-MM-DD data end date to a live quarter label like 2026Q4."""
    return dates.quarter_label(end_date)


def count_new_days(calendar: list[str], since: str | None) -> int:
    return dates.count_days_since(calendar, since)


def latest_fold_metrics(fold: str | None = None) -> dict[str, Any]:
    """Return the most recent successful walk-forward row, optionally for a fold."""
    rows = [r for r in tabular.read_rows(walk_forward.RESULTS)
            if r.get("status") == "ok" and r.get("IC")]
    if fold:
        rows = [r for r in rows if r.get("fold") == fold]
    return max(rows, key=lambda r: r.get("timestamp", "")) if rows else {}


def _degradation_reasons(
    ics: list[float], window: int, ic_floor: float
) -> list[dict[str, str]]:
    reasons: list[dict[str, str]] = []
    if window >= 2 and len(ics) >= window:
        recent = ics[-window:]
        if all(recent[i] > recent[i + 1] for i in range(len(recent) - 1)):
            reasons.append({
                "trigger": "degradation",
                "detail": "IC declined for last " + str(window) + " folds: "
                          + ", ".join(f"{v:.4f}" for v in recent),
            })
    if ic_floor > 0 and ics and ics[-1] < ic_floor:
        reasons.append({
            "trigger": "ic_floor",
            "detail": f"latest IC {ics[-1]:.4f} < floor {ic_floor:.4f}",
        })
    return reasons


def evaluate(policy: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
    """Decide whether a retrain is due.  Pure function, no side effects."""
    provider = paths.provider_uri(policy.get("provider_uri"))
    end = dates.data_end(provider)
    calendar = dates.read_calendar(provider)
    quarter = current_quarter(end)
    reasons: list[dict[str, str]] = []

    last_train = state.get("last_train")
    last_quarter = state.get("last_quarter")
    data_end_at_train = state.get("data_end_at_train")

    # 1) quarterly cadence
    if policy.get("quarterly", True) and last_quarter and quarter != last_quarter:
        reasons.append({
            "trigger": "quarterly",
            "detail": f"data quarter {quarter} != last trained quarter {last_quarter}",
        })

    # 2) data accumulation
    min_new = int(policy.get("min_new_days", 20) or 0)
    if min_new > 0:
        new_days = count_new_days(calendar, data_end_at_train)
        if new_days >= min_new:
            reasons.append({
                "trigger": "data",
                "detail": f"{new_days} new trading days >= {min_new} since {data_end_at_train}",
            })

    # 3) performance degradation from walk-forward history
    history = state.get("train_history") or []
    ics = [h["IC"] for h in history if isinstance(h.get("IC"), (int, float))]
    reasons.extend(_degradation_reasons(
        ics,
        int(policy.get("degrade_window", 2) or 0),
        float(policy.get("ic_floor", 0) or 0),
    ))

    # cooldown veto for non-forced triggers
    cooldown = int(policy.get("cooldown_days", 14) or 0)
    vetoed = False
    if reasons and last_train and cooldown > 0:
        elapsed = (datetime.now() - datetime.fromisoformat(last_train)).days
        if elapsed < cooldown:
            vetoed = True
            reasons.append({
                "trigger": "cooldown",
                "detail": f"only {elapsed}d since last retrain (< {cooldown}d); triggers vetoed",
            })

    return {
        "data_end": end,
        "quarter": quarter,
        "reasons": reasons,
        "due": bool(reasons) and not vetoed,
        "cooldown_vetoed": vetoed,
        "last_train": last_train,
        "last_quarter": last_quarter,
        "new_days": count_new_days(calendar, data_end_at_train),
    }


# ---------------------------------------------------------------------------
# actions
# ---------------------------------------------------------------------------
def _base_config(policy: dict[str, Any]) -> Path:
    base = REPO_ROOT / policy.get("base_config", "a_share/config/generated/label5d_rank_lgbm.yaml")
    return base if base.exists() else walk_forward.DEFAULT_BASE


def train(spec: dict[str, Any], policy: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
    """Execute one quarterly retrain through the walk-forward runner."""
    quarter = spec["quarter"]
    cmd = [
        "-m", "a_share.walk_forward",
        "--base", str(_base_config(policy)),
        "--test-quarter", quarter,
        "--run",
    ]
    print(f"[train] retraining {quarter}: {proc.module_command(*cmd)}", flush=True)
    outcome = proc.run_module(*cmd, stream_log=True)
    if not outcome.ok:
        result = {"status": "failed", "returncode": outcome.returncode, "quarter": quarter}
        append_history({"action": "retrain", **result})
        return result

    year, q = dates.parse_quarter(quarter)
    row = latest_fold_metrics(f"live_{year}Q{q}")
    run_id = row.get("run_id", "")
    metrics = {k: row.get(k) for k in tune.METRIC_KEYS if row.get(k)}
    state["last_train"] = datetime.now().isoformat(timespec="seconds")
    state["last_quarter"] = quarter
    state["data_end_at_train"] = spec["data_end"]
    state["last_run_id"] = run_id
    history = state.setdefault("train_history", [])
    history[:] = [h for h in history if h.get("quarter") != quarter]
    history.append({
        "quarter": quarter,
        "run_id": run_id,
        "data_end": spec["data_end"],
        "IC": float(metrics.get("IC", 0)) or None,
        "IR": float(metrics.get(metric_vocab.EXCESS_IR, 0)) or None,
    })
    save_state(state)

    result = {"status": "ok", "quarter": quarter, "run_id": run_id, "metrics": metrics}
    append_history({"action": "retrain", "data_end": spec["data_end"], **result})
    print(f"[train] done: run={run_id} IC={metrics.get('IC')} "
          f"IR={metrics.get(metric_vocab.EXCESS_IR)}", flush=True)
    return result


def export_watchlist(policy: dict[str, Any], result: dict[str, Any]) -> str | None:
    if not policy.get("export_watchlist", True) or result.get("status") != "ok":
        return None
    out = paths.SIGNALS_DIR / f"live_{result['quarter']}_watchlist.csv"
    outcome = proc.run_module(
        "-m", "a_share.predict_latest",
        "--run_id", result["run_id"],
        "--topk", str(policy.get("watchlist_topk", 50)),
        "--output", str(out),
        stream_log=True,
    )
    if outcome.ok:
        print(f"[signal] watchlist -> {out}", flush=True)
        return str(out)
    print("[signal] watchlist export failed", flush=True)
    return None


def write_report(decision: dict[str, Any], result: dict[str, Any] | None) -> None:
    lines = [
        "# A-share Auto-Retrain Status",
        "",
        f"- Checked: {dates.now_stamp()}",
        f"- Data end: {decision['data_end']} (quarter {decision['quarter']})",
        f"- Last retrain: {decision.get('last_train') or 'never'}",
        f"- Due: {'YES' if decision['due'] else 'NO'}"
        + (" (cooldown vetoed)" if decision.get("cooldown_vetoed") else ""),
        "",
        "## Triggers",
    ]
    if decision["reasons"]:
        for reason in decision["reasons"]:
            lines.append(f"- **{reason['trigger']}**: {reason['detail']}")
    else:
        lines.append("- None; model is current.")
    if result:
        lines += ["", "## Result", f"- Status: {result['status']}"]
        if result.get("run_id"):
            lines.append(f"- Run: {result['run_id']}")
        for key, value in (result.get("metrics") or {}).items():
            lines.append(f"- {key}: {value}")
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", default=str(POLICY_PATH))
    parser.add_argument("--check", action="store_true", help="evaluate triggers only, never train")
    parser.add_argument("--run", action="store_true", help="evaluate and retrain if due")
    parser.add_argument("--force", action="store_true", help="retrain unconditionally, bypass cooldown")
    parser.add_argument("--notify", action="store_true", help="write a markdown status report")
    args = parser.parse_args()

    policy = load_policy(Path(args.policy).expanduser().resolve())
    state = load_state()
    decision = evaluate(policy, state)
    decision["force"] = args.force

    print(json.dumps(decision, ensure_ascii=False, indent=2))
    append_history({"action": "check", **decision})

    result: dict[str, Any] | None = None
    if args.force or (args.run and decision["due"]):
        if args.force:
            decision["reasons"].append({"trigger": "manual", "detail": "--force requested"})
        result = train({"quarter": decision["quarter"], "data_end": decision["data_end"]},
                       policy, state)
        if result.get("status") == "ok":
            export_watchlist(policy, result)
    elif not args.check:
        print("[skip] no retrain due; use --run to enable training or --force to override")

    if args.notify:
        write_report(decision, result)
        print(f"[notify] report -> {REPORT_PATH}")


if __name__ == "__main__":
    main()
