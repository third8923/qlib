"""Bridge trained model runs to tradable signal watchlists.

A finished qlib workflow stores ``pred.pkl`` (cross-sectional scores for every
instrument and test date) inside its mlflow run.  This module:

* discovers every run that has a usable ``pred.pkl`` and attributes it to a
  registry model id via the experiment name or ``model_runs.csv``;
* generates a *named* watchlist (``<model_id>_<date>.csv``) from any run so the
  signal board can show a real, reproducible example per model;
* exposes helpers used by the workbench API.

Usage:
    python -m a_share.model_signals list
    python -m a_share.model_signals generate --run_id <rid>
    python -m a_share.model_signals generate --all --topk 30
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from a_share._core import dataset, experiments, paths, tabular
from a_share.predict_latest import find_run, select_topk

REPO_ROOT = paths.REPO_ROOT
MLRUNS = paths.MLRUNS
SIGNALS_DIR = paths.SIGNALS_DIR
MODEL_RUNS = paths.MODEL_RUNS
INDEX = paths.MODEL_SIGNAL_INDEX

INDEX_COLUMNS = [
    "timestamp", "model_id", "run_id", "strategy", "date", "topk",
    "universe", "file", "avg_score", "up_count",
]

DEFAULT_TOP_K = 30
DEFAULT_LIMIT_PCT = 0.098


def _model_from_runs_csv(run_id: str) -> str:
    return experiments.model_run_map().get(run_id, "")


def list_runs() -> list[dict[str, Any]]:
    """List every mlflow run that carries a pred.pkl, newest first.

    ``meta.yaml`` is *not* required here: a run whose metadata was never written
    (interrupted teardown) still has a usable ``pred.pkl`` and must stay visible.
    """
    out: list[dict[str, Any]] = []
    run_map: dict[str, str] | None = None
    for run in experiments.iter_runs(MLRUNS, require_meta=False):
        if not run.has_pred():
            continue
        if run_map is None:
            run_map = experiments.model_run_map()
        model_id = (experiments.model_id_from_experiment(run.experiment_name)
                    or run_map.get(run.run_id, ""))
        try:
            pred = pd.read_pickle(run.pred_path)
            date_level = pred.index.names[0]
            date = pd.Timestamp(pred.index.get_level_values(date_level).max()).strftime("%Y-%m-%d")
            universe = int(pred.shape[0])
        except Exception:  # noqa: BLE001 - a corrupt artifact must not hide the run
            date, universe = "", 0
        out.append({
            "run_id": run.run_id,
            "experiment": run.experiment_name,
            "model_id": model_id,
            "date": date,
            "universe": universe,
            "pred_path": str(run.pred_path),
            "mtime": datetime.fromtimestamp(run.mtime).isoformat(timespec="seconds"),
        })
    return sorted(out, key=lambda x: x["mtime"], reverse=True)


def _append_index(row: dict[str, Any]) -> None:
    """Record one generated watchlist, keeping a single row per identity.

    Repeated "generate" clicks must not grow the audit trail with identical
    entries, so the key ``(model, run, date, topk)`` is replaced in place.
    """
    key_fields = ("model_id", "run_id", "date", "topk")
    existing = [r for r in tabular.read_rows(INDEX)
                if tuple(r.get(k, "") for k in key_fields)
                != tuple(str(row.get(k, "")) for k in key_fields)]
    existing.append({k: str(row.get(k, "")) for k in INDEX_COLUMNS})
    tabular.write_rows(INDEX, existing, INDEX_COLUMNS)


def list_generated() -> list[dict[str, str]]:
    return tabular.read_rows(INDEX)


def generate_signal(
    run_id: str,
    *,
    model_id: str = "",
    topk: int = DEFAULT_TOP_K,
    strategy: str = "",
    no_filter: bool = False,
    output: str | None = None,
    provider_uri: str | None = None,
    limit_pct: float = DEFAULT_LIMIT_PCT,
) -> dict[str, Any]:
    """Generate a named watchlist from a run's pred.pkl and index it."""
    run = find_run(MLRUNS, run_id)
    cross, date = dataset.load_latest_scores(run)
    score_col = cross.columns[0]

    selected, date = select_topk(
        cross, date,
        topk=topk,
        provider_uri=provider_uri or paths.DEFAULT_PROVIDER_URI,
        limit_pct=limit_pct,
        no_filter=no_filter,
    )

    mid = (model_id or _model_from_runs_csv(run_id)
           or experiments.model_id_from_experiment(experiments.experiment_name_of(run))
           or "model")
    out = (Path(output).expanduser() if output
           else SIGNALS_DIR / f"{mid}_{date}.csv")
    dataset.save_signal_csv(selected, out)

    avg = float(pd.to_numeric(selected[score_col], errors="coerce").mean()) if score_col in selected else 0.0
    up = int((pd.to_numeric(selected.get("$change"), errors="coerce") > 0).sum())
    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model_id": mid,
        "run_id": run_id,
        "strategy": strategy,
        "date": date,
        "topk": topk,
        "universe": len(cross),
        "file": out.name,
        "avg_score": round(avg, 6),
        "up_count": up,
    }
    _append_index(row)
    return {**row, "path": str(out), "rows": len(selected)}


def generate_all(topk: int = DEFAULT_TOP_K, *, attributed_only: bool = True) -> list[dict[str, Any]]:
    """Generate one watchlist per registry model that has a pred.pkl run.

    By default only runs attributed to a registry model id are used, so the
    examples are reproducible and correctly labelled.  Unattributed tune/wf
    runs are skipped to avoid them overwriting each other under a generic name.
    """
    seen: set[str] = set()
    results: list[dict[str, Any]] = []
    for run in list_runs():
        mid = run["model_id"]
        if attributed_only and not mid:
            continue
        key = mid or run["run_id"]
        if key in seen:
            continue
        seen.add(key)
        try:
            results.append(generate_signal(
                run["run_id"], model_id=mid, topk=topk,
                strategy=run.get("experiment", ""),
            ))
        except Exception as exc:  # noqa: BLE001 - report per-model, keep going
            results.append({"model_id": key, "run_id": run["run_id"], "error": str(exc)})
    return results


def _cmd_list() -> None:
    for run in list_runs():
        label = run["model_id"] or "(unattributed)"
        print(f"{label:22} {run['run_id'][:10]} {run['date']} universe={run['universe']}")


def _cmd_generate(args: argparse.Namespace) -> None:
    if args.all:
        print(json.dumps(generate_all(args.topk), ensure_ascii=False, indent=2))
        return
    results = []
    for run_id in args.run_ids:
        try:
            results.append(generate_signal(
                run_id, model_id=args.model_id, topk=args.topk,
                no_filter=args.no_filter, output=args.output,
            ))
        except Exception as exc:  # noqa: BLE001
            results.append({"run_id": run_id, "error": str(exc)})
    print(json.dumps(results, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd")

    sub.add_parser("list", help="list runs with pred.pkl")

    gen = sub.add_parser("generate", help="generate a watchlist from a run")
    gen.add_argument("--run_id", action="append", default=[], dest="run_ids")
    gen.add_argument("--all", action="store_true")
    gen.add_argument("--model_id", default="")
    gen.add_argument("--topk", type=int, default=DEFAULT_TOP_K)
    gen.add_argument("--no-filter", action="store_true")
    gen.add_argument("--output")

    args = parser.parse_args()
    if args.cmd == "list":
        _cmd_list()
    elif args.cmd == "generate":
        if not args.all and not args.run_ids:
            parser.error("generate requires --run_id or --all")
        _cmd_generate(args)
    else:
        parser.error("a command is required")


if __name__ == "__main__":
    main()
