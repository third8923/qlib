"""Walk-forward (rolling) training and evaluation for A-share qlib workflows.

The baseline workflow trains once on 2010-2019 and tests on 2022-2026, which
means the 2026 prediction still comes from a 2019 model.  This module generates
one independent workflow per test year: each fold retrains on a trailing window,
validates on the year immediately before the test year, and tests on one year.
The concatenation of folds is the only out-of-sample track record that can be
taken seriously for live use.

Quarterly ("live-style") folds are also supported: train through the quarter
before last, validate on the last completed quarter, test on the current one.

Usage:
    python -m a_share.walk_forward --dry-run
    python -m a_share.walk_forward --test-years 2022 2023 2024 2025 2026 --run
    python -m a_share.walk_forward --mode expanding --run
    python -m a_share.walk_forward --test-quarter 2026Q4 --run
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import pandas as pd

from a_share import tune
from a_share._core import (
    dates,
    experiments,
    metrics as metric_vocab,
    paths,
    proc,
    tabular,
)

# Re-exported: callers and tests used these module-level names.
REPO_ROOT = paths.REPO_ROOT
DEFAULT_BASE = paths.DEFAULT_BASE_CONFIG
GEN_DIR = paths.WALKFORWARD_GEN_DIR
LOG_DIR = paths.WALKFORWARD_LOGS
RESULTS = paths.WALKFORWARD_RESULTS
DEFAULT_PROVIDER = paths.default_provider()
MLRUNS = paths.MLRUNS

DEFAULT_MODEL_ID = tune.DEFAULT_MODEL_ID
DEFAULT_TEST_YEARS = [2022, 2023, 2024, 2025, 2026]
EXPANDING_START = "2010-01-01"

SUMMARY_KEYS = [
    "IC",
    "ICIR",
    "Rank IC",
    "Rank ICIR",
    metric_vocab.EXCESS_ANNUAL_RETURN,
    metric_vocab.EXCESS_IR,
    metric_vocab.EXCESS_MAX_DD,
]


# ---------------------------------------------------------------------------
# fold construction
# ---------------------------------------------------------------------------
def data_end(provider_uri: Path | str | None = None) -> str:
    """Last trading day actually present in the installed qlib calendar."""
    try:
        return dates.data_end(provider_uri)
    except FileNotFoundError as exc:
        raise RuntimeError(f"trading calendar unavailable: {exc}") from exc


def _train_start(test_year: int, valid_years: int, train_years: int, mode: str) -> str:
    if mode == "expanding":
        return EXPANDING_START
    return f"{test_year - valid_years - 1 - train_years}-01-01"


def folds_for_year(
    year: int,
    train_years: int,
    valid_years: int,
    mode: str,
    end: str | None = None,
) -> dict[str, Any]:
    """Build train/valid/test segments for one test year."""
    end = end or data_end()
    test_start = f"{year}-01-01"
    test_end = end if year == int(end[:4]) else f"{year}-12-31"
    valid_end = f"{year - 1}-12-31"
    valid_start = f"{year - valid_years}-01-01"
    train_end = f"{year - valid_years - 1}-12-31"
    train_start = _train_start(year, valid_years, train_years, mode)
    return {
        "name": f"wf_{year}",
        "handler": {
            "start_time": train_start,
            "end_time": test_end,
            "fit_start_time": train_start,
            "fit_end_time": train_end,
        },
        "segments": {
            "train": [train_start, train_end],
            "valid": [valid_start, valid_end],
            "test": [test_start, test_end],
        },
    }


def quarter_bounds(year: int, quarter: int) -> tuple[str, str]:
    """Return (start, end) date strings for a calendar quarter."""
    return dates.quarter_bounds(year, quarter)


def fold_for_quarter(
    test_year: int,
    test_q: int,
    train_years: int,
    mode: str,
    end: str | None = None,
) -> dict[str, Any]:
    """Live-style fold: train through the quarter before last, validate on the
    last completed quarter, test on the current quarter.

    Example for 2026Q4: train through 2026-06-30, validate 2026Q3, test 2026Q4.
    This mirrors a real quarterly retrain performed at the start of Q4.
    """
    end = end or data_end()
    test_start, test_end = dates.quarter_bounds(test_year, test_q)
    # Clamp the test end to the last date actually present in the dataset.
    if dates.quarter_is_current(test_year, test_q, end):
        test_end = end
    if test_start > test_end:
        raise ValueError(
            f"test quarter {test_year}Q{test_q} starts {test_start} after "
            f"the last available trading day {end}; nothing to backtest"
        )
    valid_year, valid_q = dates.previous_quarter(test_year, test_q)
    valid_start, valid_end = dates.quarter_bounds(valid_year, valid_q)
    train_end = (pd.Timestamp(valid_start) - pd.DateOffset(days=1)).strftime("%Y-%m-%d")
    if mode == "expanding":
        train_start = EXPANDING_START
    else:
        # Trailing N years ending at train_end.
        train_start = (pd.Timestamp(train_end) - pd.DateOffset(years=train_years)).strftime("%Y-%m-%d")
    return {
        "name": f"live_{test_year}Q{test_q}",
        "handler": {
            "start_time": train_start,
            "end_time": test_end,
            "fit_start_time": train_start,
            "fit_end_time": train_end,
        },
        "segments": {
            "train": [train_start, train_end],
            "valid": [valid_start, valid_end],
            "test": [test_start, test_end],
        },
    }


def fold_run_name(spec: dict[str, Any]) -> str:
    """Stable, model-scoped name for configs/logs/experiments.

    Different models share the same fold (e.g. ``live_2026Q4``).  Without the
    model prefix their generated configs, logs and mlflow experiments would
    silently overwrite each other, which is exactly why only one model used to
    appear in the workbench.
    """
    return f"{spec.get('model_id', DEFAULT_MODEL_ID)}__{spec['name']}"


# ---------------------------------------------------------------------------
# fold execution
# ---------------------------------------------------------------------------
def build_fold_config(base: Path, spec: dict[str, Any]) -> Path:
    run_name = fold_run_name(spec)
    variant = {
        "experiment_name": f"a_share_{run_name}",
        "handler": spec["handler"],
        "segments": spec["segments"],
        "backtest_range": spec["segments"]["test"],
    }
    return tune.build_config(run_name, variant, base=base, out_dir=GEN_DIR)


def run_fold(config: Path, spec: dict[str, Any], dry_run: bool) -> None:
    name = fold_run_name(spec)
    print(f"[fold] {name}: train={spec['segments']['train']} "
          f"valid={spec['segments']['valid']} test={spec['segments']['test']} -> {config}")
    if dry_run:
        return

    log = paths.ensure_dir(LOG_DIR) / f"{name}.log"
    snapshot = experiments.snapshot_ids(MLRUNS)
    outcome = proc.run_workflow(config, log_path=log)
    run = experiments.newest_since(snapshot, MLRUNS)
    run_dir = run.path if run else None
    metrics = experiments.read_metrics(run_dir)
    # A fold is successful when it produced pred.pkl and an IC metric, even if
    # the process exited non-zero during mlflow/CUDA teardown (see
    # proc.artifacts_are_valid).
    status = "ok" if proc.artifacts_are_valid(run_dir, metrics) else f"failed({outcome.returncode})"

    row: dict[str, Any] = {
        "timestamp": dates.now_stamp(),
        "fold": spec["name"],
        "model_id": spec.get("model_id", DEFAULT_MODEL_ID),
        "mode": spec["mode"],
        "train": str(spec["segments"]["train"]),
        "valid": str(spec["segments"]["valid"]),
        "test": str(spec["segments"]["test"]),
        "run_id": run.run_id if run else "",
        "status": status,
    }
    row.update(metric_vocab.format_metrics(metrics))
    row["log"] = str(log)
    tabular.append_row(RESULTS, row, columns=list(row))
    print(f"[done] {spec['name']}: {status} in {outcome.elapsed_s:.0f}s; "
          f"IC={metrics.get('IC', float('nan')):.4f} "
          f"IR={metrics.get(metric_vocab.EXCESS_IR, float('nan')):.3f}")


# ---------------------------------------------------------------------------
# summary
# ---------------------------------------------------------------------------
def summarize() -> None:
    """Print mean/std of key metrics across successful folds."""
    if not RESULTS.exists():
        print("no walk-forward results yet")
        return
    with RESULTS.open(encoding="utf-8") as fp:
        all_rows = [r for r in csv.DictReader(fp) if r["status"] == "ok" and r.get("IC")]
    # Only the most recent successful run per (model, fold) is authoritative.
    rows = tabular.dedupe_latest(all_rows, ("model_id", "fold"))
    if not rows:
        print("no successful folds")
        return
    print(f"\nwalk-forward folds: {len(rows)}")
    for key in SUMMARY_KEYS:
        values = [float(r[key]) for r in rows if r.get(key)]
        stats = metric_vocab.summarize(values)
        if not stats:
            continue
        print(f"  {key}: mean={stats['mean']:.6f} std={stats['std']:.6f} "
              f"min={stats['min']:.6f} max={stats['max']:.6f}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default=str(DEFAULT_BASE),
                        help="starting config (already tuned variant)")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID,
                        help="registry model id recorded in walkforward_results.csv")
    parser.add_argument("--test-years", type=int, nargs="+", default=DEFAULT_TEST_YEARS)
    parser.add_argument("--test-quarter", help="live-style quarter, e.g. 2026Q4")
    parser.add_argument("--train-years", type=int, default=8,
                        help="trailing training window; ignored in expanding mode")
    parser.add_argument("--valid-years", type=int, default=1)
    parser.add_argument("--mode", choices=["rolling", "expanding"], default="rolling",
                        help="yearly modes; --test-quarter uses the live quarterly fold")
    parser.add_argument("--run", action="store_true", help="actually run; default is dry-run")
    parser.add_argument("--dry-run", action="store_true", help="explicit no-op alias for the default")
    args = parser.parse_args()

    base = Path(args.base).expanduser().resolve()
    if not base.exists():
        parser.error(f"base config not found: {base}")

    if args.test_quarter:
        try:
            qy, qq = dates.parse_quarter(args.test_quarter)
        except ValueError:
            parser.error(f"invalid --test-quarter: {args.test_quarter}; expected e.g. 2026Q4")
        specs = [fold_for_quarter(qy, qq, args.train_years, args.mode)]
    else:
        specs = [folds_for_year(year, args.train_years, args.valid_years, args.mode)
                 for year in args.test_years]

    for spec in specs:
        spec["mode"] = args.mode
        spec["model_id"] = args.model_id
        config = build_fold_config(base, spec)
        run_fold(config, spec, dry_run=not args.run)

    if args.run:
        summarize()


if __name__ == "__main__":
    main()
