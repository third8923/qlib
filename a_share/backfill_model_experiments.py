"""Backfill walk-forward folds for every registered model.

Why this exists
---------------
The tuning and walk-forward views only had LightGBM data because, historically,
those experiments were only ever run for the baseline model.  The other six
models have a baseline run in ``model_runs.csv`` but no per-fold experiment
records.  This script closes that gap using each model's own generated config
as the base, so tree / linear / deep models keep their correct model class,
dataset type (DatasetH vs TSDatasetH), step_len, device and label.

It is intentionally conservative:
  * folds default to the two decision-relevant windows already used for LGBM:
    ``wf_2024`` (full out-of-sample year) and ``live_2026Q4`` (live quarterly
    retrain).  Both are short test windows, so the backtest cost is bounded.
  * each model/fold writes its own config, log and mlflow experiment (the
    walk_forward naming fix), so runs never overwrite each other.
  * ``--dry-run`` only generates configs, no training.

Usage
-----
    python -m a_share.backfill_model_experiments --list
    python -m a_share.backfill_model_experiments --dry-run
    python -m a_share.backfill_model_experiments --models xgb_alpha158,catboost_alpha158 --run
    python -m a_share.backfill_model_experiments --all --run
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from a_share import walk_forward as wf
from a_share._core import dates, paths, tabular
from a_share.models.registry import get_spec as get_model

REPO_ROOT = paths.REPO_ROOT
GEN_MODELS = paths.MODEL_GEN_DIR
DELIV_GEN_MODELS = paths.DELIVERY_PACKAGE_DIR / "a_share" / "config" / "generated" / "models"
RUNS_CSV = paths.MODEL_RUNS

#: Every registry model except the LightGBM baseline, which already has folds.
BACKFILL_MODELS = [
    "xgb_alpha158",
    "catboost_alpha158",
    "linear_alpha158",
    "gru_alpha158_ts",
    "transformer_alpha158_ts",
    "mgt_dee",
]


def base_config_for(model_id: str) -> Path:
    """Pick the most recent successful baseline config for a model.

    The authoritative path is recorded in ``model_runs.csv``.  If that file
    points at a stale location (older runs referenced the source tree), fall
    back to the newest generated config whose filename starts with the model id.
    """
    preferred: Path | None = None
    rows = [r for r in tabular.read_rows(RUNS_CSV)
            if r.get("model_id") == model_id and r.get("config")]
    if rows:
        candidate = Path(rows[-1]["config"])
        if candidate.exists():
            preferred = candidate

    candidates = list(GEN_MODELS.glob(f"{model_id}_*.yaml")) + list(
        DELIV_GEN_MODELS.glob(f"{model_id}_*.yaml")
    )
    if candidates:
        newest = max(candidates, key=lambda p: p.stat().st_mtime)
        if preferred is None or newest.stat().st_mtime > preferred.stat().st_mtime:
            preferred = newest

    if preferred is None:
        raise FileNotFoundError(f"no generated config found for {model_id}")
    return preferred.resolve()


def specs_for(args: argparse.Namespace) -> list[dict]:
    if args.test_quarter:
        year, quarter = dates.parse_quarter(args.test_quarter)
        specs = [wf.fold_for_quarter(year, quarter, args.train_years, args.mode)]
    else:
        specs = [wf.folds_for_year(year, args.train_years, args.valid_years, args.mode)
                 for year in args.test_years]
    for spec in specs:
        spec["mode"] = args.mode
    return specs


def _print_model_table() -> None:
    from a_share.models.registry import list_models

    for model in list_models():
        model_id = model["id"]
        try:
            config = base_config_for(model_id)
            print(f"{model_id:26} {model['name']:32} {config.name}")
        except FileNotFoundError as exc:
            print(f"{model_id:26} {model['name']:32} MISSING ({exc})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="list models and their base configs")
    parser.add_argument("--models", help="comma-separated model ids to backfill")
    parser.add_argument("--all", action="store_true", help="backfill all six non-LGBM models")
    parser.add_argument("--test-years", type=int, nargs="+", default=[2024])
    parser.add_argument("--test-quarter", help="live-style quarter, e.g. 2026Q4")
    parser.add_argument("--train-years", type=int, default=8)
    parser.add_argument("--valid-years", type=int, default=1)
    parser.add_argument("--mode", choices=["rolling", "expanding"], default="rolling")
    parser.add_argument("--run", action="store_true", help="actually train (default is dry-run)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.list:
        _print_model_table()
        return

    if args.all:
        models = BACKFILL_MODELS
    elif args.models:
        models = [x.strip() for x in args.models.split(",") if x.strip()]
    else:
        parser.error("pass --all or --models <ids> (use --list to see them)")

    dry_run = args.dry_run or not args.run
    fold_specs = specs_for(args)
    for model_id in models:
        try:
            label = get_model(model_id).name
        except Exception:  # noqa: BLE001 - unknown id is reported by base_config_for
            label = model_id
        try:
            base = base_config_for(model_id)
        except FileNotFoundError as exc:
            print(f"[skip] {model_id}: {exc}", file=sys.stderr)
            continue
        for spec in fold_specs:
            spec = dict(spec)
            spec["model_id"] = model_id
            print(f"[backfill] {label} ({model_id}) base={base.name} fold={spec['name']}")
            config = wf.build_fold_config(base, spec)
            wf.run_fold(config, spec, dry_run=dry_run)


if __name__ == "__main__":
    main()
