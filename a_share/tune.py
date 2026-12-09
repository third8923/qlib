"""Generate and run reproducible A-share tuning variants.

Starts from ``a_share/config/benchmark_latest.yaml``, applies a named patch set,
writes a standalone config under ``a_share/config/generated``, runs it through
``a_share.run_benchmark`` (which carries the mlflow-3 shim), and appends the key
metrics to ``a_share/tuning_results.csv``.

This module is also the *config builder* for the rest of the package:
:func:`build_config` is reused by ``a_share.walk_forward`` and
``a_share.backfill_model_experiments``, and :func:`run_variant` by the
walk-forward fold runner.

Usage:
    python -m a_share.tune --list
    python -m a_share.tune --variants feat_rank_lgbm --run
    python -m a_share.tune --variants feat_rank_lgbm,label5d_rank_lgbm --dry-run
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from a_share._core import experiments, metrics as metric_vocab, paths, proc, tabular, yamlio
from a_share._core.dates import now_stamp

# Re-exported for backwards compatibility: callers used ``a_share.tune.MLRUNS``,
# ``BASE_CONFIG``, ``GEN_DIR``, ``LOG_DIR``, ``RESULTS`` and ``METRIC_KEYS``.
REPO_ROOT = paths.REPO_ROOT
BASE_CONFIG = paths.BASE_CONFIG
GEN_DIR = paths.GEN_DIR
LOG_DIR = paths.TUNING_LOGS
RESULTS = paths.TUNING_RESULTS
MLRUNS = paths.MLRUNS
METRIC_KEYS = list(metric_vocab.METRIC_KEYS)

DEFAULT_MODEL_ID = "lgbm_alpha158"

# Processor specs shared by the regularized variants.  The baseline leaves
# Alpha158 features raw; cross-sectional rank normalization removes the
# price-level/volatility regime drift that caused the 6-round early stop.
_RANK_PROCS: list[dict[str, Any]] = [
    {"class": "CSRankNorm", "kwargs": {"fields_group": "feature"}},
]
_LABEL_PROCS: list[dict[str, Any]] = [
    {"class": "DropnaLabel"},
    {"class": "CSRankNorm", "kwargs": {"fields_group": "feature"}},
    {"class": "CSZScoreNorm", "kwargs": {"fields_group": "label"}},
]
# pandas 2.3.x groupby.apply inside CSZScoreNorm breaks on the sparse tail of a
# 5-day label; cross-sectional rank normalization is robust and matches the
# rank-based nature of stock selection.
_LABEL5D_PROCS: list[dict[str, Any]] = [
    {"class": "DropnaLabel"},
    {"class": "CSRankNorm", "kwargs": {"fields_group": "feature"}},
    {"class": "CSRankNorm", "kwargs": {"fields_group": "label"}},
]
_REG_LGBM: dict[str, Any] = {
    "learning_rate": 0.05,
    "num_leaves": 31,
    "max_depth": 8,
    "min_data_in_leaf": 100,
    "lambda_l1": 10.0,
    "lambda_l2": 100.0,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "num_boost_round": 500,
    "early_stopping_rounds": 100,
    "verbose_eval": 100,
}

_LABEL_5D = ["Ref($close, -6)/Ref($close, -1) - 1"]

VARIANTS: dict[str, dict[str, Any]] = {
    "feat_rank_lgbm": {
        "description": "CSRankNorm Alpha158 features + regularized LGBM; 1-day label, CSI300.",
        "experiment_name": "a_share_tune_feat_rank",
        "handler": {
            "infer_processors": _RANK_PROCS,
            "learn_processors": _LABEL_PROCS,
        },
        "model": _REG_LGBM,
    },
    "label5d_rank_lgbm": {
        "description": "Same as feat_rank_lgbm but predicts 5-day forward return.",
        "experiment_name": "a_share_tune_label5d",
        "handler": {
            "label": _LABEL_5D,
            "infer_processors": _RANK_PROCS,
            "learn_processors": _LABEL5D_PROCS,
        },
        "model": _REG_LGBM,
    },
    "csi500_rank_lgbm": {
        "description": "CSI500 universe with rank-normalized features and 1-day label.",
        "experiment_name": "a_share_tune_csi500",
        "replace": [
            ("market: &market csi300", "market: &market csi500"),
            ("benchmark: &benchmark SH000300", "benchmark: &benchmark SH000905"),
        ],
        "handler": {
            "infer_processors": _RANK_PROCS,
            "learn_processors": _LABEL_PROCS,
        },
        "model": _REG_LGBM,
    },
    "label5d_weekly": {
        "description": "5-day label with weekly rebalance; aligns label horizon and trading frequency.",
        "experiment_name": "a_share_tune_label5d_weekly",
        "handler": {
            "label": _LABEL_5D,
            "infer_processors": _RANK_PROCS,
            "learn_processors": _LABEL5D_PROCS,
        },
        "model": _REG_LGBM,
        "executor": {
            "class": "SimulatorExecutor",
            "module_path": "qlib.backtest.executor",
            "kwargs": {"time_per_step": "week", "generate_portfolio_metrics": True},
        },
    },
    "limit_guard_lgbm": {
        "description": "feat_rank_lgbm plus conservative ±9.8% no-trade band on the baseline.",
        "experiment_name": "a_share_tune_limit_guard",
        "replace": [
            (
                "                    limit_buffer: 0.001",
                "                    limit_buffer: 0.001\n"
                '                    limit_threshold: ["$change >= 0.098", "$change <= -0.098"]',
            ),
        ],
        "handler": {
            "infer_processors": _RANK_PROCS,
            "learn_processors": _LABEL_PROCS,
        },
        "model": _REG_LGBM,
    },
}

# All shipped variants are tuned around the LightGBM baseline.  Model-aware
# variants can override this field; record_result persists it for the workbench.
for _variant in VARIANTS.values():
    _variant.setdefault("model_id", DEFAULT_MODEL_ID)
del _variant


# ---------------------------------------------------------------------------
# config generation
# ---------------------------------------------------------------------------
def build_config(
    name: str,
    variant: dict[str, Any],
    *,
    base: Path | None = None,
    out_dir: Path | None = None,
) -> Path:
    """Write a standalone generated config and return its path.

    ``base`` lets walk-forward start from an already-tuned generated config
    instead of the raw benchmark config; ``out_dir`` overrides the destination.
    """
    text = (base or BASE_CONFIG).read_text(encoding="utf-8")
    for old, new in variant.get("replace", []):
        if old not in text:
            raise ValueError(f"replace target not found for {name}: {old}")
        text = text.replace(old, new)

    doc = yamlio.load_config_text(text)
    doc["experiment_name"] = variant.get("experiment_name", f"a_share_tune_{name}")

    handler = doc["data_handler_config"]
    handler.update(variant.get("handler", {}))
    doc["task"]["model"]["kwargs"].update(variant.get("model", {}))

    segments = variant.get("segments")
    if segments:
        doc["task"]["dataset"]["kwargs"]["segments"].update(segments)

    executor = variant.get("executor")
    for record in doc["task"]["record"]:
        if record.get("class") != "PortAnaRecord":
            continue
        config = record["kwargs"]["config"]
        if executor:
            config["executor"] = executor
        # Keep the backtest window aligned with the dataset test segment.
        # Otherwise every fold silently backtests the full 2022-2026 range,
        # leaking training-period predictions into the reported metrics.
        backtest_range = variant.get("backtest_range")
        if backtest_range:
            config["backtest"]["start_time"] = backtest_range[0]
            config["backtest"]["end_time"] = backtest_range[1]

    target_dir = out_dir or GEN_DIR
    return yamlio.dump_config_file(doc, target_dir / f"{name}.yaml")


# ---------------------------------------------------------------------------
# result ledger
# ---------------------------------------------------------------------------
def append_result(path: Path, row: dict[str, Any]) -> None:
    """Append a result row using the on-disk header order.

    Thin alias over :func:`a_share._core.tabular.append_row`, kept because
    ``walk_forward`` historically called ``tune.append_result``.
    """
    tabular.append_row(path, row, columns=["timestamp", "variant", "model_id",
                                           "run_id", "status", *METRIC_KEYS, "log"])


def record_result(
    name: str,
    run: Path | None,
    status: str,
    log: Path | None = None,
    model_id: str = DEFAULT_MODEL_ID,
) -> None:
    metrics = experiments.read_metrics(run)
    row: dict[str, Any] = {
        "timestamp": now_stamp(),
        "variant": name,
        "model_id": model_id,
        "run_id": run.name if run else "",
        "status": status,
    }
    row.update(metric_vocab.format_metrics(metrics))
    row["log"] = str(log) if log else ""
    tabular.append_row(RESULTS, row, columns=list(row))
    print(f"[result] {name}: {status} run={run.name if run else '-'}")


def read_metrics(run_dir: Path) -> dict[str, float]:
    """Backwards-compatible alias for :func:`a_share._core.experiments.read_metrics`."""
    return experiments.read_metrics(run_dir)


def latest_run(mlruns: Path = MLRUNS) -> Path | None:
    run = experiments.latest_run(mlruns)
    return run.path if run else None


# ---------------------------------------------------------------------------
# execution
# ---------------------------------------------------------------------------
def execute_config(
    config: Path,
    *,
    log_path: Path,
    default_model_id: str = DEFAULT_MODEL_ID,
) -> tuple[proc.RunOutcome, Path | None, dict[str, float]]:
    """Run one workflow config and locate the run it produced.

    Returns ``(outcome, run_dir, metrics)``.  Success is judged by artifacts,
    not by the exit code -- see :func:`a_share._core.proc.artifacts_are_valid`.
    """
    snapshot = experiments.snapshot_ids(MLRUNS)
    outcome = proc.run_workflow(config, log_path=log_path)
    run = experiments.newest_since(snapshot, MLRUNS)
    run_dir = run.path if run else None
    return outcome, run_dir, experiments.read_metrics(run_dir)


def run_variant(name: str, variant: dict[str, Any], dry_run: bool = False) -> None:
    config = build_config(name, variant)
    print(f"[config] {name} -> {config}")
    if dry_run:
        return

    log = paths.ensure_dir(LOG_DIR) / f"{name}.log"
    outcome, run, _metrics = execute_config(config, log_path=log)
    model_id = variant.get("model_id", DEFAULT_MODEL_ID)
    # Tuning keeps the strict exit-code semantics it always had; walk-forward
    # deliberately judges by artifacts instead (see proc.artifacts_are_valid).
    status = "ok" if outcome.ok else f"failed({outcome.returncode})"
    record_result(name, run, status, log, model_id)
    print(f"[done] {name}: {status} in {outcome.elapsed_s:.0f}s; log={log}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="list available variants")
    parser.add_argument("--variants", help="comma-separated variant names")
    parser.add_argument("--run", action="store_true", help="actually run (default is dry-run)")
    parser.add_argument("--dry-run", action="store_true", help="only generate configs")
    parser.add_argument("--include-baseline", action="store_true",
                        help="append current latest run as baseline row")
    args = parser.parse_args()

    if args.list:
        for name, variant in VARIANTS.items():
            print(f"{name}: {variant['description']}")
        return

    if args.include_baseline:
        run = latest_run()
        record_result("baseline", run, "ok" if run else "missing", model_id=DEFAULT_MODEL_ID)
        if run is None:
            return

    names = [x.strip() for x in args.variants.split(",")] if args.variants else list(VARIANTS)
    unknown = [n for n in names if n not in VARIANTS]
    if unknown:
        parser.error(f"unknown variants: {unknown}; available: {list(VARIANTS)}")

    dry_run = args.dry_run or not args.run
    for name in names:
        run_variant(name, VARIANTS[name], dry_run=dry_run)


if __name__ == "__main__":
    main()
