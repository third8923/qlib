"""Config-driven training runner for the QuantDesk model lab.

Every model is described in ``registry.py``.  This module turns a registry id
into a standalone Qlib workflow config, runs it through ``a_share.run_benchmark``
(which carries the mlflow-3 compatibility shim), and records metrics in a small
CSV so the workbench can compare heterogeneous models uniformly.
"""
from __future__ import annotations

import subprocess
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any

from a_share._core import (
    experiments,
    metrics as metric_vocab,
    paths,
    proc,
    tabular,
    yamlio,
)
from a_share.models.registry import (
    MODEL_SPECS,
    STRATEGIES,
    get_spec,
    handler_kwargs,
)

REPO_ROOT = paths.REPO_ROOT
BASE_CONFIG = paths.BASE_CONFIG
GEN_DIR = paths.MODEL_GEN_DIR
LOG_DIR = paths.MODEL_LOGS
MODEL_RUNS = paths.MODEL_RUNS
MLRUNS = paths.MLRUNS

BENCHMARKS = {
    "csi300": "SH000300",
    "csi500": "SH000905",
    "csi800": "SH000906",
    "csi1000": "SH000852",
}

RUN_COLUMNS = [
    "timestamp", "model_id", "strategy", "market", "run_id",
    "IC", "ICIR", "Rank IC", "Rank ICIR",
    "excess_annual_with_cost", "ir_with_cost", "max_drawdown_with_cost",
    "config", "log",
]

#: Mapping of the ledger's short column names to mlflow metric names.
RUN_METRIC_MAP = {
    "IC": "IC",
    "ICIR": "ICIR",
    "Rank IC": "Rank IC",
    "Rank ICIR": "Rank ICIR",
    "excess_annual_with_cost": metric_vocab.EXCESS_ANNUAL_RETURN,
    "ir_with_cost": metric_vocab.EXCESS_IR,
    "max_drawdown_with_cost": metric_vocab.EXCESS_MAX_DD,
}


# ---------------------------------------------------------------------------
# config generation
# ---------------------------------------------------------------------------
def build_config(
    model_id: str,
    *,
    strategy: str = "topk50_drop5",
    market: str = "csi300",
    train_start: str = "2010-01-01",
    train_end: str = "2019-12-31",
    valid_start: str = "2020-01-01",
    valid_end: str = "2021-12-31",
    test_start: str = "2022-01-01",
    test_end: str = "2026-11-27",
    overrides: dict[str, Any] | None = None,
) -> Path:
    """Write a standalone workflow config for a registry model."""
    spec = get_spec(model_id)
    if strategy not in STRATEGIES:
        raise ValueError(f"未知策略: {strategy}")
    if market not in BENCHMARKS:
        raise ValueError(f"未知股票池: {market}")

    doc = yamlio.load_config_file(BASE_CONFIG)
    benchmark = BENCHMARKS[market]
    doc["experiment_name"] = f"a_share_model_{model_id}_{strategy}"
    doc["qlib_init"]["kernels"] = 1
    doc["market"] = market
    doc["benchmark"] = benchmark

    handler = doc["data_handler_config"]
    handler.update(handler_kwargs(spec))
    handler["start_time"] = train_start
    handler["end_time"] = test_end
    handler["fit_start_time"] = train_start
    handler["fit_end_time"] = train_end
    handler["instruments"] = market

    model = deepcopy(spec.model)
    if overrides:
        model["kwargs"].update(overrides)
    doc["task"]["model"] = model

    dataset = doc["task"]["dataset"]
    dataset["class"] = spec.dataset
    dataset["module_path"] = "qlib.data.dataset"
    dataset["kwargs"] = {
        "handler": {
            "class": spec.handler,
            "module_path": "qlib.contrib.data.handler",
            "kwargs": handler,
        },
        "segments": {
            "train": [train_start, train_end],
            "valid": [valid_start, valid_end],
            "test": [test_start, test_end],
        },
    }
    if spec.step_len:
        dataset["kwargs"]["step_len"] = spec.step_len

    strategy_spec = STRATEGIES[strategy]
    portfolio = doc["port_analysis_config"]
    portfolio["strategy"]["kwargs"].update({
        "topk": strategy_spec["topk"],
        "n_drop": strategy_spec["n_drop"],
    })
    if strategy_spec["time_per_step"] == "week":
        portfolio["executor"] = {
            "class": "SimulatorExecutor",
            "module_path": "qlib.backtest.executor",
            "kwargs": {"time_per_step": "week", "generate_portfolio_metrics": True},
        }
    else:
        portfolio.pop("executor", None)
    portfolio["backtest"]["start_time"] = test_start
    portfolio["backtest"]["end_time"] = test_end
    portfolio["backtest"]["benchmark"] = benchmark

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return yamlio.dump_config_file(doc, paths.ensure_dir(GEN_DIR) / f"{model_id}_{stamp}.yaml")


# ---------------------------------------------------------------------------
# run ledger
# ---------------------------------------------------------------------------
def _append_run(row: dict[str, Any]) -> None:
    tabular.append_row(MODEL_RUNS, row, columns=RUN_COLUMNS)


def list_runs() -> list[dict[str, str]]:
    return tabular.read_rows(MODEL_RUNS)


def _ledger_row(model_id: str, strategy: str, market: str, run_id: str,
                metrics: dict[str, float], config: Path, log_path: Path) -> dict[str, Any]:
    row: dict[str, Any] = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model_id": model_id,
        "strategy": strategy,
        "market": market,
        "run_id": run_id,
        "config": str(config),
        "log": str(log_path),
    }
    for column, metric in RUN_METRIC_MAP.items():
        row[column] = metrics.get(metric, "")
    return row


# ---------------------------------------------------------------------------
# GPU probe (workbench status panel)
# ---------------------------------------------------------------------------
def gpu_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "torch": None, "torch_cuda": None, "cuda_available": False,
        "gpu_count": 0, "name": "", "memory_total_mb": 0, "memory_used_mb": 0,
        "driver": "", "error": "",
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["torch_cuda"] = torch.version.cuda
        info["cuda_available"] = torch.cuda.is_available()
        info["gpu_count"] = torch.cuda.device_count()
        if info["cuda_available"]:
            info["name"] = torch.cuda.get_device_name(0)
    except Exception as exc:  # noqa: BLE001 - torch is optional
        info["error"] = str(exc)
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,driver_version",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=False,
        )
        if out.returncode == 0 and out.stdout.strip():
            parts = [x.strip() for x in out.stdout.splitlines()[0].split(",")]
            if not info["name"] and parts:
                info["name"] = parts[0]
            if len(parts) >= 2:
                info["memory_total_mb"] = int(float(parts[1]))
            if len(parts) >= 3:
                info["memory_used_mb"] = int(float(parts[2]))
            if len(parts) >= 4:
                info["driver"] = parts[3]
    except Exception as exc:  # noqa: BLE001 - nvidia-smi may be absent
        if not info["error"]:
            info["error"] = str(exc)
    return info


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------
def train_model(
    model_id: str,
    *,
    strategy: str = "topk50_drop5",
    market: str = "csi300",
    overrides: dict[str, Any] | None = None,
    dry_run: bool = False,
    **segments: str,
) -> dict[str, Any]:
    """Generate config, run the Qlib workflow, and record comparable metrics."""
    config = build_config(
        model_id, strategy=strategy, market=market, overrides=overrides,
        **{k: v for k, v in segments.items() if v},
    )
    if dry_run:
        return {"model_id": model_id, "config": str(config), "dry_run": True}

    paths.ensure_dir(LOG_DIR)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = LOG_DIR / f"{model_id}_{stamp}.log"
    started_at = datetime.now().timestamp()

    outcome = proc.run_workflow(config, log_path=log_path)
    experiment_name = f"a_share_model_{model_id}_{strategy}"
    run = experiments.latest_run_after(started_at, experiment_name, MLRUNS)
    metrics = experiments.read_metrics(run.path if run else None)

    # A nonzero exit is a hard failure *unless* the workflow already produced a
    # complete run (Windows CUDA/torch teardown can abort after metrics are
    # saved).  Gate on real artifacts instead of the exit code.
    if not outcome.ok and not proc.artifacts_are_valid(run.path if run else None, metrics):
        raise RuntimeError(f"训练失败（退出码 {outcome.returncode}），日志: {log_path}")

    row = _ledger_row(model_id, strategy, market, run.run_id if run else "",
                      metrics, config, log_path)
    _append_run(row)
    return {
        "model_id": model_id,
        "run_id": row["run_id"],
        "metrics": metrics,
        "config": str(config),
        "log": str(log_path),
    }
