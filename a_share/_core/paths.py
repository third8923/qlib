"""Single source of truth for repository paths.

Every module that needs the repo root, a result CSV, a generated-config folder
or the installed qlib dataset imports it from here.  Before this module existed
each entry point recomputed ``Path(__file__).resolve().parents[N]`` separately,
so a file moved one level deep silently wrote its results somewhere else.
"""
from __future__ import annotations

import os
from pathlib import Path

# a_share/_core/paths.py -> parents[2] is the repository root.
REPO_ROOT = Path(__file__).resolve().parents[2]
A_SHARE_DIR = REPO_ROOT / "a_share"

# ---- configuration --------------------------------------------------------
CONFIG_DIR = A_SHARE_DIR / "config"
BASE_CONFIG = CONFIG_DIR / "benchmark_latest.yaml"
LIGHTGBM_CONFIG = CONFIG_DIR / "workflow_lightgbm_cn.yaml"
RETRAIN_POLICY = CONFIG_DIR / "retrain_policy.yaml"
# Per-model retrain strategies + preset schemes + scheduler queue.
RETRAIN_STRATEGIES = CONFIG_DIR / "retrain_strategies.yaml"
RETRAIN_QUEUE = A_SHARE_DIR / "retrain_queue.json"
GEN_DIR = CONFIG_DIR / "generated"
MODEL_GEN_DIR = GEN_DIR / "models"
WALKFORWARD_GEN_DIR = CONFIG_DIR / "walkforward"
# The canonical tuned variant used by walk-forward / retrain by default.
DEFAULT_BASE_CONFIG = GEN_DIR / "label5d_rank_lgbm.yaml"
# Where generated configs written by ``a_share.models.zoo`` land (mirrors the
# delivery bundle layout, which is why backfill looks in two places).
DELIVERY_PACKAGE_DIR = REPO_ROOT / "delivery" / "QuantDesk"

# ---- experiment tracking --------------------------------------------------
MLRUNS = REPO_ROOT / "mlruns"

# ---- result ledgers -------------------------------------------------------
TUNING_RESULTS = A_SHARE_DIR / "tuning_results.csv"
WALKFORWARD_RESULTS = A_SHARE_DIR / "walkforward_results.csv"
MODEL_RUNS = A_SHARE_DIR / "model_runs.csv"
MODEL_SIGNAL_INDEX = A_SHARE_DIR / "model_signal_index.csv"
MODEL_TRAIN_SUMMARY = A_SHARE_DIR / "model_train_summary.json"

# ---- logs -----------------------------------------------------------------
TUNING_LOGS = A_SHARE_DIR / "tuning_logs"
WALKFORWARD_LOGS = A_SHARE_DIR / "walkforward_logs"
MODEL_LOGS = A_SHARE_DIR / "model_logs"
LOG_DIRS = (TUNING_LOGS, WALKFORWARD_LOGS, MODEL_LOGS)

# ---- generated signals ----------------------------------------------------
SIGNALS_DIR = A_SHARE_DIR / "signals"

# ---- retrain state machine ------------------------------------------------
RETRAIN_STATE = A_SHARE_DIR / "retrain_state.json"
RETRAIN_HISTORY = A_SHARE_DIR / "retrain_history.jsonl"
RETRAIN_STATUS = A_SHARE_DIR / "retrain_status.md"

# ---- qlib dataset ---------------------------------------------------------
# CLI defaults keep this literal (unchanged command-line behaviour).
DEFAULT_PROVIDER_URI = "~/.qlib/qlib_data/cn_data"
PROVIDER_ENV = "QLIB_PROVIDER_URI"


def default_provider() -> Path:
    """The dataset path the ``a_share`` CLIs default to, unexpanded-env free."""
    return Path(DEFAULT_PROVIDER_URI).expanduser()


def provider_uri(value: str | Path | None = None) -> Path:
    """Resolve a dataset path.

    ``value`` wins when given, then the ``QLIB_PROVIDER_URI`` environment
    variable, then :data:`DEFAULT_PROVIDER_URI`.  The environment hook is how
    the workbench points at an offline data pack; CLI flags keep overriding it.
    """
    if value:
        return Path(value).expanduser()
    return Path(os.environ.get(PROVIDER_ENV, DEFAULT_PROVIDER_URI)).expanduser()


def ensure_dir(path: Path) -> Path:
    """``mkdir -p`` that also returns the path, for one-line call sites."""
    path.mkdir(parents=True, exist_ok=True)
    return path
