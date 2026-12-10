"""Path configuration for the qlib A-share workbench.

Every path now comes from :mod:`a_share._core.paths`, so the workbench and the
CLI tools can never disagree about where results live.  The workbench-specific
locations (data packs, exports, task log) are defined here.
"""
from __future__ import annotations

from a_share._core import paths as core_paths

WORKBENCH_DIR = core_paths.REPO_ROOT / "workbench"
REPO_ROOT = core_paths.REPO_ROOT
A_SHARE = core_paths.A_SHARE_DIR

# ---- shared layout (re-exported for API modules) --------------------------
MLRUNS = core_paths.MLRUNS
TUNING_RESULTS = core_paths.TUNING_RESULTS
WALKFORWARD_RESULTS = core_paths.WALKFORWARD_RESULTS
MODEL_RUNS = core_paths.MODEL_RUNS
MODEL_SIGNAL_INDEX = core_paths.MODEL_SIGNAL_INDEX
RETRAIN_STATE = core_paths.RETRAIN_STATE
RETRAIN_HISTORY = core_paths.RETRAIN_HISTORY
RETRAIN_STATUS = core_paths.RETRAIN_STATUS
POLICY = core_paths.RETRAIN_POLICY
RETRAIN_STRATEGIES = core_paths.RETRAIN_STRATEGIES
RETRAIN_QUEUE = core_paths.RETRAIN_QUEUE
SIGNALS_DIR = core_paths.SIGNALS_DIR
# The log panel has always shown the tuning and walk-forward logs only; model-lab
# logs live in their own directory and stay out of it so the payload is stable.
LOG_DIRS = [core_paths.TUNING_LOGS, core_paths.WALKFORWARD_LOGS]
MODEL_LOG_DIR = core_paths.MODEL_LOGS

# ---- workbench-owned locations -------------------------------------------
DEFAULT_PROVIDER = core_paths.default_provider()
QLIB_DATA_ROOT = DEFAULT_PROVIDER.parent
DATA_PACKS = WORKBENCH_DIR / "data_packs"
EXPORTS = WORKBENCH_DIR / "exports"
TEMPLATES = WORKBENCH_DIR / "templates"
STATIC = WORKBENCH_DIR / "static"
TASKS_LOG = WORKBENCH_DIR / "tasks.jsonl"


def provider_uri():
    """Dataset path, overridable via ``QLIB_PROVIDER_URI`` for offline packs."""
    return core_paths.provider_uri()
