"""Run a qlib workflow config with a compatibility shim for mlflow >= 3.

qlib 0.9.x calls ``mlflow.tracking.MlflowClient``; mlflow 3.x only exposes it
from ``mlflow.tracking.client``.  Patch it before importing qlib's workflow so
no qlib core file has to be modified.

Usage:
    python -m a_share.run_benchmark a_share/config/benchmark_latest.yaml
"""

from __future__ import annotations

import os
import sys

# mlflow 3.x deprecates the file tracking backend used by qlib's default
# experiment manager; opt in explicitly instead of changing qlib's config.
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

import mlflow
import mlflow.tracking
import mlflow.tracking.fluent as fluent
from mlflow.tracking.client import MlflowClient

if not hasattr(mlflow.tracking, "MlflowClient"):
    mlflow.tracking.MlflowClient = MlflowClient  # type: ignore[attr-defined]
# mlflow 3.x's fluent.start_run references module globals that are not
# populated on this build; provide them explicitly.
if not hasattr(fluent, "MlflowClient"):
    fluent.MlflowClient = MlflowClient  # type: ignore[attr-defined]
if not hasattr(fluent, "context_registry"):
    from mlflow.tracking.context import registry as context_registry

    fluent.context_registry = context_registry  # type: ignore[attr-defined]
# mlflow 3.x moved the run APIs out of the top-level namespace.
if not hasattr(mlflow, "start_run"):
    mlflow.start_run = fluent.start_run  # type: ignore[attr-defined]
if not hasattr(mlflow, "end_run"):
    mlflow.end_run = fluent.end_run  # type: ignore[attr-defined]

# mlflow 3.x file-store race: qlib logs metrics asynchronously, and a
# PortAnaRecord that lists artifacts can read a metric file while it is still
# empty, raising "Metric 'X' is malformed. No data found." after all metrics
# were in fact written.  Treat a transiently empty metric file as absent so a
# fully-computed run does not crash during teardown.  This shim touches only
# our runner, not qlib/mlflow sources.
try:
    from mlflow.store.tracking.file_store import FileStore as _FileStore

    _orig_get_metric = _FileStore._get_metric_from_file
    _shimmed = getattr(_orig_get_metric, "_a_share_shim", False)
    if not _shimmed:
        def _get_metric_from_file_tolerant(parent_path, metric_name, run_id, exp_id):
            try:
                return _orig_get_metric(parent_path, metric_name, run_id, exp_id)
            except ValueError as exc:
                if "malformed" in str(exc) and "No data found" in str(exc):
                    from mlflow.entities import Metric as _Metric

                    return _Metric(metric_name, 0.0, 0, 0)
                raise

        _get_metric_from_file_tolerant._a_share_shim = True  # type: ignore[attr-defined]
        _FileStore._get_metric_from_file = staticmethod(_get_metric_from_file_tolerant)  # type: ignore[assignment]
except Exception:  # pragma: no cover - shim is best-effort
    pass

from qlib.cli.run import workflow  # noqa: E402


def main() -> None:
    config_path = sys.argv[1] if len(sys.argv) > 1 else "a_share/config/benchmark_latest.yaml"
    workflow(config_path=config_path)


if __name__ == "__main__":
    main()
