"""mlflow file-store discovery helpers.

qlib records every workflow into an mlflow *file* store: ``mlruns/<exp_id>/<run_id>``
where each run directory holds ``meta.yaml``, ``metrics/<name>`` and
``artifacts/``.  Discovering "the run that was just produced", "the newest run",
and "which experiment owns this run" was reimplemented in ``a_share.tune``,
``a_share.walk_forward``, ``a_share.models.zoo``, ``a_share.predict_latest``,
``workbench.api.data`` and ``workbench.api.models`` -- each with a subtly
different glob.  All of them now call into this module.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from a_share._core import paths
from a_share._core.tabular import read_rows

META_NAME = "meta.yaml"
_NAME_RE = re.compile(r"^name:\s*(.+)$")


@dataclass(frozen=True)
class RunInfo:
    """A discovered mlflow run directory."""

    path: Path
    experiment_id: str
    experiment_name: str
    mtime: float

    @property
    def run_id(self) -> str:
        return self.path.name

    @property
    def metrics_dir(self) -> Path:
        return self.path / "metrics"

    @property
    def artifacts_dir(self) -> Path:
        return self.path / "artifacts"

    @property
    def pred_path(self) -> Path:
        return self.artifacts_dir / "pred.pkl"

    def has_pred(self) -> bool:
        return self.pred_path.exists()


def _meta_value(meta: Path, key: str = "name") -> str:
    """Read one scalar field out of an mlflow ``meta.yaml`` without PyYAML."""
    if not meta.exists():
        return ""
    pattern = re.compile(rf"^{re.escape(key)}:\s*(.+)$")
    for line in meta.read_text(encoding="utf-8", errors="replace").splitlines():
        match = pattern.match(line.strip())
        if match:
            return match.group(1).strip().strip("'\"")
    return ""


def experiment_name_of(run_dir: Path) -> str:
    """Resolve the experiment name for a run directory.

    mlflow writes the name on the *experiment* ``meta.yaml``; some qlib versions
    also stamp it on the run itself, which is checked first for speed.
    """
    name = _meta_value(run_dir / META_NAME)
    if name:
        return name
    return _meta_value(run_dir.parent / META_NAME)


def iter_runs(
    root: Path | None = None,
    *,
    require_meta: bool = True,
) -> Iterable[RunInfo]:
    """Yield every run directory under ``root`` (default: the repo ``mlruns``)."""
    root = root or paths.MLRUNS
    if not root.exists():
        return
    for run_dir in root.glob("*/*"):
        if not run_dir.is_dir():
            continue
        if require_meta and not (run_dir / META_NAME).exists():
            continue
        yield RunInfo(
            path=run_dir,
            experiment_id=run_dir.parent.name,
            experiment_name=experiment_name_of(run_dir),
            mtime=run_dir.stat().st_mtime,
        )


def list_runs(root: Path | None = None, *, newest_first: bool = True) -> list[RunInfo]:
    runs = list(iter_runs(root))
    runs.sort(key=lambda r: r.mtime, reverse=newest_first)
    return runs


def latest_run(root: Path | None = None) -> RunInfo | None:
    runs = list_runs(root)
    return runs[0] if runs else None


def find_run(run_id: str, root: Path | None = None) -> RunInfo:
    """Locate a run by id, raising ``FileNotFoundError`` with a useful message."""
    root = root or paths.MLRUNS
    for run_dir in root.glob(f"*/{run_id}"):
        if run_dir.is_dir():
            return RunInfo(
                path=run_dir,
                experiment_id=run_dir.parent.name,
                experiment_name=experiment_name_of(run_dir),
                mtime=run_dir.stat().st_mtime,
            )
    raise FileNotFoundError(f"run {run_id} not found under {root}")


def snapshot_ids(root: Path | None = None) -> set[str]:
    """Return the run ids currently on disk, for before/after diffing."""
    return {r.run_id for r in iter_runs(root)}


def newest_since(snapshot: set[str], root: Path | None = None) -> RunInfo | None:
    """The newest run that is not in ``snapshot`` (i.e. just produced)."""
    fresh = [r for r in iter_runs(root) if r.run_id not in snapshot]
    return max(fresh, key=lambda r: r.mtime) if fresh else None


def experiment_id_for_name(name: str, root: Path | None = None) -> str | None:
    """Map an experiment name to its numeric directory id."""
    root = root or paths.MLRUNS
    if not name or not root.exists():
        return None
    for meta in root.glob(f"*/{META_NAME}"):
        if _meta_value(meta) == name:
            return meta.parent.name
    return None


def latest_run_after(
    started_at: float,
    experiment_name: str = "",
    root: Path | None = None,
    tolerance_s: float = 2.0,
) -> RunInfo | None:
    """Newest run started after ``started_at``, optionally scoped to one experiment.

    Restricting to the experiment keeps an overlapping training in another
    experiment from being mis-attributed by mtime.  Runs without metric files are
    de-prioritised: qlib may append an empty "workflow" recorder at teardown.
    """
    root = root or paths.MLRUNS
    experiment_id = experiment_id_for_name(experiment_name, root) if experiment_name else None
    if experiment_id:
        candidates = [r for r in iter_runs(root) if r.experiment_id == experiment_id]
    else:
        candidates = list(iter_runs(root))
    fresh = [r for r in candidates if r.mtime >= started_at - tolerance_s]
    with_metrics = [r for r in fresh if any(r.metrics_dir.glob("*"))]
    pool = with_metrics or fresh
    return max(pool, key=lambda r: r.mtime) if pool else None


def read_metrics(run_dir: Path | None) -> dict[str, float]:
    """Parse ``metrics/<name>`` files: each line is ``<timestamp> <value> <step>``."""
    out: dict[str, float] = {}
    if run_dir is None:
        return out
    metrics_dir = run_dir / "metrics"
    if not metrics_dir.is_dir():
        return out
    for path in metrics_dir.glob("*"):
        if not path.is_file():
            continue
        lines = [x.strip() for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
        if not lines:
            continue
        parts = lines[-1].split()
        if len(parts) < 2:
            continue
        try:
            out[path.name] = float(parts[1])
        except ValueError:
            continue
    return out


def model_run_map() -> dict[str, str]:
    """``run_id -> model_id`` attribution from ``a_share/model_runs.csv``."""
    out: dict[str, str] = {}
    for row in read_rows(paths.MODEL_RUNS):
        run_id = row.get("run_id", "")
        model_id = row.get("model_id", "")
        if run_id and model_id:
            out[run_id] = model_id
    return out


def model_id_from_experiment(name: str) -> str:
    """Recover a registry model id from ``a_share_model_<id>_<strategy>``."""
    match = re.search(r"a_share_model_(.+?)_(?:topk\d+_drop\d+|weekly_)", name)
    return match.group(1) if match else ""


def as_dict(run: RunInfo, metrics: dict[str, Any] | None = None) -> dict[str, Any]:
    """Flat description used by the workbench ``/api/runs`` payload.

    The key set and values are part of the public API because the dashboard
    renders them directly.

    .. note::
       ``name`` is intentionally an empty string.  The historical implementation
       tried to read it out of the run's ``meta.yaml`` but broke out of the scan
       on the first ``params:``/``tags:`` line and never assigned it, so every
       response shipped ``"name": ""``.  Reconstructing the behaviour preserves
       the response byte-for-byte; the experiment name is available on the
       richer payloads (``a_share.model_signals.list_runs``) instead.
    """
    return {
        "run_id": run.run_id,
        "experiment_id": run.experiment_id,
        "mtime": run.mtime,
        "name": "",
        "metrics": metrics or {},
        "has_pred": run.has_pred(),
        "has_ic": (run.artifacts_dir / "sig_analysis" / "ic.pkl").exists(),
        "has_portfolio": (run.artifacts_dir / "portfolio_analysis" / "report_normal_1day.pkl").exists(),
    }
