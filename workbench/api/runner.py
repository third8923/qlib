"""Task runner for the workbench control plane.

The runner turns a UI action into a ``python -m a_share...`` command, runs it in
a background thread, streams its output into a bounded tail buffer, and records
every transition to ``workbench/tasks.jsonl`` so recent tasks survive a restart.

Command construction is a pure function (:func:`build_command`) so it can be
tested without spawning anything; execution lives in :func:`_execute`.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import tarfile
import threading
import uuid
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from a_share._core import proc

from workbench import paths

TASKS: dict[str, dict[str, Any]] = {}
_LOCK = threading.Lock()

#: Keep the in-memory tail bounded; the full log lives in the task's own log file.
_LOG_TAIL_LINES = 300
_LOG_TAIL_CHARS = 12000
_HISTORY_TASK_LIMIT = 50
_LOG_TAIL_FOR_HISTORY = 1500


def _log(event: dict[str, Any]) -> None:
    event.setdefault("timestamp", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    paths.TASKS_LOG.parent.mkdir(parents=True, exist_ok=True)
    with paths.TASKS_LOG.open("a", encoding="utf-8") as fp:
        fp.write(json.dumps(event, ensure_ascii=False) + "\n")


def list_tasks(limit: int = _HISTORY_TASK_LIMIT) -> list[dict[str, Any]]:
    """In-memory tasks (newest first) followed by task records replayed from disk."""
    with _LOCK:
        tasks = sorted(TASKS.values(), key=lambda t: t["created"], reverse=True)[:limit]
    if not paths.TASKS_LOG.exists():
        return tasks
    known = {t["id"] for t in tasks}
    for line in reversed(paths.TASKS_LOG.read_text(encoding="utf-8").splitlines()):
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if event.get("event") != "task" or event.get("id") in known:
            continue
        tasks.append(event)
        known.add(event.get("id"))
        if len(tasks) >= limit:
            break
    return tasks


def get_task(task_id: str) -> dict[str, Any] | None:
    with _LOCK:
        return TASKS.get(task_id)


def run_task(kind: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    """Start a background task and return its handle immediately."""
    params = params or {}
    # Validate the request *before* registering it, so a typo in the model name
    # returns a 400 instead of a task that fails a second later.
    build_command({"kind": kind, "params": params})

    task: dict[str, Any] = {
        "id": uuid.uuid4().hex[:12],
        "kind": kind,
        "params": params,
        "status": "running",
        "created": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "log": "",
        "returncode": None,
    }
    with _LOCK:
        TASKS[task["id"]] = task
    _log({"event": "task", **task})
    threading.Thread(target=_execute, args=(task,), daemon=True).start()
    return task


# ---------------------------------------------------------------------------
# command construction
# ---------------------------------------------------------------------------
def _flag(value: Any, flag: str) -> list[str]:
    """``("--x", value)`` when the value is set, else nothing."""
    return [flag, str(value)] if value else []


def _train_model_command(params: dict[str, Any]) -> list[str]:
    if not params.get("model"):
        raise ValueError("model is required for train_model")
    cmd = [
        "-m", "a_share.model_cli",
        "--model", str(params["model"]),
        "--strategy", str(params.get("strategy", "topk50_drop5")),
        "--market", str(params.get("market", "csi300")),
    ]
    if params.get("overrides"):
        cmd += ["--overrides", json.dumps(params["overrides"], ensure_ascii=False)]
    for key, flag in (
        ("train_start", "--train-start"), ("train_end", "--train-end"),
        ("valid_start", "--valid-start"), ("valid_end", "--valid-end"),
        ("test_start", "--test-start"), ("test_end", "--test-end"),
    ):
        cmd += _flag(params.get(key), flag)
    if params.get("dry_run"):
        cmd.append("--dry-run")
    return cmd


def _walkforward_command(params: dict[str, Any]) -> list[str]:
    cmd = ["-m", "a_share.walk_forward"]
    if params.get("quarter"):
        cmd += ["--test-quarter", str(params["quarter"])]
    else:
        years = str(params.get("years", "2022 2023 2024 2025 2026"))
        cmd += ["--test-years"] + years.split()
    cmd.append("--run")
    return cmd


def _auto_retrain_command(params: dict[str, Any]) -> list[str]:
    mode = params.get("mode")
    flag = "--force" if mode == "force" else ("--check" if mode == "check" else "--run")
    return ["-m", "a_share.auto_retrain", flag, "--notify"]


def _predict_command(params: dict[str, Any]) -> list[str]:
    cmd = ["-m", "a_share.predict_latest"]
    cmd += _flag(params.get("run_id"), "--run_id")
    cmd += ["--topk", str(params.get("topk", 50))]
    cmd += _flag(params.get("output"), "--output")
    return cmd


def _model_signal_command(params: dict[str, Any]) -> list[str]:
    cmd = ["-m", "a_share.model_signals", "generate"]
    if params.get("run_ids"):
        ids = params["run_ids"]
        if isinstance(ids, str):
            ids = [x for x in ids.replace(",", " ").split() if x]
        for run_id in ids:
            cmd += ["--run_id", str(run_id)]
    elif params.get("all"):
        cmd.append("--all")
    else:
        cmd += ["--run_id", str(params.get("run_id", ""))]
    cmd += _flag(params.get("model_id"), "--model_id")
    cmd += ["--topk", str(params.get("topk", 30))]
    if params.get("no_filter"):
        cmd.append("--no-filter")
    return cmd


def _bootstrap_command(params: dict[str, Any]) -> list[str]:
    cmd = [
        "-m", "a_share.data.bootstrap_cn", "install",
        "--target_dir", str(params.get("target_dir", paths.DEFAULT_PROVIDER_URI)),
    ]
    cmd += _flag(params.get("mirror"), "--mirror")
    if params.get("force"):
        cmd.append("--force")
    return cmd


def _incremental_command(params: dict[str, Any]) -> list[str]:
    cmd = [
        "-m", "a_share.data.update_incremental",
        "--source", str(params.get("source", "snapshot")),
        "--workers", str(params.get("workers", 3)),
    ]
    # Do not inject "today" by default.  Before the close the newest bar is
    # yesterday, and the updater resolves that from the live quote snapshot.
    # Passing today used to force a stale local calendar to win (12-04 while
    # the market had already traded through 12-09).
    if params.get("end"):
        cmd += ["--end", str(params["end"])]
    for key, flag in (("universe", "--universe"), ("symbols", "--symbols"), ("limit", "--limit")):
        cmd += _flag(params.get(key), flag)
    for key in ("live_symbols", "no_apply"):
        if params.get(key):
            cmd.append(f"--{key}")
    return cmd


def _full_calibrate_command(params: dict[str, Any]) -> list[str]:
    cmd = [
        "-m", "a_share.data.calibrate_full",
        "--target_dir", str(params.get("target_dir", paths.DEFAULT_PROVIDER)),
    ]
    for key, flag in (("mirror", "--mirror"), ("sample", "--sample"),
                      ("use_local", "--use_local"), ("tag", "--tag")):
        cmd += _flag(params.get(key), flag)
    if params.get("apply"):
        cmd.append("--apply")
    return cmd


def _refresh_signals_command(params: dict[str, Any]) -> list[str]:
    cmd = ["-m", "a_share.refresh_signals"]
    for key in ("end", "topk", "models"):
        cmd += _flag(params.get(key), f"--{key}")
    if params.get("dry_run"):
        cmd.append("--dry-run")
    return cmd


def _generate_signals_command(params: dict[str, Any]) -> list[str]:
    """Fast path: rebuild watchlists from existing runs, no retraining."""
    cmd = ["-m", "a_share.model_signals", "generate", "--all"]
    cmd += ["--topk", str(params.get("topk", 30))]
    return cmd


def _incremental_score_command(params: dict[str, Any]) -> list[str]:
    """Re-score the latest data date with saved models, no retraining."""
    cmd = ["-m", "a_share.score_incremental"]
    for key in ("end", "topk", "models"):
        cmd += _flag(params.get(key), f"--{key}")
    if params.get("dry_run"):
        cmd.append("--dry-run")
    return cmd


def _tune_command(params: dict[str, Any]) -> list[str]:
    return ["-m", "a_share.tune", "--variants", str(params.get("variants", "")), "--run"]


def _live_scan_command(params: dict[str, Any]) -> list[str]:
    cmd = ["-m", "live_trading", "scan"]
    cmd += _flag(params.get("config"), "--config")
    return cmd


#: ``kind -> builder``; ``extract_pack`` is handled in-process and has no command.
_COMMAND_BUILDERS: dict[str, Callable[[dict[str, Any]], list[str]]] = {
    "train_model": _train_model_command,
    "walkforward": _walkforward_command,
    "auto_retrain": _auto_retrain_command,
    "predict": _predict_command,
    "model_signal": _model_signal_command,
    "bootstrap": _bootstrap_command,
    "incremental_update": _incremental_command,
    "full_calibrate": _full_calibrate_command,
    "refresh_signals": _refresh_signals_command,
    "generate_signals": _generate_signals_command,
    "incremental_score": _incremental_score_command,
    "tune": _tune_command,
    "live_scan": _live_scan_command,
}


def build_command(task: dict[str, Any]) -> list[str]:
    """Turn a task description into the argv it should run.

    Raises ``ValueError`` for an unknown kind or a missing required parameter.
    """
    kind = task["kind"]
    params = task.get("params") or {}
    if kind == "extract_pack":
        # Handled inline in _execute, not via subprocess.
        return []
    if kind == "benchmark":
        return ["-m", "a_share.run_benchmark",
                str(params.get("config", "a_share/config/benchmark_latest.yaml"))]
    if kind == "sync_instruments":
        return ["-m", "a_share.data.sync_instruments"]
    builder = _COMMAND_BUILDERS.get(kind)
    if builder is None:
        raise ValueError(f"unknown task kind: {kind}")
    return builder(params)


def _execute(task: dict[str, Any]) -> None:
    """Thread body: run the command, stream its output, record the outcome."""
    try:
        if task["kind"] == "extract_pack":
            _extract_pack(task)
            return
        argv = build_command(task)
        task["command"] = " ".join(proc.module_command(*argv))
        _log({"event": "task", "id": task["id"], "status": "running",
              "command": task["command"]})
        _stream(task, argv)
    except Exception as exc:  # noqa: BLE001 - surface any failure in the task log
        task["status"] = "failed"
        task["log"] += f"\n[workbench error] {type(exc).__name__}: {exc}\n"
    finally:
        task["finished"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        _log({
            "event": "task",
            "id": task["id"],
            "status": task["status"],
            "returncode": task.get("returncode"),
            "finished": task["finished"],
            "log_tail": task.get("log", "")[-_LOG_TAIL_FOR_HISTORY:],
        })


def _stream(task: dict[str, Any], argv: list[str]) -> None:
    command = proc.module_command(*argv)
    child = subprocess.Popen(
        command,
        cwd=str(paths.REPO_ROOT),
        env=proc.workflow_env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    assert child.stdout is not None
    chunks: list[str] = []
    for line in child.stdout:
        chunks.append(line)
        if len(chunks) > _LOG_TAIL_LINES:
            chunks.pop(0)
        task["log"] = "".join(chunks)[-_LOG_TAIL_CHARS:]
    returncode = child.wait()
    task["status"] = "ok" if returncode == 0 else "failed"
    task["returncode"] = returncode


# ---------------------------------------------------------------------------
# in-process data-pack extraction
# ---------------------------------------------------------------------------
def _unpack(pack: Path, target: Path) -> None:
    suffix = pack.suffix.lower()
    if suffix == ".zip":
        with zipfile.ZipFile(pack) as archive:
            archive.extractall(target)
    elif suffix in (".gz", ".tgz") or pack.name.endswith(".tar.gz"):
        with tarfile.open(pack, "r:*") as archive:
            try:
                archive.extractall(target, filter="data")  # Python >= 3.12
            except TypeError:  # older Python without the filter kwarg
                archive.extractall(target)
    else:
        raise ValueError(f"unsupported pack format: {suffix}")


def _dataset_root(root: Path) -> Path | None:
    """Locate the qlib dataset inside an extracted pack (``calendars/day.txt``)."""
    for candidate in [root] + [p for p in root.iterdir() if p.is_dir()]:
        if (candidate / "calendars" / "day.txt").exists():
            return candidate
    for calendar_file in root.rglob("day.txt"):
        if calendar_file.parent.name == "calendars":
            return calendar_file.parent.parent
    return None


def _extract_pack(task: dict[str, Any]) -> None:
    params = task["params"]
    pack = Path(params["pack_path"]).expanduser().resolve()
    target = Path(params.get("target_dir", str(paths.DEFAULT_PROVIDER))).expanduser().resolve()
    if not pack.exists():
        raise FileNotFoundError(pack)

    staging = target.parent / f".qlib-extract-{uuid.uuid4().hex[:8]}"
    staging.mkdir(parents=True, exist_ok=True)
    try:
        task["log"] = f"Extracting {pack.name} -> {staging}\n"
        _unpack(pack, staging)
        root = _dataset_root(staging)
        if root is None:
            raise RuntimeError("no qlib dataset (calendars/day.txt) found in the pack")

        target.parent.mkdir(parents=True, exist_ok=True)
        backup = None
        if target.exists():
            backup = target.with_name(
                target.name + ".bak-" + datetime.now().strftime("%Y%m%d-%H%M%S")
            )
            target.rename(backup)
        root.rename(target)
        task["log"] += f"Installed to {target}\n"
        if backup:
            task["log"] += f"Previous dataset backed up at {backup}\n"
        task["status"] = "ok"
        task["returncode"] = 0
    except Exception as exc:  # noqa: BLE001 - reported through the task log
        task["status"] = "failed"
        task["returncode"] = 1
        task["log"] += f"\n[extract error] {type(exc).__name__}: {exc}\n"
    finally:
        shutil.rmtree(staging, ignore_errors=True)
