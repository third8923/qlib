"""Subprocess launching for qlib workflows.

Every runner used to build its own environment (``PYTHONPATH`` + the mlflow
file-store opt-in) and its own ``subprocess.run`` invocation, and each copy
logged differently.  These helpers centralise that so the environment can never
drift between the tuning, walk-forward, model-lab and workbench runners.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from a_share._core import paths

#: qlib's default experiment manager writes an mlflow *file* store, which
#: mlflow 3.x only allows when this flag is set.
MLFLOW_FILE_STORE_ENV = "MLFLOW_ALLOW_FILE_STORE"

#: Forces child interpreters to emit UTF-8 regardless of the console code page.
#: Without it a child's ``sys.stdout`` is cp936/GBK on a Chinese Windows install
#: while every parent here decodes the pipe as UTF-8, so any Chinese in a child's
#: log (qlib progress lines, our own ``[config]``/``[done]`` output) arrives as
#: mojibake in the workbench task centre.
PYTHONIOENCODING_ENV = "PYTHONIOENCODING"
UTF8_ENCODING = "utf-8"


def workflow_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """Environment for a child qlib process.

    Prepends the repository root to ``PYTHONPATH`` so ``-m a_share...`` works
    from any working directory, opts into the mlflow file store, and pins the
    child's stdio encoding to UTF-8 so Chinese log output survives the pipe.
    """
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in (str(paths.REPO_ROOT), env.get("PYTHONPATH", "")) if p
    )
    env.setdefault(MLFLOW_FILE_STORE_ENV, "true")
    env[PYTHONIOENCODING_ENV] = UTF8_ENCODING
    if extra:
        env.update(extra)
    return env


def module_command(*args: str) -> list[str]:
    """``[python, -m, a_share.x, ...]`` using the current interpreter."""
    return [sys.executable, *args]


@dataclass
class RunOutcome:
    """Result of one child workflow process."""

    command: list[str]
    returncode: int
    log_path: Path | None
    elapsed_s: float

    @property
    def ok(self) -> bool:
        return self.returncode == 0


def run_workflow(
    config: Path,
    *,
    log_path: Path | None = None,
    extra_env: dict[str, str] | None = None,
    cwd: Path | None = None,
) -> RunOutcome:
    """Run ``python -m a_share.run_benchmark <config>`` with logging.

    ``run_benchmark`` (not ``qlib.cli.run``) is deliberate: it installs the
    mlflow-3 compatibility shim before qlib imports mlflow.
    """
    cmd = module_command("-m", "a_share.run_benchmark", str(config))
    started = time.time()
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w", encoding="utf-8") as fp:
            proc = subprocess.run(
                cmd,
                cwd=str(cwd or paths.REPO_ROOT),
                env=workflow_env(extra_env),
                stdout=fp,
                stderr=subprocess.STDOUT,
                check=False,
            )
    else:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd or paths.REPO_ROOT),
            env=workflow_env(extra_env),
            check=False,
        )
    return RunOutcome(
        command=cmd,
        returncode=proc.returncode,
        log_path=log_path,
        elapsed_s=time.time() - started,
    )


def run_module(
    *args: str,
    log_path: Path | None = None,
    extra_env: dict[str, str] | None = None,
    cwd: Path | None = None,
    stream_log: bool = False,
) -> RunOutcome:
    """Run an arbitrary ``python -m a_share...`` module.

    ``stream_log=True`` forwards the child's stdout/stderr to our own stream
    (used by the retrainer, whose console output is the audit trail); otherwise
    the output goes to ``log_path``.
    """
    cmd = module_command(*args)
    started = time.time()
    kwargs = {
        "cwd": str(cwd or paths.REPO_ROOT),
        "env": workflow_env(extra_env),
        "check": False,
    }
    if stream_log or log_path is None:
        proc = subprocess.run(cmd, **kwargs)
    else:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w", encoding="utf-8") as fp:
            proc = subprocess.run(cmd, stdout=fp, stderr=subprocess.STDOUT, **kwargs)
    return RunOutcome(
        command=cmd,
        returncode=proc.returncode,
        log_path=log_path,
        elapsed_s=time.time() - started,
    )


def artifacts_are_valid(run_dir: Path | None, metrics: dict[str, float] | None = None) -> bool:
    """True when a run produced predictions *and* an IC metric.

    mlflow 3.x's file store can raise during teardown (a metric file is read
    back while still empty) *after* every metric and ``pred.pkl`` were written,
    and CUDA/torch can abort the interpreter on Windows shutdown.  A non-zero
    exit code therefore must not discard a run that is provably complete; judge
    by the artifacts instead.
    """
    if run_dir is None or not (run_dir / "artifacts" / "pred.pkl").exists():
        return False
    return "IC" in (metrics if metrics is not None else {})
