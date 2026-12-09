"""Regression tests for task-log encoding.

The workbench task centre used to show mojibake for any Chinese in a child
process's output: children inherited the Windows console code page (cp936/GBK)
for ``sys.stdout`` while the parent decoded the pipe as UTF-8.  These tests pin
both halves of the fix.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from a_share._core import proc

CHINESE = "中文测试 ABC"


def test_workflow_env_pins_utf8_stdio(monkeypatch):
    monkeypatch.delenv(proc.PYTHONIOENCODING_ENV, raising=False)
    env = proc.workflow_env()
    assert env[proc.PYTHONIOENCODING_ENV] == proc.UTF8_ENCODING


def test_workflow_env_overrides_an_inherited_encoding(monkeypatch):
    # A parent process may itself run under GBK; the child must still be UTF-8.
    monkeypatch.setenv(proc.PYTHONIOENCODING_ENV, "gbk")
    env = proc.workflow_env()
    assert env[proc.PYTHONIOENCODING_ENV] == "utf-8"


def test_workflow_env_sets_repo_root_on_pythonpath():
    env = proc.workflow_env()
    entries = env["PYTHONPATH"].split(__import__("os").pathsep)
    assert str(proc.paths.REPO_ROOT) in entries


def test_workflow_env_opts_into_the_mlflow_file_store():
    env = proc.workflow_env()
    assert env[proc.MLFLOW_FILE_STORE_ENV] == "true"


def test_workflow_env_applies_extras():
    env = proc.workflow_env({"MY_FLAG": "1"})
    assert env["MY_FLAG"] == "1"


def test_child_stdout_roundtrips_chinese_through_a_pipe():
    """The exact path the task runner uses: Popen + text UTF-8 + PYTHONIOENCODING."""
    child = subprocess.Popen(
        [sys.executable, "-c", f"print('{CHINESE}')"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=proc.workflow_env(),
    )
    assert child.stdout is not None
    output = child.stdout.read()
    child.wait()
    assert CHINESE in output
    # No replacement characters means the decoding agreed with the child.
    assert "\ufffd" not in output


def test_without_the_fix_chinese_would_be_lost():
    """Documents the bug: inheriting the console code page corrupts the pipe.

    This simulates the old behaviour by forcing the child to GBK, which is what
    ``sys.stdout.encoding`` resolved to before the fix.  The assertion is that
    decoding GBK bytes as UTF-8 mangles them -- proving the fix is load-bearing.
    """
    child = subprocess.Popen(
        [sys.executable, "-c", f"print('{CHINESE}')"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env={**__import__("os").environ.copy(), "PYTHONIOENCODING": "gbk"},
    )
    assert child.stdout is not None
    broken = child.stdout.read()
    child.wait()
    assert "\ufffd" in broken or CHINESE not in broken


TQDM_SCRIPT = (
    "from tqdm import tqdm\n"
    "import time\n"
    "for _ in tqdm(range(3), desc='Downloading artifacts'):\n"
    "    time.sleep(0.005)\n"
    "print('TASK_DONE_中文')\n"
)


def test_tqdm_progress_glyphs_survive_the_pipe():
    """tqdm's bar uses Unicode block glyphs (U+2588, U+2501).

    Under GBK those characters are unencodable and became U+FFFD, which is what
    showed up as mojibake in the task centre.  With the UTF-8 pin they survive
    and so does the surrounding Chinese.
    """
    child = subprocess.Popen(
        [sys.executable, "-c", TQDM_SCRIPT],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace",
        env=proc.workflow_env(),
    )
    assert child.stdout is not None
    output = child.stdout.read()
    child.wait()
    assert "TASK_DONE_中文" in output
    assert "\ufffd" not in output


def test_gbk_would_destroy_the_tqdm_bar():
    """Counterpart proving the pin matters for progress output, not just text."""
    child = subprocess.Popen(
        [sys.executable, "-c", TQDM_SCRIPT],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace",
        env={**__import__("os").environ.copy(), "PYTHONIOENCODING": "gbk"},
    )
    assert child.stdout is not None
    output = child.stdout.read()
    child.wait()
    assert "\ufffd" in output or "TASK_DONE_中文" not in output


# ---------------------------------------------------------------------------
# tasks.jsonl hygiene
# ---------------------------------------------------------------------------
def test_task_log_is_written_as_plain_utf8_without_bom(tmp_path: Path, monkeypatch):
    from workbench.api import runner

    log_path = tmp_path / "tasks.jsonl"
    monkeypatch.setattr(runner.paths, "TASKS_LOG", log_path)
    runner._log({"event": "task", "id": "abc", "note": CHINESE})

    raw = log_path.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf"), "BOM breaks JSON parsers"
    payload = json.loads(raw.decode("utf-8"))
    assert payload["note"] == CHINESE


def test_task_history_reads_back_chinese(tmp_path: Path, monkeypatch):
    from workbench.api import runner

    log_path = tmp_path / "tasks.jsonl"
    monkeypatch.setattr(runner.paths, "TASKS_LOG", log_path)
    runner._log({"event": "task", "id": "abc", "log_tail": CHINESE})

    tasks = runner.list_tasks()
    assert any(t.get("log_tail") == CHINESE for t in tasks)
