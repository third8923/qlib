"""Regression tests for workbench view correctness.

Two real defects found during end-to-end validation:

1. ``overview()`` reported the newest run directory as "latest", but interrupted
   trainings leave empty shell directories, so the dashboard's KPI panel showed
   nothing even though plenty of completed runs existed.
2. The consensus view attributed generic watchlists (``watchlist_2026-11-27.csv``)
   to a phantom model named "watchlist", inflating the model count while the
   day view -- which used a stricter rule -- disagreed.  The two views must agree.
"""
from __future__ import annotations

import csv
from pathlib import Path

import pytest

from workbench.api import data as d


# ---------------------------------------------------------------------------
# latest-run selection
# ---------------------------------------------------------------------------
def _run(run_id: str, mtime: float, metrics: dict | None = None,
         pred: bool = False) -> dict:
    return {"run_id": run_id, "mtime": mtime, "metrics": metrics or {},
            "has_pred": pred, "name": ""}


def test_is_completed_requires_metrics_or_predictions():
    assert d._is_completed(_run("a", 1, {"IC": 0.1})) is True
    assert d._is_completed(_run("b", 1, pred=True)) is True
    assert d._is_completed(_run("c", 1)) is False


def test_overview_skips_metrics_less_shells(monkeypatch):
    runs = [
        _run("shell_newest", 300),                     # interrupted training
        _run("shell_second", 200),
        _run("real_run", 100, {"IC": 0.03, "ICIR": 0.2}),
    ]
    monkeypatch.setattr(d, "list_runs", lambda: runs)
    monkeypatch.setattr(d, "walkforward_rows", lambda: [])
    monkeypatch.setattr(d, "signals", lambda: [])
    monkeypatch.setattr(d, "tuning_rows", lambda: [])
    monkeypatch.setattr(d, "data_status", lambda: {})
    monkeypatch.setattr(d, "retrain_info", lambda: {})

    ov = d.overview()
    assert ov["latest_run"]["run_id"] == "real_run"
    assert ov["latest_run"]["metrics"]["IC"] == 0.03
    assert ov["run_count"] == 3
    assert ov["completed_run_count"] == 1


def test_overview_with_only_shells_reports_no_latest(monkeypatch):
    monkeypatch.setattr(d, "list_runs", lambda: [_run("shell", 1)])
    monkeypatch.setattr(d, "walkforward_rows", lambda: [])
    monkeypatch.setattr(d, "signals", lambda: [])
    monkeypatch.setattr(d, "tuning_rows", lambda: [])
    monkeypatch.setattr(d, "data_status", lambda: {})
    monkeypatch.setattr(d, "retrain_info", lambda: {})

    ov = d.overview()
    assert ov["latest_run"]["run_id"] is None
    assert ov["latest_run"]["metrics"] == {}


# ---------------------------------------------------------------------------
# model attribution
# ---------------------------------------------------------------------------
@pytest.fixture
def signal_env(tmp_path: Path, monkeypatch):
    """A signal dir with model watchlists plus a generic watchlist."""
    sig_dir = tmp_path / "signals"
    sig_dir.mkdir()
    index = tmp_path / "model_signal_index.csv"

    def write_signal(name: str, date: str, rows: int = 2) -> None:
        lines = [
            "rank,date,instrument,code,name,score,$close,$change",
        ]
        for i in range(1, rows + 1):
            lines.append(f"{i},{date},SH{600000+i:06d},{600000+i:06d},股票{i},"
                         f"0.{i},10.0,0.01")
        (sig_dir / name).write_text("\ufeff" + "\n".join(lines) + "\n", encoding="utf-8")

    write_signal("lgbm_alpha158_2026-12-04.csv", "2026-12-04")
    write_signal("xgb_alpha158_2026-12-04.csv", "2026-12-04")
    write_signal("watchlist_2026-12-04.csv", "2026-12-04")       # generic!
    write_signal("live_2026Q4_watchlist.csv", "2026-12-04")      # generic!
    index.write_text(
        "timestamp,model_id,run_id,strategy,date,topk,universe,file,avg_score,up_count\n"
        "2026-12-04T10:00:00,lgbm_alpha158,run1,,2026-12-04,30,800,"
        "lgbm_alpha158_2026-12-04.csv,0.3,1\n"
        "2026-12-04T11:00:00,xgb_alpha158,run2,,2026-12-04,30,800,"
        "xgb_alpha158_2026-12-04.csv,0.4,1\n",
        encoding="utf-8-sig",
    )

    monkeypatch.setattr(d.paths, "SIGNALS_DIR", sig_dir)
    monkeypatch.setattr(d.paths, "MODEL_SIGNAL_INDEX", index)
    return sig_dir, index


def test_generic_watchlists_are_not_treated_as_models(signal_env):
    model_files = d._model_files()
    assert "watchlist_2026-12-04.csv" not in model_files
    assert "live_2026Q4_watchlist.csv" not in model_files
    assert model_files["lgbm_alpha158_2026-12-04.csv"] == "lgbm_alpha158"


def test_consensus_and_day_agree_on_the_model_set(signal_env):
    cons = d.consensus()
    day = d.signals_day()
    assert cons["model_ids"] == day["model_ids"] == ["lgbm_alpha158", "xgb_alpha158"]
    assert "watchlist" not in cons["model_ids"]


def test_consensus_counts_only_real_models(signal_env):
    cons = d.consensus()
    assert cons["stats"]["model_count"] == 2
    # Both models picked the same two instruments -> 2 votes each.
    assert cons["stats"]["stock_count"] == 2
    assert all(s["votes"] == 2 for s in cons["stocks"])


def test_consensus_defaults_to_newest_signal_day_with_date_switch(signal_env):
    """The board opens on the newest signal day even mid-retrain, and exposes
    per-date model counts + every earlier day so the UI can offer a switcher."""
    sig_dir, index = signal_env
    (sig_dir / "lgbm_alpha158_2026-12-10.csv").write_text(
        "\ufeffrank,date,instrument,code,name,score,$close,$change\n"
        "1,2026-12-10,SH600703,600703,新标的,0.9,7.88,0.02\n",
        encoding="utf-8",
    )
    with index.open("a", encoding="utf-8", newline="") as fp:
        csv.writer(fp).writerow(["2026-12-10T10:00:00", "lgbm_alpha158", "run10",
                                 "", "2026-12-10", "30", "800",
                                 "lgbm_alpha158_2026-12-10.csv", "0.9", "1"])
    cons = d.consensus()
    # Newest day wins by default, with an honest single-model flag.
    assert cons["date"] == "2026-12-10"
    assert cons["model_ids"] == ["lgbm_alpha158"]
    assert cons["multi_model"] is False
    assert "2026-12-04" in cons["dates"]
    assert cons["date_model_counts"]["2026-12-10"] == 1
    assert cons["date_model_counts"]["2026-12-04"] == 2
    # An earlier, fuller day is still reachable through the date switcher.
    forced = d.consensus("2026-12-04")
    assert forced["model_ids"] == ["lgbm_alpha158", "xgb_alpha158"]
    assert forced["multi_model"] is True


def test_duplicate_index_rows_use_the_newest_timestamp(signal_env):
    sig_dir, index = signal_env
    # Simulate a retrain: the same file re-indexed later under the same model.
    with index.open("a", encoding="utf-8", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(["2026-12-05T09:00:00", "xgb_alpha158", "run3", "",
                         "2026-12-04", "30", "800",
                         "lgbm_alpha158_2026-12-04.csv", "0.4", "1"])
    model_files = d._model_files()
    # The newest row wins, deterministically.
    assert model_files["lgbm_alpha158_2026-12-04.csv"] == "xgb_alpha158"


# ---------------------------------------------------------------------------
# find_run must skip runs without predictions
# ---------------------------------------------------------------------------
def test_find_run_skips_runs_without_pred(tmp_path: Path):
    """Interrupted trainings leave empty shells; they must not be selected."""
    from a_share.predict_latest import find_run

    root = tmp_path / "mlruns"
    # Newest run has meta but no pred.pkl (interrupted).
    shell = root / "1" / "shell_run"
    shell.mkdir(parents=True)
    (shell / "meta.yaml").write_text("run_id: shell_run\n", encoding="utf-8")

    # Slightly older run with a real prediction artefact.
    real = root / "1" / "real_run"
    real.mkdir(parents=True)
    (real / "meta.yaml").write_text("run_id: real_run\n", encoding="utf-8")
    (real / "artifacts").mkdir()
    (real / "artifacts" / "pred.pkl").write_bytes(b"x")

    import os
    import time

    now = time.time()
    os.utime(shell, (now, now))
    os.utime(real, (now - 60, now - 60))

    assert find_run(root, None).name == "real_run"


def test_find_run_honours_an_explicit_id(tmp_path: Path):
    from a_share.predict_latest import find_run

    root = tmp_path / "mlruns"
    run = root / "2" / "explicit"
    run.mkdir(parents=True)
    (run / "meta.yaml").write_text("run_id: explicit\n", encoding="utf-8")
    assert find_run(root, "explicit").name == "explicit"


def test_find_run_raises_when_there_is_nothing(tmp_path: Path):
    from a_share.predict_latest import find_run

    with pytest.raises(FileNotFoundError):
        find_run(tmp_path / "empty", None)
