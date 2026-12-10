"""Tests for the delivery packager (``a_share.package_delivery``).

The packager decides what leaves the building, so these tests pin the rules:
generated/machine-specific files are excluded, the layout is stable, batch files
are CRLF, and the manifest records a verifiable SHA-256.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from a_share import package_delivery as pkg


# ---------------------------------------------------------------------------
# exclusion rules
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("relative", [
    "qlib/__pycache__/x.cpython-313.pyc",
    "a_share/data/__pycache__/bootstrap_cn.cpython-313.pyc",
    "workbench/app.pyc",
    "a_share/tuning_logs/wf_2024.log",
    "a_share/config/walkforward/wf_2024.yaml",
    "a_share/config/generated/models/lgbm_alpha158_20261202_072635.yaml",
    "a_share/retrain_history.jsonl",
    "a_share/retrain_status.md",
    "a_share/retrain_queue.json",
    "a_share/retrain_state.json",
    "a_share/model_train_summary.json",
    "a_share/model_runs.csv",
    "a_share/model_signal_index.csv",
    "a_share/signals/lgbm_alpha158_2026-12-10.csv",
    "a_share/data/stock_profile.csv",
    "a_share/model_logs/xgb_cli.json",
    "workbench/tasks.jsonl",
    "workbench/data_packs/cn_data.tar.gz",
    "workbench/exports/signals_x.csv",
    "live_trading/out/orders.json",
    "live_trading/.cache/minute.bin",
    "live_trading/config/ui_overlay.yaml",
    "qlib/tests/test_config_validation.py",
    "mlruns/565933208657179974/run_x/artifacts/pred.pkl",
    "mlruns/.trash/junk",
    "a_share/x.swp",
])
def test_excluded_paths(relative):
    assert pkg._is_excluded(Path(relative))


@pytest.mark.parametrize("relative", [
    "a_share/_core/paths.py",
    "a_share/config/benchmark_latest.yaml",
    "workbench/static/app.js",
    "workbench/templates/index.html",
    "qlib/data/_libs/rolling.cp313-win_amd64.pyd",
    "live_trading/config/default.yaml",
    "live_trading/templates/ptrade_strategy.py",
    "scripts/dump_bin.py",
])
def test_included_paths(relative):
    assert not pkg._is_excluded(Path(relative))


# ---------------------------------------------------------------------------
# plan
# ---------------------------------------------------------------------------
def test_bundle_is_source_only():
    assert "live_trading" in pkg.INCLUDE_TREES
    assert "mlruns" not in pkg.INCLUDE_TREES
    assert "tests" in pkg.EXCLUDE_DIRS


def test_plan_records_files_and_bytes(tmp_path: Path, monkeypatch):
    repo = tmp_path / "repo"
    (repo / "a_share").mkdir(parents=True)
    (repo / "a_share" / "keep.py").write_text("x" * 10, encoding="utf-8")
    (repo / "a_share" / "__pycache__").mkdir()
    (repo / "a_share" / "__pycache__" / "drop.pyc").write_bytes(b"bin")
    monkeypatch.setattr(pkg, "REPO_ROOT", repo)
    monkeypatch.setattr(pkg, "PACKAGING_DIR", repo / "packaging")
    monkeypatch.setattr(pkg, "INCLUDE_TREES", ("a_share",))
    monkeypatch.setattr(pkg, "PACKAGING_FILES", ())

    plan = pkg.collect_plan()
    relative = [p.as_posix() for _, p in plan.files]
    assert relative == ["a_share/keep.py"]
    assert plan.total_bytes == 10


def test_plan_skips_missing_trees(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(pkg, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(pkg, "PACKAGING_DIR", tmp_path / "packaging")
    monkeypatch.setattr(pkg, "INCLUDE_TREES", ("does_not_exist",))
    monkeypatch.setattr(pkg, "PACKAGING_FILES", ())
    plan = pkg.collect_plan()
    assert plan.files == []
    assert any("missing" in skip for skip in plan.skipped_trees)


def test_plan_groups_by_tree(tmp_path: Path, monkeypatch):
    repo = tmp_path / "repo"
    (repo / "a_share").mkdir(parents=True)
    (repo / "qlib").mkdir()
    (repo / "a_share" / "a.py").write_text("aa", encoding="utf-8")
    (repo / "a_share" / "b.py").write_text("bb", encoding="utf-8")
    (repo / "qlib" / "c.py").write_text("c", encoding="utf-8")
    monkeypatch.setattr(pkg, "REPO_ROOT", repo)
    monkeypatch.setattr(pkg, "PACKAGING_DIR", repo / "packaging")
    monkeypatch.setattr(pkg, "INCLUDE_TREES", ("a_share", "qlib"))
    monkeypatch.setattr(pkg, "PACKAGING_FILES", ())

    groups = pkg.collect_plan().by_tree()
    assert groups["a_share"] == (2, 4)
    assert groups["qlib"] == (1, 1)


# ---------------------------------------------------------------------------
# staging
# ---------------------------------------------------------------------------
def test_stage_copies_files_and_normalizes_batch_line_endings(tmp_path: Path, monkeypatch):
    repo = tmp_path / "repo"
    (repo / "packaging").mkdir(parents=True)
    (repo / "a_share").mkdir()
    (repo / "a_share" / "mod.py").write_text("pass\n", encoding="utf-8")
    # A batch file written with bare LF must come out as CRLF.
    (repo / "packaging" / "启动.bat").write_bytes("@echo off\necho hi\n".encode("utf-8"))

    stage_dir = tmp_path / "stage" / "QuantDesk"
    monkeypatch.setattr(pkg, "REPO_ROOT", repo)
    monkeypatch.setattr(pkg, "PACKAGING_DIR", repo / "packaging")
    monkeypatch.setattr(pkg, "STAGE_DIR", stage_dir)
    monkeypatch.setattr(pkg, "INCLUDE_TREES", ("a_share",))
    monkeypatch.setattr(pkg, "PACKAGING_FILES", ("启动.bat",))

    pkg.stage(pkg.collect_plan())
    assert (stage_dir / "a_share" / "mod.py").exists()
    data = (stage_dir / "启动.bat").read_bytes()
    assert b"\r\n" in data
    assert b"\n" not in data.replace(b"\r\n", b"")


def test_stage_cleans_the_previous_tree(tmp_path: Path, monkeypatch):
    stage_dir = tmp_path / "QuantDesk"
    stage_dir.mkdir()
    (stage_dir / "stale.txt").write_text("old", encoding="utf-8")
    repo = tmp_path / "repo"
    (repo / "a_share").mkdir(parents=True)
    (repo / "a_share" / "a.py").write_text("a", encoding="utf-8")
    monkeypatch.setattr(pkg, "REPO_ROOT", repo)
    monkeypatch.setattr(pkg, "PACKAGING_DIR", repo / "packaging")
    monkeypatch.setattr(pkg, "STAGE_DIR", stage_dir)
    monkeypatch.setattr(pkg, "INCLUDE_TREES", ("a_share",))
    monkeypatch.setattr(pkg, "PACKAGING_FILES", ())

    pkg.stage(pkg.collect_plan())
    assert not (stage_dir / "stale.txt").exists()
    assert (stage_dir / "a_share" / "a.py").exists()


# ---------------------------------------------------------------------------
# zip + manifest
# ---------------------------------------------------------------------------
def test_create_zip_uses_a_single_top_level_folder(tmp_path: Path):
    source = tmp_path / "QuantDesk"
    (source / "a_share").mkdir(parents=True)
    (source / "a_share" / "a.py").write_text("a", encoding="utf-8")
    (source / "启动工作台.bat").write_bytes(b"@echo off\r\n")

    destination = pkg.create_zip(tmp_path / "out.zip", source)
    import zipfile

    names = zipfile.ZipFile(destination).namelist()
    assert all(name.startswith("QuantDesk/") for name in names)
    assert "QuantDesk/a_share/a.py" in names


def test_record_writes_a_verifiable_sha256(tmp_path: Path, monkeypatch):
    bundle = tmp_path / "QuantDesk-v9.9.9.zip"
    bundle.write_bytes(b"payload")
    manifest = tmp_path / "交付清单.json"
    monkeypatch.setattr(pkg, "MANIFEST", manifest)

    entry = pkg.record(bundle, version="9.9.9")
    assert entry["sha256"] == pkg.sha256_file(bundle)
    assert entry["size_bytes"] == 7
    stored = json.loads(manifest.read_text(encoding="utf-8"))
    assert stored["QuantDesk-v9.9.9.zip"]["version"] == "9.9.9"


def test_record_preserves_previous_entries(tmp_path: Path, monkeypatch):
    manifest = tmp_path / "交付清单.json"
    manifest.write_text(json.dumps({"old.zip": {"sha256": "abc"}}), encoding="utf-8")
    bundle = tmp_path / "new.zip"
    bundle.write_bytes(b"x")
    monkeypatch.setattr(pkg, "MANIFEST", manifest)

    pkg.record(bundle, version="1.0.0")
    stored = json.loads(manifest.read_text(encoding="utf-8"))
    assert "old.zip" in stored and "new.zip" in stored


# ---------------------------------------------------------------------------
# versioning
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("existing,expected", [
    ([], "1.4.0"),
    ([(1, 3, 2)], "1.3.3"),
    ([(1, 3, 9)], "1.3.10"),
    ([(1, 2), (1, 3, 2)], "1.3.3"),
    ([(2, 0, 0), (1, 9, 9)], "2.0.1"),
])
def test_next_version(existing, expected):
    assert pkg.next_version(existing) == expected


def test_existing_versions_reads_the_delivery_dir(tmp_path: Path, monkeypatch):
    (tmp_path / "QuantDesk-v1.0.zip").write_bytes(b"")
    (tmp_path / "QuantDesk-v1.2.6.zip").write_bytes(b"")
    (tmp_path / "unrelated.zip").write_bytes(b"")
    monkeypatch.setattr(pkg, "DELIVERY_DIR", tmp_path)
    assert sorted(pkg._existing_versions()) == [(1, 0), (1, 2, 6)]


# ---------------------------------------------------------------------------
# CLI guards
# ---------------------------------------------------------------------------
def test_main_rejects_a_malformed_version(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(pkg, "MANIFEST", tmp_path / "m.json")
    monkeypatch.setattr(pkg, "collect_plan", lambda: pkg.Plan(files=[(Path("x.py"), Path("x.py"))]))
    assert pkg.main(["--version", "1.4"]) == 1
    assert pkg.main(["--version", "v1.4.0"]) == 1


def test_main_errors_when_nothing_to_pack(monkeypatch):
    monkeypatch.setattr(pkg, "collect_plan", lambda: pkg.Plan())
    assert pkg.main([]) == 1
