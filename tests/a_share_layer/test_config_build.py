"""Tests for config generation (the YAML contract qlib workflows depend on)."""
from __future__ import annotations

from pathlib import Path

import pytest

from a_share import tune, walk_forward
from a_share._core import paths, yamlio


def _load(path: Path) -> dict:
    return yamlio.load_config_file(path)


def test_build_config_writes_a_readable_workflow(tmp_path: Path):
    out = tune.build_config("demo", {"experiment_name": "exp_demo"}, out_dir=tmp_path)
    assert out.exists()
    doc = _load(out)
    assert doc["experiment_name"] == "exp_demo"
    # Everything a qlib workflow needs must still be present.
    for key in ("qlib_init", "market", "benchmark", "data_handler_config", "task"):
        assert key in doc
    assert doc["task"]["dataset"]["class"] == "DatasetH"


def test_build_config_applies_handler_and_model_overrides(tmp_path: Path):
    variant = {
        "handler": {"label": ["Ref($close, -1) - 1"]},
        "model": {"num_leaves": 7},
    }
    doc = _load(tune.build_config("demo", variant, out_dir=tmp_path))
    assert doc["data_handler_config"]["label"] == ["Ref($close, -1) - 1"]
    assert doc["task"]["model"]["kwargs"]["num_leaves"] == 7


def test_build_config_updates_segments_and_backtest_window(tmp_path: Path):
    variant = {
        "segments": {"test": ["2024-01-01", "2024-12-31"]},
        "backtest_range": ["2024-01-01", "2024-12-31"],
    }
    doc = _load(tune.build_config("demo", variant, out_dir=tmp_path))
    assert doc["task"]["dataset"]["kwargs"]["segments"]["test"] == ["2024-01-01", "2024-12-31"]
    for record in doc["task"]["record"]:
        if record.get("class") == "PortAnaRecord":
            backtest = record["kwargs"]["config"]["backtest"]
            assert backtest["start_time"] == "2024-01-01"
            assert backtest["end_time"] == "2024-12-31"


def test_build_config_installs_the_weekly_executor(tmp_path: Path):
    variant = {
        "executor": {
            "class": "SimulatorExecutor",
            "module_path": "qlib.backtest.executor",
            "kwargs": {"time_per_step": "week", "generate_portfolio_metrics": True},
        },
    }
    doc = _load(tune.build_config("demo", variant, out_dir=tmp_path))
    executor = next(
        record["kwargs"]["config"]["executor"]
        for record in doc["task"]["record"] if record.get("class") == "PortAnaRecord"
    )
    assert executor["kwargs"]["time_per_step"] == "week"


def test_build_config_raises_on_a_missing_replace_target(tmp_path: Path):
    variant = {"replace": [("this text does not exist", "x")]}
    with pytest.raises(ValueError, match="replace target not found"):
        tune.build_config("demo", variant, out_dir=tmp_path)


def test_every_shipped_variant_generates(tmp_path: Path):
    for name in tune.VARIANTS:
        out = tune.build_config(name, tune.VARIANTS[name], out_dir=tmp_path)
        doc = _load(out)
        assert doc["experiment_name"] == tune.VARIANTS[name]["experiment_name"]


@pytest.mark.parametrize("name", ["feat_rank_lgbm", "label5d_rank_lgbm", "csi500_rank_lgbm"])
def test_shipped_variants_carry_rank_processors(name: str, tmp_path: Path):
    doc = _load(tune.build_config(name, tune.VARIANTS[name], out_dir=tmp_path))
    classes = [p["class"] for p in doc["data_handler_config"]["infer_processors"]]
    assert "CSRankNorm" in classes


# ---------------------------------------------------------------------------
# walk-forward fold construction
# ---------------------------------------------------------------------------
def test_folds_for_year_uses_a_trailing_window():
    spec = walk_forward.folds_for_year(2024, train_years=8, valid_years=1,
                                       mode="rolling", end="2026-12-01")
    assert spec["name"] == "wf_2024"
    train, valid, test = (spec["segments"][k] for k in ("train", "valid", "test"))
    # train_start = year - valid_years - 1 - train_years, train_end = 2022-12-31.
    assert train == ["2014-01-01", "2022-12-31"]
    assert valid == ["2023-01-01", "2023-12-31"]
    assert test == ["2024-01-01", "2024-12-31"]
    # fit_end_time must not leak validation or test data into normalization.
    assert spec["handler"]["fit_end_time"] == "2022-12-31"


def test_folds_for_year_clamps_the_current_year_to_the_data_end():
    spec = walk_forward.folds_for_year(2026, 8, 1, "rolling", end="2026-12-01")
    assert spec["segments"]["test"] == ["2026-01-01", "2026-12-01"]


def test_folds_for_year_expanding_starts_in_2010():
    spec = walk_forward.folds_for_year(2024, 8, 1, "expanding", end="2026-12-01")
    assert spec["segments"]["train"][0] == "2010-01-01"


def test_fold_for_quarter_mirrors_a_live_retrain():
    spec = walk_forward.fold_for_quarter(2026, 4, train_years=8, mode="rolling",
                                         end="2026-12-01")
    assert spec["name"] == "live_2026Q4"
    assert spec["segments"]["train"] == ["2018-06-30", "2026-06-30"]
    assert spec["segments"]["valid"] == ["2026-07-01", "2026-09-30"]
    assert spec["segments"]["test"] == ["2026-10-01", "2026-12-01"]


def test_fold_for_quarter_rejects_a_quarter_after_the_data():
    with pytest.raises(ValueError, match="nothing to backtest"):
        walk_forward.fold_for_quarter(2027, 2, train_years=8, mode="rolling",
                                      end="2026-12-01")


def test_fold_for_quarter_wraps_validation_to_the_previous_year():
    spec = walk_forward.fold_for_quarter(2025, 1, train_years=8, mode="rolling",
                                         end="2026-12-01")
    assert spec["segments"]["valid"] == ["2024-10-01", "2024-12-31"]
    assert spec["segments"]["train"][1] == "2024-09-30"


def test_fold_run_name_is_model_scoped():
    spec = {"name": "live_2026Q4", "model_id": "mgt_dee"}
    assert walk_forward.fold_run_name(spec) == "mgt_dee__live_2026Q4"
    # No model id falls back to the LightGBM baseline.
    assert walk_forward.fold_run_name({"name": "wf_2024"}) == "lgbm_alpha158__wf_2024"


def test_fold_config_output_is_model_scoped(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(walk_forward, "GEN_DIR", tmp_path)
    spec = walk_forward.folds_for_year(2024, 8, 1, "rolling", end="2026-12-01")
    spec["model_id"] = "xgb_alpha158"
    out = walk_forward.build_fold_config(paths.BASE_CONFIG, spec)
    assert out.name == "xgb_alpha158__wf_2024.yaml"
    doc = _load(out)
    assert doc["experiment_name"] == "a_share_xgb_alpha158__wf_2024"
    assert doc["task"]["dataset"]["kwargs"]["segments"]["test"] == ["2024-01-01", "2024-12-31"]
