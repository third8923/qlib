"""Tests for mlflow run discovery and metric parsing."""
from __future__ import annotations

from pathlib import Path

from a_share._core import experiments


def test_iter_runs_skips_directories_without_meta(tmp_path: Path):
    root = tmp_path / "mlruns"
    (root / "1" / "with_meta").mkdir(parents=True)
    (root / "1" / "with_meta" / "meta.yaml").write_text("name: exp\n", encoding="utf-8")
    (root / "1" / "no_meta").mkdir()
    runs = list(experiments.iter_runs(root))
    assert [r.run_id for r in runs] == ["with_meta"]


def test_iter_runs_can_include_meta_less_runs(tmp_path: Path):
    root = tmp_path / "mlruns"
    (root / "1" / "no_meta").mkdir(parents=True)
    assert list(experiments.iter_runs(root, require_meta=False))[0].run_id == "no_meta"


def test_experiment_name_falls_back_to_the_experiment_meta(tmp_path: Path):
    root = tmp_path / "mlruns"
    exp_dir = root / "42"
    run_dir = exp_dir / "run_a"
    run_dir.mkdir(parents=True)
    (run_dir / "meta.yaml").write_text("run_id: run_a\n", encoding="utf-8")
    (exp_dir / "meta.yaml").write_text("experiment_id: '42'\nname: my_experiment\n",
                                       encoding="utf-8")
    run = experiments.find_run("run_a", root)
    assert run.experiment_id == "42"
    assert run.experiment_name == "my_experiment"


def test_list_runs_is_newest_first(mlruns_fixture: Path):
    runs = experiments.list_runs(mlruns_fixture)
    assert [r.run_id for r in runs] == ["run_new", "run_old"]


def test_latest_run(mlruns_fixture: Path):
    run = experiments.latest_run(mlruns_fixture)
    assert run is not None and run.run_id == "run_new"


def test_find_run_raises_for_unknown_id(mlruns_fixture: Path):
    try:
        experiments.find_run("does_not_exist", mlruns_fixture)
    except FileNotFoundError as exc:
        assert "does_not_exist" in str(exc)
    else:  # pragma: no cover - the assertion above is the real check
        raise AssertionError("expected FileNotFoundError")


def test_read_metrics_uses_the_last_line_and_skips_malformed(mlruns_fixture: Path):
    metrics = experiments.read_metrics(mlruns_fixture / "222" / "run_new")
    assert metrics["IC"] == 0.0450
    assert metrics["Rank IC"] == 0.0300
    assert "broken" not in metrics


def test_read_metrics_returns_the_latest_value_per_key(mlruns_fixture: Path):
    metrics = experiments.read_metrics(mlruns_fixture / "111" / "run_old")
    assert metrics["IC"] == 0.0120


def test_read_metrics_on_missing_directory():
    assert experiments.read_metrics(None) == {}
    assert experiments.read_metrics(Path("definitely/absent")) == {}


def test_as_dict_key_set_is_the_public_api(mlruns_fixture: Path):
    run = experiments.latest_run(mlruns_fixture)
    payload = experiments.as_dict(run, {"IC": 0.045})
    assert set(payload) == {
        "run_id", "experiment_id", "mtime", "name", "metrics",
        "has_pred", "has_ic", "has_portfolio",
    }
    # ``name`` is deliberately empty: the dashboard has always received "".
    assert payload["name"] == ""
    assert payload["metrics"] == {"IC": 0.045}
    assert payload["has_pred"] is True


def test_snapshot_and_newest_since(mlruns_fixture: Path):
    before = experiments.snapshot_ids(mlruns_fixture)
    assert before == {"run_old", "run_new"}
    assert experiments.newest_since(before, mlruns_fixture) is None


def test_experiment_id_for_name(mlruns_fixture: Path):
    assert experiments.experiment_id_for_name(
        "a_share_tune_label5d", mlruns_fixture) == "222"
    assert experiments.experiment_id_for_name("nope", mlruns_fixture) is None
    assert experiments.experiment_id_for_name("", mlruns_fixture) is None


def test_latest_run_after_scopes_to_one_experiment(mlruns_fixture: Path):
    import time

    run = experiments.latest_run_after(time.time() - 3600, "a_share_tune_label5d",
                                       mlruns_fixture)
    assert run is not None and run.run_id == "run_new"


def test_model_id_from_experiment_parses_registry_ids():
    assert experiments.model_id_from_experiment(
        "a_share_model_mgt_dee_topk50_drop5") == "mgt_dee"
    assert experiments.model_id_from_experiment(
        "a_share_model_transformer_alpha158_ts_topk30_drop3") == "transformer_alpha158_ts"
    assert experiments.model_id_from_experiment("a_share_tune_label5d") == ""


def test_model_run_map_reads_the_ledger(tmp_path: Path, monkeypatch):
    import a_share._core.paths as core_paths

    ledger = tmp_path / "model_runs.csv"
    ledger.write_text("run_id,model_id\nabc,lgbm_alpha158\ndef,xgb_alpha158\n",
                      encoding="utf-8-sig")
    monkeypatch.setattr(core_paths, "MODEL_RUNS", ledger)
    monkeypatch.setattr(experiments.paths, "MODEL_RUNS", ledger)
    assert experiments.model_run_map() == {"abc": "lgbm_alpha158", "def": "xgb_alpha158"}
