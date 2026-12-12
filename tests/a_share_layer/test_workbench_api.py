"""HTTP smoke tests for the workbench.

The app is exercised against a throwaway repository layout (tmp ``mlruns``,
``a_share`` and workbench dirs) so the suite never depends on, or writes to, the
real dataset or the checked-in ledgers.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest


@pytest.fixture
def app_client(tmp_path: Path, monkeypatch):
    """A Flask test client wired to an isolated, mostly-empty repo layout."""
    from a_share._core import paths as core_paths

    repo = tmp_path / "repo"
    a_share = repo / "a_share"
    workbench_dir = repo / "workbench"
    for directory in (
        a_share / "signals", a_share / "config", a_share / "tuning_logs",
        a_share / "walkforward_logs", repo / "mlruns", workbench_dir / "exports",
        workbench_dir / "data_packs", workbench_dir / "templates",
        workbench_dir / "static",
    ):
        directory.mkdir(parents=True, exist_ok=True)

    (workbench_dir / "templates" / "index.html").write_text(
        "<html><body>workbench</body></html>", encoding="utf-8")

    signal_csv = a_share / "signals" / "lgbm_alpha158_2026-11-27.csv"
    signal_csv.write_text(
        "rank,date,instrument,code,name,market,board,industry,score,$close,$volume,"
        "$change,$factor,$adj_close,$adj_volume,turnover,pe,pb,float_mv,snapshot_date\n"
        "1,2026-11-27,SH600519,600519,贵州茅台,上交所,主板,白酒,0.5123,1680.0,20000,"
        "0.0123,1.0,1680.0,20000,0.25,30.1,8.2,2100000000000,2026-11-28\n"
        "2,2026-11-27,SZ300498,300498,温氏股份,深交所,创业板,畜牧业,0.4021,16.59,900000,"
        "-0.0045,1.0,16.59,900000,0.55,5.2,0.6,220000000000,2026-11-28\n",
        encoding="utf-8-sig",
    )
    (a_share / "model_signal_index.csv").write_text(
        "timestamp,model_id,run_id,strategy,date,topk,universe,file,avg_score,up_count\n"
        f"2026-11-27T10:00:00,lgbm_alpha158,run_x,topk50_drop5,2026-11-27,30,300,"
        f"{signal_csv.name},0.46,1\n",
        encoding="utf-8-sig",
    )
    (a_share / "config" / "retrain_policy.yaml").write_text(
        "quarterly: true\nmin_new_days: 20\n", encoding="utf-8")

    # Point the dataset somewhere empty and local: data_status() walks the
    # provider tree, and hitting the real ~0.7 GB dataset would make the suite
    # both slow and dependent on machine state.
    provider = tmp_path / "provider"
    (provider / "calendars").mkdir(parents=True)
    (provider / "calendars" / "day.txt").write_text(
        "2026-11-26\n2026-11-27\n", encoding="utf-8")
    (provider / "instruments").mkdir()
    (provider / "instruments" / "all.txt").write_text(
        "SH600519\t2020-01-01\t2026-11-27\n", encoding="utf-8")
    monkeypatch.setenv("QLIB_PROVIDER_URI", str(provider))

    # Point every path constant at the isolated tree.
    mapping = {
        "REPO_ROOT": repo,
        "A_SHARE_DIR": a_share,
        "CONFIG_DIR": a_share / "config",
        "RETRAIN_POLICY": a_share / "config" / "retrain_policy.yaml",
        "RETRAIN_STRATEGIES": a_share / "config" / "retrain_strategies.yaml",
        "RETRAIN_QUEUE": a_share / "retrain_queue.json",
        "GEN_DIR": a_share / "config" / "generated",
        "MODEL_GEN_DIR": a_share / "config" / "generated" / "models",
        "WALKFORWARD_GEN_DIR": a_share / "config" / "walkforward",
        "MLRUNS": repo / "mlruns",
        "TUNING_RESULTS": a_share / "tuning_results.csv",
        "WALKFORWARD_RESULTS": a_share / "walkforward_results.csv",
        "MODEL_RUNS": a_share / "model_runs.csv",
        "MODEL_SIGNAL_INDEX": a_share / "model_signal_index.csv",
        "SIGNALS_DIR": a_share / "signals",
        "TUNING_LOGS": a_share / "tuning_logs",
        "WALKFORWARD_LOGS": a_share / "walkforward_logs",
        "MODEL_LOGS": a_share / "model_logs",
        "RETRAIN_STATE": a_share / "retrain_state.json",
        "RETRAIN_HISTORY": a_share / "retrain_history.jsonl",
        "RETRAIN_STATUS": a_share / "retrain_status.md",
        "MODEL_TRAIN_SUMMARY": a_share / "model_train_summary.json",
    }
    for name, value in mapping.items():
        monkeypatch.setattr(core_paths, name, value, raising=False)

    from workbench import paths as wb_paths

    wb_mapping = {
        "REPO_ROOT": repo,
        "A_SHARE": a_share,
        "MLRUNS": repo / "mlruns",
        "TUNING_RESULTS": a_share / "tuning_results.csv",
        "WALKFORWARD_RESULTS": a_share / "walkforward_results.csv",
        "MODEL_RUNS": a_share / "model_runs.csv",
        "MODEL_SIGNAL_INDEX": a_share / "model_signal_index.csv",
        "POLICY": a_share / "config" / "retrain_policy.yaml",
        "RETRAIN_STRATEGIES": a_share / "config" / "retrain_strategies.yaml",
        "RETRAIN_QUEUE": a_share / "retrain_queue.json",
        "SIGNALS_DIR": a_share / "signals",
        "LOG_DIRS": [a_share / "tuning_logs", a_share / "walkforward_logs"],
        "RETRAIN_STATE": a_share / "retrain_state.json",
        "RETRAIN_HISTORY": a_share / "retrain_history.jsonl",
        "DATA_PACKS": workbench_dir / "data_packs",
        "EXPORTS": workbench_dir / "exports",
        "TASKS_LOG": workbench_dir / "tasks.jsonl",
        "TEMPLATES": workbench_dir / "templates",
        "STATIC": workbench_dir / "static",
    }
    for name, value in wb_mapping.items():
        monkeypatch.setattr(wb_paths, name, value, raising=False)

    # The API modules read paths through ``workbench.paths`` and ``a_share._core``;
    # reload them so module-level constants pick up the patched values.
    import importlib

    from workbench.api import data, exports, packs, runner, scheduler
    from a_share import retrain_planner
    from workbench.api import retrain_planner_api

    for module in (data, exports, packs, runner, scheduler,
                   retrain_planner, retrain_planner_api):
        importlib.reload(module)
    import workbench.app as app_module

    importlib.reload(app_module)
    return app_module.create_app().test_client()


def test_index_page_renders(app_client):
    response = app_client.get("/")
    assert response.status_code == 200
    assert "workbench" in response.get_data(as_text=True)


@pytest.mark.parametrize("endpoint", [
    "/api/overview", "/api/runs", "/api/tuning", "/api/walkforward",
    "/api/signals", "/api/signals/consensus", "/api/signals/day",
    "/api/models", "/api/model/runs", "/api/model/signal-runs",
    "/api/model/signals", "/api/data/status", "/api/retrain",
    "/api/retrain/plan", "/api/retrain/strategies", "/api/retrain/queue",
    "/api/retrain/scheduler",
    "/api/logs", "/api/tasks", "/api/packs", "/api/policy",
])
def test_read_endpoints_return_200(app_client, endpoint):
    response = app_client.get(endpoint)
    assert response.status_code == 200, endpoint
    assert response.get_json() is not None, endpoint


def test_overview_shape(app_client):
    payload = app_client.get("/api/overview").get_json()
    for key in ("data", "run_count", "tuning_count", "walkforward_count",
                "signal_count", "latest_run", "retrain"):
        assert key in payload


def test_signals_lists_the_watchlist(app_client):
    payload = app_client.get("/api/signals").get_json()
    assert len(payload) == 1
    assert payload[0]["file"] == "lgbm_alpha158_2026-11-27.csv"
    assert payload[0]["date"] == "2026-11-27"
    assert payload[0]["count"] == 2


def test_consensus_counts_votes_across_models(app_client):
    payload = app_client.get("/api/signals/consensus").get_json()
    assert payload["date"] == "2026-11-27"
    assert payload["model_ids"] == ["lgbm_alpha158"]
    assert payload["stats"]["stock_count"] == 2
    assert payload["stocks"][0]["rank"] == 1


def test_signals_day_falls_back_to_the_newest_date(app_client):
    payload = app_client.get("/api/signals/day").get_json()
    assert payload["date"] == "2026-11-27"
    assert payload["dates"] == ["2026-11-27"]
    assert len(payload["stocks"]) == 2


def test_run_detail_404_for_unknown_run(app_client):
    response = app_client.get("/api/run/does_not_exist")
    assert response.status_code == 404
    assert "error" in response.get_json()


def test_task_submission_returns_202(app_client):
    response = app_client.post("/api/tasks", json={
        "kind": "predict", "params": {"topk": 5},
    })
    assert response.status_code == 202
    body = response.get_json()
    assert body["kind"] == "predict"
    assert body["status"] == "running"
    # The task must be retrievable right away.
    assert app_client.get(f"/api/tasks/{body['id']}").status_code == 200


@pytest.mark.parametrize("payload", [
    {},                                   # missing kind
    {"kind": "not_a_real_task"},          # unknown kind
    {"kind": "train_model", "params": {}},  # missing required model
])
def test_task_submission_rejects_bad_requests(app_client, payload):
    response = app_client.post("/api/tasks", json=payload)
    assert response.status_code == 400
    assert "error" in response.get_json()


def test_export_signals_csv(app_client, monkeypatch):
    response = app_client.post("/api/signals/export",
                               json={"file": "lgbm_alpha158_2026-11-27.csv", "format": "csv"})
    assert response.status_code == 200
    body = response.get_json()
    assert body["rows"] == 2
    assert body["name"].endswith(".csv")
    assert body["download_url"].startswith("/api/exports/download/")
    # The written file must be downloadable.
    assert app_client.get(body["download_url"]).status_code == 200


def test_export_rejects_unknown_format(app_client):
    response = app_client.post("/api/signals/export",
                               json={"file": "lgbm_alpha158_2026-11-27.csv", "format": "pdf"})
    assert response.status_code == 400


def test_export_rejects_unknown_signal_file(app_client):
    response = app_client.post("/api/signals/export",
                               json={"file": "nope.csv", "format": "csv"})
    assert response.status_code == 400


def test_article_html_and_markdown(app_client):
    html = app_client.get("/api/signals/article?file=lgbm_alpha158_2026-11-27.csv&format=html")
    assert html.status_code == 200
    assert "贵州茅台" in html.get_data(as_text=True)

    md = app_client.get("/api/signals/article?file=lgbm_alpha158_2026-11-27.csv&format=md")
    assert md.status_code == 200
    assert md.get_data(as_text=True).startswith("# ")


def test_article_rejects_unknown_format(app_client):
    response = app_client.get(
        "/api/signals/article?file=lgbm_alpha158_2026-11-27.csv&format=docx")
    assert response.status_code == 400


def test_policy_roundtrip(app_client):
    original = app_client.get("/api/policy").get_json()
    assert original == {"quarterly": True, "min_new_days": 20}
    assert app_client.post("/api/policy", json=original).status_code == 200
    assert app_client.get("/api/policy").get_json() == original


def test_pack_upload_and_list(app_client):
    import io

    response = app_client.post(
        "/api/packs/upload",
        data={"file": (io.BytesIO(b"fake"), "pack.tar.gz")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 200
    assert response.get_json()["name"] == "pack.tar.gz"
    listed = app_client.get("/api/packs").get_json()
    assert any(item["name"] == "pack.tar.gz" for item in listed)


def test_pack_upload_without_file_is_rejected(app_client):
    assert app_client.post("/api/packs/upload", data={},
                           content_type="multipart/form-data").status_code == 400


def test_pack_download_blocks_path_traversal(app_client):
    response = app_client.get("/api/packs/download/..%2F..%2Fetc%2Fpasswd")
    assert response.status_code in (404, 400)


# ---------------------------------------------------------------------------
# runner command construction (no processes spawned)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("task,expected", [
    ({"kind": "benchmark", "params": {}},
     ["-m", "a_share.run_benchmark", "a_share/config/benchmark_latest.yaml"]),
    ({"kind": "sync_instruments", "params": {}},
     ["-m", "a_share.data.sync_instruments"]),
    ({"kind": "extract_pack", "params": {}}, []),
    ({"kind": "walkforward", "params": {"quarter": "2026Q4"}},
     ["-m", "a_share.walk_forward", "--test-quarter", "2026Q4", "--run"]),
    ({"kind": "auto_retrain", "params": {"mode": "force"}},
     ["-m", "a_share.auto_retrain", "--force", "--notify"]),
    ({"kind": "auto_retrain", "params": {}},
     ["-m", "a_share.auto_retrain", "--run", "--notify"]),
    ({"kind": "predict", "params": {"topk": 10}},
     ["-m", "a_share.predict_latest", "--topk", "10"]),
    ({"kind": "refresh_signals", "params": {"topk": 30}},
     ["-m", "a_share.refresh_signals", "--topk", "30"]),
    ({"kind": "refresh_signals", "params": {"end": "2026-12-09", "topk": 30}},
     ["-m", "a_share.refresh_signals", "--end", "2026-12-09", "--topk", "30"]),
    ({"kind": "generate_signals", "params": {"topk": 30}},
     ["-m", "a_share.model_signals", "generate", "--all", "--topk", "30"]),
    ({"kind": "incremental_score", "params": {"topk": 30}},
     ["-m", "a_share.score_incremental", "--topk", "30"]),
    ({"kind": "incremental_score", "params": {"end": "2026-12-11", "topk": 30, "models": "lgbm_alpha158,xgb_alpha158"}},
     ["-m", "a_share.score_incremental", "--end", "2026-12-11", "--topk", "30",
      "--models", "lgbm_alpha158,xgb_alpha158"]),
    ({"kind": "tune", "params": {"variants": "a,b"}},
     ["-m", "a_share.tune", "--variants", "a,b", "--run"]),
])
def test_build_command(task, expected):
    from workbench.api import runner

    assert runner.build_command(task) == expected


def test_build_command_rejects_unknown_kind():
    from workbench.api import runner

    with pytest.raises(ValueError, match="unknown task kind"):
        runner.build_command({"kind": "nope", "params": {}})


def test_build_command_requires_a_model():
    from workbench.api import runner

    with pytest.raises(ValueError, match="model is required"):
        runner.build_command({"kind": "train_model", "params": {}})


def test_build_command_passes_model_overrides_as_json():
    from workbench.api import runner

    argv = runner.build_command({
        "kind": "train_model",
        "params": {"model": "mgt_dee", "overrides": {"n_epochs": 5}},
    })
    assert "--overrides" in argv
    overrides = argv[argv.index("--overrides") + 1]
    assert json.loads(overrides) == {"n_epochs": 5}
