"""qlib A-share Workbench - web UI and control plane.

Run:  python -m workbench.app --port 8765
Then open http://127.0.0.1:8765

Layer contract
--------------
* ``workbench.app``        -- HTTP routing only: parse the request, delegate, map errors.
* ``workbench.paths``      -- where everything lives (delegates to ``a_share._core.paths``).
* ``workbench.api.*``      -- the actual read/write services.
"""
from __future__ import annotations

import argparse
import threading
import webbrowser
from pathlib import Path
from typing import Any, Callable

from flask import Flask, jsonify, render_template, request, send_file

from a_share._core import yamlio

from workbench import paths
from workbench.api import cover as cv
from workbench.api import data as d
from workbench.api import exports as ex
from workbench.api import live as lv
from workbench.api import models as m
from workbench.api import packs, retrain_planner_api, runner, scheduler

#: Status codes for the exception types the services raise.
_ERROR_STATUS: dict[type[Exception], int] = {
    FileNotFoundError: 404,
    ValueError: 400,
    KeyError: 400,
    RuntimeError: 400,
}


def _status_for(exc: Exception) -> int:
    return _ERROR_STATUS.get(type(exc), 500)


def _fail(exc: Exception):
    return jsonify({"error": str(exc)}), _status_for(exc)


def api(endpoint: str) -> Callable:
    """Register a JSON GET endpoint, mapping service exceptions to HTTP codes."""
    def decorator(func: Callable[[], Any]) -> Callable[[], Any]:
        def wrapper():
            try:
                return jsonify(func())
            except Exception as exc:  # noqa: BLE001 - the API boundary owns mapping
                return _fail(exc)
        wrapper.__name__ = f"api_{endpoint}"
        return wrapper
    return decorator


def create_app() -> Flask:
    app = Flask(__name__, template_folder=str(paths.TEMPLATES), static_folder=str(paths.STATIC))
    app.json.ensure_ascii = False

    @app.after_request
    def no_cache(response):
        response.headers["Cache-Control"] = "no-store"
        return response

    # ---- pages ----------------------------------------------------------
    @app.route("/")
    def index():
        return render_template("index.html")

    # ---- dashboard ------------------------------------------------------
    @app.route("/api/overview")
    def api_overview():
        return jsonify(d.overview())

    @app.route("/api/runs")
    def api_runs():
        return jsonify(d.list_runs())

    @app.route("/api/run/<run_id>")
    def api_run(run_id):
        try:
            return jsonify(d.run_detail(run_id))
        except Exception as exc:  # noqa: BLE001
            return _fail(exc)

    @app.route("/api/tuning")
    def api_tuning():
        return jsonify(d.tuning_rows())

    @app.route("/api/walkforward")
    def api_walkforward():
        return jsonify(d.walkforward_rows())

    @app.route("/api/logs")
    def api_logs():
        return jsonify(d.logs())

    @app.route("/api/retrain")
    def api_retrain():
        return jsonify(d.retrain_info())

    # ---- signals --------------------------------------------------------
    @app.route("/api/signals")
    def api_signals():
        return jsonify(d.signals())

    @app.route("/api/signals/consensus")
    def api_signal_consensus():
        return jsonify(d.consensus(request.args.get("date")))

    @app.route("/api/signals/day")
    def api_signal_day():
        return jsonify(d.signals_day(request.args.get("date")))

    @app.route("/api/signals/export", methods=["POST"])
    def api_signal_export():
        body = request.get_json(silent=True) or {}
        try:
            return jsonify(ex.export_signals(
                body.get("file"), body.get("codes"), body.get("format", "csv")))
        except Exception as exc:  # noqa: BLE001
            return _fail(exc)

    @app.route("/api/signals/article")
    def api_signal_article():
        try:
            return ex.article_response(
                request.args.get("file"),
                request.args.get("codes", ""),
                request.args.get("format", "html"),
            )
        except Exception as exc:  # noqa: BLE001
            return _fail(exc)

    @app.route("/api/signals/article/cover.png")
    def api_signal_article_cover():
        try:
            return cv.cover_response(request.args.get("date"))
        except Exception as exc:  # noqa: BLE001
            return _fail(exc)

    @app.route("/api/exports/download/<name>")
    def api_export_download(name):
        try:
            return ex.download_export(name)
        except Exception as exc:  # noqa: BLE001
            return _fail(exc)

    # ---- model lab ------------------------------------------------------
    @app.route("/api/models")
    def api_models():
        return jsonify(m.overview())

    @app.route("/api/models/gpu")
    def api_models_gpu():
        return jsonify(m.gpu())

    @app.route("/api/model/runs")
    def api_model_runs():
        return jsonify(m.runs())

    @app.route("/api/model/signal-runs")
    def api_model_signal_runs():
        """Runs that carry a pred.pkl, usable as a signal source."""
        return jsonify(m.signal_runs())

    @app.route("/api/model/signals")
    def api_model_signals():
        """Watchlists already generated from trained-model runs."""
        return jsonify(m.generated_signals())

    # ---- dataset --------------------------------------------------------
    @app.route("/api/data/status")
    def api_data_status():
        return jsonify(d.data_status())

    # ---- tasks ----------------------------------------------------------
    @app.route("/api/tasks", methods=["GET", "POST"])
    def api_tasks():
        if request.method == "POST":
            body = request.get_json(silent=True) or {}
            kind = body.get("kind")
            if not kind:
                return jsonify({"error": "kind is required"}), 400
            try:
                return jsonify(runner.run_task(kind, body.get("params") or {})), 202
            except Exception as exc:  # noqa: BLE001
                return _fail(exc)
        return jsonify(runner.list_tasks())

    @app.route("/api/tasks/<task_id>")
    def api_task(task_id):
        task = runner.get_task(task_id)
        if task is None:
            return jsonify({"error": "task not found"}), 404
        return jsonify(task)

    # ---- live trading ---------------------------------------------------
    @app.route("/api/live/config")
    def api_live_config():
        try:
            return jsonify(lv.config())
        except Exception as exc:  # noqa: BLE001
            return _fail(exc)

    @app.route("/api/live/config", methods=["POST"])
    def api_live_config_save():
        try:
            return jsonify(lv.save_config(request.get_json(silent=True) or {}))
        except Exception as exc:  # noqa: BLE001
            return _fail(exc)

    @app.route("/api/live/brokers")
    def api_live_brokers():
        try:
            return jsonify(lv.brokers())
        except Exception as exc:  # noqa: BLE001
            return _fail(exc)

    @app.route("/api/live/candidates")
    def api_live_candidates():
        try:
            return jsonify(lv.candidates())
        except Exception as exc:  # noqa: BLE001
            return _fail(exc)

    @app.route("/api/live/status")
    def api_live_status():
        try:
            return jsonify(lv.status())
        except Exception as exc:  # noqa: BLE001
            return _fail(exc)

    @app.route("/api/live/demo", methods=["POST"])
    def api_live_demo():
        try:
            return jsonify(lv.demo())
        except Exception as exc:  # noqa: BLE001
            return _fail(exc)

    @app.route("/api/live/loop/start", methods=["POST"])
    def api_live_loop_start():
        return jsonify(lv.loop_start())

    @app.route("/api/live/loop/stop", methods=["POST"])
    def api_live_loop_stop():
        return jsonify(lv.loop_stop())

    @app.route("/api/live/ledger/reset", methods=["POST"])
    def api_live_ledger_reset():
        try:
            return jsonify(lv.reset_ledger())
        except Exception as exc:  # noqa: BLE001
            return _fail(exc)

    @app.route("/api/live/exports")
    def api_live_exports():
        return jsonify({"files": lv.status().get("files", [])})

    @app.route("/api/live/download/<path:name>")
    def api_live_download(name):
        try:
            path = lv.export_path(name)
            return send_file(path, as_attachment=True, download_name=path.name)
        except Exception as exc:  # noqa: BLE001
            return _fail(exc)

    # ---- data packs -----------------------------------------------------
    @app.route("/api/packs")
    def api_packs():
        return jsonify(packs.list_packs())

    @app.route("/api/packs/create", methods=["POST"])
    def api_pack_create():
        body = request.get_json(silent=True) or {}
        try:
            return jsonify(packs.create_pack(body.get("name"), body.get("source"))), 201
        except Exception as exc:  # noqa: BLE001
            return _fail(exc)

    @app.route("/api/packs/extract", methods=["POST"])
    def api_pack_extract():
        body = request.get_json(silent=True) or {}
        if not body.get("pack_path"):
            return jsonify({"error": "pack_path is required"}), 400
        try:
            return jsonify(runner.run_task("extract_pack", body)), 202
        except Exception as exc:  # noqa: BLE001
            return _fail(exc)

    @app.route("/api/packs/upload", methods=["POST"])
    def api_pack_upload():
        upload = request.files.get("file")
        if not upload or not upload.filename:
            return jsonify({"error": "file is required"}), 400
        safe = Path(upload.filename).name
        paths.DATA_PACKS.mkdir(parents=True, exist_ok=True)
        dest = paths.DATA_PACKS / safe
        upload.save(dest)
        return jsonify({"path": str(dest), "name": safe, "size_bytes": dest.stat().st_size})

    @app.route("/api/packs/download/<name>")
    def api_pack_download(name):
        safe = Path(name).name  # prevent path traversal
        path = paths.DATA_PACKS / safe
        if not path.exists():
            return jsonify({"error": "pack not found"}), 404
        return send_file(path, as_attachment=True, download_name=safe)

    # ---- per-model retrain strategies + idle scheduler ------------------
    @app.route("/api/retrain/plan")
    def api_retrain_plan():
        return jsonify(retrain_planner_api.plan())

    @app.route("/api/retrain/strategies", methods=["GET", "POST"])
    def api_retrain_strategies():
        if request.method == "POST":
            body = request.get_json(silent=True) or {}
            try:
                cfg = retrain_planner_api.save_strategies(body)
                return jsonify({"status": "saved", "config": cfg})
            except Exception as exc:  # noqa: BLE001
                return _fail(exc)
        return jsonify(retrain_planner_api.strategies())

    @app.route("/api/retrain/queue", methods=["GET", "POST"])
    def api_retrain_queue():
        if request.method == "POST":
            body = request.get_json(silent=True) or {}
            try:
                return jsonify(retrain_planner_api.enqueue(body))
            except Exception as exc:  # noqa: BLE001
                return _fail(exc)
        return jsonify(scheduler.list_queue())

    @app.route("/api/retrain/queue/cancel", methods=["POST"])
    def api_retrain_queue_cancel():
        body = request.get_json(silent=True) or {}
        try:
            return jsonify(scheduler.cancel(str(body.get("id", ""))))
        except Exception as exc:  # noqa: BLE001
            return _fail(exc)

    @app.route("/api/retrain/queue/clear", methods=["POST"])
    def api_retrain_queue_clear():
        return jsonify(scheduler.clear_done())

    @app.route("/api/retrain/scheduler", methods=["GET", "POST"])
    def api_retrain_scheduler():
        if request.method == "POST":
            body = request.get_json(silent=True) or {}
            if "enabled" in body:
                return jsonify(scheduler.set_enabled(bool(body["enabled"])))
            if body.get("tick"):
                return jsonify(scheduler.tick())
        return jsonify(scheduler.list_queue()["state"])

    # ---- retrain policy -------------------------------------------------
    @app.route("/api/policy", methods=["GET", "POST"])
    def api_policy():
        if request.method == "POST":
            body = request.get_json(silent=True) or {}
            try:
                yaml = yamlio.roundtrip_yaml()
                from io import StringIO

                stream = StringIO()
                yaml.dump(body, stream)
                paths.POLICY.parent.mkdir(parents=True, exist_ok=True)
                paths.POLICY.write_text(stream.getvalue(), encoding="utf-8")
                return jsonify({"status": "saved"})
            except Exception as exc:  # noqa: BLE001
                return _fail(exc)
        if not paths.POLICY.exists():
            return jsonify({})
        try:
            return jsonify(yamlio.load_safe(paths.POLICY))
        except Exception as exc:  # noqa: BLE001
            return _fail(exc)

    return app


app = create_app()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(f"http://{args.host}:{args.port}")).start()
    scheduler.start()
    print(f"qlib A-share Workbench -> http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
