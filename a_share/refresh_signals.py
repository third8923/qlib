"""Retrain registry models through the latest data date and rebuild signals.

Signal files are produced from a model run's ``pred.pkl``.  After the dataset is
extended, existing runs still stop at the old test end, so the signal board never
sees a newer date.  This script retrains each model with ``test_end`` set to the
newest trade date, then regenerates that model's watchlist from the fresh run.
Old signal files are kept, so previous signal dates remain visible.

Why the parallel mode exists
----------------------------
Each model's workflow spends almost all of its wall clock inside qlib's
``Init data`` phase (Alpha158 evaluates 158 expressions over the whole training
range), which is single-threaded and CPU-bound.  Running the models one after
another therefore costs about 7x the cost of one model even though the machine
has 16 cores and each process needs only ~150 MB.

:func:`refresh_parallel` runs several model workflows at once, each in its own
process, then generates the watchlists serially (that step is cheap and writes
shared CSV index files).

Usage:
    python -m a_share.refresh_signals --dry-run
    python -m a_share.refresh_signals                 # latest data date by default
    python -m a_share.refresh_signals --end 2026-12-04 --topk 30
    python -m a_share.refresh_signals --models lgbm_alpha158,linear_alpha158
    python -m a_share.refresh_signals --jobs 4          # 4 models at once
    python -m a_share.refresh_signals --reuse           # score only new days
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import time
from datetime import datetime
from typing import Any

from a_share._core import dates, experiments, paths
from a_share.models import zoo
from a_share.models.registry import MODEL_SPECS

REPO_ROOT = paths.REPO_ROOT

#: One model saturates roughly one core; leave headroom for pandas' transient
#: chunks and the OS.  Each workflow peaks around 150 MB, so memory is not the
#: constraint on any machine that can hold the dataset.
DEFAULT_JOBS = 3

#: ``TSDatasetH`` models materialise one sliding window per (instrument, date)
#: -- with step_len=20, 158 features and ~800 instruments that is ~11 GB each.
#: Running several at once thrashes even a large machine, so they are capped at
#: one at a time unless the caller explicitly asks for more.
TS_MODEL_MAX_JOBS = 1

#: Practical epoch budgets for the neural models.
#:
#: The registry defaults to ``n_epochs=80`` with ``early_stop=10``.  On this
#: machine one epoch costs ~3 minutes for ``mgt_dee`` (TSDatasetH windows through
#: a CUDA model), so 80 epochs is a four-hour run -- and because early stopping
#: waits 10 full epochs without improvement, a signal refresh could never finish
#: in a useful time.  ``a_share.train_all_models`` already applies these caps for
#: its own runs; the refresh path has to apply them too, otherwise the two entry
#: points behave completely differently.
NEURAL_REFRESH_OVERRIDES: dict[str, dict[str, Any]] = {
    "gru_alpha158_ts": {"n_epochs": 12, "early_stop": 4, "batch_size": 4096},
    "transformer_alpha158_ts": {"n_epochs": 12, "early_stop": 4, "batch_size": 4096},
    "mgt_dee": {"n_epochs": 12, "early_stop": 4, "batch_size": 4096,
                "hidden_size": 48, "nhead": 4, "num_layers": 2},
}


def refresh_overrides(model_id: str) -> dict[str, Any] | None:
    """Training overrides a signal refresh should use for ``model_id``.

    Reuses :data:`NEURAL_REFRESH_OVERRIDES` for the neural models and returns
    ``None`` for the tree/linear models (their registry defaults are already
    seconds-to-minutes).
    """
    return NEURAL_REFRESH_OVERRIDES.get(model_id)


def is_ts_model(model_id: str) -> bool:
    """True for models backed by ``TSDatasetH`` (sliding-window datasets)."""
    spec = MODEL_SPECS.get(model_id)
    return bool(spec and spec.dataset == "TSDatasetH")


def effective_jobs(models: list[str], requested: int) -> tuple[int, str | None]:
    """Clamp concurrency for the batch, returning ``(jobs, reason)``.

    When every model in the batch is a sliding-window model the cap is
    :data:`TS_MODEL_MAX_JOBS`; mixed batches are allowed to keep the requested
    concurrency because the cheaper DatasetH models fill the other slots.
    """
    if requested <= 1 or not models:
        return requested, None
    ts = [m for m in models if is_ts_model(m)]
    if ts and len(ts) == len(models) and requested > TS_MODEL_MAX_JOBS:
        return TS_MODEL_MAX_JOBS, (
            f"{len(ts)} 个时序数据集模型（TSDatasetH）各需约 10GB 滑动窗口内存，"
            f"并发已从 {requested} 限制为 {TS_MODEL_MAX_JOBS}；"
            f"如需强行并发请调大 TS_MODEL_MAX_JOBS"
        )
    return requested, None


def latest_trade_date(provider_uri: str | None = None) -> str:
    """Newest trade date with a real bar, capped at today.

    ``data_state.json`` can carry a date written by an early-morning snapshot,
    and the local calendar can lag behind the installed features.  A signal
    refresh must never train past either of them, so the incremental marker and
    the calendar are reconciled here instead of trusting the marker blindly.
    """
    today = datetime.now().strftime("%Y-%m-%d")
    try:
        calendar_days = [d for d in dates.read_calendar(provider_uri) if d <= today]
    except (FileNotFoundError, RuntimeError):
        calendar_days = []
    calendar_end = max(calendar_days) if calendar_days else ""
    marker = dates.latest_trade_date(provider_uri)
    if marker and marker <= today and (not calendar_end or marker <= calendar_end):
        return marker
    return calendar_end or (marker if marker and marker <= today else "")


def resolve_signal_end(requested: str, provider_uri: str | None = None) -> tuple[str, str]:
    """Resolve the model test end, applying the same cap as incremental updates.

    An explicitly requested date is still honoured when it has data; a future
    or unloaded date is clamped to the newest available trade date so the
    resulting signals are always labelled with a day the dataset actually has.
    """
    available = latest_trade_date(provider_uri)
    if not available:
        return "", "无法确定最新交易日（数据集未安装或日历为空）"
    if not requested:
        return available, f"未指定日期，默认使用最新数据日 {available}"
    if requested <= available:
        return requested, ""
    return available, f"{requested} 尚无行情数据，已按最新数据日 {available} 生成"


def _train_one(model_id: str, end: str, topk: int) -> dict[str, Any]:
    """Train one model to ``end`` and generate its watchlist.

    Returns a result dict; never raises, so one broken model cannot abort a batch.
    """
    from a_share.model_signals import generate_signal

    started = time.time()
    try:
        overrides = refresh_overrides(model_id)
        trained = zoo.train_model(model_id, test_end=end, overrides=overrides)
        run_id = trained.get("run_id", "")
        if not run_id:
            raise RuntimeError("训练完成但未找到 run_id")
        signal = generate_signal(run_id, model_id=model_id, topk=topk)
        return {
            "model_id": model_id,
            "run_id": run_id,
            "date": signal.get("date", ""),
            "file": signal.get("file", ""),
            "rows": signal.get("rows", 0),
            "overrides": overrides or {},
            "elapsed_sec": round(time.time() - started, 1),
        }
    except Exception as exc:  # noqa: BLE001 - report per model, keep the batch alive
        return {
            "model_id": model_id,
            "error": f"{type(exc).__name__}: {exc}",
            "elapsed_sec": round(time.time() - started, 1),
        }


def refresh_parallel(models: list[str], end: str, topk: int,
                     jobs: int = DEFAULT_JOBS) -> list[dict[str, Any]]:
    """Train several models concurrently, then publish their watchlists.

    Each training is already a separate ``run_benchmark`` subprocess, so this
    simply lets ``jobs`` of them overlap.  Watchlist generation happens after
    all trainings finish because it appends to a shared CSV index.
    """
    jobs = max(1, min(jobs, len(models)))
    print(f"[refresh] 并行训练 {len(models)} 个模型，并发 {jobs}", flush=True)
    started = time.time()
    results: list[dict[str, Any]] = []

    if jobs == 1:
        for index, model_id in enumerate(models, 1):
            print(f"[{index}/{len(models)}] 训练 {model_id} → {end}", flush=True)
            result = _train_one(model_id, end, topk)
            _report(index, len(models), result, end)
            results.append(result)
        return results

    # Train in parallel; publish watchlists in the same worker by deferring the
    # generate step until every training has finished (see docstring).
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = {
            pool.submit(zoo.train_model, m, test_end=end,
                        overrides=refresh_overrides(m)): m
            for m in models
        }
        trained: dict[str, dict[str, Any]] = {}
        done = 0
        for future in concurrent.futures.as_completed(futures):
            model_id = futures[future]
            done += 1
            try:
                trained[model_id] = future.result()
                print(f"[{done}/{len(models)}] 训练完成 {model_id}", flush=True)
            except Exception as exc:  # noqa: BLE001
                trained[model_id] = {"error": f"{type(exc).__name__}: {exc}"}

    # Serial publication: cheap, and it keeps model_signal_index.csv consistent.
    from a_share.model_signals import generate_signal

    for model_id in models:
        result = trained.get(model_id, {"error": "not trained"})
        if "error" in result:
            results.append({"model_id": model_id, "error": result["error"]})
            continue
        run_id = result.get("run_id", "")
        try:
            signal = generate_signal(run_id, model_id=model_id, topk=topk)
            results.append({
                "model_id": model_id,
                "run_id": run_id,
                "date": signal.get("date", ""),
                "file": signal.get("file", ""),
                "rows": signal.get("rows", 0),
            })
        except Exception as exc:  # noqa: BLE001
            results.append({"model_id": model_id,
                            "error": f"{type(exc).__name__}: {exc}"})

    print(f"[refresh] 并行训练完成，总耗时 {time.time() - started:.0f}s", flush=True)
    return results


def _report(index: int, total: int, result: dict[str, Any], end: str) -> None:
    if "error" in result:
        print(f"[{index}/{total}] FAILED {result['model_id']}: {result['error']}",
              flush=True)
    else:
        print(f"[{index}/{total}] ok {result['model_id']} → {result.get('date')} "
              f"({result.get('rows')} 行)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--end", default="",
                        help="test end date; default: latest trade date in data_state/calendar")
    parser.add_argument("--topk", type=int, default=30)
    parser.add_argument("--models", default="",
                        help="comma separated model ids; default: all registry models")
    parser.add_argument("--jobs", type=int, default=DEFAULT_JOBS,
                        help=f"models to train concurrently (default {DEFAULT_JOBS}); "
                             f"1 reproduces the old serial behaviour")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    end, end_note = resolve_signal_end(args.end)
    if not end:
        sys.exit(end_note or "无法确定最新交易日，请先更新数据")
    models = [x.strip() for x in args.models.split(",") if x.strip()] or list(MODEL_SPECS)
    unknown = [m for m in models if m not in MODEL_SPECS]
    if unknown:
        sys.exit(f"未知模型: {', '.join(unknown)}；可选: {', '.join(MODEL_SPECS)}")

    jobs, jobs_note = effective_jobs(models, args.jobs)
    print(f"[refresh_signals] test_end={end} topk={args.topk} models={len(models)} "
          f"jobs={jobs}", flush=True)
    if end_note:
        print(f"[refresh_signals] {end_note}", flush=True)
    if jobs_note:
        print(f"[refresh] {jobs_note}", flush=True)
    if args.dry_run:
        for model_id in models:
            config = zoo.build_config(model_id, test_end=end,
                                      overrides=refresh_overrides(model_id))
            print(f"[dry-run] {model_id}: {config}", flush=True)
        return

    started = time.time()
    results = refresh_parallel(models, end, args.topk, jobs=jobs)
    ok = sum(1 for r in results if "error" not in r)
    failed = len(results) - ok
    print(json.dumps({
        "end": end,
        "topk": args.topk,
        "jobs": jobs,
        "elapsed_sec": round(time.time() - started, 1),
        "ok": ok,
        "failed": failed,
        "results": results,
    }, ensure_ascii=False, indent=2), flush=True)
    # A process exit code of 0 used to mark a batch with 7/7 failures as "ok"
    # in the workbench task centre.  Keep partial success distinguishable from
    # a clean run so the UI cannot silently keep showing the old signal date.
    if failed:
        sys.exit(2 if ok else 1)


if __name__ == "__main__":
    main()
