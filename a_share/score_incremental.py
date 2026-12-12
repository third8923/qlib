"""Incrementally score the newest trade dates with already-trained models.

Why this exists
---------------
A signal's date comes from a run's ``pred.pkl`` (the model's scoring snapshot).
The old workflow could only advance that date by retraining every model, even
though ``test_end`` never changes the fitted weights: training is always
2010-01-01 .. 2019-12-31 and the test segment is only a scoring window.

Each mlflow run already stores everything needed to re-score a *new* date
without fitting again:

* ``artifacts/params.pkl``  -- the fitted model object (``model.predict``).
* ``artifacts/dataset``     -- the handler with its fitted processors and the
  Alpha158 expression config (``data_loader.fields``).  ``RobustZScoreNorm``
  keeps ``mean_train`` / ``std_train`` so inference needs no re-fit.

This module rebuilds a lightweight dataset covering a short lookback window
ending on the target date, applies the *saved* processors with ``IT_LS``
(no fit), predicts, and merges the new cross-section(s) back into ``pred.pkl``.
Watchlists are then regenerated via :mod:`a_share.model_signals`.

It deliberately does **not** run qlib's workflow: no training, no backtest, no
PortAnaRecord -- those are the slow parts.  Only raw feature evaluation for the
new window plus a forward pass is done.

Scope
-----
Only the cross-sectional models (LightGBM / XGBoost / CatBoost / Ridge) can be
scored incrementally.  The torch time-series models (GRU / Transformer /
MGT-DEE) predict with a 20-step window whose label is a 5-day *future* return;
at the newest data date that label is unknowable, their last window is all-NaN,
and replaying saved processors in a short window yields constant scores.
Those models are reported as ``needs_retrain`` and must go through the full
:mod:`a_share.refresh_signals` path instead.

Usage:
    python -m a_share.score_incremental --dry-run
    python -m a_share.score_incremental                 # latest data date
    python -m a_share.score_incremental --end 2026-12-11 --topk 30
    python -m a_share.score_incremental --models lgbm_alpha158,xgb_alpha158
"""
from __future__ import annotations

import argparse
import pickle
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from a_share._core import dates, dataset as ds, experiments, paths
from a_share.models.registry import MODEL_SPECS

REPO_ROOT = paths.REPO_ROOT

#: Trading days of raw history needed before the target date so rolling
#: Alpha158 features (the longest windows are ~60 days) and the 20-step TS
#: window are fully populated on the target date itself.  80 covers both with
#: headroom while keeping the expensive expression evaluation small.
LOOKBACK_DAYS = 80


def latest_data_date(provider_uri: str | None = None) -> str:
    """Newest trade date with a real bar, using the same cap as retraining.

    Reconciles the incremental-update marker with the calendar and ``today`` so
    an early-morning snapshot or a future requested date can never push scoring
    past data that actually exists.
    """
    from a_share.refresh_signals import latest_trade_date
    return latest_trade_date(provider_uri)


def _model_runs(mlruns: Path | None = None) -> dict[str, Any]:
    """Newest run with pred.pkl, keyed by registry model id."""
    root = mlruns or paths.MLRUNS
    out: dict[str, Any] = {}
    run_map = experiments.model_run_map()
    for run in experiments.list_runs(root):
        if not run.has_pred():
            continue
        mid = (experiments.model_id_from_experiment(run.experiment_name)
               or run_map.get(run.run_id, ""))
        if not mid or mid not in MODEL_SPECS or mid in out:
            continue
        # list_runs is newest-first, so the first per model wins.
        out[mid] = run
    return out


def _pred_max_date(pred: pd.DataFrame) -> str:
    date_level = pred.index.names[0]
    last = pred.index.get_level_values(date_level).max()
    return pd.Timestamp(last).strftime("%Y-%m-%d")


def _window_start(target: str, calendar: list[str]) -> str:
    """Start date giving ``LOOKBACK_DAYS`` trading days before ``target``."""
    earlier = [d for d in calendar if d <= target]
    if len(earlier) <= LOOKBACK_DAYS:
        return earlier[0] if earlier else target
    return earlier[-LOOKBACK_DAYS]


def _load_artifacts(run: Any) -> tuple[Any, Any, pd.DataFrame]:
    art = run.artifacts_dir
    model = pickle.loads((art / "params.pkl").read_bytes())
    stored_ds = pickle.loads((art / "dataset").read_bytes())
    pred = pd.read_pickle(run.pred_path)
    return model, stored_ds, pred


def _build_scoring_dataset(
    stored_ds: Any,
    spec: Any,
    start: str,
    end: str,
    provider_uri: str | None = None,
) -> Any:
    """Rebuild a dataset over [start, end] applying the *saved* processors.

    Reuses the exact Alpha158 expression config and fitted processors from the
    stored run so the new scores are on the same scale as the existing pred.
    ``IT_LS`` processes data without fitting (processors already carry fit
    state such as RobustZScoreNorm.mean_train/std_train).
    """
    ds.init_qlib(provider_uri)
    from qlib.data.dataset import DataHandlerLP, DatasetH, TSDatasetH
    from qlib.data.dataset.loader import QlibDataLoader

    old_h = stored_ds.handler
    fields = old_h.data_loader.fields
    instruments = old_h.instruments

    # Rebuild with the *exact* construction flags of the stored handler.
    # ``fetch_orig`` in particular must be preserved: with fetch_orig=False the
    # TS models' ``prepare(col_set=["feature", "label"])`` loses the label
    # column and their sliding-window forward pass collapses to constant
    # scores.  Keeping the original processors/flags guarantees the new scores
    # are on the identical scale to the existing pred.pkl.
    handler = DataHandlerLP(
        instruments=str(instruments),
        start_time=start,
        end_time=end,
        data_loader=QlibDataLoader(config=fields),
        infer_processors=list(old_h.infer_processors),
        learn_processors=list(old_h.learn_processors),
        shared_processors=list(old_h.shared_processors or []),
        process_type=old_h.process_type,
        drop_raw=bool(old_h.drop_raw),
        fetch_orig=bool(getattr(old_h, "fetch_orig", False)),
    )
    handler.setup_data(init_type=DataHandlerLP.IT_LS)

    segments = {"test": [start, end]}
    if spec.dataset == "TSDatasetH":
        return TSDatasetH(handler=handler, segments=segments,
                          step_len=spec.step_len or 20)
    return DatasetH(handler=handler, segments=segments)


def score_one(
    run: Any,
    model_id: str,
    target: str,
    provider_uri: str | None = None,
) -> pd.DataFrame:
    """Return the target-date score cross-section as a DataFrame (one column).

    The returned frame has a MultiIndex ``(datetime, instrument)`` like
    ``pred.pkl`` so it can be concatenated verbatim.
    """
    spec = MODEL_SPECS[model_id]
    model, stored_ds, pred = _load_artifacts(run)
    calendar = dates.read_calendar(provider_uri)
    start = _window_start(target, calendar)

    scoring = _build_scoring_dataset(stored_ds, spec, start, target, provider_uri)
    scores = _predict(model, scoring)

    if isinstance(scores, pd.Series):
        scores = scores.to_frame("score")
    # Keep only the target date; the lookback window was for feature warm-up.
    date_level = scores.index.names[0]
    mask = pd.to_datetime(scores.index.get_level_values(date_level)).strftime("%Y-%m-%d") == target
    scores = scores[mask]
    if scores.empty:
        raise RuntimeError(f"{model_id}: 目标日 {target} 无打分结果（特征窗口可能不足）")
    return scores


def _predict(model: Any, dataset: Any) -> pd.Series:
    """Call ``predict`` with the signature the model actually exposes.

    Tree/linear models expose ``predict(dataset, segment="test")``; the torch
    time-series models (GRU/Transformer/MGT-DEE) expose ``predict(dataset)`` and
    hard-code the ``test`` segment internally.
    """
    import inspect

    try:
        params = inspect.signature(model.predict).parameters
        has_segment = "segment" in params
    except (TypeError, ValueError):
        has_segment = True  # undecorated callables: assume the qlib standard
    return model.predict(dataset, "test") if has_segment else model.predict(dataset)


def merge_pred(pred: pd.DataFrame, new_scores: pd.DataFrame) -> pd.DataFrame:
    """Append/overwrite new-date scores in a pred.pkl-compatible frame."""
    if pred.empty:
        return new_scores.copy()
    date_level, inst_level = pred.index.names[0], pred.index.names[1]
    score_cols = list(pred.columns)
    value_col = score_cols[0] if score_cols else "score"

    # Normalise both to (datetime, instrument) MultiIndex with the same column.
    new = new_scores.copy()
    if len(new.columns) != 1:
        new = new.iloc[:, :1]
    new.columns = [value_col]
    new.index = new.index.set_names([date_level, inst_level])
    new[value_col] = pd.to_numeric(new[value_col], errors="coerce")

    target_dates = set(new.index.get_level_values(date_level))
    kept = pred[~pred.index.get_level_values(date_level).isin(target_dates)]
    return pd.concat([kept, new], axis=0).sort_index()


def save_pred(run: Any, pred: pd.DataFrame) -> None:
    """Atomically replace a run's pred.pkl with the extended frame."""
    target = run.pred_path
    tmp = target.with_name(target.name + ".incremental.tmp")
    pred.to_pickle(tmp)
    tmp.replace(target)


def score_all(
    models: list[str] | None = None,
    end: str = "",
    topk: int = 30,
    provider_uri: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Incrementally score each selected model and regenerate its watchlist."""
    from a_share.model_signals import generate_signal

    target = end or latest_data_date(provider_uri)
    runs = _model_runs()
    selected = [m for m in (models or list(MODEL_SPECS)) if m in runs]
    missing = [m for m in (models or []) if m not in runs]

    results: list[dict[str, Any]] = []
    print(f"[incremental] target={target} topk={topk} models={len(selected)}", flush=True)
    if missing:
        print(f"[incremental] 无可用 run 的模型: {', '.join(missing)}", flush=True)

    for model_id in selected:
        run = runs[model_id]

        # Time-series models (GRU/Transformer/MGT-DEE) score with a 20-step
        # sliding window whose label is a 5-day *future* return.  At the newest
        # data date that label is unknowable, so the last window is all-NaN and
        # the saved processors cannot be replayed in a short window (verified:
        # re-scored cross-sections collapse to a constant).  They must be fully
        # retrained; skip them explicitly rather than write bogus scores.
        if MODEL_SPECS[model_id].dataset == "TSDatasetH":
            reason = ("时序模型用 5 日未来标签，最新日窗口不可用，"
                      "增量打分不可靠；请用「全量重训」")
            results.append({"model_id": model_id, "status": "needs_retrain",
                            "reason": reason, "run_id": run.run_id[:8]})
            print(f"[incremental] SKIP {model_id}: {reason}", flush=True)
            continue

        _, _, pred = _load_artifacts(run)
        current = _pred_max_date(pred)
        if current >= target:
            results.append({"model_id": model_id, "status": "up_to_date",
                            "date": current, "run_id": run.run_id[:8]})
            print(f"[incremental] {model_id} 已是 {current}，跳过", flush=True)
            continue
        if dry_run:
            results.append({"model_id": model_id, "status": "would_score",
                            "from": current, "to": target, "run_id": run.run_id[:8]})
            print(f"[incremental] [dry-run] {model_id}: {current} -> {target}", flush=True)
            continue
        started = time.time()
        try:
            new_scores = score_one(run, model_id, target, provider_uri)
            merged = save_pred_and_return(run, pred, new_scores)
            signal = generate_signal(run.run_id, model_id=model_id, topk=topk,
                                     strategy=run.experiment_name)
            results.append({
                "model_id": model_id, "status": "scored",
                "date": signal.get("date", target), "rows": signal.get("rows", 0),
                "elapsed_sec": round(time.time() - started, 1),
                "universe": len(merged), "run_id": run.run_id[:8],
            })
            print(f"[incremental] ok {model_id} -> {signal.get('date')} "
                  f"({signal.get('rows')} 行, {time.time()-started:.0f}s)", flush=True)
        except Exception as exc:  # noqa: BLE001 - keep the batch alive
            results.append({"model_id": model_id, "status": "error",
                            "error": f"{type(exc).__name__}: {exc}",
                            "elapsed_sec": round(time.time() - started, 1)})
            print(f"[incremental] FAILED {model_id}: {type(exc).__name__}: {exc}", flush=True)

    ok = sum(1 for r in results if r["status"] in ("scored", "up_to_date"))
    failed = sum(1 for r in results if r["status"] == "error")
    skipped = sum(1 for r in results if r["status"] == "needs_retrain")
    payload = {"target": target, "topk": topk, "ok": ok, "failed": failed,
               "skipped": skipped, "results": results}
    print(__import__("json").dumps(payload, ensure_ascii=False, indent=2), flush=True)
    return payload


def save_pred_and_return(run: Any, pred: pd.DataFrame,
                         new_scores: pd.DataFrame) -> pd.DataFrame:
    merged = merge_pred(pred, new_scores)
    save_pred(run, merged)
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--end", default="",
                        help="target trade date; default: latest data date")
    parser.add_argument("--topk", type=int, default=30)
    parser.add_argument("--models", default="", help="comma separated registry model ids")
    parser.add_argument("--dry-run", action="store_true",
                        help="show which runs would be re-scored, no data writes")
    args = parser.parse_args()
    models = [x.strip() for x in args.models.split(",") if x.strip()] or None
    payload = score_all(models=models, end=args.end, topk=args.topk,
                        dry_run=args.dry_run)
    # Distinguish partial/total failure so the workbench task centre cannot
    # silently show a stale signal date as if the refresh succeeded.
    if payload["failed"] and not payload["ok"]:
        sys.exit(1)
    if payload["failed"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
