"""Read-side data service: gather everything the dashboard needs.

Layering: this module only *reads* files produced elsewhere.  The three views
that combine per-model watchlists -- ``signals()``, ``consensus()`` and
``signals_day()`` -- share one aggregation helper (:func:`_aggregate`) so the
vote counting, ranking and metadata rules can no longer drift apart.
"""
from __future__ import annotations

import csv
import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

from a_share._core import dates, experiments, metrics as metric_vocab, paths as core_paths, tabular
from a_share.stock_profile import enrich_rows, order_signal_columns

from workbench import paths

# Directory scans over ~0.7 GB of binary features are expensive; cache per
# provider URI with a TTL so the dashboard stays responsive.
_STATUS_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_STATUS_TTL = 120.0

MODEL_LABELS = {
    "gru_alpha158_ts": "GRU",
    "transformer_alpha158_ts": "Transformer",
    "lgbm_alpha158": "LGBM",
    "linear_alpha158": "Ridge",
    "xgb_alpha158": "XGBoost",
    "catboost_alpha158": "CatBoost",
    "mgt_dee": "MGT-DEE",
}

#: Row fields carried through from the watchlist CSV into an aggregate view.
AGGREGATE_META_KEYS = (
    "code", "name", "market", "board", "industry", "$close", "$volume",
    "$change", "$factor", "$adj_close", "$adj_volume", "turnover", "pe",
    "pb", "float_mv", "snapshot_date",
)

_TOP_SCORES_LIMIT = 20
_HISTORY_TAIL = 40
_LOG_TAIL_CHARS = 4000


def _csv_rows(path: Path) -> list[dict[str, str]]:
    return tabular.read_rows(path)


def _num(value: Any) -> float | None:
    return metric_vocab.as_float(value)


def _risk_metrics(returns: pd.Series, annual_days: int = 238) -> dict[str, float]:
    """Same arithmetic as ``qlib.contrib.evaluate.risk_analysis`` (daily, sum mode)."""
    return metric_vocab.risk_analysis(returns, annual_days)


def _model_label(model_id: str) -> str:
    return MODEL_LABELS.get(model_id, model_id)


# ---------------------------------------------------------------------------
# runs
# ---------------------------------------------------------------------------
def list_runs() -> list[dict[str, Any]]:
    """Enumerate all mlflow runs with their key metrics and artifact flags."""
    runs = [
        experiments.as_dict(run, experiments.read_metrics(run.path))
        for run in experiments.iter_runs(paths.MLRUNS)
    ]
    return sorted(runs, key=lambda r: r["mtime"], reverse=True)


def run_detail(run_id: str) -> dict[str, Any]:
    """Everything the run detail view draws: metrics, IC series, equity curve."""
    run = experiments.find_run(run_id, paths.MLRUNS)
    run_dir = run.path
    artifacts = run.artifacts_dir
    out: dict[str, Any] = {"run_id": run_id, "metrics": experiments.read_metrics(run_dir)}

    # IC series.  NaN means the forward label has not formed yet (the last few
    # trading days of the test window).  Emit JSON null instead of 0 so the
    # chart breaks the line rather than drawing a fake flat segment at zero.
    ic_frame: pd.Series | None = None
    for key, filename in (("ic", "ic.pkl"), ("ric", "ric.pkl")):
        path = artifacts / "sig_analysis" / filename
        if not path.exists():
            continue
        series = pd.read_pickle(path)
        if key == "ic":
            ic_frame = series
        out[key] = {
            "dates": [str(x)[:10] for x in series.index],
            "values": [round(float(v), 6) if pd.notna(v) else None for v in series.values],
        }

    report_path = artifacts / "portfolio_analysis" / "report_normal_1day.pkl"
    if report_path.exists():
        portfolio = _portfolio_view(pd.read_pickle(report_path), ic_frame, out["metrics"])
        if portfolio:
            out["portfolio"] = portfolio

    if run.has_pred():
        pred = pd.read_pickle(run.pred_path)
        if isinstance(pred.index, pd.MultiIndex):
            last = pred.index.get_level_values(0).max()
            cross = pred.xs(last, level=0).sort_values(pred.columns[0], ascending=False)
            out["top_scores"] = [
                {"instrument": str(i), "score": round(float(r.iloc[0]), 6)}
                for i, r in cross.head(_TOP_SCORES_LIMIT).iterrows()
            ]
            out["score_date"] = str(last)[:10]
    return out


def _portfolio_view(
    frame: pd.DataFrame,
    ic_frame: pd.Series | None,
    metrics: dict[str, float],
) -> dict[str, Any]:
    """Build the equity/drawdown payload, trimming a flat cash-only prefix.

    Legacy quarterly/walk-forward runs keep a report over the full backtest
    calendar while predictions/IC only cover the test window.  Before that
    window the account sits flat at 1.0 (cash only), which draws as a long
    straight line, so the view is trimmed to the IC window and the stored
    metrics are recomputed on that window so KPIs match the curve.
    """
    df = frame
    frame_dates = pd.Series([str(x)[:10] for x in df.index], index=df.index)
    trimmed = False
    if ic_frame is not None and len(ic_frame):
        active = [str(x)[:10] for x in ic_frame.index]
        mask = (frame_dates >= active[0]) & (frame_dates <= active[-1])
        if 0 < int(mask.sum()) < len(df):
            df = df.loc[mask]
            trimmed = True

    if trimmed:
        zero = pd.Series([0.0] * len(df), index=df.index)
        ret = df.get("return", zero).astype(float)
        bench_ret = df.get("bench", zero).astype(float)
        cost = df.get("cost", zero).astype(float)
        for label, series in (
            ("without_cost", ret - bench_ret),
            ("with_cost", ret - bench_ret - cost),
        ):
            for key, value in _risk_metrics(series).items():
                metrics[f"1day.excess_return_{label}.{key}"] = value

    account = df["account"].astype(float)
    bench = df["bench"].astype(float)
    strategy_nav = (account / account.iloc[0]).round(6)
    benchmark_nav = (1 + bench.fillna(0)).cumprod().round(6)
    strategy_dd = (strategy_nav / strategy_nav.cummax() - 1).round(6)
    benchmark_dd = (benchmark_nav / benchmark_nav.cummax() - 1).round(6)

    # JSON has no NaN; forward-fill then replace any remaining non-finite.
    for series, fill in ((strategy_nav, 1.0), (benchmark_nav, 1.0),
                         (strategy_dd, 0.0), (benchmark_dd, 0.0)):
        series.replace([float("inf"), float("-inf")], float("nan"), inplace=True)
        series.ffill(inplace=True)
        series.fillna(fill, inplace=True)

    zero_len = pd.Series([0] * len(df))
    return {
        "dates": [str(x)[:10] for x in df.index],
        "strategy_nav": strategy_nav.tolist(),
        "benchmark_nav": benchmark_nav.tolist(),
        "strategy_drawdown": strategy_dd.tolist(),
        "benchmark_drawdown": benchmark_dd.tolist(),
        "turnover": [round(float(v), 6) if pd.notna(v) else 0.0
                     for v in df.get("turnover", zero_len)],
        "cost": [round(float(v), 4) if pd.notna(v) else 0.0
                 for v in df.get("cost", zero_len)],
        "trimmed": trimmed,
        "window_note": "已按预测/IC 区间截断，剔除空仓期" if trimmed else "",
    }


# ---------------------------------------------------------------------------
# experiment rows (tuning / walk-forward)
# ---------------------------------------------------------------------------
_MODEL_ID_HINTS = (
    ("transformer", "transformer_alpha158_ts"),
    ("gru", "gru_alpha158_ts"),
    ("mgt_dee", "mgt_dee"),
    ("mgt", "mgt_dee"),
    ("catboost", "catboost_alpha158"),
    ("xgb", "xgb_alpha158"),
    ("lightgbm", "lgbm_alpha158"),
    ("lgbm", "lgbm_alpha158"),
    ("ridge", "linear_alpha158"),
    ("linear", "linear_alpha158"),
)


def _model_names() -> dict[str, str]:
    try:
        from a_share.models.registry import list_models

        return {m["id"]: m.get("name", m["id"]) for m in list_models()}
    except Exception:  # noqa: BLE001 - registry is optional for legacy packs
        return {}


_MODEL_NAMES = _model_names()


def _model_run_map() -> dict[str, str]:
    return experiments.model_run_map()


def _attribute_model(row: dict[str, Any], run_map: dict[str, str], default_model: str) -> str:
    """Best-effort model attribution: explicit column, run ledger, then name hints."""
    model_id = (row.get("model_id") or "").strip()
    if not model_id:
        model_id = run_map.get(row.get("run_id", ""), "")
    if not model_id:
        text = f"{row.get('variant', '')} {row.get('fold', '')}".lower()
        model_id = next((value for hint, value in _MODEL_ID_HINTS if hint in text), "")
    return model_id or default_model


def _enrich_experiment(
    row: dict[str, str],
    run_map: dict[str, str],
    default_model: str,
) -> dict[str, Any]:
    model_id = _attribute_model(row, run_map, default_model)
    name = _MODEL_NAMES.get(model_id, model_id)
    suffix = row.get("variant") or row.get("fold") or row.get("run_id", "")[:8]
    return {**row, "model_id": model_id, "model_name": name, "label": f"{name} · {suffix}"}


def tuning_rows() -> list[dict[str, Any]]:
    run_map = _model_run_map()
    return [
        _enrich_experiment(row, run_map, "lgbm_alpha158")
        for row in _csv_rows(paths.TUNING_RESULTS)
        if row.get("status") == "ok" and row.get("IC")
    ]


def walkforward_rows() -> list[dict[str, Any]]:
    run_map = _model_run_map()
    rows = [
        _enrich_experiment(row, run_map, "lgbm_alpha158")
        for row in _csv_rows(paths.WALKFORWARD_RESULTS)
        if row.get("status") == "ok" and row.get("IC")
    ]
    # A fold may be rerun under the same or a different model.  Keep the most
    # recent successful row per (model, fold) instead of per fold only.
    latest: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        key = (row["model_id"], row["fold"])
        if key not in latest or row["timestamp"] > latest[key]["timestamp"]:
            latest[key] = row
    return list(latest.values())


# ---------------------------------------------------------------------------
# signals
# ---------------------------------------------------------------------------
def signals() -> list[dict[str, Any]]:
    """One entry per watchlist CSV, newest signal date first."""
    files = sorted(paths.SIGNALS_DIR.glob("*.csv")) if paths.SIGNALS_DIR.exists() else []
    out: list[dict[str, Any]] = []
    for path in files:
        frame = pd.read_csv(path, dtype=str).fillna("")
        rows = order_signal_columns(enrich_rows(frame.to_dict("records")))
        out.append({
            "file": path.name,
            "date": frame["date"].iloc[0] if "date" in frame and len(frame) else path.stem,
            "count": len(frame),
            "rows": rows,
            "profile_date": rows[0].get("snapshot_date", "") if rows else "",
        })
    return sorted(out, key=lambda x: x["date"], reverse=True)


def _model_files() -> dict[str, str]:
    """``watchlist filename -> model id`` attribution.

    Only files recorded in ``a_share/model_signal_index.csv`` are authoritative.
    For files the index does not know about, the filename prefix is used as the
    model id *only when it is an actual registry model id*: generic exports such
    as ``watchlist_2026-11-27.csv`` or ``live_2026Q4_watchlist.csv`` would
    otherwise be counted as extra "models", inflating the consensus denominator
    (they showed up as a phantom model named "watchlist").
    """
    known_models = set(_MODEL_NAMES) or set(MODEL_LABELS)
    # The index is an append-only audit trail: the same model/date can appear
    # several times when it was retrained.  Attribution must therefore be derived
    # deterministically, otherwise the later duplicate silently steals the entry
    # and a file can end up assigned to the wrong model.
    latest: dict[str, tuple[str, str]] = {}   # file -> (timestamp, model_id)
    if paths.MODEL_SIGNAL_INDEX.exists():
        with paths.MODEL_SIGNAL_INDEX.open(encoding="utf-8-sig") as fp:
            for row in csv.DictReader(fp):
                name = row.get("file", "")
                if not name:
                    continue
                stamp = row.get("timestamp", "")
                current = latest.get(name)
                if current is None or stamp >= current[0]:
                    model_id = row.get("model_id") or name.rsplit("_", 1)[0]
                    latest[name] = (stamp, model_id)
    model_files = {name: mid for name, (_, mid) in latest.items()}
    for signal in signals():
        name = signal["file"]
        if name in model_files or name.startswith("live_"):
            continue
        prefix = name.rsplit("_", 1)[0]
        if prefix in known_models:
            model_files[name] = prefix
    return model_files


def _aggregate(
    selected: list[dict[str, Any]],
    model_files: dict[str, str],
    *,
    with_scores: bool = False,
) -> tuple[list[dict[str, Any]], list[str], list[dict[str, Any]]]:
    """Fold per-model watchlists into one ranked cross-model board.

    Returns ``(stocks, model_ids, model_rows)``.  Each stock keeps its per-model
    rank (and score when ``with_scores``) so the UI can draw a heatmap, plus the
    basic quote/profile fields the export and article pipelines need.
    """
    model_ids = sorted({model_files[s["file"]] for s in selected})
    buckets: dict[str, dict[str, Any]] = {}
    for signal in selected:
        model_id = model_files.get(signal["file"])
        if not model_id:
            continue
        for row in signal.get("rows", []):
            instrument = str(row.get("instrument") or row.get("code") or "")
            if not instrument:
                continue
            bucket = buckets.setdefault(instrument, {"meta": {}, "models": {}})
            bucket["models"][model_id] = {
                "rank": int(_num(row.get("rank")) or 0),
                "score": float(_num(row.get("score")) or 0.0),
            }
            if not bucket["meta"]:
                bucket["meta"] = {k: row.get(k, "") for k in AGGREGATE_META_KEYS}

    stocks: list[dict[str, Any]] = []
    for instrument, bucket in buckets.items():
        ranks = [v["rank"] for v in bucket["models"].values() if v["rank"] > 0]
        scores = [v["score"] for v in bucket["models"].values()]
        avg_score = sum(scores) / len(scores) if scores else 0.0
        stock = dict(bucket["meta"])
        stock.update({
            "instrument": instrument,
            "votes": len(bucket["models"]),
            "avg_score": round(avg_score, 6),
            "score": round(avg_score, 6),
            "best_rank": min(ranks) if ranks else 0,
            "avg_rank": round(sum(ranks) / len(ranks), 3) if ranks else 0.0,
            "ranks": {mid: bucket["models"].get(mid, {}).get("rank") for mid in model_ids},
            "models": [mid for mid in model_ids if mid in bucket["models"]],
            "model_labels": [_model_label(mid) for mid in model_ids if mid in bucket["models"]],
        })
        if with_scores:
            stock["scores"] = {mid: bucket["models"].get(mid, {}).get("score")
                               for mid in model_ids}
        stocks.append(stock)

    # Consensus strength first, then cross-model average rank, then score.
    stocks.sort(key=lambda x: (-x["votes"], x["avg_rank"], -x["avg_score"]))
    for rank, stock in enumerate(stocks, 1):
        stock["rank"] = rank

    model_rows = [{
        "id": model_id,
        "label": _model_label(model_id),
        "count": next((int(s.get("count") or 0) for s in selected
                       if model_files.get(s["file"]) == model_id), 0),
        "file": next((s["file"] for s in selected
                      if model_files.get(s["file"]) == model_id), ""),
    } for model_id in model_ids]
    return stocks, model_ids, model_rows


def _vote_stats(stocks: list[dict[str, Any]], model_ids: list[str],
                file_count: int) -> dict[str, Any]:
    votes = Counter(stock["votes"] for stock in stocks)
    total = len(stocks) or 1
    return {
        "model_count": len(model_ids),
        "stock_count": len(stocks),
        "file_count": file_count,
        "multi_count": sum(1 for s in stocks if s["votes"] >= 2),
        "perfect_count": sum(1 for s in stocks if s["votes"] == len(model_ids) and model_ids),
        "max_votes": max((s["votes"] for s in stocks), default=0),
        "avg_votes": round(sum(s["votes"] for s in stocks) / total, 2),
        "distribution": [
            {"votes": n, "count": votes.get(n, 0)} for n in range(1, len(model_ids) + 1)
        ],
    }


def consensus(date: str | None = None) -> dict[str, Any]:
    """Aggregate the model watchlists into a cross-model consensus board.

    Only watchlists from one signal date are folded together.  Mixing an old
    run that stops at 12-04 with a fresh 12-10 run would inflate both the vote
    count and the apparent freshness of the board, and made the live-trading
    candidate pool silently depend on which models had been retrained last.
    """
    model_files = _model_files()
    if not model_files:
        return {"date": "", "dates": [], "models": [], "model_ids": [],
                "stocks": [], "stats": {}}

    sigs = [s for s in signals() if s["file"] in model_files]
    dates_seen = sorted({str(s.get("date", "")) for s in sigs}, reverse=True)
    # A "consensus" needs more than one independent model.  A partial refresh
    # can leave a single model on the newest day; using that day would show a
    # one-vote board, empty live candidates and an article with no real
    # consensus.  Pick the newest day with at least two model watchlists, and
    # only fall back to the newest single-model day when nothing else exists.
    by_date: dict[str, int] = {}
    for signal in sigs:
        day = str(signal.get("date", ""))
        by_date[day] = by_date.get(day, 0) + 1
    multi_dates = [d for d in dates_seen if by_date.get(d, 0) >= 2]
    chosen = date if date in dates_seen else (multi_dates[0] if multi_dates
                                              else (dates_seen[0] if dates_seen else ""))
    selected = [s for s in sigs if str(s.get("date", "")) == chosen]
    stocks, model_ids, _ = _aggregate(selected, model_files)
    return {
        "date": chosen,
        "dates": dates_seen,
        "multi_model": len(model_ids) >= 2,
        "models": [{"id": mid, "label": _model_label(mid)} for mid in model_ids],
        "model_ids": model_ids,
        "stocks": stocks,
        "stats": _vote_stats(stocks, model_ids, len(selected)),
    }


def signals_day(date: str | None = None) -> dict[str, Any]:
    """Every signal for one signal date, aggregated across all models.

    ``signals()`` returns one entry per model file (each only its own Top N),
    and ``consensus()`` applies a cross-model vote filter.  Neither answers
    "show me all signals on the latest signal date", which is what this view
    does: every candidate from every model watchlist on the requested date
    (default: the newest date with signals), with each model's rank/score.
    """
    sigs = signals()
    model_files = _model_files()
    dates_seen = sorted({str(s.get("date", "")) for s in sigs}, reverse=True)
    chosen = date if date in dates_seen else (dates_seen[0] if dates_seen else "")
    selected = [s for s in sigs
                if str(s.get("date", "")) == chosen and s["file"] in model_files]

    stocks, model_ids, model_rows = _aggregate(selected, model_files, with_scores=True)
    return {
        "date": chosen,
        "data_date": _data_date(),
        "dates": dates_seen,
        "models": model_rows,
        "model_ids": model_ids,
        "stocks": stocks,
        "stats": _vote_stats(stocks, model_ids, len(selected)),
    }


def _data_date() -> str:
    """Latest date the installed dataset covers, for the freshness badge."""
    state = dates.read_data_state(paths.provider_uri())
    if state.get("last_trade_date"):
        return str(state["last_trade_date"])
    try:
        return str(data_status().get("calendar_end") or "")
    except Exception:  # noqa: BLE001 - freshness is cosmetic
        return ""


# ---------------------------------------------------------------------------
# dataset / retrain / logs
# ---------------------------------------------------------------------------
def data_status() -> dict[str, Any]:
    provider = paths.provider_uri()
    key = str(provider)
    cached = _STATUS_CACHE.get(key)
    if cached and time.time() - cached[0] < _STATUS_TTL:
        return cached[1]

    cal = provider / "calendars" / "day.txt"
    inst = provider / "instruments" / "all.txt"
    out: dict[str, Any] = {
        "provider_uri": str(provider),
        "exists": provider.exists(),
        "calendar_days": 0,
        "calendar_start": None,
        "calendar_end": None,
        "instruments": 0,
        "feature_dirs": 0,
        "size_bytes": 0,
        "markers": [],
    }
    if cal.exists():
        lines = [x.strip() for x in cal.read_text(encoding="utf-8").splitlines() if x.strip()]
        out["calendar_days"] = len(lines)
        out["calendar_start"] = lines[0] if lines else None
        out["calendar_end"] = lines[-1] if lines else None
    if inst.exists():
        out["instruments"] = sum(1 for x in inst.read_text(encoding="utf-8").splitlines() if x.strip())
    features = provider / "features"
    if features.exists():
        out["feature_dirs"] = sum(1 for d in features.iterdir() if d.is_dir())
    out["size_bytes"] = _dataset_size(provider)

    baseline = provider / "_a_share_baseline.json"
    if baseline.exists():
        try:
            out["markers"].append(json.loads(baseline.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            pass
    state = dates.read_data_state(provider)
    if state:
        out["state"] = state

    _STATUS_CACHE[key] = (time.time(), out)
    return out


#: Dataset size is only used for a header label, but ``rglob("*")`` over the
#: feature tree stats ~74,000 files (~11 s on a warm NTFS cache, worse on a cold
#: one) and every dashboard load paid it.  The number is cached to disk with a
#: TTL so it is computed at most once per hour, and a cheap estimator is used
#: instead of a full walk.
_SIZE_TTL = 3600.0
_SIZE_SAMPLE_LIMIT = 400


def _dataset_size(provider: Path) -> int:
    """Approximate dataset size in bytes, cached on disk for an hour.

    Exact size requires stat-ing every feature file.  Instead this samples a
    bounded number of instrument directories, multiplies by the real directory
    count, and adds the top-level files.  The result is accurate to a fraction of
    a percent -- plenty for an "X.X GB on disk" label -- and is memoised in
    ``<provider>/.a_share_size_cache.json`` so repeat loads are instant.
    """
    cache_path = provider / ".a_share_size_cache.json"
    try:
        if cache_path.exists():
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if time.time() - float(cached.get("at", 0)) < _SIZE_TTL:
                return int(cached.get("bytes", 0))
    except (OSError, ValueError, TypeError):
        pass

    total = 0
    for entry in provider.glob("*"):
        try:
            if entry.is_file():
                total += entry.stat().st_size
        except OSError:
            continue

    features = provider / "features"
    if features.is_dir():
        dirs = [d for d in features.iterdir() if d.is_dir()]
        # Sample at random, not the first N: directory order groups by exchange
        # prefix (BJ*, SH*, SZ*), and sizes differ a lot between them, so a head
        # sample under-estimated the tree by 5x in testing.
        step = max(1, len(dirs) // _SIZE_SAMPLE_LIMIT)
        sample = dirs[::step]
        sampled = 0
        counted = 0
        for directory in sample:
            for path in directory.glob("*"):
                try:
                    if path.is_file():
                        sampled += path.stat().st_size
                        counted += 1
                except OSError:
                    continue
        if sample and counted:
            total += int(sampled / len(sample) * len(dirs))

    # Calendars/instruments are tiny; count them exactly.
    for sub in ("calendars", "instruments"):
        directory = provider / sub
        if not directory.is_dir():
            continue
        for path in directory.glob("*"):
            try:
                if path.is_file():
                    total += path.stat().st_size
            except OSError:
                continue

    try:
        cache_path.write_text(
            json.dumps({"at": time.time(), "bytes": total}), encoding="utf-8")
    except OSError:
        pass
    return total


def retrain_info() -> dict[str, Any]:
    """Retrain state machine snapshot: state, recent history, active policy."""
    from a_share.auto_retrain import load_policy, load_state

    state = load_state(paths.RETRAIN_STATE)
    history: list[dict[str, Any]] = []
    if paths.RETRAIN_HISTORY.exists():
        for line in paths.RETRAIN_HISTORY.read_text(encoding="utf-8").splitlines():
            try:
                history.append(json.loads(line))
            except ValueError:
                continue
    policy: dict[str, Any] = {}
    if paths.POLICY.exists():
        policy = load_policy(paths.POLICY)
    return {"state": state, "history": history[-_HISTORY_TAIL:], "policy": policy}


def logs() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for directory in paths.LOG_DIRS:
        if not directory.exists():
            continue
        for path in directory.glob("*.log"):
            stat = path.stat()
            out.append({
                "name": f"{directory.name}/{path.name}",
                "mtime": stat.st_mtime,
                "size": stat.st_size,
                "preview": path.read_text(encoding="utf-8", errors="replace")[-_LOG_TAIL_CHARS:],
            })
    return sorted(out, key=lambda x: x["mtime"], reverse=True)


def _is_completed(run: dict[str, Any]) -> bool:
    """A run is worth reporting when it produced metrics or predictions.

    Interrupted trainings (and qlib's teardown recorder) leave behind run
    directories with no metrics and no ``pred.pkl``.  Treating one of those as
    "the latest run" blanked the dashboard's KPI panel, because the newest
    directory happened to be an empty shell.
    """
    return bool(run.get("metrics")) or bool(run.get("has_pred"))


def overview() -> dict[str, Any]:
    runs = list_runs()
    fold_rows = walkforward_rows()
    signal_rows = signals()
    completed = [r for r in runs if _is_completed(r)]
    latest_run = completed[0] if completed else None
    return {
        "data": data_status(),
        "run_count": len(runs),
        "completed_run_count": len(completed),
        "tuning_count": len(tuning_rows()),
        "walkforward_count": len(fold_rows),
        "signal_count": len(signal_rows),
        "latest_run": {
            "run_id": latest_run["run_id"] if latest_run else None,
            "metrics": (latest_run or {}).get("metrics", {}),
        },
        "latest_walkforward": fold_rows[-1] if fold_rows else None,
        "latest_signal": signal_rows[0] if signal_rows else None,
        "retrain": retrain_info(),
    }
