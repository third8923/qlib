"""
Incremental A-share data updater for an installed qlib dataset.

The baseline can be installed with ``a_share.data.bootstrap_cn`` (full market,
daily community release).  This module then fetches ONLY new trading days and
appends them with qlib's native ``DumpDataUpdate`` -- no full rebuild, no
full-market re-download.

Fetch sources
-------------
- ``akshare`` (default): AKShare's Tencent endpoint.  Supports thread
  concurrency; full market typically finishes in minutes.  Produces every
  baseline field including ``adjclose`` and ``vwap``.
- ``baostock`` (legacy): serial only.  baostock keeps a process-global session
  per IP; concurrent logins invalidate each other.  Kept for compatibility.

Key detail: qlib stores prices normalized to the baseline's first valid close.
We read the last valid rows from the installed binaries, use them as anchors,
and rescale fresh rows onto the same basis.  Anchors include close/factor/
volume/amount/adjclose/vwap so Alpha158 volume and amount features stay on the
same scale as the baseline.

Usage:
    python -m a_share.data.update_incremental --source akshare --end 2026-11-30
    python -m a_share.data.update_incremental --symbols SH600519,SZ000001 --limit 20
    python -m a_share.data.update_incremental --no_apply          # CSV only
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from a_share.data.data_state import read_state, write_state
from a_share.data.fetch_daily import _bs_login, fetch_one as fetch_one_bs
from a_share.data.fetch_daily_akshare import fetch_one as fetch_one_ak
from a_share.data.fetch_daily_fast import fetch_one as fetch_one_fast
from a_share.data.fetch_daily_snapshot import (
    derive_one as derive_snapshot,
    fetch_snapshot_quotes,
    snapshot_usable,
)
from a_share.data.incremental_support import (
    RunLedger,
    latest_run_dir,
    pending_from,
    read_ledger,
    resolve_end,
    supports_board,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

ANCHOR_FIELDS = ["close", "factor", "volume", "amount", "adjclose", "vwap"]
SCALE_FIELDS = ["close", "factor", "volume", "amount"]


def from_qlib_code(code: str) -> str:
    """SH600519 -> sh.600519."""
    code = code.strip().upper()
    return f"{code[:2].lower()}.{code[2:]}"


def read_instruments(qlib_dir: str | Path) -> pd.DataFrame:
    path = Path(qlib_dir).expanduser() / "instruments" / "all.txt"
    df = pd.read_csv(path, sep="\t", header=None, names=["symbol", "start_datetime", "end_datetime"], dtype=str)
    df["symbol"] = df["symbol"].str.upper()
    return df


def detect_fields(qlib_dir: str | Path) -> list[str]:
    """Read the actual feature fields of an installed dataset."""
    features = Path(qlib_dir).expanduser() / "features"
    for folder in sorted(features.iterdir()):
        if not folder.is_dir():
            continue
        fields = sorted({p.name.split(".")[0] for p in folder.glob("*.day.bin")})
        if fields:
            return fields
    raise RuntimeError(f"no *.day.bin feature files found under {features}")


_CALENDAR_CACHE: dict[str, np.ndarray] = {}


def _read_calendar(qlib_dir: str | Path) -> np.ndarray:
    path = Path(qlib_dir).expanduser() / "calendars" / "day.txt"
    key = str(path)
    if key not in _CALENDAR_CACHE:
        _CALENDAR_CACHE[key] = np.loadtxt(path, dtype=str, ndmin=1)
    return _CALENDAR_CACHE[key]


def extend_calendar(
    qlib_dir: str | Path,
    through_date: str,
    *,
    backup: bool = True,
) -> list[str]:
    """Append confirmed trading days to ``calendars/day.txt`` (tail only).

    qlib maps each bin value to a calendar index.  Inserting a date in the
    middle would shift every later instrument and corrupt the dataset, so this
    helper only appends dates strictly newer than the current tail, and only
    when the authoritative online calendar confirms them.  A backup is written
    before the append.  Call this *before* ``apply_update`` so the dumper sees
    the new dates.  Returns the appended dates.
    """
    path = Path(qlib_dir).expanduser() / "calendars" / "day.txt"
    if not path.exists():
        return []
    local = [str(x).strip() for x in
             path.read_text(encoding="utf-8").splitlines() if str(x).strip()]
    if not local or through_date <= local[-1]:
        return []
    try:
        from a_share.data.calendar import get_calendar

        authoritative = sorted(d.strftime("%Y-%m-%d") for d in get_calendar())
    except Exception as exc:  # noqa: BLE001 - network/source failures are non-fatal
        print(f"[calendar] authoritative source unavailable ({type(exc).__name__}); "
              f"keeping local calendar at {local[-1]}", flush=True)
        return []
    new_days = [d for d in authoritative if local[-1] < d <= through_date]
    if not new_days:
        return []
    if backup:
        shutil.copy2(
            path,
            path.with_name(path.name + ".bak-" + datetime.now().strftime("%Y%m%d-%H%M%S")),
        )
    with path.open("a", encoding="utf-8") as handle:
        for day in new_days:
            handle.write(day + "\n")
    _CALENDAR_CACHE.pop(str(path), None)
    return new_days


def _bin_series(path: Path, calendar: np.ndarray) -> pd.Series:
    values = np.fromfile(path, dtype="<f4")
    if values.size < 2:
        return pd.Series(dtype=float)
    start = int(values[0])
    data = values[1:]
    idx = calendar[start : start + len(data)]
    if len(idx) != len(data):
        raise RuntimeError(f"calendar/bin length mismatch in {path.name}")
    return pd.Series(data, index=pd.to_datetime(idx))


def load_anchor_frame(
    qlib_dir: str | Path,
    code: str,
    end_date: str | None = None,
    max_rows: int = 8,
) -> pd.DataFrame:
    """Last ``max_rows`` valid rows of an instrument, newest last.

    ``adjclose`` and ``vwap`` are derived on the fly for older datasets that
    may not carry those bins, so a single anchor row always has all fields
    needed by :func:`rescale_to_anchor`.
    """
    qlib_dir = Path(qlib_dir).expanduser()
    calendar = _read_calendar(qlib_dir)
    base = qlib_dir / "features" / code.lower()
    series: dict[str, pd.Series] = {}
    for field in ("close", "factor", "volume", "amount"):
        path = base / f"{field}.day.bin"
        if not path.exists():
            return pd.DataFrame()
        series[field] = _bin_series(path, calendar).rename(field)
    frame = pd.concat(list(series.values()), axis=1)
    if "adjclose.day.bin" in {p.name for p in base.glob("*.day.bin")}:
        frame["adjclose"] = _bin_series(base / "adjclose.day.bin", calendar)
    else:
        frame["adjclose"] = frame["close"]  # fallback: K=1
    if "vwap.day.bin" in {p.name for p in base.glob("*.day.bin")}:
        frame["vwap"] = _bin_series(base / "vwap.day.bin", calendar)
    else:
        frame["vwap"] = 10.0 * frame["amount"] / frame["volume"]
    frame = frame.dropna(subset=ANCHOR_FIELDS)
    valid = np.isfinite(frame[ANCHOR_FIELDS]).all(axis=1)
    for field in SCALE_FIELDS:
        valid &= frame[field] > 0
    frame = frame.loc[valid]
    if end_date:
        frame = frame.loc[: pd.Timestamp(end_date)]
    return frame[ANCHOR_FIELDS].tail(max_rows)


def load_anchor(qlib_dir: str | Path, code: str, end_date: str | None = None) -> dict[str, Any] | None:
    """Compatibility wrapper: return the newest anchor as a dict."""
    frame = load_anchor_frame(qlib_dir, code, end_date=end_date, max_rows=1)
    if frame.empty:
        return None
    row = frame.iloc[0]
    return {"date": row.name.strftime("%Y-%m-%d"), **{f: float(row[f]) for f in ANCHOR_FIELDS}}


def rescale_to_anchor(df: pd.DataFrame, anchors: pd.DataFrame | list[dict[str, Any]]) -> pd.DataFrame:
    """Rebase a freshly fetched series onto the installed dataset's scale.

    Several anchor rows are accepted: if the newest anchor day was suspended
    upstream (no overlapping bar), older valid overlap days are tried in order.

    Prices are propagated from the anchor with the source raw-close returns,
    not with the adjusted-close ratio.  Tencent's hfq prices are rounded to
    cents, so hfq/raw drifts slightly even between corporate actions; deriving
    close from ``change`` keeps the series consistent with the baseline while
    still letting factor jump correctly on ex-dividend days.
    """
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    if isinstance(anchors, pd.DataFrame):
        candidates = [
            {"date": idx.strftime("%Y-%m-%d"), **{f: float(row[f]) for f in ANCHOR_FIELDS}}
            for idx, row in anchors.iterrows()
        ]
    else:
        candidates = list(anchors)
    candidates.reverse()  # newest first
    needed = list(SCALE_FIELDS) + (["raw_close"] if "raw_close" in out.columns else [])
    chosen: dict[str, Any] | None = None
    anchor_fetched: pd.Series | None = None
    for anchor in candidates:
        anchor_ts = pd.Timestamp(anchor["date"])
        row = out.loc[out["date"] == anchor_ts]
        if row.empty:
            continue
        fetched = row.iloc[0]
        if any(
            not np.isfinite(fetched.get(field, np.nan)) or float(fetched.get(field, np.nan)) <= 0
            for field in needed
        ):
            continue
        chosen, anchor_fetched = anchor, fetched
        break
    if chosen is None or anchor_fetched is None:
        raise RuntimeError(f"no overlapping valid anchor in {[a['date'] for a in candidates]}")

    anchor_ts = pd.Timestamp(chosen["date"])
    tail = out.loc[out["date"] > anchor_ts].copy().sort_values("date").reset_index(drop=True)
    if tail.empty:
        return tail
    src_hfq_close = pd.to_numeric(tail["close"], errors="coerce").astype(float).values
    changes = pd.to_numeric(tail.get("change"), errors="coerce").fillna(0.0).astype(float)
    closes: list[float] = []
    prev = float(chosen["close"])
    for change in changes:
        prev *= 1.0 + float(change)
        closes.append(prev)
    tail["close"] = closes
    price_ratio = tail["close"].astype(float).values / np.where(src_hfq_close > 0, src_hfq_close, np.nan)
    for col in ("open", "high", "low"):
        if col in tail:
            tail[col] = pd.to_numeric(tail[col], errors="coerce") * price_ratio

    if "raw_close" in tail.columns:
        with np.errstate(divide="ignore", invalid="ignore"):
            tail["factor"] = tail["close"] / pd.to_numeric(tail["raw_close"], errors="coerce")
    else:
        tail["factor"] = tail["factor"] * (
            float(chosen["factor"]) / float(anchor_fetched["factor"])
        )
    tail["volume"] = tail["volume"] * (
        float(chosen["volume"]) / float(anchor_fetched["volume"])
    )
    tail["amount"] = tail["amount"] * (
        float(chosen["amount"]) / float(anchor_fetched["amount"])
    )

    k = float(chosen["adjclose"]) / float(chosen["close"])
    tail["adjclose"] = tail["close"] * k
    with np.errstate(divide="ignore", invalid="ignore"):
        tail["vwap"] = 10.0 * tail["amount"] / tail["volume"].replace(0, np.nan)
    if "preclose" in tail and "change" in tail:
        with np.errstate(divide="ignore", invalid="ignore"):
            tail["preclose"] = tail["close"] / (1.0 + tail["change"])
        tail.loc[tail["change"] <= -1, "preclose"] = np.nan
    return tail.reset_index(drop=True)


def _fetcher(source: str):
    """Return the per-symbol kline fetcher for ``source``.

    ``fast`` / ``snapshot`` use the lightweight window fetch: it issues the same
    two requests (raw + back-adjusted) but asks for ~40 bars instead of a
    two-year, 640-bar payload, which is ~4x faster per instrument and produces
    byte-identical rows once rebased onto the anchor.  ``akshare`` keeps the
    full-history implementation for compatibility.
    """
    if source in ("snapshot", "fast"):
        return fetch_one_fast
    if source == "akshare":
        return fetch_one_ak
    if source == "baostock":
        return fetch_one_bs
    raise ValueError(f"unknown source {source!r}")


def _disable_tqdm() -> None:
    """Silence akshare's per-request tqdm bars so real progress stays visible."""
    try:
        import akshare.stock.quote.stock_hist_tx as _txmod

        _txmod.get_tqdm = lambda enable=True: (lambda it, *a, **k: it)
    except Exception:  # noqa: BLE001
        pass


def _eta(done: int, total: int, t0: float) -> str:
    """Human ETA string for the progress line."""
    elapsed = time.time() - t0
    if done <= 0 or elapsed <= 0:
        return "?"
    rate = done / elapsed
    remaining = (total - done) / rate if rate > 0 else 0
    return f"{remaining:.0f}s"


def _write_progress(out_dir: Path, i: int, total: int, t0: float, statuses: dict[str, int]) -> None:
    """Emit a small JSON the workbench can poll for a live percentage."""
    elapsed = time.time() - t0
    done = i
    rate = done / elapsed if elapsed > 0 else 0.0
    eta = (total - done) / rate if rate > 0 else None
    payload = {
        "done": done,
        "total": total,
        "pct": round(100.0 * done / total, 2) if total else 0.0,
        "elapsed_sec": round(elapsed, 1),
        "eta_sec": round(eta, 1) if eta is not None else None,
        "status_counts": dict(statuses),
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    try:
        (out_dir / "_progress.json").write_text(
            json.dumps(payload, ensure_ascii=False), encoding="utf-8"
        )
    except Exception:  # noqa: BLE001
        pass


def _start_date(anchor_date: str) -> str:
    return (datetime.strptime(anchor_date, "%Y-%m-%d") - timedelta(days=15)).strftime("%Y-%m-%d")


def clean_raw_dir(out_dir: str | Path) -> None:
    """Remove stale CSVs so an interrupted run cannot poison the next apply."""
    out_dir = Path(out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in out_dir.glob("*.csv"):
        path.unlink()
    report = out_dir / "_incremental_report.json"
    if report.exists():
        report.unlink()


def fetch_incremental(
    symbols: list[str],
    qlib_dir: str | Path,
    out_dir: str | Path,
    end: str,
    retry: int = 2,
    source: str = "akshare",
    workers: int = 4,
    clean: bool = False,
) -> dict[str, Any]:
    # Never delete historical CSVs.  A fresh timestamped subdirectory avoids
    # stale rows being re-applied and keeps every run auditable.
    out_dir = Path(out_dir).expanduser().resolve()
    if any(out_dir.glob("*.csv")):
        out_dir = out_dir / f"run-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Snapshot mode prefetches ~50 symbols per HTTP request, then falls back
    # to the kline path for any symbol that fails a safety gate.
    quotes: dict[str, Any] = {}
    if source == "snapshot":
        _disable_tqdm()
        quotes = fetch_snapshot_quotes(symbols)

    def one(code: str) -> tuple[str, pd.DataFrame | None, str, str | None]:
        code = code.upper()
        anchors = load_anchor_frame(qlib_dir, code)
        if anchors.empty:
            if source in ("baostock", "snapshot"):
                if source == "snapshot":
                    try:
                        fetched = fetch_one_ak(code, "2000-01-01", end)
                    except Exception as exc:  # noqa: BLE001
                        return code, None, "failed", f"{type(exc).__name__}: {exc}"
                    if fetched is None or fetched.empty:
                        return code, None, "empty", None
                    return code, fetched, "new_listing", None
                return code, None, "new_listing_skipped", "no baseline anchor"
            try:
                fetched = fetch_one_ak(code, "2000-01-01", end)
            except Exception as exc:  # noqa: BLE001
                return code, None, "failed", f"{type(exc).__name__}: {exc}"
            if fetched is None or fetched.empty:
                return code, None, "empty", None
            return code, fetched, "new_listing", None
        if anchors.iloc[-1].name >= pd.Timestamp(end):
            return code, None, "up_to_date", None

        if source == "snapshot":
            usable, reason = snapshot_usable(quotes.get(code), anchors.iloc[-1], end)
            if usable:
                df = derive_snapshot(code, quotes[code], anchors.iloc[-1], end)
                if df is not None and not df.empty:
                    return code, df, "ok", None
            # gate failed -> fall back to kline path below
        fetcher = _fetcher("fast" if source == "snapshot" else source)
        start = _start_date(anchors.iloc[-1].name.strftime("%Y-%m-%d"))
        err = None
        for attempt in range(retry + 1):
            try:
                fetched = fetcher(code, start, end)
                if fetched is None or fetched.empty:
                    err = "empty response"
                    break
                df = rescale_to_anchor(fetched, anchors)
                # rescale_to_anchor drops every row at or before the anchor and
                # rebases the rest onto it.  An empty result means the source has
                # no bar after our anchor -- for a delisted or long-suspended
                # instrument that is the expected answer, not a success with
                # zero rows.  Report it as its own status so the run summary is
                # honest and a resume does not keep retrying it.
                if df is None or df.empty:
                    return code, None, "no_new_bar", (
                        f"anchor ends {anchors.iloc[-1].name.date()}, source has no later bar"
                    )
                return code, df, "ok", None
            except Exception as exc:  # noqa: BLE001
                err = f"{type(exc).__name__}: {exc}"
                # "no overlapping valid anchor" means the fetched window shares
                # no trading day with the installed anchor -- almost always a
                # delisted name whose last bar predates the fetch window.  That
                # is a data condition, not a transient network failure, so it is
                # classified separately and never retried.
                if "no overlapping valid anchor" in err:
                    return code, None, "stale_anchor", (
                        f"anchor ends {anchors.iloc[-1].name.date()}, "
                        f"no overlap with the source window"
                    )
                if attempt < retry and source == "baostock":
                    try:
                        import baostock as bs

                        bs.logout()
                    except Exception:  # noqa: BLE001
                        pass
                    _bs_login()
        return code, None, "failed", err

    ok = new = skipped = failed = 0
    statuses: dict[str, int] = {}
    failed_detail: list[tuple[str, str]] = []
    ledger = RunLedger.open(out_dir, len(symbols), end)
    sink = CsvSink(out_dir)
    t0 = time.time()
    if source == "baostock":
        _bs_login()

    def _report(code: str, df: pd.DataFrame | None, status: str, err: str | None) -> None:
        """Record one symbol to both the in-memory counters and the on-disk ledger."""
        _record_result(code, df, status, err, out_dir, statuses, failed_detail, sink=sink)
        ledger.record(code, status, err)

    try:
        total = len(symbols)
        if source == "akshare":
            iterator: Any
            with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
                futures = {pool.submit(one, code): code for code in symbols}
                iterator = (f.result() for f in as_completed(futures))
                for i, (code, df, status, err) in enumerate(iterator, 1):
                    _report(code, df, status, err)
                    ok = statuses.get("ok", 0)
                    new = statuses.get("new_listing", 0)
                    skipped = sum(v for k, v in statuses.items() if k in {"up_to_date", "new_listing_skipped", "empty"})
                    failed = statuses.get("failed", 0)
                    if i % 20 == 0 or i == total:
                        _write_progress(out_dir, i, total, t0, statuses)
                    if i % 100 == 0 or i == total:
                        print(
                            f"[{i}/{total}] ok={ok} new={new} skipped={skipped} failed={failed} "
                            f"elapsed={time.time() - t0:.0f}s eta={_eta(i, total, t0)}",
                            flush=True,
                        )
        else:
            for i, code in enumerate(symbols, 1):
                code, df, status, err = one(code)
                _report(code, df, status, err)
                ok = statuses.get("ok", 0)
                new = statuses.get("new_listing", 0)
                skipped = sum(v for k, v in statuses.items() if k in {"up_to_date", "new_listing_skipped", "empty"})
                failed = statuses.get("failed", 0)
                if i % 20 == 0 or i == total:
                    _write_progress(out_dir, i, total, t0, statuses)
                if i % 100 == 0 or i == total:
                    print(
                        f"[{i}/{total}] ok={ok} new={new} skipped={skipped} failed={failed} "
                        f"elapsed={time.time() - t0:.0f}s eta={_eta(i, total, t0)}",
                        flush=True,
                    )
    finally:
        if source == "baostock":
            try:
                import baostock as bs

                bs.logout()
            except Exception:  # noqa: BLE001
                pass
        sink.flush()
        ledger.close({"elapsed_sec": round(time.time() - t0, 1)})

    report = {
        "total": len(symbols),
        "ok": ok,
        "new": new,
        "skipped": skipped,
        "failed": failed,
        "status_counts": statuses,
        "failed_detail": failed_detail[:30],
        "elapsed_sec": round(time.time() - t0, 1),
        "source": source,
        "end": end,
        "out_dir": str(out_dir),
    }
    # Surface the no-op statuses separately so a healthy run never looks broken:
    # delisted/long-suspended names legitimately have nothing to add.
    report["delisted_or_suspended"] = (
        statuses.get("no_new_bar", 0) + statuses.get("stale_anchor", 0)
    )
    write_report(out_dir, report)
    return report


def write_report(out_dir: str | Path, report: dict[str, Any]) -> None:
    """Persist the run report.

    ``main`` enriches the report with the requested end date, the resume
    decision and the apply outcome *after* fetching finishes, so it re-saves
    through this function instead of the report being stuck at its fetch-time
    snapshot.
    """
    try:
        (Path(out_dir) / "_incremental_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    except OSError:
        pass  # reporting must never fail the run


def _record_result(
    code: str,
    df: pd.DataFrame | None,
    status: str,
    err: str | None,
    out_dir: Path,
    statuses: dict[str, int],
    failed_detail: list[tuple[str, str]],
    sink: "CsvSink | None" = None,
) -> None:
    statuses[status] = statuses.get(status, 0) + 1
    if status == "failed":
        failed_detail.append((code, err or "unknown error"))
    if df is not None and not df.empty:
        (sink or _DEFAULT_SINK(out_dir)).write(code, df)


class CsvSink:
    """Buffered per-symbol CSV writer.

    Writing one tiny file per symbol means thousands of open/close syscalls on a
    mechanical disk, which dominated the wall-clock time of a full-market run.
    Rows are buffered in memory and flushed to a single append per symbol when
    the buffer is full, cutting the syscall count roughly by the batch size while
    keeping the one-file-per-symbol layout that qlib's ``DumpDataUpdate`` reads.

    Buffers are bounded so a 5000-symbol run cannot grow without limit.
    """

    def __init__(self, out_dir: Path, flush_every: int = 400, max_buffer: int = 2000) -> None:
        self.out_dir = Path(out_dir)
        self.flush_every = flush_every
        self.max_buffer = max_buffer
        self._buffer: dict[str, list[pd.DataFrame]] = {}
        self._pending = 0

    def write(self, code: str, frame: pd.DataFrame) -> None:
        self._buffer.setdefault(code, []).append(frame)
        self._pending += 1
        if self._pending >= self.flush_every:
            self.flush()

    def flush(self) -> None:
        """Write every buffered symbol and clear the buffer."""
        for code, frames in self._buffer.items():
            target = self.out_dir / f"{code}.csv"
            combined = frames[0] if len(frames) == 1 else pd.concat(frames, ignore_index=True)
            if combined.empty:
                continue
            # A symbol normally gets exactly one row.  If a retry (or a resumed
            # run) already wrote a file, append the new row without a second
            # header so the CSV stays readable by qlib's DumpDataUpdate.
            already = target.exists() and target.stat().st_size > 0
            combined.to_csv(target, index=False, mode="a" if already else "w",
                            header=not already)
        self._buffer.clear()
        self._pending = 0


def _DEFAULT_SINK(out_dir: Path) -> CsvSink:
    """Per-call fallback sink (used by callers that do not manage one)."""
    return CsvSink(Path(out_dir), flush_every=1)


def apply_update(
    raw_dir: str | Path,
    qlib_dir: str | Path,
    fields: list[str] | None = None,
    backup_dir: str | Path | None = None,
    max_workers: int = 8,
) -> dict[str, Any]:
    """Append incremental CSVs to the installed qlib binary dataset."""
    import dump_bin  # type: ignore  # noqa: PLC0415

    qlib_dir = Path(qlib_dir).expanduser().resolve()
    fields = fields or detect_fields(qlib_dir)

    # pandas 3.x returns StringDtype for CSV date columns; qlib's
    # DumpDataUpdate calls np.issubdtype on it and raises TypeError.
    original_read_as_df = dump_bin.read_as_df

    def _read_as_df_with_datetime(path):
        df = original_read_as_df(path)
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"])
        return df

    dump_bin.read_as_df = _read_as_df_with_datetime
    try:
        dumper = dump_bin.DumpDataUpdate(
            data_path=str(Path(raw_dir).expanduser().resolve()),
            qlib_dir=str(qlib_dir),
            backup_dir=str(Path(backup_dir).expanduser().resolve()) if backup_dir else None,
            freq="day",
            max_workers=max_workers,
            date_field_name="date",
            symbol_field_name="symbol",
            include_fields=",".join(fields),
        )
        dumper.dump()
    finally:
        dump_bin.read_as_df = original_read_as_df

    return {"status": "updated", "qlib_dir": str(qlib_dir), "fields": fields}


def _is_stock_code(code: str) -> bool:
    """Filter out baostock indices/funds (e.g. SH000030) that have no qlib bins."""
    code = code.upper()
    market, num = code[:2], code[2:]
    if market == "SH":
        return num.startswith(("60", "68"))
    if market == "SZ":
        return num.startswith(("00", "30"))
    if market == "BJ":
        return num.startswith(("8", "4", "92"))
    return False


def discover_symbols(
    end: str, universe: str, qlib_dir: str | Path, live: bool = False
) -> list[str]:
    """Resolve the universe.

    By default use the installed instruments (instant, offline).  The old
    behaviour queried baostock's ``query_all_stock`` on every run (~62 s) just
    to pick up new listings.  Pass ``--live_symbols`` for that; for a daily
    update new listings can be picked up by the next full calibration.
    """
    from a_share.data.fetch_daily import get_all_symbols, get_index_symbols, to_qlib_code

    local = [c for c in read_instruments(qlib_dir)["symbol"].tolist() if _is_stock_code(c)]
    if universe != "all":
        try:
            codes = [to_qlib_code(s) for s in get_index_symbols(universe)]
            return [c for c in codes if _is_stock_code(c)]
        except Exception:
            return local
    if not live:
        return local
    try:
        codes = [to_qlib_code(s) for s in get_all_symbols(end)]
        live_codes = [c for c in codes if _is_stock_code(c)]
        return sorted(set(live_codes) | set(local))
    except Exception:
        return local


def _snapshot_market_day(universe: list[str], timeout_s: int = 20) -> str | None:
    """Ask the snapshot endpoint which trading day the market currently shows.

    Used to align ``--end`` when the local calendar is stale or the user passed a
    weekend/holiday date.  Returns ``YYYY-MM-DD`` or ``None`` when unknown.
    """
    if not universe:
        return None
    probe = [c for c in universe if supports_board(c)][:3]
    if not probe:
        return None
    try:
        import requests

        codes = [f"{c[:2].lower()}{c[2:]}" for c in probe]
        response = requests.get(
            "https://qt.gtimg.cn/q=" + ",".join(codes), timeout=timeout_s
        )
        text = response.content.decode("gbk", errors="replace")
    except Exception:  # noqa: BLE001 - freshness probe is best effort
        return None
    days: list[str] = []
    for line in text.split(";"):
        if '="' not in line:
            continue
        fields = line.split('"')[1].split("~")
        if len(fields) < 38:
            continue
        stamp = fields[30][:8]
        if len(stamp) == 8 and stamp.isdigit():
            days.append(f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:]}")
    return max(days) if days else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--qlib_dir", default="~/.qlib/qlib_data/cn_data")
    parser.add_argument("--raw_dir", default="~/.qlib/a_share_incremental")
    parser.add_argument("--end", default=None,
                        help="target trading day; default: the newest trading day (NOT today, "
                             "which is usually a weekend/holiday and has no bar to fetch)")
    parser.add_argument("--universe", default="all", choices=["all", "csi300", "csi500", "sse50"])
    parser.add_argument("--symbols", default=None, help="comma separated qlib codes, overrides --universe")
    parser.add_argument("--limit", type=int, default=None, help="limit symbol count (smoke test)")
    parser.add_argument("--source", default="snapshot",
                        choices=["snapshot", "fast", "akshare", "baostock"],
                        help="snapshot/fast: batch quotes + lightweight windowed kline "
                             "(default, fastest); akshare: full-history kline (legacy); "
                             "baostock: serial legacy")
    parser.add_argument("--retry", type=int, default=2)
    parser.add_argument("--workers", type=int, default=8,
                        help="fetch threads; the Tencent source starts refusing connections "
                             "above ~12, so higher values make a run slower, not faster")
    parser.add_argument("--no_apply", action="store_true", help="only write CSVs, do not modify qlib data")
    parser.add_argument("--no_sync", action="store_true", help="do not refresh static universe files")
    parser.add_argument("--live_symbols", action="store_true", help="discover new listings via baostock (adds ~60s); default uses installed instruments")
    parser.add_argument("--keep_raw", action="store_true", help="deprecated: runs now always use a fresh subdirectory")
    parser.add_argument("--backup_dir", default=None, help="optional full backup before append")
    parser.add_argument("--include_bse", action="store_true",
                        help="also try Beijing Stock Exchange symbols (the Tencent source has no data "
                             "for them, so they normally only waste requests)")
    parser.add_argument("--resume", action="store_true",
                        help="only retry symbols the previous run did not confirm as ok")
    parser.add_argument("--fresh", action="store_true",
                        help="ignore the previous run's ledger and refetch everything")
    parser.add_argument("--no_align", action="store_true",
                        help="do not adjust --end to a real trading day (debugging only)")
    args = parser.parse_args()

    if args.symbols:
        symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    else:
        symbols = discover_symbols(args.end or "", args.universe, args.qlib_dir,
                                   live=args.live_symbols)

    # -- 1. drop boards the source cannot serve --------------------------------
    dropped_bse = 0
    if not args.include_bse:
        before = len(symbols)
        symbols = [c for c in symbols if supports_board(c)]
        dropped_bse = before - len(symbols)

    if args.limit:
        symbols = symbols[: args.limit]

    # -- 2. refresh the local calendar, then align the target date -------------
    # qlib's bin layout is calendar-index based, so the calendar must already
    # contain the new dates before apply_update() writes the CSVs into bins.
    snapshot_day = None
    if not args.no_align:
        snapshot_day = _snapshot_market_day(symbols)
        now = datetime.now()
        # Before the close "today" has no complete bar; fall back to yesterday
        # only when the snapshot probe could not tell us the market's own day.
        safe_day = (now.strftime("%Y-%m-%d") if now.hour >= 15
                    else (now - timedelta(days=1)).strftime("%Y-%m-%d"))
        try:
            added = extend_calendar(args.qlib_dir, snapshot_day or safe_day)
            if added:
                print(f"[calendar] appended {len(added)} trading days: "
                      f"{added[0]} .. {added[-1]}", flush=True)
        except Exception as exc:  # noqa: BLE001 - best effort, never block the update
            print(f"[calendar] extend failed (non-fatal): {exc}", flush=True)

    end = args.end
    end_note = ""
    if not args.no_align:
        calendar_days = [str(x) for x in _read_calendar(args.qlib_dir)]
        try:
            end, end_note = resolve_end(
                args.end, calendar_days, snapshot_day=snapshot_day,
                today=datetime.now().strftime("%Y-%m-%d"),
            )
        except ValueError as exc:
            sys.exit(f"[error] {exc}")
    elif not end:
        end = datetime.now().strftime("%Y-%m-%d")

    # -- 3. resume: retry only what is still missing --------------------------
    # Look this up BEFORE fetch_incremental creates this run's own directory,
    # otherwise "the latest run" would be the one we are about to start.
    pending = None
    if args.resume and not args.fresh:
        previous_dir = latest_run_dir(args.raw_dir)
        if previous_dir is None:
            print("[resume] 未找到上一次运行记录，将执行全量抓取", flush=True)
        else:
            previous = read_ledger(previous_dir)
            if not previous:
                print(f"[resume] {previous_dir.name} 没有台账（旧版本运行），"
                      f"将执行全量抓取", flush=True)
            else:
                pending = pending_from(previous, symbols)
                print(f"[resume] {previous_dir.name}: 上次记录 {len(previous)} 只，"
                      f"待补 {len(pending)}/{len(symbols)} 只", flush=True)
                symbols = pending

    if not symbols:
        print(json.dumps({
            "status": "no_change",
            "end": end,
            "message": "所有标的都已是最新，无需更新",
        }, ensure_ascii=False, indent=2), flush=True)
        return

    print(
        f"Incremental update: {len(symbols)} symbols, end={end}, "
        f"source={args.source}, workers={args.workers}"
        + (f" (dropped {dropped_bse} BSE symbols)" if dropped_bse else "")
        + (f"\n  note: {end_note}" if end_note else ""),
        flush=True,
    )
    report = fetch_incremental(
        symbols,
        args.qlib_dir,
        args.raw_dir,
        end,
        retry=args.retry,
        source=args.source,
        workers=args.workers,
        clean=not args.keep_raw,
    )
    report["requested_end"] = args.end
    report["end_note"] = end_note
    report["dropped_bse"] = dropped_bse
    if pending is not None:
        report["resumed_pending"] = len(pending)
    if not args.no_apply and report["ok"] + report["new"] > 0:
        report["apply"] = apply_update(
            report["out_dir"],
            args.qlib_dir,
            backup_dir=args.backup_dir,
            max_workers=args.workers,
        )
        if not args.no_sync:
            from a_share.data.sync_instruments import sync as sync_inst

            report["sync_instruments"] = sync_inst(args.qlib_dir, backup=True)

    if not args.no_apply:
        marker_path = Path(args.qlib_dir).expanduser().resolve() / "_a_share_baseline.json"
        baseline_tag = None
        if marker_path.exists():
            try:
                baseline_tag = json.loads(marker_path.read_text(encoding="utf-8")).get("release_tag")
            except Exception:
                pass
        from a_share.data.data_state import calendar_info

        info = calendar_info(args.qlib_dir)
        # A handful of per-symbol failures must not label the whole run failed:
        # what matters is whether the dataset actually advanced.  ``degraded``
        # records "advanced, but some symbols need a --resume".
        written = report["ok"] + report["new"]
        if written == 0:
            status = "no_change"
        elif report["failed"] == 0:
            status = "ok"
        elif report["failed"] <= max(1, written * 0.01):
            status = "degraded"
        else:
            status = "failed"
        report["state"] = write_state(
            args.qlib_dir,
            {
                "version": 1,
                "mode": "incremental",
                "source": args.source,
                "last_trade_date": info.get("calendar_end"),
                "baseline_tag": baseline_tag,
                "rows": written,
                "ok": report["ok"],
                "failed": report["failed"],
                "delisted_or_suspended": report.get("delisted_or_suspended", 0),
                "status": status,
            },
        )
        report["status"] = status

    write_report(report["out_dir"], report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
