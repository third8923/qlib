"""AKShare (Tencent source) daily A-share fetcher for qlib incremental updates.

Why Tencent instead of Eastmoney
---------------------------------
``ak.stock_zh_a_hist_em`` is fast but Eastmoney's push2 server enforces a
per-IP rate limit that is easily triggered by a full-market sweep.  The
Tencent endpoint behind ``ak.stock_zh_a_hist_tx`` is stable for sequential
and moderately concurrent requests and exposes both raw and back-adjusted
prices, which is enough to derive the same qlib fields as ``fetch_daily.py``.

The returned columns intentionally match the installed community baseline:

    date, symbol, open, high, low, close, volume, amount,
    factor, change, adjclose, vwap

Semantics follow ``fetch_daily.py`` and qlib's YahooNormalize1d:
- prices come from back-adjusted (hfq) closes;
- ``factor = hfq_close / raw_close``;
- prices/factor are normalized by the first valid hfq close;
- volume is scaled by that same base;
- ``adjclose = close * first_valid_raw_close`` (the baseline keeps a constant
  adjclose/close ratio per instrument);
- ``vwap = 10 * amount / volume`` because the baseline stores amount in
  thousands of CNY and volume in lots * first close;
- ``change`` is computed from raw closes (unitless, never anchor-scaled).

Usage:
    from a_share.data.fetch_daily_akshare import fetch_one
    df = fetch_one("SH600519", "2026-11-20", "2026-11-30")
"""

from __future__ import annotations

import threading
import time

import numpy as np
import pandas as pd

try:
    import akshare as ak
except ImportError as exc:  # pragma: no cover
    raise SystemExit("akshare is required: pip install akshare") from exc

# ---------------------------------------------------------------------------
# HTTP connection reuse
# ---------------------------------------------------------------------------
# ``requests`` opens a fresh TCP connection per call and akshare makes two calls
# per instrument.  On Windows the ephemeral port range is only 1000 ports wide
# (``netsh int ipv4 show dynamicport tcp`` reports 30000..30999), and every
# closed connection holds its port in TIME_WAIT for two minutes.  A full-market
# sweep therefore issues >11,000 connections against a 1,000-port budget: the
# ports run out, ``connect`` fails with WinError 10048 ("Only one usage of each
# socket address"), and the run degenerates into blocking retries -- which is
# the real reason a daily update took 50+ minutes with ~40% failures.
#
# Routing every request through one shared, pooled session keeps connections
# alive between instruments.  Measured on this machine: 40 instruments dropped
# from 5.1 s (new connection each time) to 1.6 s, i.e. ~3.7 minutes for the full
# market instead of ~86.
_HTTP_POOL_SIZE = 16
_session_lock = threading.Lock()
_shared_session = None


def _get_session():
    """Return the process-wide pooled ``requests.Session`` (created once)."""
    global _shared_session
    if _shared_session is not None:
        return _shared_session
    with _session_lock:
        if _shared_session is None:
            import requests
            from requests.adapters import HTTPAdapter

            session = requests.Session()
            adapter = HTTPAdapter(
                pool_connections=4,
                pool_maxsize=_HTTP_POOL_SIZE,
                max_retries=0,  # retries are handled explicitly by _hist_once
                pool_block=False,
            )
            session.mount("https://", adapter)
            session.mount("http://", adapter)
            _shared_session = session
    return _shared_session


def install_connection_reuse() -> None:
    """Route ``requests.Session.get`` through one shared keep-alive session.

    akshare builds its own ``requests.Session`` per call deep inside
    ``akshare.utils.http``, so the only reliable seam is the bound ``get``
    method.  Calls that already target the shared session pass through
    untouched.  Idempotent, which matters because several entry points call it.
    """
    import requests

    shared = _get_session()
    original = requests.sessions.Session.get
    if getattr(original, "_a_share_shared_session", False):
        return

    def _shared_get(self, url, **kwargs):
        if self is shared:
            return original(self, url, **kwargs)
        return shared.get(url, **kwargs)

    _shared_get._a_share_shared_session = True  # type: ignore[attr-defined]
    requests.sessions.Session.get = _shared_get


def reset_connection_pool() -> None:
    """Drop the shared session so a later run starts with clean sockets."""
    global _shared_session
    with _session_lock:
        if _shared_session is not None:
            try:
                _shared_session.close()
            except Exception:  # noqa: BLE001
                pass
            _shared_session = None

OUTPUT_COLUMNS = [
    "date",
    "symbol",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "amount",
    "factor",
    "change",
    "raw_close",
    "adjclose",
    "vwap",
]

_NUMERIC = ["open", "high", "low", "close", "volume", "turnover", "amount"]


def to_tencent_code(qlib_code: str) -> str:
    """SH600519 -> sh600519; 'sh.600519' also accepted."""
    code = qlib_code.strip()
    if "." in code:
        market, num = code.lower().split(".", 1)
        return f"{market}{num}"
    code = code.upper()
    if code[:2] in {"SH", "SZ", "BJ"}:
        return f"{code[:2].lower()}{code[2:]}"
    raise ValueError(f"unsupported qlib code: {qlib_code!r}")


def _compact_date(value: str) -> str:
    return str(value).replace("-", "").replace("/", "")[:8]


def _hist(symbol: str, start: str, end: str, adjust: str, retries: int = 4) -> pd.DataFrame:
    tx = to_tencent_code(symbol)
    last_exc: Exception | None = None
    # Every request must go through the shared session or a full-market run
    # exhausts the Windows ephemeral port range (see install_connection_reuse).
    install_connection_reuse()
    # akshare's stock_zh_a_hist_tx calls get_tx_start_year() (one HTTP request)
    # on every invocation to clamp the start year.  For an incremental update
    # we already know the exact start date, so patch that helper to a constant
    # and skip the wasted round-trip.  Patch the module akshare actually uses.
    import akshare.stock.quote.stock_hist_tx as _txmod

    original_start_year = _txmod.get_tx_start_year
    original_tqdm = _txmod.get_tqdm
    # The function is imported into stock_hist_tx's own namespace, so patch
    # that module's reference (patching index_stock_zh would have no effect).
    _txmod.get_tx_start_year = lambda symbol: "2000-01-01"
    _txmod.get_tqdm = lambda enable=True: (lambda it, *a, **k: it)
    try:
        df = _hist_once(tx, start, end, adjust, retries)
    finally:
        _txmod.get_tx_start_year = original_start_year
        _txmod.get_tqdm = original_tqdm
    return df


def _hist_once(symbol: str, start: str, end: str, adjust: str, retries: int) -> pd.DataFrame:
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            df = ak.stock_zh_a_hist_tx(
                symbol=symbol,
                start_date=_compact_date(start),
                end_date=_compact_date(end),
                adjust=adjust,
            )
            if df is None or df.empty:
                return pd.DataFrame()
            df = df.copy()
            df["date"] = pd.to_datetime(df["date"])
            for col in _NUMERIC:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors="coerce")
            return df.sort_values("date").reset_index(drop=True)
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt < retries - 1:
                time.sleep(0.8 * (attempt + 1))
    raise RuntimeError(f"akshare tx {symbol} adjust={adjust!r} failed: {last_exc}")


def _build_output(raw: pd.DataFrame, hfq: pd.DataFrame, symbol: str) -> pd.DataFrame | None:
    if raw.empty or hfq.empty:
        return None
    merged = raw[["date", "close", "volume", "amount"]].merge(
        hfq[["date", "open", "high", "low", "close"]],
        on="date",
        how="inner",
        suffixes=("_raw", "_hfq"),
    )
    if merged.empty:
        return None
    merged = merged.sort_values("date").reset_index(drop=True)
    raw_close = merged["close_raw"]
    hfq_close = merged["close_hfq"]
    factor = hfq_close / raw_close.replace(0, np.nan)
    valid = np.isfinite(raw_close) & np.isfinite(hfq_close) & np.isfinite(factor) & (factor > 0)
    valid &= np.isfinite(merged["volume"]) & (merged["volume"] > 0)
    merged = merged.loc[valid].reset_index(drop=True)
    if merged.empty:
        return None

    raw_close = merged["close_raw"]
    hfq_close = merged["close_hfq"]
    factor = (hfq_close / raw_close).values
    base = float(hfq_close.iloc[0])
    first_raw = float(raw_close.iloc[0])
    if not np.isfinite(base) or base <= 0 or not np.isfinite(first_raw) or first_raw <= 0:
        return None

    out = pd.DataFrame(
        {
            "date": merged["date"],
            "symbol": symbol.upper(),
            "open": merged["open"].values / base,
            "high": merged["high"].values / base,
            "low": merged["low"].values / base,
            "close": hfq_close.values / base,
            "volume": (merged["volume"].values / factor) * base,
            "amount": merged["amount"].values,
            "factor": factor / base,
            "change": raw_close.pct_change().fillna(0.0).values,
            "raw_close": raw_close.values,
        }
    )
    out["adjclose"] = out["close"] * first_raw
    with np.errstate(divide="ignore", invalid="ignore"):
        out["vwap"] = 10.0 * out["amount"] / out["volume"].replace(0, np.nan)
    out = out[OUTPUT_COLUMNS].dropna(subset=["close", "factor"])
    return out if not out.empty else None


def fetch_one(symbol: str, start: str, end: str) -> pd.DataFrame | None:
    """Fetch and normalize one instrument.  Safe to call from worker threads."""
    raw = _hist(symbol, start, end, "")
    hfq = _hist(symbol, start, end, "hfq")
    return _build_output(raw, hfq, symbol)
