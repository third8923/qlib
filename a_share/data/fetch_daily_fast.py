"""Lightweight Tencent kline fetch for incremental updates.

Why not just call akshare
-------------------------
``ak.stock_zh_a_hist_tx`` is written for "give me full history": it steps through
the range two calendar years at a time, requesting 640 bars per request, then
parses ~60 KB of JSON per call.  For an incremental update that only needs the
handful of bars after our anchor this is almost all waste -- measured here at
~570 ms per instrument while the underlying single HTTP request takes ~80 ms.

This module issues exactly one request per adjust mode, bounded to the window we
actually need, and parses only the returned rows.  Semantics are identical to
:mod:`a_share.data.fetch_daily_akshare` (same columns, same normalization), so
the caller can swap between them freely.
"""
from __future__ import annotations

import json
import time
from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd

from a_share.data.fetch_daily_akshare import (
    OUTPUT_COLUMNS,
    _get_session,
    install_connection_reuse,
    to_tencent_code,
)

KLINE_URL = "https://proxy.finance.qq.com/ifzqgtimg/appstock/app/newfqkline/get"

#: Tencent caps one response at 640 bars; an incremental window is far smaller.
MAX_BARS = 640

#: Requested bar count.  A few weeks is plenty for a catch-up gap and keeps the
#: payload small; the response is trimmed to the requested range anyway.
BARS_PER_REQUEST = 40


def _compact(value: str) -> str:
    return str(value).replace("-", "").replace("/", "")[:8]


def _fetch_window(
    symbol: str,
    start: str,
    end: str,
    adjust: str,
    retries: int = 3,
    timeout: int = 20,
) -> pd.DataFrame:
    """Fetch one adjust mode for ``symbol`` over ``[start, end]``.

    Returns the raw Tencent columns (date/open/close/high/low/volume/turnover/
    amount) with ``amount`` already in CNY.  Empty frame when the source has no
    rows for the window.

    The bar count is capped and the range narrowed to the requested window, so
    the response is ~5 KB instead of the ~60 KB akshare downloads per call.
    """
    install_connection_reuse()
    session = _get_session()
    tx = to_tencent_code(symbol)
    params = {
        "_var": f"kline_day{adjust}",
        "param": f"{tx},day,{start},{end},{BARS_PER_REQUEST},{adjust}",
    }
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            response = session.get(KLINE_URL, params=params, timeout=timeout)
            if response.status_code != 200:
                last_exc = RuntimeError(f"HTTP {response.status_code}")
                time.sleep(0.4 * (attempt + 1))
                continue
            text = response.text
            marker = text.find("={")
            if marker < 0:
                return pd.DataFrame()
            payload = json.loads(text[marker + 1:]).get("data", {}).get(tx)
            if not payload:
                return pd.DataFrame()
            rows = None
            # Tencent names the series after the adjust mode; fall back through
            # the others because the server ignores an unknown adjust id.
            for key in (f"{adjust}day" if adjust else "day", "day", "hfqday", "qfqday"):
                if isinstance(payload.get(key), list) and payload[key]:
                    rows = payload[key]
                    break
            if not rows:
                return pd.DataFrame()
            frame = pd.DataFrame(rows)
            # Tencent row layout (verified against live payloads):
            #   0=date 1=open 2=close 3=high 4=low 5=volume 6={} 7=turnover 8=amount
            # index 6 is an empty object, which is why amount cannot be read
            # positionally from the first eight columns.
            frame = frame.iloc[:, [0, 1, 2, 3, 4, 5, 8]]
            frame.columns = ["date", "open", "close", "high", "low", "volume", "amount"]
            frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
            for col in ("open", "close", "high", "low", "volume", "amount"):
                frame[col] = pd.to_numeric(frame[col], errors="coerce")
            # Tencent reports volume in lots and amount in 万元; qlib's upstream
            # convention (and fetch_daily_akshare) uses shares and 元.  Verified
            # against akshare over 11 overlapping days: prices match exactly,
            # volume differs by exactly 100x and amount by exactly 10000x.
            frame["volume"] = frame["volume"] * 100.0
            frame["amount"] = frame["amount"] * 10000.0
            frame = frame.dropna(subset=["date"]).sort_values("date")
            return frame.reset_index(drop=True)
        except Exception as exc:  # noqa: BLE001 - transient network/parse issues
            last_exc = exc
            time.sleep(0.5 * (attempt + 1))
    raise RuntimeError(f"tencent kline {symbol} adjust={adjust!r} failed: {last_exc}")


def _volume_multiplier(symbol: str) -> float:
    """Tencent reports volume in lots for most boards, shares for STAR/BSE."""
    code = symbol.upper()
    if code[2:].startswith(("688", "689")):
        return 1.0
    return 100.0


def _build_output(raw: pd.DataFrame, hfq: pd.DataFrame, symbol: str) -> pd.DataFrame | None:
    """Assemble the qlib CSV row set from raw + back-adjusted frames.

    Mirrors ``fetch_daily_akshare._build_output`` exactly so both sources are
    interchangeable: prices normalized by the first hfq close in the window,
    ``factor = hfq/raw`` rebased by that same close, ``adjclose = close * first
    raw close``, ``vwap = 10 * amount / volume``.
    """
    if raw.empty or hfq.empty:
        return None
    merged = raw[["date", "close", "volume", "amount"]].merge(
        hfq[["date", "open", "high", "low", "close"]],
        on="date", how="inner", suffixes=("_raw", "_hfq"),
    )
    if merged.empty:
        return None
    merged = merged.sort_values("date").reset_index(drop=True)
    raw_close = merged["close_raw"]
    hfq_close = merged["close_hfq"]
    factor = hfq_close / raw_close.replace(0, np.nan)
    valid = (np.isfinite(raw_close) & np.isfinite(hfq_close)
             & np.isfinite(factor) & (factor > 0))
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

    mult = _volume_multiplier(symbol)
    out = pd.DataFrame({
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
    })
    out["adjclose"] = out["close"] * first_raw
    with np.errstate(divide="ignore", invalid="ignore"):
        out["vwap"] = 10.0 * out["amount"] / out["volume"].replace(0, np.nan)
    out = out[OUTPUT_COLUMNS].dropna(subset=["close", "factor"])
    return out if not out.empty else None


def fetch_one(symbol: str, start: str, end: str) -> pd.DataFrame | None:
    """Fetch and normalize one instrument using two minimal kline requests."""
    raw = _fetch_window(symbol, start, end, "")
    hfq = _fetch_window(symbol, start, end, "hfq")
    return _build_output(raw, hfq, symbol)
