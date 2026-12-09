"""Batch snapshot fetcher for single-trading-day qlib increments.

Why this exists
---------------
``fetch_daily_akshare.fetch_one`` issues three HTTP requests per instrument
(``get_tx_start_year`` + raw kline + hfq kline).  For a 5,000-name universe a
daily update therefore needs ~15,000 requests and takes 60-100 minutes.

Tencent's snapshot endpoint ``https://qt.gtimg.cn/q=`` returns up to ~50
instruments in one request (~0.25 s).  For the overwhelmingly common case --
the installed dataset is exactly one trading day behind -- the new bar can be
derived from the snapshot plus the installed anchor with zero error on the
fields that matter most (``close``, ``factor``, ``amount``).

Safety gates (a failure on ANY gate falls back to the per-stock kline path)
---------------------------------------------------------------------------
1. Snapshot timestamp must be the requested trading day.
2. Snapshot ``prev close`` must match the anchor's raw close within 0.15%.
   This simultaneously detects corporate actions, suspensions, and gaps
   larger than one trading day.
3. Anchor must exist in the installed qlib binaries.
4. Snapshot must carry finite, positive close/volume.

Field derivation (verified against 300 real instruments across all boards)
---------------------------------------------------------------------------
- ``factor``      = anchor factor (unchanged when gate 2 passes)
- ``close``       = anchor close * snapshot close / snapshot prev
- ``open/high/low`` = snapshot price * factor
- ``volume``      = snapshot volume / factor  (main/GEM/BSE)
                  = snapshot volume / factor / 100  (STAR 688/689)
- ``amount``      = snapshot amount (10k CNY) * 10  -> qlib thousand CNY
- ``adjclose``    = close * anchor(adjclose/close)
- ``vwap``        = 10 * amount / volume
- ``change``      = close/prev - 1

Usage:
    from a_share.data.fetch_daily_snapshot import fetch_snapshot_quotes, derive_one
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
import requests

OUTPUT_COLUMNS = [
    "date", "symbol", "open", "high", "low", "close", "volume", "amount",
    "factor", "change", "raw_close", "adjclose", "vwap",
]

SNAPSHOT_URL = "https://qt.gtimg.cn/q="
BATCH_SIZE = 50
PREV_TOLERANCE = 0.0015


def _tx_code(symbol: str) -> str:
    code = symbol.strip().upper()
    if "." in code:
        market, num = code.lower().split(".", 1)
        return f"{market}{num}"
    return f"{code[:2].lower()}{code[2:]}"


def _is_star(symbol: str) -> bool:
    return symbol[2:].startswith(("688", "689"))


def _compact(day: str) -> str:
    return str(day).replace("-", "")[:8]


def fetch_snapshot_quotes(
    symbols: list[str],
    retries: int = 3,
    batch_size: int = BATCH_SIZE,
) -> dict[str, dict[str, Any]]:
    """Fetch raw quotes in batches.  Returns qlib-code (SH600519) -> quote dict."""
    out: dict[str, dict[str, Any]] = {}
    codes = [_tx_code(s) for s in symbols]
    # Reuse the process-wide pooled session: a batch sweep across 5k symbols
    # would otherwise burn through the Windows ephemeral port range.
    from a_share.data.fetch_daily_akshare import _get_session

    session = _get_session()
    for start in range(0, len(codes), batch_size):
        chunk = codes[start:start + batch_size]
        url = SNAPSHOT_URL + ",".join(chunk)
        response = None
        for attempt in range(retries):
            try:
                response = session.get(url, timeout=15)
                if response.status_code == 200:
                    break
            except requests.RequestException:
                response = None
            time.sleep(0.6 * (attempt + 1))
        if response is None or response.status_code != 200:
            continue
        text = response.content.decode("gbk", errors="replace")
        for line in text.split(";"):
            if '="' not in line:
                continue
            key = line.split("=", 1)[0].strip().replace("v_", "").upper()
            fields = line.split('"')[1].split("~")
            if len(fields) < 38:
                continue
            try:
                out[key] = {
                    "close": float(fields[3]),
                    "prev": float(fields[4]),
                    "open": float(fields[5]),
                    "volume": float(fields[6]),
                    "timestamp": fields[30][:14],
                    "high": float(fields[33]),
                    "low": float(fields[34]),
                    "amount": float(fields[37]),
                }
            except (ValueError, IndexError):
                continue
    return out


def snapshot_usable(
    quote: dict[str, Any] | None,
    anchor: pd.Series,
    end: str,
) -> tuple[bool, str | None]:
    """All safety gates.  Returns (usable, reason)."""
    if quote is None:
        return False, "no_quote"
    if quote["timestamp"][:8] != _compact(end):
        return False, f"stale_quote:{quote['timestamp'][:8]}"
    raw_close = float(anchor["close"]) / float(anchor["factor"])
    if not np.isfinite(raw_close) or raw_close <= 0:
        return False, "bad_anchor"
    if not np.isfinite(quote["prev"]) or quote["prev"] <= 0:
        return False, "bad_prev"
    diff = abs(quote["prev"] - raw_close) / raw_close
    if diff > PREV_TOLERANCE:
        return False, f"prev_mismatch:{diff * 100:.2f}%"
    if not np.isfinite(quote["close"]) or quote["close"] <= 0:
        return False, "bad_close"
    if not np.isfinite(quote["volume"]) or quote["volume"] <= 0:
        return False, "suspended_or_bad_volume"
    return True, None


def derive_one(
    symbol: str,
    quote: dict[str, Any],
    anchor: pd.Series,
    end: str,
) -> pd.DataFrame | None:
    """Derive one qlib-compatible CSV row from a validated snapshot quote."""
    factor = float(anchor["factor"])
    k = float(anchor["adjclose"]) / float(anchor["close"])
    close = float(anchor["close"]) * quote["close"] / quote["prev"]
    volume = quote["volume"] / factor
    if _is_star(symbol):
        volume /= 100.0
    amount = quote["amount"] * 10.0
    with np.errstate(divide="ignore", invalid="ignore"):
        vwap = 10.0 * amount / volume
    row = {
        "date": end,
        "symbol": symbol.upper(),
        "open": quote["open"] * factor,
        "high": quote["high"] * factor,
        "low": quote["low"] * factor,
        "close": close,
        "volume": volume,
        "amount": amount,
        "factor": factor,
        "change": quote["close"] / quote["prev"] - 1.0,
        "raw_close": quote["close"],
        "adjclose": close * k,
        "vwap": vwap,
    }
    frame = pd.DataFrame([row])[OUTPUT_COLUMNS]
    if not np.isfinite(frame[OUTPUT_COLUMNS[2:]].to_numpy(dtype=float)).all():
        return None
    return frame
