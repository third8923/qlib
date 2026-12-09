"""
A-share daily data fetcher for qlib.

Fetches raw A-share daily bars via baostock (primary source, no token required)
and normalizes them into the qlib CSV field convention:

    date,symbol,open,high,low,close,volume,amount,factor,change,preclose

Design notes (aligned with qlib's YahooNormalize1d semantics):
- baostock provides three adjustment modes: 1=back-adjusted, 2=forward-adjusted, 3=raw.
  We use back-adjusted (adjustflag=1) prices as the base OHLC, and derive
  ``factor = adj_close / raw_close`` so qlib can reconstruct real share amounts.
- ``change`` uses baostock's ``pctChg`` (percentage) divided by 100.  This field is
  identical across all adjustment modes and correctly reflects the true daily move,
  which is exactly what qlib's limit-up/limit-down detection needs.
- ``preclose`` is the RAW previous close (baostock returns it unadjusted).  It is
  kept as an extra field for per-board limit expressions.
- Suspended days (tradestatus != 1 or volume <= 0) are blanked to NaN so qlib
  treats them as non-tradable, matching YahooNormalize1d behavior.

Usage:
    python -m a_share.data.fetch_daily --start 2010-01-01 --end 2024-12-31 \\
        --out ./raw_csv --limit 20            # small smoke run
    python -m a_share.data.fetch_daily --start 2005-01-01 --end 2024-12-31 \\
        --out ./raw_csv --universe csi300      # full CSI300
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import baostock as bs
except ImportError as exc:  # pragma: no cover
    raise SystemExit("baostock is required: pip install baostock") from exc

# Fields we request from baostock in one query.
BS_FIELDS = (
    "date,code,open,high,low,close,preclose,volume,amount,"
    "adjustflag,turn,tradestatus,pctChg,peTTM,pbMRQ,isST"
)

# qlib expects these columns; extra fields are allowed and dumped by dump_bin.py.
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
    "preclose",
    "limit_up_pct",
    "limit_dn_pct",
]

# A-share daily price-limit rules by board (as of 2024).
#   主板 (60/00): 10%, ST: 5%
#   创业板 (30) / 科创板 (688): 20%, ST: 20%
#   北交所 (8/4): 30%
#   Note: new listings have no limit on their first day; that nuance is handled
#   by the config-side limit expression if needed.
def board_limits(symbol: str, is_st: bool = False, is_new: bool = False) -> tuple[float, float]:
    """Return (up_limit, down_limit) as positive fractions for a symbol."""
    num = symbol.split(".")[-1] if "." in symbol else symbol
    num = num.lstrip("SHszbj") if not num.isdigit() else num
    # Normalize to digits only
    digits = "".join(ch for ch in num if ch.isdigit())
    if is_new:
        return 0.99, 0.99  # effectively unlimited on first day
    if digits.startswith(("30", "688")):
        return 0.20, 0.20  # ChiNext / STAR, ST stays 20%
    if digits.startswith(("8", "4", "92")):
        return 0.30, 0.30  # Beijing Stock Exchange
    if is_st:
        return 0.05, 0.05  # mainboard ST
    return 0.10, 0.10  # mainboard


def _add_limit_fields(out: pd.DataFrame, adj: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Attach per-day limit-up/down percentages using board + ST status."""
    out = out.copy()
    is_st_series = adj["isST"].astype(str).eq("1") if "isST" in adj.columns else pd.Series(False, index=adj.index)
    # First trading day has no price limit.
    first_idx = out["date"].idxmin() if not out.empty else None
    ups, dns = [], []
    for pos, (idx, row) in enumerate(out.iterrows()):
        is_st = bool(is_st_series.get(idx, False))
        is_new = bool(first_idx is not None and idx == first_idx)
        up, dn = board_limits(symbol, is_st=is_st, is_new=is_new)
        ups.append(up)
        dns.append(dn)
    out["limit_up_pct"] = ups
    out["limit_dn_pct"] = dns
    return out


# --------------------------------------------------------------------------- #
# Code conventions
# --------------------------------------------------------------------------- #
def to_qlib_code(baostock_code: str) -> str:
    """Convert baostock code ``sh.600519`` to qlib code ``SH600519``."""
    market, num = baostock_code.lower().split(".")
    return f"{market.upper()}{num}"


def _bs_login() -> None:
    result = bs.login()
    if result.error_code != "0":
        raise RuntimeError(f"baostock login failed: {result.error_msg}")


def get_all_symbols(day: str | None = None) -> list[str]:
    """Return all A-share symbols (baostock format, e.g. 'sh.600519')."""
    _bs_login()
    day = day or time.strftime("%Y-%m-%d")
    rs = bs.query_all_stock(day=day)
    if rs.error_code != "0":
        bs.logout()
        raise RuntimeError(f"query_all_stock failed: {rs.error_msg}")
    codes: list[str] = []
    while rs.next():
        row = rs.get_row_data()
        # baostock includes indices (sh.000001) and funds; keep only A-share stocks.
        code = row[0]
        num = code.split(".")[-1]
        if code.startswith(("sh.", "sz.", "bj.")) and (
            num.startswith(("60", "68", "00", "30", "8", "4"))
        ):
            codes.append(code)
    bs.logout()
    return sorted(set(codes))


def get_index_symbols(index: str = "csi300") -> list[str]:
    """Get constituent symbols via baostock's index membership query.

    Parameters
    ----------
    index : {'csi300', 'csi500', 'sse50'}
    """
    _bs_login()
    query_map = {
        "csi300": bs.query_hs300_stocks,
        "csi500": bs.query_zz500_stocks,
        "sse50": bs.query_sz50_stocks,
    }
    if index not in query_map:
        bs.logout()
        raise ValueError(f"Unsupported index {index!r}; choose from {list(query_map)}")
    rs = query_map[index]()
    if rs.error_code != "0":
        bs.logout()
        raise RuntimeError(f"query_{index} failed: {rs.error_msg}")
    codes: list[str] = []
    while rs.next():
        row = rs.get_row_data()
        # fields: updateDate, code, code_name
        code = row[1] if len(row) >= 2 else row[0]
        if code.startswith(("sh.", "sz.", "bj.")):
            codes.append(code)
        else:
            num = code.zfill(6)
            prefix = "sh." if num.startswith(("6", "5")) else "sz."
            codes.append(prefix + num)
    bs.logout()
    return sorted(set(codes))


# --------------------------------------------------------------------------- #
# Per-symbol fetch + normalize
# --------------------------------------------------------------------------- #
def fetch_one(symbol: str, start: str, end: str) -> pd.DataFrame | None:
    """Fetch and normalize one symbol into qlib CSV convention.

    NOTE: caller must have an active baostock login in THIS process.  baostock
    uses a process-global session; logging in/out per symbol breaks concurrent
    workers, so the batch driver logs in once per worker process.
    """
    # Pull two adjustment modes in one session:
    #   adjustflag=1 -> back-adjusted OHLC (base for qlib prices)
    #   adjustflag=3 -> raw close (to derive factor)
    def _query(flag: str) -> pd.DataFrame:
        rs = bs.query_history_k_data_plus(
            symbol,
            BS_FIELDS,
            start_date=start,
            end_date=end,
            frequency="d",
            adjustflag=flag,
        )
        if rs.error_code != "0":
            raise RuntimeError(f"{symbol} query(flag={flag}) failed: {rs.error_msg}")
        rows = []
        while rs.next():
            rows.append(rs.get_row_data())
        return pd.DataFrame(rows, columns=rs.fields)

    adj = _query("1")
    raw = _query("3")

    if adj.empty or raw.empty:
        return None

    for df in (adj, raw):
        df["date"] = pd.to_datetime(df["date"])
        for col in ("open", "high", "low", "close", "preclose", "volume", "amount", "pctChg"):
            df[col] = pd.to_numeric(df[col], errors="coerce")

    adj = adj.sort_values("date").reset_index(drop=True)
    raw = raw.sort_values("date").reset_index(drop=True)

    # factor = back-adjusted close / raw close.  Forward-fill guards against
    # occasional missing raw closes on suspension days.
    raw_close = raw.set_index("date")["close"].reindex(adj["date"]).values
    factor = (adj["close"].values / raw_close)
    factor = pd.Series(factor, index=adj.index).ffill().bfill().values

    # Map baostock code "sh.600519" -> qlib code "SH600519".  instrument codes
    # must match benchmark configs (SH600519, SZ000001) and dump_bin derives the
    # features directory name from the CSV file name.
    qlib_code = to_qlib_code(symbol)

    out = pd.DataFrame(
        {
            "date": adj["date"],
            "symbol": qlib_code,
            "open": adj["open"].values,
            "high": adj["high"].values,
            "low": adj["low"].values,
            "close": adj["close"].values,
            "volume": adj["volume"].values / factor,  # qlib divides volume by factor
            "amount": adj["amount"].values,
            "factor": factor,
            "change": adj["pctChg"].values / 100.0,
            "preclose": raw["preclose"].values,
        }
    )

    # Suspended / invalid days -> NaN so qlib marks them non-tradable.
    suspended = (adj["tradestatus"].astype(str) != "1") | (adj["volume"] <= 0) | (adj["close"].isna())
    out.loc[suspended, ["open", "high", "low", "close", "volume", "factor", "change"]] = np.nan

    # qlib normalizes all prices so the first valid close == 1.  In YahooNormalize1d
    # the ``factor`` column is ALSO divided by this first close (it is not in the
    # skip list), so we mirror that exactly.  Exchange uses $factor for 100-share
    # lot rounding; leaving it un-normalized would inflate share counts by the
    # first-day price (e.g. ~11743x for Moutai).
    first_valid = out["close"].first_valid_index()
    if first_valid is not None:
        base = float(out.loc[first_valid, "close"])
        if base > 0:
            for col in ("open", "high", "low", "close", "factor"):
                out[col] = out[col] / base
            # Yahoo: volume = volume * first_close after dividing by raw factor
            out["volume"] = out["volume"] * base

    out = _add_limit_fields(out, adj, symbol)

    out = out[OUTPUT_COLUMNS]
    out = out.dropna(subset=["close"])
    if out.empty:
        return None
    return out


# --------------------------------------------------------------------------- #
# Batch driver
# --------------------------------------------------------------------------- #
def fetch_all(
    symbols: list[str],
    start: str,
    end: str,
    out_dir: str | Path,
    workers: int = 1,
    retry: int = 2,
) -> dict:
    """Fetch all symbols and write one CSV per symbol into ``out_dir``.

    baostock maintains a single server-side session per IP.  Multiple processes
    logging in/out concurrently invalidate each other (``用户未登录``), so all
    queries are serialized over ONE login.  ``workers`` is accepted for CLI
    compatibility but ignored; full-market downloads are I/O bound on baostock's
    own servers and parallel sessions are not supported by the API.
    """
    out_dir = Path(out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    ok, failed, empty = 0, [], []
    t0 = time.time()

    _bs_login()
    try:
        total = len(symbols)
        for i, symbol in enumerate(symbols, 1):
            df, err = None, None
            for attempt in range(retry + 1):
                try:
                    df = fetch_one(symbol, start, end)
                    err = None
                    break
                except Exception as exc:  # noqa: BLE001
                    err = f"{type(exc).__name__}: {exc}"
                    # Session may have dropped; re-login before retrying.
                    if attempt < retry:
                        try:
                            bs.logout()
                        except Exception:  # noqa: BLE001
                            pass
                        _bs_login()
            if err:
                failed.append((symbol, err))
            elif df is None or df.empty:
                empty.append(symbol)
            else:
                # File name maps to qlib instrument code via dump_bin.py's
                # fname_to_code (lower-cased stem). SH600519.csv -> SH600519.
                df.to_csv(out_dir / f"{to_qlib_code(symbol)}.csv", index=False)
                ok += 1
            if i % 100 == 0 or i == total:
                print(
                    f"[{i}/{total}] ok={ok} empty={len(empty)} failed={len(failed)} "
                    f"elapsed={time.time() - t0:.0f}s",
                    flush=True,
                )
    finally:
        try:
            bs.logout()
        except Exception:  # noqa: BLE001
            pass

    report = {
        "total": len(symbols),
        "ok": ok,
        "empty": len(empty),
        "failed": len(failed),
        "failed_detail": failed[:20],
        "elapsed_sec": round(time.time() - t0, 1),
        "out_dir": str(out_dir),
    }
    import json

    (out_dir / "_fetch_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch A-share daily data via baostock")
    parser.add_argument("--start", default="2005-01-01")
    parser.add_argument("--end", default=None, help="default: today")
    parser.add_argument("--out", default="~/.qlib/a_share_raw")
    parser.add_argument("--universe", default="all", choices=["all", "csi300", "csi500", "sse50"])
    parser.add_argument("--symbols", default=None, help="comma separated symbols, overrides --universe")
    parser.add_argument("--limit", type=int, default=None, help="limit number of symbols (smoke test)")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    end = args.end or time.strftime("%Y-%m-%d")
    if args.symbols:
        symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    elif args.universe == "all":
        symbols = get_all_symbols(end)
    else:
        symbols = get_index_symbols(args.universe)
    if args.limit:
        symbols = symbols[: args.limit]

    print(f"Fetching {len(symbols)} symbols [{args.start} -> {end}] into {args.out}", flush=True)
    report = fetch_all(symbols, args.start, end, args.out, workers=args.workers)
    print("\nFetch report:", flush=True)
    for key, value in report.items():
        print(f"  {key}: {value}", flush=True)


if __name__ == "__main__":
    main()
