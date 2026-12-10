"""
A-share trading calendar helper.

Uses akshare as primary source with a version-compat shim (the function was renamed
from ``tool_trade_date_hist_sina`` to ``calendar_trade_date_hist_sina`` in akshare
1.20.45), and falls back to baostock when akshare is unavailable or blocked.
"""

from __future__ import annotations

import time

import pandas as pd


def get_calendar_from_akshare() -> list[pd.Timestamp]:
    """Fetch A-share trading calendar via akshare (Sina source)."""
    import akshare as ak

    # Compat: renamed in akshare >= 1.20.45
    fn = getattr(ak, "calendar_trade_date_hist_sina", None) or getattr(
        ak, "tool_trade_date_hist_sina", None
    )
    if fn is None:
        raise RuntimeError("akshare has no trade-date-hist function available")
    df = fn()
    dates = pd.to_datetime(df["trade_date"])
    return sorted(dates.tolist())


def get_calendar_from_baostock(start: str = "2000-01-01", end: str | None = None) -> list[pd.Timestamp]:
    """Fallback: fetch trading calendar via baostock query_trade_dates."""
    import baostock as bs

    end = end or time.strftime("%Y-%m-%d")
    result = bs.login()
    if result.error_code != "0":
        raise RuntimeError(f"baostock login failed: {result.error_msg}")
    rs = bs.query_trade_dates(start_date=start, end_date=end)
    if rs.error_code != "0":
        bs.logout()
        raise RuntimeError(f"query_trade_dates failed: {rs.error_msg}")
    rows = []
    while rs.next():
        rows.append(rs.get_row_data())
    bs.logout()
    df = pd.DataFrame(rows, columns=rs.fields)
    trading = df[df["is_trading_day"] == "1"]["calendar_date"]
    return sorted(pd.to_datetime(trading).tolist())


def get_calendar(start: str | None = None, end: str | None = None) -> list[pd.Timestamp]:
    """Return trading calendar, trying akshare first then baostock.

    Optionally filter to [start, end].
    """
    dates: list[pd.Timestamp] | None = None
    try:
        dates = get_calendar_from_akshare()
    except Exception as exc:  # noqa: BLE001
        print(f"[calendar] akshare failed ({type(exc).__name__}), falling back to baostock")
    if not dates:
        dates = get_calendar_from_baostock()

    if start:
        dates = [d for d in dates if d >= pd.Timestamp(start)]
    if end:
        dates = [d for d in dates if d <= pd.Timestamp(end)]
    return dates


if __name__ == "__main__":
    cal = get_calendar(start="2024-01-01", end="2024-12-31")
    print(f"calendar rows: {len(cal)}")
    print("first:", cal[0].date() if cal else None, "last:", cal[-1].date() if cal else None)
