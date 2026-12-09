"""Trading-calendar and quarter arithmetic.

``a_share.walk_forward``, ``a_share.auto_retrain``, ``a_share.refresh_signals``
and ``workbench.api.data`` each parsed ``calendars/day.txt`` (or the incremental
``data_state.json``) themselves, and two of them disagreed about how to compare
calendar quarters (string comparison breaks across year boundaries).  The
canonical implementations live here.
"""
from __future__ import annotations

import calendar as _calendar
import json
from datetime import datetime
from pathlib import Path

from a_share._core import paths

CALENDAR_RELPATH = Path("calendars") / "day.txt"
DATA_STATE_NAME = "data_state.json"


def read_calendar(provider_uri: str | Path | None = None) -> list[str]:
    """All traded days in the installed dataset, ascending.

    Raises ``FileNotFoundError`` when the dataset has no daily calendar: callers
    depend on that to report "dataset not installed" rather than silently
    building folds over an empty range.
    """
    provider = paths.provider_uri(provider_uri)
    cal_path = provider / CALENDAR_RELPATH
    if not cal_path.exists():
        raise FileNotFoundError(f"trading calendar not found: {cal_path}")
    lines = [x.strip() for x in cal_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    if not lines:
        raise RuntimeError(f"empty trading calendar: {cal_path}")
    return lines


def data_end(provider_uri: str | Path | None = None) -> str:
    """Last trading day actually present in the dataset (``YYYY-MM-DD``).

    Reading the calendar instead of hardcoding a date keeps rolling folds and
    the retraining scheduler in sync with dataset updates.
    """
    return read_calendar(provider_uri)[-1]


def read_data_state(provider_uri: str | Path | None = None) -> dict:
    """The incremental-update marker written next to the dataset, if any."""
    path = paths.provider_uri(provider_uri) / DATA_STATE_NAME
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def latest_trade_date(provider_uri: str | Path | None = None) -> str:
    """Newest known trade date: the incremental marker wins, then the calendar."""
    state = read_data_state(provider_uri)
    marker = str(state.get("last_trade_date") or "")
    if marker:
        return marker
    try:
        return data_end(provider_uri)
    except (FileNotFoundError, RuntimeError):
        return ""


def count_days_since(calendar: list[str], since: str | None) -> int:
    """How many calendar days are strictly newer than ``since``."""
    if not since:
        return len(calendar)
    return sum(1 for day in calendar if day > since)


# ---- quarter helpers ------------------------------------------------------
def quarter_of(date_str: str) -> int:
    return (int(date_str[5:7]) - 1) // 3 + 1


def quarter_label(date_str: str) -> str:
    """``2026-11-27`` -> ``2026Q4``."""
    return f"{date_str[:4]}Q{quarter_of(date_str)}"


def parse_quarter(label: str) -> tuple[int, int]:
    """``2026Q4`` -> ``(2026, 4)``; raises ``ValueError`` on bad input."""
    text = label.strip().upper()
    if len(text) != 6 or text[4] != "Q" or not text[:4].isdigit() or text[5] not in "1234":
        raise ValueError(f"invalid quarter label: {label!r}; expected e.g. 2026Q4")
    return int(text[:4]), int(text[5])


def quarter_bounds(year: int, quarter: int) -> tuple[str, str]:
    """First and last calendar day of a quarter."""
    start_month = 3 * (quarter - 1) + 1
    end_month = start_month + 2
    last_day = _calendar.monthrange(year, end_month)[1]
    return (f"{year}-{start_month:02d}-01", f"{year}-{end_month:02d}-{last_day:02d}")


def previous_quarter(year: int, quarter: int) -> tuple[int, int]:
    return (year - 1, 4) if quarter == 1 else (year, quarter - 1)


def quarter_is_current(target_year: int, target_quarter: int, end_date: str) -> bool:
    """True when ``target`` is the quarter that ``end_date`` falls in or later.

    Compared as ``(year, quarter)`` tuples on purpose: lexicographic comparison
    of labels breaks across year boundaries (``"2027Q1" > "2026Q4"`` is true by
    string but false numerically only because of the digit ordering; the tuple
    form is unambiguous and is what every caller needs).
    """
    return (target_year, target_quarter) >= (int(end_date[:4]), quarter_of(end_date))


def now_stamp(fmt: str = "%Y-%m-%d %H:%M:%S") -> str:
    return datetime.now().strftime(fmt)
