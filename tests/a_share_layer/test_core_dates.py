"""Tests for date/quarter arithmetic and calendar reading."""
from __future__ import annotations

from pathlib import Path

import pytest

from a_share._core import dates


def test_quarter_label_and_parse_roundtrip():
    assert dates.quarter_label("2026-11-27") == "2026Q4"
    assert dates.quarter_label("2026-01-04") == "2026Q1"
    assert dates.parse_quarter("2026Q4") == (2026, 4)
    assert dates.parse_quarter("2026q1") == (2026, 1)


@pytest.mark.parametrize("bad", ["2026X4", "26Q4", "2026Q5", "2026Q0", "", "2026-4"])
def test_parse_quarter_rejects_malformed_labels(bad):
    with pytest.raises(ValueError):
        dates.parse_quarter(bad)


def test_quarter_bounds_handles_leap_and_31_day_months():
    assert dates.quarter_bounds(2024, 1) == ("2024-01-01", "2024-03-31")
    assert dates.quarter_bounds(2026, 2) == ("2026-04-01", "2026-06-30")
    assert dates.quarter_bounds(2026, 3) == ("2026-07-01", "2026-09-30")
    assert dates.quarter_bounds(2026, 4) == ("2026-10-01", "2026-12-31")


def test_quarter_is_current_compares_numerically_not_lexicographically():
    end = "2026-12-01"
    assert dates.quarter_is_current(2026, 4, end) is True
    assert dates.quarter_is_current(2026, 3, end) is False
    # The string "2027Q1" sorts below "2026Q4"; the numeric comparison must
    # still report that 2027Q1 lies after the data end.
    assert dates.quarter_is_current(2027, 1, end) is True
    assert dates.quarter_is_current(2025, 4, end) is False


def test_previous_quarter_wraps_across_the_year():
    assert dates.previous_quarter(2026, 4) == (2026, 3)
    assert dates.previous_quarter(2026, 1) == (2025, 4)


def test_read_calendar_and_data_end(calendar_dataset: Path):
    calendar = dates.read_calendar(calendar_dataset)
    assert calendar[0] == "2026-09-29"
    assert dates.data_end(calendar_dataset) == "2026-12-01"


def test_data_end_reports_missing_dataset_instead_of_guessing(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        dates.data_end(tmp_path / "absent")


def test_read_calendar_rejects_empty_file(tmp_path: Path):
    root = tmp_path / "empty"
    (root / "calendars").mkdir(parents=True)
    (root / "calendars" / "day.txt").write_text("\n\n", encoding="utf-8")
    with pytest.raises(RuntimeError):
        dates.read_calendar(root)


def test_count_days_since(calendar_dataset: Path):
    calendar = dates.read_calendar(calendar_dataset)
    assert dates.count_days_since(calendar, None) == len(calendar)
    assert dates.count_days_since(calendar, "2026-10-08") == 2
    assert dates.count_days_since(calendar, "2026-12-01") == 0


def test_latest_trade_date_prefers_incremental_state(calendar_dataset: Path):
    import json

    assert dates.latest_trade_date(calendar_dataset) == "2026-12-01"
    (calendar_dataset / "data_state.json").write_text(
        json.dumps({"last_trade_date": "2026-12-02"}), encoding="utf-8"
    )
    assert dates.latest_trade_date(calendar_dataset) == "2026-12-02"


def test_latest_trade_date_is_empty_without_dataset(tmp_path: Path):
    assert dates.latest_trade_date(tmp_path / "absent") == ""


def test_read_data_state_tolerates_corrupt_json(calendar_dataset: Path):
    (calendar_dataset / "data_state.json").write_text("{not json", encoding="utf-8")
    assert dates.read_data_state(calendar_dataset) == {}
