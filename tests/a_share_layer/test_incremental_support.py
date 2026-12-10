"""Tests for incremental-update reliability helpers.

These pin the three fixes that turned a 50-minute, 40%-failure update into a
couple of minutes with no failures:

* ``resolve_end`` never targets a non-trading day (the original code used
  *today*, which is usually a weekend and makes every symbol fall back to the
  expensive per-stock path);
* ``supports_board`` keeps unsupported boards out of the universe;
* ``RunLedger`` / ``pending_from`` make a failed or interrupted run resumable.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from a_share.data import incremental_support as sup


# ---------------------------------------------------------------------------
# end-date alignment
# ---------------------------------------------------------------------------
CAL = ["2026-11-26", "2026-11-27", "2026-11-30", "2026-12-01",
       "2026-12-02", "2026-12-03", "2026-12-04"]


def test_explicit_trading_day_is_honoured():
    end, note = sup.resolve_end("2026-12-04", CAL)
    assert end == "2026-12-04"
    assert note == ""


def test_weekend_request_is_rolled_back_to_the_last_trading_day():
    end, note = sup.resolve_end("2026-12-06", CAL)  # a Sunday
    assert end == "2026-12-04"
    assert "周日" in note


def test_saturday_request_is_rolled_back():
    end, note = sup.resolve_end("2026-12-05", CAL)
    assert end == "2026-12-04"
    assert "周六" in note


def test_holiday_request_falls_back_to_the_previous_calendar_day():
    # A weekday that the calendar has no session for (e.g. a public holiday
    # between two trading days) must not be reported as a weekend.
    cal = ["2026-09-29", "2026-09-30", "2026-10-08"]  # National Day gap
    end, note = sup.resolve_end("2026-10-01", cal)
    assert end == "2026-09-30"
    assert "不在交易日历" in note


def test_no_request_uses_the_calendar_end():
    end, note = sup.resolve_end(None, CAL)
    assert end == "2026-12-04"
    assert note == ""


def test_no_request_prefers_the_snapshot_day():
    end, _ = sup.resolve_end(None, CAL, snapshot_day="2026-12-04")
    assert end == "2026-12-04"


def test_snapshot_beyond_the_calendar_is_reported_not_silently_ignored():
    end, note = sup.resolve_end(None, CAL, snapshot_day="2026-12-08")
    assert end == "2026-12-08"
    assert "日历停在" in note


def test_request_before_the_calendar_start_is_an_error():
    with pytest.raises(ValueError, match="早于交易日历起点"):
        sup.resolve_end("2020-01-01", CAL)


def test_empty_calendar_is_an_error():
    with pytest.raises(ValueError, match="empty trading calendar"):
        sup.resolve_end(None, [])


def test_snapshot_day_matching_the_request_is_accepted():
    # The snapshot proves the market traded that day even if the local
    # calendar has not been refreshed yet.
    end, note = sup.resolve_end("2026-12-07", CAL, snapshot_day="2026-12-07")
    assert end == "2026-12-07"
    assert note == ""


def test_preopen_today_request_is_capped_at_yesterday_snapshot():
    # Regression: a pre-open scheduler passes --end=2026-12-10 while the
    # newest bar is 2026-12-09.  The stale local calendar ends at 12-04;
    # resolving to 12-04 silently skipped three trading days.
    end, note = sup.resolve_end(
        "2026-12-10", CAL, snapshot_day="2026-12-09", today="2026-12-10")
    assert end == "2026-12-09"
    assert "尚无行情" in note and "日历停在" in note


def test_explicit_past_date_is_not_pulled_forward_by_newer_snapshot():
    # Asking for 12-05 (Saturday) must stay behind the snapshot at 12-09.
    end, note = sup.resolve_end(
        "2026-12-05", CAL, snapshot_day="2026-12-09", today="2026-12-10")
    assert end == "2026-12-04"
    assert "周六" in note


def test_future_snapshot_stamp_is_ignored():
    end, note = sup.resolve_end(
        "2026-12-10", CAL, snapshot_day="2026-12-31", today="2026-12-10")
    assert end == "2026-12-04"
    assert "不在交易日历" in note


def test_extend_calendar_appends_only_confirmed_tail_days(tmp_path, monkeypatch):
    import pandas as pd

    import a_share.data.calendar as cal_mod
    from a_share.data import update_incremental as upd

    cal_dir = tmp_path / "calendars"
    cal_dir.mkdir()
    day_file = cal_dir / "day.txt"
    day_file.write_text("2026-12-03\n2026-12-04\n", encoding="utf-8")

    # The authoritative feed includes a future day (12-10) that must not be
    # appended because the caller asked only through 12-09.
    authoritative = ["2026-12-03", "2026-12-04", "2026-12-07",
                     "2026-12-08", "2026-12-09", "2026-12-10"]
    monkeypatch.setattr(
        cal_mod, "get_calendar", lambda: [pd.Timestamp(x) for x in authoritative])

    added = upd.extend_calendar(tmp_path, "2026-12-09")
    assert added == ["2026-12-07", "2026-12-08", "2026-12-09"]
    assert day_file.read_text(encoding="utf-8").splitlines() == [
        "2026-12-03", "2026-12-04", "2026-12-07", "2026-12-08", "2026-12-09"]
    assert len(list(cal_dir.glob("day.txt.bak-*"))) == 1
    # Idempotent: a second call must not duplicate dates.
    assert upd.extend_calendar(tmp_path, "2026-12-09") == []


def test_extend_calendar_keeps_file_intact_when_source_fails(tmp_path, monkeypatch):
    import a_share.data.calendar as cal_mod
    from a_share.data import update_incremental as upd

    cal_dir = tmp_path / "calendars"
    cal_dir.mkdir()
    day_file = cal_dir / "day.txt"
    day_file.write_text("2026-12-04\n", encoding="utf-8")

    def boom():
        raise RuntimeError("calendar source down")

    monkeypatch.setattr(cal_mod, "get_calendar", boom)
    assert upd.extend_calendar(tmp_path, "2026-12-09") == []
    assert day_file.read_text(encoding="utf-8") == "2026-12-04\n"


# ---------------------------------------------------------------------------
# board filtering
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("code,board", [
    ("SH600519", "SH"), ("SZ000001", "SZ"), ("BJ830799", "BJ"),
    ("SH688111", "SH"), ("SZ300498", "SZ"),
])
def test_board_of(code, board):
    assert sup.board_of(code) == board


@pytest.mark.parametrize("code,supported", [
    ("SH600519", True), ("SZ000001", True),
    ("BJ830799", False), ("BJ920000", False),
    ("", False), ("garbage", False),
])
def test_supports_board(code, supported):
    assert sup.supports_board(code) is supported


# ---------------------------------------------------------------------------
# ledger / resume
# ---------------------------------------------------------------------------
def test_ledger_records_and_is_readable(tmp_path: Path):
    run_dir = tmp_path / "run-1"
    run_dir.mkdir()
    ledger = sup.RunLedger.open(run_dir, total=3, end="2026-12-04")
    ledger.record("SH600519", "ok")
    ledger.record("SZ000001", "ok")
    ledger.record("BJ830799", "failed", "empty response")
    ledger.close({"elapsed_sec": 1.0})

    actual = sup.read_ledger(run_dir)
    assert actual == {"SH600519": "ok", "SZ000001": "ok", "BJ830799": "failed"}
    assert ledger.failed == 1


def test_ledger_header_and_footer_are_written(tmp_path: Path):
    import json

    run_dir = tmp_path / "run-2"
    run_dir.mkdir()
    ledger = sup.RunLedger.open(run_dir, total=1, end="2026-12-04")
    ledger.record("SH600519", "ok")
    ledger.close()

    lines = [json.loads(x) for x in
             (run_dir / sup.LEDGER_NAME).read_text(encoding="utf-8").splitlines()]
    assert lines[0]["event"] == "start"
    assert lines[0]["total"] == 1
    assert lines[-1]["event"] == "end"
    assert lines[-1]["counts"] == {"ok": 1}


def test_read_ledger_of_missing_run_is_empty(tmp_path: Path):
    assert sup.read_ledger(tmp_path / "nope") == {}


def test_read_ledger_skips_malformed_lines(tmp_path: Path):
    run_dir = tmp_path / "run-3"
    run_dir.mkdir()
    (run_dir / sup.LEDGER_NAME).write_text(
        '{"code": "SH600519", "status": "ok"}\nnot json\n', encoding="utf-8")
    assert sup.read_ledger(run_dir) == {"SH600519": "ok"}


def test_pending_from_drops_completed_symbols():
    previous = {
        "SH600519": "ok",
        "SZ000001": "up_to_date",
        "SH600002": "no_new_bar",
        "SH600003": "failed",
    }
    universe = ["SH600519", "SZ000001", "SH600002", "SH600003", "SH600004"]
    assert sup.pending_from(previous, universe) == ["SH600002", "SH600003", "SH600004"]


def test_pending_from_with_no_history_returns_everything():
    assert sup.pending_from({}, ["A", "B"]) == ["A", "B"]


def test_latest_run_dir_picks_the_newest(tmp_path: Path):
    for name in ("run-20261201-190000", "run-20261206-223933", "run-20261130-100000"):
        (tmp_path / name).mkdir()
    (tmp_path / "not-a-run").mkdir()
    assert sup.latest_run_dir(tmp_path).name == "run-20261206-223933"


def test_latest_run_dir_of_empty_root(tmp_path: Path):
    assert sup.latest_run_dir(tmp_path) is None
    assert sup.latest_run_dir(tmp_path / "absent") is None


def test_env_flag(monkeypatch):
    monkeypatch.setenv("QLIB_TEST_FLAG", "1")
    assert sup.env_flag("QLIB_TEST_FLAG") is True
    monkeypatch.setenv("QLIB_TEST_FLAG", "no")
    assert sup.env_flag("QLIB_TEST_FLAG") is False
    monkeypatch.delenv("QLIB_TEST_FLAG")
    assert sup.env_flag("QLIB_TEST_FLAG") is False
    assert sup.env_flag("QLIB_TEST_FLAG", default=True) is True
