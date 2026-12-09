"""Tests for the CSV ledger helpers.

These guard the append-only result CSVs: a writer that reorders columns would
corrupt every row without raising, which is exactly the bug the helpers exist to
prevent.
"""
from __future__ import annotations

from pathlib import Path

from a_share._core import tabular


def test_append_creates_header_from_first_row(tmp_path: Path):
    path = tmp_path / "ledger.csv"
    tabular.append_row(path, {"a": 1, "b": 2})
    assert tabular.read_header(path) == ["a", "b"]
    assert tabular.read_rows(path) == [{"a": "1", "b": "2"}]


def test_append_follows_existing_header_order(tmp_path: Path):
    path = tmp_path / "ledger.csv"
    tabular.append_row(path, {"a": 1, "b": 2}, columns=["a", "b"])
    # Insert the same keys in the opposite order: the on-disk order must win.
    tabular.append_row(path, {"b": 20, "a": 10})
    rows = tabular.read_rows(path)
    assert tabular.read_header(path) == ["a", "b"]
    assert rows[1] == {"a": "10", "b": "20"}


def test_append_extends_header_with_a_new_column(tmp_path: Path):
    path = tmp_path / "ledger.csv"
    tabular.append_row(path, {"a": 1}, columns=["a"])
    tabular.append_row(path, {"a": 2, "b": 3}, columns=["a", "b"])
    assert tabular.read_header(path) == ["a", "b"]
    rows = tabular.read_rows(path)
    assert rows[0] == {"a": "1", "b": ""}
    assert rows[1] == {"a": "2", "b": "3"}


def test_append_drops_unknown_keys(tmp_path: Path):
    path = tmp_path / "ledger.csv"
    tabular.append_row(path, {"a": 1}, columns=["a"])
    tabular.append_row(path, {"a": 2, "surprise": 9}, columns=["a"])
    assert tabular.read_header(path) == ["a"]
    assert tabular.read_rows(path)[1] == {"a": "2"}


def test_read_rows_handles_missing_and_empty_files(tmp_path: Path):
    assert tabular.read_rows(tmp_path / "absent.csv") == []
    empty = tmp_path / "empty.csv"
    empty.write_text("", encoding="utf-8")
    assert tabular.read_rows(empty) == []
    assert tabular.read_header(empty) == []


def test_read_rows_strips_a_utf8_bom(tmp_path: Path):
    path = tmp_path / "bom.csv"
    path.write_text("\ufeffa,b\n1,2\n", encoding="utf-8")
    assert tabular.read_header(path) == ["a", "b"]
    assert tabular.read_rows(path) == [{"a": "1", "b": "2"}]


def test_write_rows_roundtrip_with_fixed_columns(tmp_path: Path):
    path = tmp_path / "index.csv"
    tabular.write_rows(path, [{"a": "1", "b": "2", "extra": "x"}], ["a", "b"])
    assert tabular.read_header(path) == ["a", "b"]
    assert tabular.read_rows(path) == [{"a": "1", "b": "2"}]


def test_dedupe_latest_keeps_newest_per_key():
    rows = [
        {"model_id": "m", "fold": "wf_2024", "timestamp": "2026-01-01 00:00:00", "IC": "0.01"},
        {"model_id": "m", "fold": "wf_2024", "timestamp": "2026-02-01 00:00:00", "IC": "0.03"},
        {"model_id": "m", "fold": "wf_2025", "timestamp": "2026-01-15 00:00:00", "IC": "0.02"},
        {"model_id": "n", "fold": "wf_2024", "timestamp": "2026-01-01 00:00:00", "IC": "0.04"},
    ]
    kept = tabular.dedupe_latest(rows, ("model_id", "fold"))
    assert len(kept) == 3
    by_key = {(r["model_id"], r["fold"]): r["IC"] for r in kept}
    assert by_key[("m", "wf_2024")] == "0.03"
    assert by_key[("m", "wf_2025")] == "0.02"
    assert by_key[("n", "wf_2024")] == "0.04"


def test_dedupe_latest_on_empty_input():
    assert tabular.dedupe_latest([], ("a",)) == []
