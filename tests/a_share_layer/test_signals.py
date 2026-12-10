"""Tests for the watchlist/signal formatting helpers."""
from __future__ import annotations

import pandas as pd
import pytest

from a_share import stock_profile
from a_share._core import dataset


@pytest.mark.parametrize("raw,expected", [
    ("600519", "SH600519"),
    ("SH600519", "SH600519"),
    ("SH.600519", "SH600519"),
    ("600519.SH", "SH600519"),
    ("000001", "SZ000001"),
    ("300498", "SZ300498"),
    ("688111", "SH688111"),
    ("830799", "BJ830799"),
    ("", ""),
    (None, ""),
])
def test_to_qlib_code(raw, expected):
    assert stock_profile.to_qlib_code(raw) == expected


@pytest.mark.parametrize("code,market,board", [
    ("SH600519", "上交所", "主板"),
    ("SH688111", "上交所", "科创板"),
    ("SZ000001", "深交所", "主板"),
    ("SZ300498", "深交所", "创业板"),
    ("BJ830799", "北交所", "北交所"),
])
def test_market_board(code, market, board):
    assert stock_profile.market_board(code) == (market, board)


def test_order_signal_columns_is_stable_and_keeps_extras():
    rows = [{"instrument": "SH600519", "score": 0.5, "custom": "x", "rank": 1, "date": "d"}]
    ordered = stock_profile.order_signal_columns(rows)[0]
    keys = list(ordered)
    assert keys[:3] == ["rank", "date", "instrument"]
    assert "custom" in keys
    # Extra columns go after the canonical ones.
    assert keys.index("custom") > keys.index("score")


def test_enrich_rows_fills_missing_fields_without_overwriting(monkeypatch):
    monkeypatch.setattr(stock_profile, "load_profiles", lambda: {
        "SH600519": {"instrument": "SH600519", "code": "600519", "name": "贵州茅台",
                     "market": "上交所", "board": "主板", "industry": "白酒",
                     "turnover": "0.25", "pe": "30", "pb": "8",
                     "float_mv": "2.1e12", "snapshot_date": "2026-11-28"},
    })
    rows = stock_profile.enrich_rows([{"instrument": "600519", "name": "覆盖我"}])
    assert rows[0]["instrument"] == "SH600519"
    assert rows[0]["name"] == "覆盖我"          # explicit value wins
    assert rows[0]["industry"] == "白酒"        # missing value is filled
    assert rows[0]["code"] == "600519"


@pytest.mark.parametrize("code,band", [
    ("SH600519", 0.098),   # main board keeps the caller's band
    ("SH688111", 0.196),   # STAR doubles it
    ("SZ300498", 0.196),   # ChiNext doubles it
    ("BJ830799", 0.294),   # BSE triples it
])
def test_board_limit_pct(code, band):
    assert dataset.board_limit_pct(code, 0.098) == pytest.approx(band)


def test_board_limit_pct_is_capped_at_the_real_regulatory_limit():
    # A generous main-board band must not push GEM/BSE past their real limits.
    assert dataset.board_limit_pct("SZ300498", 0.15) == pytest.approx(0.198)
    assert dataset.board_limit_pct("BJ830799", 0.15) == pytest.approx(0.298)


def test_to_display_quotes_restores_raw_prices():
    frame = pd.DataFrame({
        "$close": [16.59], "$volume": [1000.0], "$change": [0.01], "$factor": [0.0397],
    })
    out = dataset.to_display_quotes(frame)
    # Raw close = adjusted close / factor; raw volume = adjusted volume * factor.
    assert out["$close"].iloc[0] == pytest.approx(16.59 / 0.0397)
    assert out["$volume"].iloc[0] == pytest.approx(1000.0 * 0.0397)
    assert out["$adj_close"].iloc[0] == pytest.approx(16.59)
    assert out["$adj_volume"].iloc[0] == pytest.approx(1000.0)


def test_to_display_quotes_leaves_zero_factors_alone():
    frame = pd.DataFrame({"$close": [1.0], "$volume": [2.0], "$change": [0.0], "$factor": [0.0]})
    out = dataset.to_display_quotes(frame)
    assert out["$close"].iloc[0] == pytest.approx(1.0)
    assert out["$volume"].iloc[0] == pytest.approx(2.0)


def test_to_display_quotes_without_factor_is_a_no_op():
    frame = pd.DataFrame({"$close": [1.0]})
    out = dataset.to_display_quotes(frame)
    assert list(out.columns) == ["$close"]
