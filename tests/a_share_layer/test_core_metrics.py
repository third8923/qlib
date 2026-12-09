"""Tests for metric vocabulary, formatting and risk arithmetic."""
from __future__ import annotations

import pandas as pd
import pytest

from a_share._core import metrics


def test_metric_keys_cover_both_rebalance_frequencies():
    assert "IC" in metrics.METRIC_KEYS
    assert "1day.excess_return_with_cost.annualized_return" in metrics.METRIC_KEYS
    assert "1week.excess_return_with_cost.annualized_return" in metrics.METRIC_KEYS
    # Derived names must all come from the declared base list.
    for key in metrics.METRIC_KEYS:
        assert key.startswith(("IC", "Rank", "1day.", "1week."))


def test_format_metrics_keeps_every_column_even_when_missing():
    formatted = metrics.format_metrics({"IC": 0.0123456})
    assert set(formatted) == set(metrics.METRIC_KEYS)
    assert formatted["IC"] == "0.012346"
    assert formatted["ICIR"] == ""


def test_as_float():
    assert metrics.as_float("1.5") == 1.5
    assert metrics.as_float(2) == 2.0
    assert metrics.as_float(None) is None
    assert metrics.as_float("") is None
    assert metrics.as_float("abc") is None
    assert metrics.as_float(float("nan")) is None


def test_risk_analysis_matches_hand_computed_values():
    returns = pd.Series([0.01, -0.02, 0.03, 0.00])
    result = metrics.risk_analysis(returns)
    expected_mean = returns.mean()
    expected_std = returns.std(ddof=1)
    assert result["mean"] == pytest.approx(expected_mean)
    assert result["std"] == pytest.approx(expected_std)
    assert result["annualized_return"] == pytest.approx(expected_mean * 238)
    assert result["information_ratio"] == pytest.approx(
        expected_mean / expected_std * (238 ** 0.5))
    cum = returns.cumsum()
    assert result["max_drawdown"] == pytest.approx(float((cum - cum.cummax()).min()))


def test_risk_analysis_of_empty_series_returns_zeros():
    result = metrics.risk_analysis(pd.Series([], dtype=float))
    assert result == {
        "mean": 0.0, "std": 0.0, "annualized_return": 0.0,
        "information_ratio": 0.0, "max_drawdown": 0.0,
    }


def test_risk_analysis_handles_zero_volatility():
    result = metrics.risk_analysis(pd.Series([0.0, 0.0, 0.0]))
    assert result["std"] == 0.0
    assert result["information_ratio"] == 0.0


def test_risk_analysis_drops_nan():
    result = metrics.risk_analysis(pd.Series([0.01, float("nan"), 0.03]))
    assert result["mean"] == pytest.approx(0.02)


def test_summarize():
    assert metrics.summarize([]) == {}
    result = metrics.summarize([0.01, 0.03])
    assert result["mean"] == pytest.approx(0.02)
    assert result["std"] == pytest.approx(0.01)
    assert result["min"] == pytest.approx(0.01)
    assert result["max"] == pytest.approx(0.03)
