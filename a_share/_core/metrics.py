"""Metric-key vocabulary shared by every reporting path.

Three places used to keep their own slightly different list of "the metrics
that matter" (``a_share.tune``, ``a_share.walk_forward``, ``a_share.report_benchmark``)
and the workbench recomputed risk statistics with a fourth copy of the same
arithmetic.  Everything now derives from the constants and helpers here.
"""
from __future__ import annotations

import math
from typing import Any, Iterable

# Headline signal-quality metrics.
SIGNAL_METRICS: tuple[str, ...] = ("IC", "ICIR", "Rank IC", "Rank ICIR")

# Portfolio metrics, per rebalance frequency.
_TIMESPANS: tuple[str, ...] = ("1day", "1week")
_PortfolioMetrics: tuple[str, ...] = (
    "excess_return_with_cost.annualized_return",
    "excess_return_with_cost.information_ratio",
    "excess_return_with_cost.max_drawdown",
    "excess_return_without_cost.annualized_return",
    "excess_return_without_cost.information_ratio",
    "excess_return_without_cost.max_drawdown",
    "bench.annualized_return",
)

PORTFOLIO_METRICS: tuple[str, ...] = tuple(
    f"{span}.{metric}" for span in _TIMESPANS for metric in _PortfolioMetrics
)

#: Full ordered key list persisted in the tuning / walk-forward ledgers.
METRIC_KEYS: tuple[str, ...] = SIGNAL_METRICS + PORTFOLIO_METRICS

#: Subset printed by ``a_share.report_benchmark`` in addition to the above.
REPORT_EXTRA_KEYS: tuple[str, ...] = ("1day.ffr", "1day.pa", "1day.pos")

EXCESS_ANNUAL_RETURN = "1day.excess_return_with_cost.annualized_return"
EXCESS_IR = "1day.excess_return_with_cost.information_ratio"
EXCESS_MAX_DD = "1day.excess_return_with_cost.max_drawdown"


def format_metrics(metrics: dict[str, float], keys: Iterable[str] = METRIC_KEYS) -> dict[str, str]:
    """Render selected metrics as fixed-precision strings for a CSV ledger.

    Missing keys become empty strings so the column count stays stable across
    runs that did not produce a portfolio (dry runs, failed folds).
    """
    out: dict[str, str] = {}
    for key in keys:
        if key in metrics:
            out[key] = f"{metrics[key]:.6f}"
        else:
            out[key] = ""
    return out


def as_float(value: Any) -> float | None:
    """Best-effort float conversion that maps NaN/invalid input to ``None``."""
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if f == f else None  # NaN is not equal to itself


def risk_analysis(returns: Any, annual_days: int = 238) -> dict[str, float]:
    """Risk statistics matching ``qlib.contrib.evaluate.risk_analysis`` (sum mode).

    Kept dependency-free (no pandas import at module level) because the
    workbench calls it per request on a plain pandas Series.
    """
    s = returns.dropna().astype(float)
    if s.empty:
        return {
            "mean": 0.0,
            "std": 0.0,
            "annualized_return": 0.0,
            "information_ratio": 0.0,
            "max_drawdown": 0.0,
        }
    mean = float(s.mean())
    std = float(s.std(ddof=1))
    cum = s.cumsum()
    return {
        "mean": mean,
        "std": std,
        "annualized_return": mean * annual_days,
        "information_ratio": mean / std * math.sqrt(annual_days) if std else 0.0,
        "max_drawdown": float((cum - cum.cummax()).min()),
    }


def summarize(values: list[float]) -> dict[str, float]:
    """Population mean/std/min/max used by the fold summary printer."""
    if not values:
        return {}
    mean = sum(values) / len(values)
    var = sum((v - mean) ** 2 for v in values) / len(values)
    return {
        "mean": mean,
        "std": math.sqrt(var),
        "min": min(values),
        "max": max(values),
    }
