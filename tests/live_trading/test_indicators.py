import numpy as np
import pandas as pd

from live_trading.indicators import (
    crosses_above, crosses_below, indicator_cross, kdj_frame, macd_frame, rsi_frame,
)


def _frame(n=80, start=10.0):
    close = np.linspace(start, start + 8.0, n)
    return pd.DataFrame({
        "open": close - 0.1,
        "high": close + 0.3,
        "low": close - 0.3,
        "close": close,
        "volume": np.arange(n) + 100,
    })


def test_indicator_frames_shapes_and_finite_values():
    frame = _frame()
    assert len(macd_frame(frame["close"])) == len(frame)
    assert len(kdj_frame(frame)) == len(frame)
    assert len(rsi_frame(frame["close"])) == len(frame)
    assert np.isfinite(macd_frame(frame["close"])["dif"].iloc[-1])
    assert 0 <= rsi_frame(frame["close"]).iloc[-1] <= 100


def test_cross_helpers():
    assert crosses_above(pd.Series([1.0, 2.0]), pd.Series([1.5, 1.5]))
    assert not crosses_above(pd.Series([2.0, 3.0]), pd.Series([1.5, 1.5]))
    assert crosses_below(pd.Series([2.0, 1.0]), pd.Series([1.5, 1.5]))


def test_indicator_cross_api_returns_values():
    frame = _frame()
    for name in ("macd", "kdj", "rsi"):
        for direction in ("golden", "death"):
            result = indicator_cross(frame, name, direction)
            assert set(result) == {"name", "direction", "fired", "values"}
            assert isinstance(result["fired"], bool)
            assert result["values"]
