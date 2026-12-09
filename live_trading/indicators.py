"""Pure-pandas technical indicators used by the resonance engine.

No TA-Lib dependency: the formulas are short, deterministic and easy to test.
Each ``*_frame`` helper returns the full frame; the ``*_cross`` helpers only
report whether a golden/death cross happened on the latest bar.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def macd_frame(close: pd.Series, fast: int = 12, slow: int = 26,
               signal: int = 9) -> pd.DataFrame:
    dif = ema(close, fast) - ema(close, slow)
    dea = ema(dif, signal)
    return pd.DataFrame({"dif": dif, "dea": dea, "hist": 2.0 * (dif - dea)})


def kdj_frame(frame: pd.DataFrame, n: int = 9, m1: int = 3,
              m2: int = 3) -> pd.DataFrame:
    low = frame["low"].rolling(n, min_periods=1).min()
    high = frame["high"].rolling(n, min_periods=1).max()
    spread = (high - low).replace(0, np.nan)
    rsv = ((frame["close"] - low) / spread * 100).fillna(50.0)
    k = rsv.ewm(alpha=1.0 / m1, adjust=False).mean()
    d = k.ewm(alpha=1.0 / m2, adjust=False).mean()
    return pd.DataFrame({"k": k, "d": d, "j": 3.0 * k - 2.0 * d})


def rsi_frame(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / n, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / n, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100.0 - 100.0 / (1.0 + rs)
    return rsi.fillna(50.0).where(avg_loss != 0, 100.0).fillna(50.0)


def _last_two(series: pd.Series) -> tuple[float, float]:
    values = series.dropna().tolist()
    if len(values) < 2:
        return (float("nan"), float("nan"))
    return float(values[-2]), float(values[-1])


def crosses_above(fast: pd.Series, slow: pd.Series) -> bool:
    a0, a1 = _last_two(fast)
    b0, b1 = _last_two(slow)
    return bool(np.isfinite(a0) and np.isfinite(a1)
                and np.isfinite(b0) and np.isfinite(b1)
                and a0 <= b0 and a1 > b1)


def crosses_below(fast: pd.Series, slow: pd.Series) -> bool:
    a0, a1 = _last_two(fast)
    b0, b1 = _last_two(slow)
    return bool(np.isfinite(a0) and np.isfinite(a1)
                and np.isfinite(b0) and np.isfinite(b1)
                and a0 >= b0 and a1 < b1)


def indicator_cross(frame: pd.DataFrame, indicator: str, direction: str,
                    params: dict[str, Any] | None = None) -> dict[str, Any]:
    """Evaluate one indicator on one period frame.

    Returns ``{'name', 'period', 'direction', 'fired', 'values'}``.
    """
    p = params or {}
    name = indicator.lower()
    golden = direction.lower() in ("golden", "buy", "up")
    if name == "macd":
        frame_macd = macd_frame(frame["close"],
                                int(p.get("fast", 12)), int(p.get("slow", 26)),
                                int(p.get("signal", 9)))
        fired = crosses_above(frame_macd["dif"], frame_macd["dea"]) if golden \
            else crosses_below(frame_macd["dif"], frame_macd["dea"])
        values = {"dif": _last_two(frame_macd["dif"])[1],
                  "dea": _last_two(frame_macd["dea"])[1]}
    elif name == "kdj":
        frame_kdj = kdj_frame(frame, int(p.get("n", 9)), int(p.get("m1", 3)),
                              int(p.get("m2", 3)))
        fired = crosses_above(frame_kdj["k"], frame_kdj["d"]) if golden \
            else crosses_below(frame_kdj["k"], frame_kdj["d"])
        values = {"k": _last_two(frame_kdj["k"])[1],
                  "d": _last_two(frame_kdj["d"])[1]}
    elif name == "rsi":
        series = rsi_frame(frame["close"], int(p.get("n", 14)))
        prev, last = _last_two(series)
        oversold = float(p.get("oversold", 30))
        overbought = float(p.get("overbought", 70))
        fired = bool(np.isfinite(prev) and np.isfinite(last)
                     and ((prev < oversold and last >= oversold) if golden
                          else (prev > overbought and last <= overbought)))
        values = {"rsi": last, "prev": prev}
    else:
        raise ValueError(f"unsupported indicator: {indicator}")
    return {"name": name, "direction": "golden" if golden else "death",
            "fired": fired, "values": values}


SUPPORTED_INDICATORS = ("macd", "kdj", "rsi")
