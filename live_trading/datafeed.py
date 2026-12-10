"""Minute-bar data feeds for the live-trading engine.

The production feed uses AKShare's Eastmoney minute endpoint.  It is imported
lazily so unit tests do not require the optional dependency.  Bars are cached
locally because 1-minute history from free vendors is short and refetching it
on every loop is wasteful.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

COLUMN_MAP = {
    "时间": "time", "日期": "time", "day": "time",
    "开盘": "open", "收盘": "close", "最高": "high", "最低": "low",
    "成交量": "volume", "成交额": "amount",
}
REQUIRED_COLUMNS = ("time", "open", "high", "low", "close", "volume")


class BaseFeed:
    def fetch(self, symbol: str, period: int, bars: int = 160) -> pd.DataFrame:
        raise NotImplementedError


def normalize_frame(frame: pd.DataFrame) -> pd.DataFrame:
    df = frame.rename(columns=COLUMN_MAP).copy()
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"minute frame missing columns: {missing}")
    df["time"] = pd.to_datetime(df["time"])
    for col in REQUIRED_COLUMNS[1:]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["close"]).sort_values("time").reset_index(drop=True)
    return df.drop_duplicates(subset=["time"], keep="last")


def resample_bars(frame: pd.DataFrame, minutes: int) -> pd.DataFrame:
    """Resample 1-minute bars to a higher period (used by fallback feeds)."""
    if minutes <= 1:
        return normalize_frame(frame)
    rule = f"{minutes}min"
    out = frame.set_index("time").resample(rule).agg({
        "open": "first", "high": "max", "low": "min",
        "close": "last", "volume": "sum",
    }).dropna(subset=["close"]).reset_index()
    return normalize_frame(out)


class AkShareFeed(BaseFeed):
    def __init__(self, cache_dir: str | Path, *, adjust: str = "qfq",
                 timeout: int = 15, retries: int = 2,
                 sleep_seconds: float = 0.2) -> None:
        self.cache_dir = Path(cache_dir)
        self.adjust = adjust
        self.timeout = timeout
        self.retries = retries
        self.sleep_seconds = sleep_seconds

    def _fetch_sina(self, ak: Any, symbol: str, period: int) -> pd.DataFrame:
        """Fallback minute source: Sina.  Eastmoney throttles aggressively."""
        code = str(symbol).zfill(6)
        prefix = "sh" if code.startswith(("6", "9")) else ("bj" if code.startswith(("4", "8")) else "sz")
        raw = ak.stock_zh_a_hist_min_sina(
            symbol=f"{prefix}{code}", period=str(int(period)), adjust=self.adjust)
        return normalize_frame(raw)

    def _fetch_remote(self, symbol: str, period: int, start: str, end: str) -> pd.DataFrame:
        try:
            import akshare as ak
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise RuntimeError(
                "AKShare is required for live minute data: pip install akshare"
            ) from exc
        last_error: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                raw = ak.stock_zh_a_hist_min_em(
                    symbol=str(symbol).zfill(6), period=str(period),
                    adjust=self.adjust, start_date=start, end_date=end,
                )
                return normalize_frame(raw)
            except Exception as exc:  # noqa: BLE001 - vendor errors vary
                last_error = exc
                if attempt < self.retries:
                    time.sleep(self.sleep_seconds * (attempt + 1))
        # Eastmoney is rate-limited per IP; Sina covers the same periods.
        try:
            return self._fetch_sina(ak, symbol, period)
        except Exception as exc:  # noqa: BLE001 - report the fallback failure too
            raise RuntimeError(
                f"minute fetch failed for {symbol}/{period}m: "
                f"eastmoney={last_error}; sina={exc}"
            ) from exc

    def fetch(self, symbol: str, period: int, bars: int = 160) -> pd.DataFrame:
        code = str(symbol).zfill(6)
        path = self.cache_dir / code / f"{period}m.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        cached = pd.DataFrame()
        if path.exists():
            try:
                cached = normalize_frame(pd.read_csv(path))
            except Exception:  # noqa: BLE001 - corrupt cache should not stop the loop
                cached = pd.DataFrame()
        now = pd.Timestamp.now()
        days = max(10, int(bars * period / 240) + 5)
        start = (now - pd.Timedelta(days=days)).strftime("%Y-%m-%d 00:00:00")
        end = now.strftime("%Y-%m-%d %H:%M:%S")
        fresh = self._fetch_remote(code, int(period), start, end)
        merged = pd.concat([cached, fresh], ignore_index=True)
        merged = normalize_frame(merged).tail(max(bars * 2, 200))
        merged.to_csv(path, index=False, encoding="utf-8-sig")
        return merged.tail(bars).reset_index(drop=True)


class SyntheticFeed(BaseFeed):
    """Deterministic feed for tests and dry-run demonstrations.

    ``base_price`` anchors the generated path to a real signal close so a demo
    never quotes an implausible price (e.g. 14.65 for a 1500-yuan stock).  The
    shape of the series is unchanged: a drift down followed by a final bounce
    that reliably triggers multi-period golden crosses.
    """

    def __init__(self, seed: int = 7, base_price: float | None = None) -> None:
        self.seed = seed
        self.base_price = float(base_price) if base_price and base_price > 0 else 20.0

    def fetch(self, symbol: str, period: int, bars: int = 160) -> pd.DataFrame:
        rng = np.random.default_rng(self.seed)
        n = max(bars, 80)
        # Build the original 20-yuan template, then rebase the whole path so its
        # last bar equals the real signal close.  Indicator crosses are scale
        # invariant, so the demo keeps its deterministic golden cross while the
        # quoted price always matches the stock on the consensus board.
        shape = 20.0 + np.linspace(0, -4.0, n) + np.cumsum(rng.normal(0, 0.25, n))
        shape[-1] = shape[-2] * (1.0 + float(rng.uniform(0.002, 0.08)))
        shape = np.maximum(shape, 1.0)
        close = shape / shape[-1] * self.base_price
        open_ = np.r_[close[0], close[:-1]]
        spread = 0.05 * (self.base_price / 20.0)
        high = np.maximum(open_, close) + np.abs(rng.normal(0, spread, n))
        low = np.minimum(open_, close) - np.abs(rng.normal(0, spread, n))
        volume = rng.integers(500, 5000, n)
        times = pd.date_range(end=pd.Timestamp("2026-12-09 15:00"),
                              periods=n, freq=f"{int(period)}min")
        return normalize_frame(pd.DataFrame({
            "time": times, "open": open_, "high": high,
            "low": low, "close": close, "volume": volume,
        }))


def get_feed(cfg: dict[str, Any], *, base_price: float | None = None) -> BaseFeed:
    provider = cfg["data"].get("provider", "akshare").lower()
    if provider == "akshare":
        return AkShareFeed(
            cfg["data"]["cache_dir"], adjust=cfg["data"].get("adjust", "qfq"),
            timeout=int(cfg["data"].get("request_timeout", 15)),
            retries=int(cfg["data"].get("max_retries", 2)),
        )
    if provider == "synthetic":
        return SyntheticFeed(int(cfg["data"].get("seed", 7)), base_price=base_price)
    raise ValueError(f"unknown data provider: {provider}")
