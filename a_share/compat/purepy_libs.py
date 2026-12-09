"""
Pure-Python fallback for qlib's Cython rolling/expanding extensions.

Why this exists
---------------
qlib ships ``rolling.pyx`` / ``expanding.pyx`` and expects them compiled at
install time.  On Windows without MSVC Build Tools (or in constrained envs)
``import qlib`` fails with ``No module named qlib.data._libs.rolling``.

This module implements the exact same six functions in NumPy so the A-share
pipeline works without a C++ toolchain.  It is a *fallback*: if the compiled
extensions are present they are always preferred.

Usage (put this at the very top of your entry script, before importing qlib)::

    from a_share.compat.purepy_libs import install
    install()

Algorithm parity notes
----------------------
``rolling_slope`` etc. compute an OLS of y=value on x=0..window-1 over a
rolling window, with NaNs skipped.  We reproduce this with a straightforward
sliding window; results match the Cython version to floating-point tolerance.
"""

from __future__ import annotations

import sys
import types

import numpy as np


# --------------------------------------------------------------------------- #
# numeric core
# --------------------------------------------------------------------------- #
def _rolling_stats(a: np.ndarray, window: int, mode: str) -> np.ndarray:
    """Generic rolling OLS over windows, skipping NaNs (x = 0..window-1)."""
    a = np.asarray(a, dtype="float64")
    n = len(a)
    out = np.empty(n, dtype="float64")
    out[:] = np.nan

    x = np.arange(window, dtype="float64")
    x_mean_all = x.mean()
    x_var_all = ((x - x_mean_all) ** 2).sum()

    for i in range(n):
        start = i - window + 1
        if start < 0:
            continue
        y = a[start : i + 1]
        mask = ~np.isnan(y)
        N = int(mask.sum())
        if N < 2:
            continue
        xs = x[mask]
        ys = y[mask]
        x_mean = xs.mean()
        y_mean = ys.mean()
        sxx = ((xs - x_mean) ** 2).sum()
        if sxx == 0:
            continue
        sxy = ((xs - x_mean) * (ys - y_mean)).sum()
        slope = sxy / sxx
        if mode == "slope":
            out[i] = slope
        elif mode == "resi":
            interp = y_mean - slope * x_mean
            # Cython residual is measured at x = window (the "next" point).
            out[i] = ys[-1] - (slope * window + interp)
        elif mode == "rsquare":
            syy = ((ys - y_mean) ** 2).sum()
            if syy == 0:
                out[i] = np.nan
            else:
                r2 = (sxy * sxy) / (sxx * syy)
                out[i] = r2
        else:  # pragma: no cover
            raise ValueError(mode)
    return out


def rolling_mean(a: np.ndarray, window: int) -> np.ndarray:
    """Rolling mean that ignores leading incomplete windows."""
    a = np.asarray(a, dtype="float64")
    n = len(a)
    out = np.empty(n, dtype="float64")
    out[:] = np.nan
    for i in range(window - 1, n):
        w = a[i - window + 1 : i + 1]
        valid = w[~np.isnan(w)]
        out[i] = valid.mean() if len(valid) else np.nan
    return out


def rolling_slope(a: np.ndarray, window: int) -> np.ndarray:
    return _rolling_stats(a, window, "slope")


def rolling_rsquare(a: np.ndarray, window: int) -> np.ndarray:
    return _rolling_stats(a, window, "rsquare")


def rolling_resi(a: np.ndarray, window: int) -> np.ndarray:
    return _rolling_stats(a, window, "resi")


def _expanding_stats(a: np.ndarray, mode: str) -> np.ndarray:
    a = np.asarray(a, dtype="float64")
    n = len(a)
    out = np.empty(n, dtype="float64")
    out[:] = np.nan
    for i in range(n):
        y = a[: i + 1]
        mask = ~np.isnan(y)
        N = int(mask.sum())
        if N < 2:
            continue
        xs = np.arange(N, dtype="float64")
        ys = y[mask]
        x_mean = xs.mean()
        y_mean = ys.mean()
        sxx = ((xs - x_mean) ** 2).sum()
        sxy = ((xs - x_mean) * (ys - y_mean)).sum()
        slope = sxy / sxx
        if mode == "slope":
            out[i] = slope
        elif mode == "resi":
            interp = y_mean - slope * x_mean
            out[i] = ys[-1] - (slope * N + interp)
        elif mode == "rsquare":
            syy = ((ys - y_mean) ** 2).sum()
            out[i] = (sxy * sxy) / (sxx * syy) if syy else np.nan
    return out


def expanding_mean(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype="float64")
    return np.array([np.nanmean(a[: i + 1]) for i in range(len(a))], dtype="float64")


def expanding_slope(a: np.ndarray) -> np.ndarray:
    return _expanding_stats(a, "slope")


def expanding_rsquare(a: np.ndarray) -> np.ndarray:
    return _expanding_stats(a, "rsquare")


def expanding_resi(a: np.ndarray) -> np.ndarray:
    return _expanding_stats(a, "resi")


# --------------------------------------------------------------------------- #
# injection
# --------------------------------------------------------------------------- #
def install(force: bool = False) -> bool:
    """Inject pure-Python modules into ``sys.modules`` if compiled ones are absent.

    Returns True if fallback was installed, False if compiled extensions exist.
    """
    installed = False

    def _ensure(module_name: str, funcs: dict) -> None:
        nonlocal installed
        mod = sys.modules.get(module_name)
        if mod is not None and not force:
            return
        try:
            __import__(module_name)
            if not force:
                return  # compiled/native module available
        except ImportError:
            pass
        m = types.ModuleType(module_name)
        for name, func in funcs.items():
            setattr(m, name, func)
        sys.modules[module_name] = m
        installed = True

    _ensure(
        "qlib.data._libs.rolling",
        {
            "rolling_mean": rolling_mean,
            "rolling_slope": rolling_slope,
            "rolling_rsquare": rolling_rsquare,
            "rolling_resi": rolling_resi,
        },
    )
    _ensure(
        "qlib.data._libs.expanding",
        {
            "expanding_mean": expanding_mean,
            "expanding_slope": expanding_slope,
            "expanding_rsquare": expanding_rsquare,
            "expanding_resi": expanding_resi,
        },
    )
    return installed


if __name__ == "__main__":
    print("fallback installed:", install())
