"""qlib dataset access and quote normalization.

The A-share dataset stores back-adjusted values: ``$close = original_close *
$factor`` and ``$volume = original_volume / $factor`` (see
``docs/component/data.rst``).  Model-facing code must keep that convention;
anything a human reads (watchlists, articles, exports) must convert back to raw
exchange quotes.  Getting that wrong is what once made 300498 look like a
0.66 CNY penny stock, so the conversion lives in exactly one place now.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from a_share._core import paths

#: Daily fields every A-share consumer needs.
QUOTE_FIELDS = ["$close", "$volume", "$change", "$factor"]

_qlib_initialized_for: set[str] = set()


def init_qlib(provider_uri: str | Path | None = None, kernels: int = 1) -> str:
    """Initialise qlib once per dataset path.

    qlib's initialization is process-global, and repeated calls re-read the
    provider.  Re-initializing the *same* dataset is skipped, while a different
    dataset (e.g. an offline pack) re-initializes normally.

    ``kernels=1`` by default: qlib loads features in worker processes, which
    fails with ``WinError 87`` in restricted Windows environments.
    """
    import qlib
    from qlib.constant import REG_CN

    uri = str(paths.provider_uri(provider_uri))
    if uri in _qlib_initialized_for:
        return uri
    qlib.init(provider_uri=uri, region=REG_CN, kernels=kernels)
    _qlib_initialized_for.clear()
    _qlib_initialized_for.add(uri)
    return uri


def load_quotes(
    symbols: list[str],
    date: str,
    provider_uri: str | Path | None = None,
) -> pd.DataFrame:
    """Load daily quote fields for ``symbols`` on ``date``, one row per symbol."""
    from qlib.data import D

    if not symbols:
        return pd.DataFrame(columns=QUOTE_FIELDS)
    init_qlib(provider_uri)
    feats = D.features(symbols, QUOTE_FIELDS, start_time=date, end_time=date)
    if feats.empty:
        return feats
    if "datetime" in feats.index.names:
        feats = feats.droplevel("datetime")
    return feats.loc[~feats.index.duplicated(keep="last")]


def board_limit_pct(code: str, main_board: float) -> float:
    """Price-limit band for a board, expressed as a positive fraction.

    The community baseline has no ``limit_up_pct`` field, so the band is
    inferred from the listing code: STAR Market (``SH688*``) and ChiNext
    (``SZ30*``) move ±20%, Beijing Stock Exchange (``BJ*``/``SZ8*``/``SH8*``)
    ±30%, everything else ±10%.  ST names (5%) cannot be detected without an
    ``isST`` field and are conservatively covered by the main-board band.

    ``main_board`` is the band the caller considers safe for the main board
    (e.g. 9.8%, slightly inside the real 10% to never trade a locked limit).
    """
    c = str(code).upper()
    if c.startswith("SH688") or c.startswith("SZ30"):
        return min(main_board * 2, 0.198)
    if c.startswith("BJ") or c.startswith("SZ8") or c.startswith("SH8"):
        return min(main_board * 3, 0.298)
    return main_board


def to_display_quotes(df: pd.DataFrame) -> pd.DataFrame:
    """Convert adjusted qlib quotes back to raw exchange quotes, in place-ish.

    Raw values are written back to ``$close`` / ``$volume``; the adjusted values
    are kept as ``$adj_close`` / ``$adj_volume`` for audit, and ``$factor`` is
    preserved so the conversion is reversible.  ``$change`` is a ratio computed
    from adjusted prices and therefore already correct.
    """
    out = df.copy()
    if "$factor" not in out.columns:
        return out
    factor = pd.to_numeric(out["$factor"], errors="coerce")
    valid = factor.notna() & (factor != 0)
    if "$close" in out.columns:
        out["$adj_close"] = out["$close"]
        out["$close"] = out["$close"].where(~valid, out["$close"] / factor)
    if "$volume" in out.columns:
        out["$adj_volume"] = out["$volume"]
        out["$volume"] = out["$volume"].where(~valid, out["$volume"] * factor)
    out["$factor"] = factor
    return out


def filter_tradable(
    cross: pd.DataFrame,
    date: str,
    provider_uri: str | Path | None = None,
    limit_pct: float = 0.098,
) -> pd.DataFrame:
    """Drop suspended and near-limit names using baseline daily fields."""
    symbols = [str(x) for x in cross.index]
    feats = load_quotes(symbols, date, provider_uri)
    if feats.empty:
        return cross.iloc[0:0]
    out = cross.join(feats, how="left")
    chg = out["$change"].fillna(0.0)
    volume = out["$volume"].fillna(0.0)
    close = out["$close"].fillna(0.0)
    bands = pd.Series([board_limit_pct(s, limit_pct) for s in out.index], index=out.index)
    keep = (volume > 0) & (close > 0) & (chg < bands) & (chg > -bands)
    return out[keep]


def load_latest_scores(run_dir: Path) -> tuple[pd.DataFrame, str]:
    """Latest cross-section of a run's ``pred.pkl`` plus its date string."""
    pred_path = Path(run_dir) / "artifacts" / "pred.pkl"
    if not pred_path.exists():
        raise FileNotFoundError(f"missing prediction artifact: {pred_path}")
    pred = pd.read_pickle(pred_path)
    date_level = pred.index.names[0]
    last = pred.index.get_level_values(date_level).max()
    date = pd.Timestamp(last).strftime("%Y-%m-%d")
    cross = pred.xs(last, level=date_level).copy()
    cross = cross.sort_values(cross.columns[0], ascending=False)
    return cross, date


def save_signal_csv(frame: pd.DataFrame, path: Path) -> Path:
    """Write a watchlist CSV the way Excel and the workbench expect it (BOM)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    return path
