"""High-consensus candidate loader.

The live engine does not invent its own stock universe: it starts from the
cross-model consensus board already produced by the workbench, then applies
vote thresholds.  A CSV source is supported for offline replay.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd


def parse_instrument(instrument: str, name: str = "") -> dict[str, str]:
    """Normalise qlib / vendor codes to a 6-digit AKShare symbol and market."""
    text = str(instrument).strip()
    match = re.search(r"(\d{6})", text)
    if not match:
        raise ValueError(f"cannot parse 6-digit code from {instrument!r}")
    code = match.group(1)
    upper = text.upper()
    if upper.startswith("SH") or upper.endswith(".SH") or code.startswith(("6", "9")):
        market = "SH"
    elif upper.startswith("BJ") or upper.endswith(".BJ") or code.startswith(("4", "8")):
        market = "BJ"
    else:
        market = "SZ"
    st = "ST" in str(name).upper() or "*" in str(name)
    return {
        "code": code,
        "symbol": code,
        "market": market,
        "qlib_code": f"{market.lower()}{code}",
        "name": str(name),
        "is_st": "1" if st else "0",
        "is_bse": "1" if market == "BJ" else "0",
    }


def _from_consensus(cfg: dict[str, Any]) -> tuple[str, list[dict[str, Any]], list[str]]:
    from workbench.api.data import consensus  # lazy: avoids heavy imports in tests

    board = consensus()
    model_count = len(board.get("model_ids", []))
    min_votes = int(cfg["signal"].get("min_votes", 3))
    min_ratio = float(cfg["signal"].get("min_vote_ratio", 0.5))
    rows: list[dict[str, Any]] = []
    for stock in board.get("stocks", []):
        votes = int(stock.get("votes", 0))
        ratio = votes / model_count if model_count else 0.0
        if votes < min_votes or ratio < min_ratio:
            continue
        row = parse_instrument(stock.get("instrument", ""), str(stock.get("name", "")))
        row.update({
            "votes": votes,
            "model_count": model_count,
            "vote_ratio": round(ratio, 3),
            "score": float(stock.get("avg_score") or stock.get("score") or 0.0),
            "rank": int(stock.get("rank", 0)),
            "close": stock.get("$close", ""),
            "models": stock.get("models", []),
        })
        rows.append(row)
    rows.sort(key=lambda r: (-r["votes"], -r["vote_ratio"], -r["score"], r["rank"]))
    return str(board.get("date", "")), rows, board.get("model_ids", [])


def _from_csv(cfg: dict[str, Any]) -> tuple[str, list[dict[str, Any]], list[str]]:
    path = Path(cfg["signal"].get("csv_path", ""))
    if not path.exists():
        raise FileNotFoundError(f"signal csv not found: {path}")
    frame = pd.read_csv(path)
    code_col = next((c for c in ("instrument", "code", "symbol") if c in frame.columns), None)
    if not code_col:
        raise ValueError(f"signal csv needs an instrument/code/symbol column: {path}")
    name_col = next((c for c in ("name", "short_name") if c in frame.columns), "")
    rows: list[dict[str, Any]] = []
    for _, item in frame.iterrows():
        row = parse_instrument(item[code_col], str(item.get(name_col, "")) if name_col else "")
        row.update({
            "votes": int(item.get("votes", 1)),
            "model_count": int(item.get("model_count", 1)),
            "vote_ratio": 1.0,
            "score": float(item.get("score", 0)),
            "rank": int(item.get("rank", 0)),
            "close": item.get("$close", item.get("close", "")),
            "models": [],
        })
        rows.append(row)
    return str(cfg["signal"].get("signal_date", "")), rows, []


def load_candidates(cfg: dict[str, Any]) -> dict[str, Any]:
    """Return the filtered, normalised high-consensus candidate list."""
    source = cfg["signal"].get("source", "consensus").lower()
    if source == "consensus":
        date, rows, models = _from_consensus(cfg)
    elif source == "csv":
        date, rows, models = _from_csv(cfg)
    else:
        raise ValueError(f"unknown signal source: {source}")
    top_n = int(cfg["signal"].get("top_n", 20))
    return {"date": date, "models": models, "candidates": rows[:top_n]}
