"""Backfill raw quote fields into already generated signal CSVs.

Qlib's ``$close`` is an adjusted price (``original_close * $factor``).  Older
signal files exported it directly under a 最新价 label, so many stocks appeared
to trade for a few cents.  This utility is idempotent: files that already carry
``$factor`` / ``$adj_close`` are left untouched.

Usage:
    python -m a_share.repair_signal_prices --dir a_share/signals
    python -m a_share.repair_signal_prices --dir delivery/QuantDesk/a_share/signals \
        --provider_uri ~/.qlib/qlib_data/cn_data
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from a_share._core import dataset, paths

REPO_ROOT = paths.REPO_ROOT
NEW_COLUMNS = ["$factor", "$adj_close", "$adj_volume"]


def repair_file(path: Path, provider_uri: str) -> dict[str, int]:
    """Convert one watchlist CSV to raw quotes; returns row/conversion counts."""
    df = pd.read_csv(path, encoding="utf-8-sig", dtype=str).fillna("")
    if "$factor" in df.columns and "$adj_close" in df.columns:
        return {"rows": len(df), "changed": 0}

    if "$close" not in df.columns or "instrument" not in df.columns or "date" not in df.columns:
        return {"rows": len(df), "changed": 0}

    factors = pd.Series("", index=df.index, dtype=object)
    for date, group in df.groupby("date", sort=False):
        symbols = [str(x) for x in group["instrument"]]
        quotes = dataset.load_quotes(symbols, str(date), provider_uri)
        if quotes.empty or "$factor" not in quotes.columns:
            continue
        numeric = pd.to_numeric(quotes["$factor"], errors="coerce")
        factors.loc[group.index] = numeric.reindex(group["instrument"]).to_numpy(dtype=float)

    numeric_factor = pd.to_numeric(factors, errors="coerce")
    valid = numeric_factor.notna() & (numeric_factor != 0)
    close = pd.to_numeric(df["$close"], errors="coerce")
    df["$adj_close"] = close
    df["$close"] = close.where(~valid, close / numeric_factor)
    if "$volume" in df.columns:
        volume = pd.to_numeric(df["$volume"], errors="coerce")
        df["$adj_volume"] = volume
        df["$volume"] = volume.where(~valid, volume * numeric_factor)
    else:
        df["$adj_volume"] = ""
    df["$factor"] = factors

    # Keep the new columns next to their siblings rather than at the far right.
    ordered = [c for c in df.columns if c not in NEW_COLUMNS]
    insert_at = ordered.index("$change") + 1 if "$change" in ordered else len(ordered)
    for column in NEW_COLUMNS:
        ordered.insert(insert_at, column)
        insert_at += 1
    df = df[ordered]
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return {"rows": len(df), "changed": int(valid.sum())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", action="append", required=True, dest="dirs")
    parser.add_argument("--provider_uri", default=paths.DEFAULT_PROVIDER_URI)
    args = parser.parse_args()

    total_files = 0
    total_changed = 0
    for raw in args.dirs:
        directory = Path(raw).expanduser()
        for path in sorted(directory.glob("*.csv")):
            result = repair_file(path, args.provider_uri)
            total_files += 1
            total_changed += result["changed"]
            print(f"{path.name}: rows={result['rows']} converted={result['changed']}")
    print(f"done: {total_files} files, {total_changed} rows converted")


if __name__ == "__main__":
    main()
