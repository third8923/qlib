"""
Build a qlib-ready A-share dataset from raw CSVs.

Thin, A-share-specific wrapper around qlib's own ``scripts/dump_bin.py`` so we
reuse the upstream, battle-tested binary writer instead of reimplementing it.

Pipeline:
    raw CSV (from fetch_daily.py)
      -> dump_bin.py  -> calendars/day.txt, instruments/all.txt, features/<code>/*.bin
      -> copy constituent lists (csi300/csi500) into instruments/

Usage:
    python -m a_share.data.build_dataset \\
        --raw_dir ~/.qlib/a_share_raw \\
        --qlib_dir ~/.qlib/qlib_data/cn_data \\
        --csi_list csi300
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

# Fields we want in the final qlib store.  ``change`` and ``factor`` are required
# by Exchange; ``preclose`` is kept for custom limit expressions.
DEFAULT_INCLUDE_FIELDS = (
    "open,high,low,close,volume,amount,factor,change,preclose,limit_up_pct,limit_dn_pct"
)


def dump(raw_dir: str | Path, qlib_dir: str | Path, include_fields: str = DEFAULT_INCLUDE_FIELDS) -> dict:
    """Run qlib's DumpDataAll over the raw CSV directory."""
    from dump_bin import DumpDataAll  # type: ignore  # qlib script, on sys.path

    raw_dir = Path(raw_dir).expanduser().resolve()
    qlib_dir = Path(qlib_dir).expanduser().resolve()
    if not any(raw_dir.glob("*.csv")):
        raise FileNotFoundError(f"No CSV files found in {raw_dir}")

    csv_count = len(list(raw_dir.glob("*.csv")))
    dumper = DumpDataAll(
        data_path=str(raw_dir),
        qlib_dir=str(qlib_dir),
        freq="day",
        date_field_name="date",
        symbol_field_name="symbol",
        include_fields=include_fields,
        max_workers=8,
    )
    dumper.dump()

    report = {
        "csv_count": csv_count,
        "qlib_dir": str(qlib_dir),
        "calendars": str(qlib_dir / "calendars" / "day.txt"),
        "instruments": str(qlib_dir / "instruments" / "all.txt"),
    }
    return report


def write_index_instruments(qlib_dir: str | Path, index: str, raw_dir: str | Path | None = None) -> Path | None:
    """Create an index instrument list (csi300/csi500) from baostock membership.

    If ``raw_dir`` is provided, restrict to symbols we actually downloaded.
    """
    from a_share.data.fetch_daily import get_index_symbols

    qlib_dir = Path(qlib_dir).expanduser().resolve()
    from a_share.data.fetch_daily import to_qlib_code

    codes = get_index_symbols(index)
    if raw_dir:
        have = {p.stem.upper() for p in Path(raw_dir).expanduser().glob("*.csv")}
        codes = [c for c in codes if to_qlib_code(c) in have]

    inst_dir = qlib_dir / "instruments"
    inst_dir.mkdir(parents=True, exist_ok=True)
    all_txt = inst_dir / "all.txt"
    end_date = ""
    if all_txt.exists():
        try:
            df = pd.read_csv(all_txt, sep="\t", header=None, names=["symbol", "start", "end"])
            end_date = str(df["end"].max()) if not df.empty else ""
        except Exception:  # noqa: BLE001
            end_date = ""

    out = inst_dir / f"{index.lower()}.txt"
    lines = []
    for code in codes:
        symbol = to_qlib_code(code)
        lines.append(f"{symbol}\t2005-01-01\t{end_date}")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Build qlib binary dataset from A-share CSVs")
    parser.add_argument("--raw_dir", default="~/.qlib/a_share_raw")
    parser.add_argument("--qlib_dir", default="~/.qlib/qlib_data/cn_data")
    parser.add_argument("--include_fields", default=DEFAULT_INCLUDE_FIELDS)
    parser.add_argument("--csi_list", default="csi300", help="index instrument list to create, or 'none'")
    args = parser.parse_args()

    report = dump(args.raw_dir, args.qlib_dir, args.include_fields)
    if args.csi_list.lower() != "none":
        path = write_index_instruments(args.qlib_dir, args.csi_list, args.raw_dir)
        report["index_instruments"] = str(path) if path else None

    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
