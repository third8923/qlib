"""Synchronize universe instrument files with an updated ``all.txt``.

``qlib``'s ``DumpDataUpdate`` refreshes ``instruments/all.txt`` (start/end
dates) but leaves static universe lists such as ``csi300.txt`` untouched.
Stale end dates truncate data handlers at the old date.  This helper copies
the dates from ``all.txt`` into every other instrument file.

Usage:
    python -m a_share.data.sync_instruments --qlib_dir ~/.qlib/qlib_data/cn_data
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def _read(path: Path) -> list[list[str]]:
    return [line.split("\t") for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sync(qlib_dir: str | Path, backup: bool = True) -> dict:
    inst_dir = Path(qlib_dir).expanduser() / "instruments"
    all_path = inst_dir / "all.txt"
    dates = {row[0].upper(): (row[1], row[2]) for row in _read(all_path) if len(row) >= 3}
    changed = {}
    for path in sorted(inst_dir.glob("*.txt")):
        if path.name == "all.txt":
            continue
        rows = _read(path)
        out, n = [], 0
        for row in rows:
            if len(row) >= 3 and row[0].upper() in dates:
                start, end = dates[row[0].upper()]
                if row[1] != start or row[2] != end:
                    row[1], row[2] = start, end
                    n += 1
            out.append("\t".join(row))
        if n:
            if backup:
                shutil.copy2(path, path.with_suffix(".txt.bak"))
            path.write_text("\n".join(out) + "\n", encoding="utf-8")
            changed[path.name] = n
    return {"qlib_dir": str(inst_dir), "dates_from": len(dates), "files_changed": changed}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qlib_dir", default="~/.qlib/qlib_data/cn_data")
    parser.add_argument("--no_backup", action="store_true")
    args = parser.parse_args()
    print(json.dumps(sync(args.qlib_dir, backup=not args.no_backup), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
