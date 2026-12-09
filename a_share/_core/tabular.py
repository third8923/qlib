"""CSV ledger helpers shared by the tuning / walk-forward / model runners.

The result CSVs are append-only ledgers that the workbench reads back.  They
have been extended over time (``model_id`` arrived after ``status``), which
makes naive ``csv.DictWriter`` calls dangerous: it follows *insertion* order and
silently shifts every following column.  These helpers always honour the
on-disk header, and repair it when a new column is appended.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Iterable

# Windows Excel and the bundled watchlists are all UTF-8-with-BOM; read leniently.
READ_ENCODING = "utf-8-sig"
WRITE_ENCODING = "utf-8"


def read_header(path: Path) -> list[str]:
    """Return the real header of a CSV, tolerating a BOM and empty files."""
    if not path.exists() or not path.stat().st_size:
        return []
    with path.open(encoding=READ_ENCODING, newline="") as fp:
        first = fp.readline().lstrip("\ufeff").strip()
    return next(csv.reader([first])) if first else []


def read_rows(path: Path) -> list[dict[str, str]]:
    """Read a CSV ledger into dicts; missing files yield an empty list."""
    if not path.exists() or not path.stat().st_size:
        return []
    with path.open(encoding=READ_ENCODING, newline="") as fp:
        return [dict(r) for r in csv.DictReader(fp)]


def append_row(path: Path, row: dict[str, Any], columns: Iterable[str] | None = None) -> None:
    """Append one row, honouring (and if needed extending) the on-disk header.

    When ``columns`` names fields the existing header lacks, the file is
    rewritten with the widened header (older rows get empty values) before the
    new row is appended.  Extending only the in-memory field list would leave
    the on-disk header narrower than the data and shift every column on the next
    read, which is the exact failure this helper exists to prevent.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = read_header(path)
    if not fieldnames:
        fieldnames = list(columns) if columns is not None else list(row)
        with path.open("w", newline="", encoding=WRITE_ENCODING) as fp:
            writer = csv.DictWriter(fp, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
    elif columns:
        missing = [name for name in columns if name not in fieldnames]
        if missing:
            fieldnames = fieldnames + missing
            _rewrite_with_header(path, fieldnames)

    with path.open("a", newline="", encoding=WRITE_ENCODING) as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames, extrasaction="ignore")
        writer.writerow({k: row.get(k, "") for k in fieldnames})


def _rewrite_with_header(path: Path, fieldnames: list[str]) -> None:
    """Rewrite a CSV so its header matches ``fieldnames``, backfilling blanks."""
    existing = read_rows(path)
    write_rows(path, existing, fieldnames)


def write_rows(path: Path, rows: Iterable[dict[str, Any]], columns: Iterable[str]) -> Path:
    """Overwrite a CSV with a fixed column order (used for indexes/manifests)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = list(columns)
    with path.open("w", encoding=READ_ENCODING, newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=cols, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in cols})
    return path


def dedupe_latest(
    rows: Iterable[dict[str, str]],
    key_fields: tuple[str, ...],
    timestamp_field: str = "timestamp",
) -> list[dict[str, str]]:
    """Keep only the newest row per key.

    A fold or variant may be rerun after a fix; older rows would otherwise drag
    the reported mean down and inflate the standard deviation.
    """
    latest: dict[tuple[str, ...], dict[str, str]] = {}
    for row in rows:
        key = tuple(row.get(k, "") for k in key_fields)
        current = latest.get(key)
        if current is None or row.get(timestamp_field, "") >= current.get(timestamp_field, ""):
            latest[key] = row
    return list(latest.values())
