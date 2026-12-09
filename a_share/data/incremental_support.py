"""Incremental trading-day retrieval, failure ledger and resume support.

These helpers address the three failure modes that made a daily update slow and
unreliable:

1. **Wrong target date.** ``--end`` used to default to *today*, so a run on a
   weekend or holiday asked for a bar nobody would publish.  Every symbol then
   failed its snapshot freshness gate and fell back to the expensive kline path.
   :func:`resolve_end` pins the request to a real trading day instead.
2. **Repeat work after a failure.** A failed or interrupted run threw its
   progress away.  :class:`RunLedger` records every symbol's outcome so the next
   run only retries what is missing.
3. **Wasted requests on unsupported boards.** The Tencent endpoints carry no
   Beijing Stock Exchange data, so those symbols always came back empty while
   still costing requests.  :func:`board_of` plus the ``--include_bse`` flag
   keep them out of the default universe.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

LEDGER_NAME = "ledger.jsonl"

#: Boards the Tencent data source actually serves.
SUPPORTED_BOARDS: frozenset[str] = frozenset({"SH", "SZ"})


def board_of(code: str) -> str:
    """Map a qlib instrument code to its board key.

    ``SH600519`` -> ``SH``, ``SZ300498`` -> ``SZ``, ``BJ830799`` -> ``BJ``.
    """
    code = code.strip().upper()
    if code.startswith(("SH", "SZ", "BJ")):
        return code[:2]
    return ""


def supports_board(code: str) -> bool:
    """True when the snapshot/kline source can serve this instrument."""
    return board_of(code) in SUPPORTED_BOARDS


# ---------------------------------------------------------------------------
# end-date resolution
# ---------------------------------------------------------------------------
_WEEKDAY_NAMES = ("周一", "周二", "周三", "周四", "周五", "周六", "周日")


def _weekday(day: str) -> str:
    return _WEEKDAY_NAMES[datetime.strptime(day, "%Y-%m-%d").weekday()]


def resolve_end(
    requested: str | None,
    calendar: Iterable[str],
    *,
    snapshot_day: str | None = None,
    today: str | None = None,
) -> tuple[str, str]:
    """Pick the trading day an incremental run should target.

    Resolution order:

    1. an explicit ``--end`` whose date is present in the calendar (or is the
       snapshot day) is honoured as-is;
    2. otherwise the newest calendar day that is not past the requested date;
    3. otherwise the snapshot's own date (it proves the market has traded);
    4. otherwise the calendar's last day.

    Returns ``(end, note)`` where ``note`` explains any adjustment so the CLI
    can print why a requested date was changed.
    """
    days = sorted(str(d).strip() for d in calendar if str(d).strip())
    today = today or datetime.now().strftime("%Y-%m-%d")

    if not days:
        raise ValueError("empty trading calendar")

    if requested:
        if requested in days:
            return requested, ""
        if snapshot_day and requested == snapshot_day:
            return requested, ""
        usable = [d for d in days if d <= requested]
        if usable:
            chosen = usable[-1]
            weekday = _weekday(requested)
            if weekday in ("周六", "周日"):
                note = f"{requested} 是{weekday}（非交易日），已对齐到 {chosen}"
            else:
                note = f"{requested} 不在交易日历中，已对齐到 {chosen}"
            return chosen, note
        # Requested date predates the whole calendar: nothing to fetch.
        raise ValueError(
            f"--end {requested} 早于交易日历起点 {days[0]}，无数据可更新"
        )

    if snapshot_day and snapshot_day in days:
        return snapshot_day, ""
    if snapshot_day and snapshot_day > days[-1]:
        # The market has traded beyond our calendar: the calendar itself is
        # stale, so the snapshot date is the honest target.
        return snapshot_day, (
            f"交易日历停在 {days[-1]}，但行情已到 {snapshot_day}；"
            f"目标设为 {snapshot_day}（建议随后做一次全量校准刷新日历）"
        )
    return days[-1], ""


# ---------------------------------------------------------------------------
# run ledger / resume
# ---------------------------------------------------------------------------
@dataclass
class RunLedger:
    """Per-symbol outcome log for one incremental run.

    Written incrementally (append-only JSONL) so an interrupted run still leaves
    a usable record of which symbols succeeded.  :meth:`pending` turns that into
    the retry list for the next run.
    """

    path: Path
    total: int = 0
    end: str = ""
    counts: dict[str, int] = field(default_factory=dict)
    failures: list[tuple[str, str]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.path = Path(self.path)

    @classmethod
    def open(cls, run_dir: Path, total: int, end: str) -> "RunLedger":
        ledger = cls(path=Path(run_dir) / LEDGER_NAME, total=total, end=end)
        ledger._write_header()
        return ledger

    def _write_header(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", encoding="utf-8") as handle:
            handle.write(json.dumps({
                "event": "start",
                "total": self.total,
                "end": self.end,
                "started": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }, ensure_ascii=False) + "\n")

    def record(self, code: str, status: str, error: str | None = None) -> None:
        self.counts[status] = self.counts.get(status, 0) + 1
        if status == "failed":
            self.failures.append((code, error or "unknown"))
        entry: dict[str, Any] = {"code": code, "status": status}
        if error:
            entry["error"] = error
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def close(self, extra: dict[str, Any] | None = None) -> None:
        payload = {
            "event": "end",
            "counts": self.counts,
            "finished": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        if extra:
            payload.update(extra)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")

    @property
    def failed(self) -> int:
        return self.counts.get("failed", 0)


def read_ledger(run_dir: Path) -> dict[str, str]:
    """Return ``code -> final status`` for a previous run directory."""
    path = Path(run_dir) / LEDGER_NAME
    if not path.exists():
        return {}
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        code = entry.get("code")
        if code:
            out[str(code)] = str(entry.get("status", ""))
    return out


def pending_from(previous: dict[str, str], universe: Iterable[str]) -> list[str]:
    """Symbols still needing work: anything not previously reported ``ok``.

    ``up_to_date`` counts as done -- the dataset already held that bar.
    """
    done = {code for code, status in previous.items()
            if status in ("ok", "up_to_date", "new_listing")}
    return [code for code in universe if code not in done]


def latest_run_dir(raw_root: Path) -> Path | None:
    """Newest ``run-*`` directory under the raw root, if any."""
    root = Path(raw_root)
    if not root.exists():
        return None
    runs = [p for p in root.iterdir() if p.is_dir() and p.name.startswith("run-")]
    return max(runs, key=lambda p: p.name) if runs else None


def env_flag(name: str, default: bool = False) -> bool:
    """Read a boolean environment flag (``1/true/yes/on``)."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")
