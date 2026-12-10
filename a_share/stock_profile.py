"""Offline A-share instrument profile for the workbench and watchlists.

Build once with ``python -m a_share.stock_profile build``.  The generated CSV is
shipped with the delivery bundle, so the workbench can show stock names and
basic fields without any network access.
"""
from __future__ import annotations

import argparse
import re
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd

PROFILE_PATH = Path(__file__).resolve().parent / "data" / "stock_profile.csv"

PROFILE_COLUMNS = [
    "instrument", "code", "name", "market", "board", "industry",
    "turnover", "pe", "pb", "total_mv", "float_mv", "snapshot_date",
]

SIGNAL_COLUMNS = [
    "rank", "date", "instrument", "code", "name", "market", "board", "industry",
    "score", "$close", "$volume", "$change", "$factor", "$adj_close", "$adj_volume",
    "turnover", "pe", "pb", "float_mv",
]


def _s(v: Any) -> str:
    if v is None or (isinstance(v, float) and v != v):
        return ""
    return str(v).strip()


def to_qlib_code(code: Any) -> str:
    """Normalize baostock/AKShare/plain codes to qlib style (SH600519)."""
    c = _s(code).upper()
    if not c:
        return ""
    for prefix in ("SH.", "SZ.", "BJ."):
        if c.startswith(prefix):
            return c[:2] + c[3:]
    if c.startswith(("SH", "SZ", "BJ")):
        return c
    digits = re.sub(r"\D", "", c)
    if not digits:
        return ""
    digits = digits.zfill(6)
    if digits.startswith(("60", "68", "9")):
        return "SH" + digits
    if digits.startswith(("0", "3")):
        return "SZ" + digits
    if digits.startswith(("4", "8")):
        return "BJ" + digits
    return "SH" + digits


def market_board(instrument: str) -> tuple[str, str]:
    c = to_qlib_code(instrument)
    if c.startswith("SH688"):
        return "上交所", "科创板"
    if c.startswith("SH"):
        return "上交所", "主板"
    if c.startswith("SZ30"):
        return "深交所", "创业板"
    if c.startswith("SZ"):
        return "深交所", "主板"
    if c.startswith("BJ"):
        return "北交所", "北交所"
    return "—", "—"


@lru_cache(maxsize=1)
def load_profiles() -> dict[str, dict[str, str]]:
    if not PROFILE_PATH.exists():
        return {}
    df = pd.read_csv(PROFILE_PATH, dtype=str).fillna("")
    return {r["instrument"]: r.to_dict() for _, r in df.iterrows()}


def profile_for(instrument: str) -> dict[str, str]:
    return load_profiles().get(to_qlib_code(instrument), {})


def enrich_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Attach name/market/board/industry/snapshot fields to signal rows."""
    out: list[dict[str, Any]] = []
    for src in rows:
        row = dict(src)
        instrument = to_qlib_code(row.get("instrument") or row.get("code") or "")
        row["instrument"] = instrument
        p = profile_for(instrument)
        if not row.get("code"):
            row["code"] = instrument[2:] if instrument else ""
        for key in ("name", "market", "board", "industry", "turnover", "pe", "pb",
                    "float_mv", "snapshot_date"):
            if not row.get(key):
                row[key] = p.get(key, "")
        out.append(row)
    return out


def order_signal_columns(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return rows with a stable, reader-friendly column order."""
    cols: list[str] = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    ordered = [c for c in SIGNAL_COLUMNS if c in cols]
    ordered += [c for c in cols if c not in ordered]
    return [{k: r.get(k, "") for k in ordered} for r in rows]


def build_profile(output: Path | None = None, with_spot: bool = True) -> Path:
    """Fetch baostock industry/name + AKShare snapshot, then write the CSV."""
    import baostock as bs

    output = Path(output).expanduser() if output else PROFILE_PATH
    output.parent.mkdir(parents=True, exist_ok=True)

    login = bs.login()
    if login.error_code != "0":
        raise RuntimeError(f"baostock login failed: {login.error_msg}")
    try:
        rs = bs.query_stock_industry()
        raw: list[list[str]] = []
        while rs.error_code == "0" and rs.next():
            raw.append(rs.get_row_data())
    finally:
        bs.logout()

    prof: dict[str, dict[str, str]] = {}
    for update_date, code, name, industry, classification in raw:
        inst = to_qlib_code(code)
        if not inst:
            continue
        market, board = market_board(inst)
        prof[inst] = {
            "instrument": inst,
            "code": inst[2:],
            "name": _s(name),
            "market": market,
            "board": board,
            "industry": re.sub(r"^[A-Z]\d+", "", _s(industry)).strip(),
            "turnover": "", "pe": "", "pb": "", "total_mv": "", "float_mv": "",
            "snapshot_date": _s(update_date),
        }

    if with_spot:
        try:
            import akshare as ak
            spot = ak.stock_zh_a_spot_em()
            for _, r in spot.iterrows():
                inst = to_qlib_code(r.get("代码"))
                if not inst:
                    continue
                market, board = market_board(inst)
                item = prof.setdefault(inst, {
                    "instrument": inst, "code": inst[2:], "name": _s(r.get("名称")),
                    "market": market, "board": board, "industry": "",
                    "turnover": "", "pe": "", "pb": "", "total_mv": "", "float_mv": "",
                    "snapshot_date": "",
                })
                if not item.get("name"):
                    item["name"] = _s(r.get("名称"))
                item["turnover"] = _s(r.get("换手率"))
                item["pe"] = _s(r.get("市盈率-动态"))
                item["pb"] = _s(r.get("市净率"))
                item["total_mv"] = _s(r.get("总市值"))
                item["float_mv"] = _s(r.get("流通市值"))
        except Exception as exc:  # noqa: BLE001 - snapshot is optional
            print(f"[warn] AKShare spot snapshot skipped: {exc}")

    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    for item in prof.values():
        if not item.get("snapshot_date"):
            item["snapshot_date"] = stamp
        else:
            item["snapshot_date"] = f"{item['snapshot_date']} / {stamp}"

    df = pd.DataFrame(list(prof.values()), columns=PROFILE_COLUMNS)
    df = df.sort_values("instrument").reset_index(drop=True)
    df.to_csv(output, index=False, encoding="utf-8-sig")
    load_profiles.cache_clear()
    print(f"profile rows: {len(df)} -> {output}")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="fetch and write stock_profile.csv")
    b.add_argument("--output", help="output CSV path")
    b.add_argument("--no-spot", action="store_true", help="skip AKShare snapshot fields")
    args = parser.parse_args()
    if args.cmd == "build":
        build_profile(args.output, with_spot=not args.no_spot)


if __name__ == "__main__":
    main()
