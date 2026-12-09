"""Weekly/monthly full-baseline calibration for an incrementally updated dataset.

The daily updater is fast but derives prices from a live vendor.  This tool
downloads the upstream full ``qlib_bin.tar.gz`` into a staging directory,
compares it against the installed dataset, and records a report.  It never
touches the live dataset unless ``--apply`` is explicitly passed.

Usage:
    python -m a_share.data.calibrate_full --mirror https://gh-proxy.com --sample 200
    python -m a_share.data.calibrate_full --use_local D:/some/qlib_bin --sample 50
    python -m a_share.data.calibrate_full --apply            # replace live data after check
"""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from a_share.data.data_state import write_state

COMPARE_FIELDS = [
    "open",
    "high",
    "low",
    "close",
    "volume",
    "amount",
    "factor",
    "change",
    "adjclose",
    "vwap",
]
REL_TOL = {
    "open": 2e-3,
    "high": 2e-3,
    "low": 2e-3,
    "close": 2e-3,
    "volume": 5e-3,
    "amount": 5e-3,
    "factor": 1e-4,
    "change": 1e-3,
    "adjclose": 2e-3,
    "vwap": 2e-3,
}


def _calendar(path: Path) -> list[str]:
    return [x.strip() for x in (path / "calendars" / "day.txt").read_text(encoding="utf-8").splitlines() if x.strip()]


def _series(path: Path, code: str, field: str, calendar: list[str]) -> pd.Series:
    values = np.fromfile(path / "features" / code / f"{field}.day.bin", dtype="<f4")
    if values.size < 2:
        return pd.Series(dtype=float)
    start = int(values[0])
    data = values[1:]
    return pd.Series(data, index=calendar[start : start + len(data)])


def compare(live: Path, reference: Path, sample: int | None = None) -> dict[str, Any]:
    live_cal = _calendar(live)
    ref_cal = _calendar(reference)
    common_cal = sorted(set(live_cal) & set(ref_cal))
    live_inst = live / "instruments" / "all.txt"
    ref_inst = reference / "instruments" / "all.txt"
    live_codes: set[str] = set()
    ref_codes: set[str] = set()
    if live_inst.exists():
        live_codes = {line.split("\t")[0].lower() for line in live_inst.read_text(encoding="utf-8").splitlines() if line}
    if ref_inst.exists():
        ref_codes = {line.split("\t")[0].lower() for line in ref_inst.read_text(encoding="utf-8").splitlines() if line}
    common_codes = sorted(live_codes & ref_codes)
    one_sided = sorted(live_codes ^ ref_codes)
    if sample and sample < len(common_codes):
        step = max(1, len(common_codes) // sample)
        common_codes = common_codes[::step][:sample]
    # Keep a few one-sided symbols so new listings/delistings are visible.
    codes = common_codes + one_sided[: min(len(one_sided), max(0, (sample or 0) // 10))]

    rows: list[dict[str, Any]] = []
    bad = 0
    for code in codes:
        row: dict[str, Any] = {"symbol": code.upper(), "fields": {}}
        for field in COMPARE_FIELDS:
            lp = live / "features" / code / f"{field}.day.bin"
            rp = reference / "features" / code / f"{field}.day.bin"
            if not lp.exists() or not rp.exists():
                row["fields"][field] = {"status": "missing"}
                bad += 1
                continue
            a = _series(live, code, field, live_cal)
            b = _series(reference, code, field, ref_cal)
            common = sorted(set(a.index) & set(b.index) & set(common_cal))
            if not common:
                row["fields"][field] = {"status": "no_overlap"}
                continue
            av, bv = a.reindex(common).to_numpy(dtype=float), b.reindex(common).to_numpy(dtype=float)
            valid = np.isfinite(av) & np.isfinite(bv)
            av, bv = av[valid], bv[valid]
            if av.size == 0:
                row["fields"][field] = {"status": "empty"}
                continue
            denom = np.maximum(np.abs(bv), 1e-8)
            rel = np.abs(av - bv) / denom
            worst = float(rel.max())
            ok = worst <= REL_TOL[field]
            if not ok:
                bad += 1
            row["fields"][field] = {
                "status": "ok" if ok else "diff",
                "max_rel": round(worst, 6),
                "mean_rel": round(float(rel.mean()), 8),
                "days": int(av.size),
            }
        rows.append(row)

    return {
        "live_calendar_end": live_cal[-1] if live_cal else None,
        "reference_calendar_end": ref_cal[-1] if ref_cal else None,
        "live_calendar_days": len(live_cal),
        "reference_calendar_days": len(ref_cal),
        "common_calendar_days": len(common_cal),
        "symbols_compared": len(rows),
        "field_mismatches": bad,
        "status": "ok" if bad == 0 else "warn",
        "symbols": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--target_dir", default="~/.qlib/qlib_data/cn_data")
    parser.add_argument("--use_local", default=None, help="compare against an existing dataset instead of downloading")
    parser.add_argument("--mirror", default=None)
    parser.add_argument("--tag", default=None)
    parser.add_argument("--sample", type=int, default=200)
    parser.add_argument("--apply", action="store_true", help="replace the live dataset with the reference after check")
    parser.add_argument("--keep_stage", action="store_true")
    args = parser.parse_args()

    from a_share.data import bootstrap_cn

    live = Path(args.target_dir).expanduser().resolve()
    temp_root = live.parent / f".qlib-calibrate-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    stage = temp_root / "dataset"
    if args.use_local:
        reference = Path(args.use_local).expanduser().resolve()
        downloaded: dict[str, Any] = {"status": "local"}
    else:
        if temp_root.exists():
            shutil.rmtree(temp_root)
        temp_root.mkdir(parents=True)
        print(f"[download] full baseline -> {stage}", flush=True)
        downloaded = bootstrap_cn.install(
            stage,
            tag=args.tag,
            mirror=args.mirror,
            force=True,
            concurrency=8,
        )
        reference = stage

    print(f"[compare] {live} vs {reference}, sample={args.sample}", flush=True)
    report = compare(live, reference, sample=args.sample)
    report["checked_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    report["download"] = downloaded
    report["reference"] = str(reference)
    report["applied"] = False

    if args.apply and report["status"] == "ok" and not args.use_local:
        backup = live.with_name(live.name + ".bak-" + datetime.now().strftime("%Y%m%d-%H%M%S"))
        live.rename(backup)
        try:
            reference.rename(live)
        except Exception:
            backup.rename(live)
            raise
        report["applied"] = True
        report["backup_dir"] = str(backup)
        print(f"[apply] installed calibrated dataset, backup -> {backup}", flush=True)
    elif args.apply:
        print("[apply] skipped: comparison has mismatches or --use_local was given", flush=True)

    report_path = live / "calibration_report.json"
    if live.exists():
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        write_state(
            live,
            {
                "version": 1,
                "mode": "full_calibration",
                "last_trade_date": report["live_calendar_end"],
                "baseline_tag": downloaded.get("release_tag"),
                "status": "ok" if report["applied"] else report["status"],
                "rows": report["symbols_compared"],
                "failed": report["field_mismatches"],
            },
        )
    print(json.dumps({k: v for k, v in report.items() if k != "symbols"}, ensure_ascii=False, indent=2), flush=True)

    if not args.use_local and not args.keep_stage:
        shutil.rmtree(temp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
