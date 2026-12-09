"""
End-to-end verification for the A-share dataset.

Checks:
  1. CSV schema and normalization (first close == 1, factor finite, change sane)
  2. qlib binary dataset can be initialized and features loaded
  3. CNExchange can be instantiated from a config dict (limits + T+1)

Usage:
    python -m a_share.examples.verify --raw_dir ~/.qlib/a_share_raw
    python -m a_share.examples.verify --qlib_dir ~/.qlib/qlib_data/cn_data --check_data
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Fallback for environments without compiled qlib Cython extensions (e.g. Windows
# without MSVC Build Tools).  No-op when the compiled modules are present.
def _bootstrap() -> None:
    try:
        from a_share.compat.purepy_libs import install

        install()
    except Exception:  # noqa: BLE001
        pass


_bootstrap()

REQUIRED_COLS = [
    "date",
    "symbol",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "factor",
    "change",
    "limit_up_pct",
    "limit_dn_pct",
]


def check_csv(raw_dir: str | Path) -> dict:
    """Validate generated raw CSVs."""
    raw_dir = Path(raw_dir).expanduser().resolve()
    files = sorted(raw_dir.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV in {raw_dir}")

    report: dict = {"files": len(files), "problems": [], "sample": None}
    for path in files[:50]:  # check up to 50 for speed
        df = pd.read_csv(path)
        missing = set(REQUIRED_COLS) - set(df.columns)
        if missing:
            report["problems"].append(f"{path.name}: missing cols {missing}")
            continue
        if df.empty:
            report["problems"].append(f"{path.name}: empty")
            continue
        first_close = float(df["close"].dropna().iloc[0]) if df["close"].notna().any() else np.nan
        if not np.isclose(first_close, 1.0, rtol=1e-6):
            report["problems"].append(f"{path.name}: first close {first_close:.6f} != 1.0")
        if not np.isfinite(df["factor"].dropna()).all():
            report["problems"].append(f"{path.name}: non-finite factor")
        if df["change"].abs().max() > 1.5:
            report["problems"].append(f"{path.name}: change out of range {df['change'].abs().max()}")
        if report["sample"] is None:
            report["sample"] = {
                "file": path.name,
                "rows": len(df),
                "first_close": round(first_close, 6),
                "factor_min": round(float(df["factor"].min()), 8),
                "limit_up_values": sorted(df["limit_up_pct"].unique().tolist()),
            }
    report["ok"] = len(report["problems"]) == 0
    return report


def check_qlib_data(qlib_dir: str | Path) -> dict:
    """Initialize qlib and read back a few features."""
    import qlib
    from qlib.constant import REG_CN
    from qlib.data import D

    qlib_dir = Path(qlib_dir).expanduser().resolve()
    # kernels=1 avoids multiprocessing spawn issues on restricted/Windows envs.
    qlib.init(
        provider_uri=str(qlib_dir),
        region=REG_CN,
        expression_cache=None,
        dataset_cache=None,
        kernels=1,
    )

    cal = D.calendar()
    # Default D.instruments() returns market names; read the actual codes from
    # instruments/all.txt to build a sample list.
    all_txt = Path(qlib_dir) / "instruments" / "all.txt"
    codes: list[str] = []
    if all_txt.exists():
        for line in all_txt.read_text(encoding="utf-8").splitlines():
            parts = line.split("\t")
            if parts and parts[0]:
                codes.append(parts[0].strip().upper())
    report = {
        "calendar_len": len(cal),
        "calendar_first": str(cal[0].date()) if len(cal) else None,
        "calendar_last": str(cal[-1].date()) if len(cal) else None,
        "instruments": len(codes),
    }
    sample = codes[:1]
    if sample:
        try:
            fields = ["$close", "$factor", "$change", "$limit_up_pct", "$limit_dn_pct"]
            df = D.features(sample, fields)
            report["features_loaded"] = True
            report["feature_shape"] = list(df.shape)
            # reset_index so JSON keys become plain strings, not (inst, dt) tuples
            report["feature_head"] = df.head(2).reset_index().astype(str).to_dict("records")
        except Exception as exc:  # noqa: BLE001
            report["features_loaded"] = False
            report["feature_error"] = f"{type(exc).__name__}: {exc}"
    return report


def check_exchange_config(qlib_dir: str | Path | None = None) -> dict:
    """Verify CNExchange can be built from workflow-style config."""
    import qlib
    from qlib.constant import REG_CN
    from qlib.utils import init_instance_by_config
    from qlib.backtest.exchange import Exchange

    # Exchange needs C.trade_unit etc., which requires qlib.init first.
    if qlib_dir and Path(qlib_dir).expanduser().exists():
        qlib.init(
            provider_uri=str(Path(qlib_dir).expanduser()),
            region=REG_CN,
            expression_cache=None,
            dataset_cache=None,
            kernels=1,
        )
    else:
        # Minimal init without data: region presets still get registered.
        qlib.init(region=REG_CN, kernels=1)

    cfg = {
        "class": "CNExchange",
        "module_path": "a_share.exchange.cn_exchange",
        "kwargs": {
            "enforce_t1": True,
            "use_board_limits": True,
            "open_cost": 0.00026,
            "close_cost": 0.00076,
            "start_time": "2022-01-04",
            "end_time": "2022-01-20",
            "codes": ["SH600519"],
        },
    }
    try:
        ex = init_instance_by_config(cfg, accept_types=Exchange)
        return {
            "ok": True,
            "class": type(ex).__name__,
            "enforce_t1": getattr(ex, "enforce_t1", None),
            "limit_threshold": getattr(ex, "limit_threshold", None),
            "all_fields_contain_limit": any("limit" in f for f in getattr(ex, "all_fields", [])),
        }
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify A-share dataset")
    parser.add_argument("--raw_dir", default="~/.qlib/a_share_raw")
    parser.add_argument("--qlib_dir", default="~/.qlib/qlib_data/cn_data")
    parser.add_argument("--check_data", action="store_true", help="also init qlib and read features")
    args = parser.parse_args()

    print("== CSV schema check ==")
    print(_dump(check_csv(args.raw_dir)))
    print("\n== Exchange config check ==")
    print(_dump(check_exchange_config(args.qlib_dir if args.check_data else None)))
    if args.check_data:
        print("\n== qlib binary data check ==")
        print(_dump(check_qlib_data(args.qlib_dir)))


def _dump(obj: dict) -> str:
    import json

    return json.dumps(obj, indent=2, ensure_ascii=False, default=str)


if __name__ == "__main__":
    main()
