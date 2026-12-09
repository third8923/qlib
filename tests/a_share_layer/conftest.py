"""Shared fixtures for the A-share layer tests."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


@pytest.fixture
def calendar_dataset(tmp_path: Path) -> Path:
    """A minimal qlib-shaped dataset: only a daily calendar and instruments."""
    root = tmp_path / "cn_data"
    (root / "calendars").mkdir(parents=True)
    (root / "instruments").mkdir()
    days = ["2026-09-29", "2026-09-30", "2026-10-08", "2026-10-09", "2026-12-01"]
    (root / "calendars" / "day.txt").write_text("\n".join(days) + "\n", encoding="utf-8")
    (root / "instruments" / "all.txt").write_text(
        "SH600000\t2020-01-01\t2026-12-01\nSZ000001\t2020-01-01\t2026-12-01\n",
        encoding="utf-8",
    )
    return root


@pytest.fixture
def mlruns_fixture(tmp_path: Path) -> Path:
    """Two experiments with one run each, the second newer and richer."""
    root = tmp_path / "mlruns"
    for exp_id, exp_name in (("111", "a_share_model_lgbm_alpha158_topk50_drop5"),
                             ("222", "a_share_tune_label5d")):
        exp_dir = root / exp_id
        exp_dir.mkdir(parents=True)
        (exp_dir / "meta.yaml").write_text(f"experiment_id: '{exp_id}'\nname: {exp_name}\n",
                                           encoding="utf-8")
    older = root / "111" / "run_old"
    older.mkdir(parents=True)
    (older / "meta.yaml").write_text("run_id: run_old\nstatus: 3\n", encoding="utf-8")
    (older / "metrics").mkdir()
    (older / "metrics" / "IC").write_text("1700000000 0.0100 0\n1700000100 0.0120 1\n",
                                          encoding="utf-8")

    newer = root / "222" / "run_new"
    newer.mkdir(parents=True)
    (newer / "meta.yaml").write_text("run_id: run_new\nstatus: 3\n", encoding="utf-8")
    (newer / "metrics").mkdir()
    (newer / "metrics" / "IC").write_text("1700000200 0.0450 0\n", encoding="utf-8")
    (newer / "metrics" / "Rank IC").write_text("1700000200 0.0300 0\n", encoding="utf-8")
    (newer / "metrics" / "broken").write_text("garbage-without-value\n", encoding="utf-8")
    (newer / "artifacts").mkdir()
    (newer / "artifacts" / "pred.pkl").write_bytes(b"not-a-real-pickle")

    # Make the mtime ordering deterministic instead of relying on write speed.
    import os
    import time

    now = time.time()
    os.utime(older, (now - 600, now - 600))
    os.utime(newer, (now, now))
    return root


@pytest.fixture
def watchlist_csv(tmp_path: Path) -> Path:
    """A three-row watchlist in the format the signal board consumes."""
    path = tmp_path / "signals" / "lgbm_alpha158_2026-11-27.csv"
    path.parent.mkdir(parents=True)
    path.write_text(
        "rank,date,instrument,code,name,market,board,industry,score,$close,$volume,"
        "$change,$factor,$adj_close,$adj_volume,turnover,pe,pb,float_mv,snapshot_date\n"
        "1,2026-11-27,SH600519,600519,贵州茅台,上交所,主板,白酒,0.5123,1680.0,20000,"
        "0.0123,1.0,1680.0,20000,0.25,30.1,8.2,2100000000000,2026-11-28\n"
        "2,2026-11-27,SZ000001,000001,平安银行,深交所,主板,银行,0.4021,11.5,900000,"
        "-0.0045,1.0,11.5,900000,0.55,5.2,0.6,220000000000,2026-11-28\n"
        "3,2026-11-27,SH688111,688111,金山办公,上交所,科创板,软件,0.3311,290.0,15000,"
        "0.0310,1.0,290.0,15000,1.10,88.0,12.4,130000000000,2026-11-28\n",
        encoding="utf-8-sig",
    )
    return path
