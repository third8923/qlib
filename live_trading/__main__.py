"""CLI: python -m live_trading {scan|loop|brokers|demo}"""
from __future__ import annotations

import argparse
import json
from typing import Any

from live_trading.config import load_broker_profile, load_config, load_yaml
from live_trading.engine import LiveTradingEngine


def _demo(cfg: dict[str, Any]) -> None:
    """End-to-end smoke test with synthetic bars and paper broker."""
    cfg["signal"]["source"] = "synthetic"
    cfg["data"]["provider"] = "synthetic"
    cfg["data"]["seed"] = 86      # seed 86 produces a clean golden-cross demo
    cfg["broker"]["profile"] = "paper"
    engine = LiveTradingEngine(cfg)
    candidate = {
        "symbol": "600519", "code": "600519", "market": "SH",
        "qlib_code": "sh600519", "name": "贵州茅台(演示)",
        "votes": 6, "model_count": 7, "vote_ratio": 0.857,
        "score": 0.9, "rank": 1, "close": "", "models": [],
        "is_st": "0", "is_bse": "0",
    }
    scanned = engine.scan(candidate)
    decision = engine.decide(scanned, trade_date="2026-12-09")
    print(json.dumps({
        "buy": scanned["buy"], "sell": scanned["sell"],
        "decision": decision, "account": engine.broker.account(),
    }, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["scan", "loop", "brokers", "demo"])
    parser.add_argument("--config", default=None, help="YAML overlay config")
    args = parser.parse_args()
    cfg = load_config(args.config)

    if args.command == "brokers":
        data = load_yaml(cfg["broker"]["profiles_file"])
        print(json.dumps(data, ensure_ascii=False, indent=2))
        return
    if args.command == "demo":
        _demo(cfg)
        return
    engine = LiveTradingEngine(cfg)
    profile = load_broker_profile(cfg)
    print(f"[live_trading] broker={profile.get('name', profile.get('broker'))} "
          f"channel={profile.get('channel')} dry_run={profile.get('dry_run')}")
    if args.command == "loop":
        engine.run_loop()
    else:
        print(json.dumps(engine.run_once(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
