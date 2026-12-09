"""CLI entrypoint used by the workbench model-lab task runner.

Examples:
    python -m a_share.model_cli --list
    python -m a_share.model_cli --model mgt_dee --dry-run
    python -m a_share.model_cli --model xgb_alpha158 --strategy topk50_drop5
    python -m a_share.model_cli --model mgt_dee --overrides '{"n_epochs":20}'
"""
from __future__ import annotations

import argparse
import json

from a_share.models import zoo
from a_share.models.registry import MODEL_SPECS, STRATEGIES


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--list", action="store_true", help="list models/strategies/GPU as JSON")
    p.add_argument("--model", help="registry model id")
    p.add_argument("--strategy", default="topk50_drop5")
    p.add_argument("--market", default="csi300")
    p.add_argument("--overrides", help="JSON dict of model kwargs")
    p.add_argument("--train-start", default="2010-01-01")
    p.add_argument("--train-end", default="2019-12-31")
    p.add_argument("--valid-start", default="2020-01-01")
    p.add_argument("--valid-end", default="2021-12-31")
    p.add_argument("--test-start", default="2022-01-01")
    p.add_argument("--test-end", default="2026-11-27")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    if args.list:
        print(json.dumps({
            "models": [spec.ui_dict() for spec in MODEL_SPECS.values()],
            "strategies": STRATEGIES,
            "gpu": zoo.gpu_info(),
        }, ensure_ascii=False, indent=2))
        return
    if not args.model:
        p.error("--model is required unless --list is used")

    overrides = json.loads(args.overrides) if args.overrides else None
    result = zoo.train_model(
        args.model,
        strategy=args.strategy,
        market=args.market,
        overrides=overrides,
        dry_run=args.dry_run,
        train_start=args.train_start,
        train_end=args.train_end,
        valid_start=args.valid_start,
        valid_end=args.valid_end,
        test_start=args.test_start,
        test_end=args.test_end,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
