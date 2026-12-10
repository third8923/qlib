"""Print the key metrics of the latest qlib workflow run.

Usage:
    python -m a_share.report_benchmark [--mlruns D:/qlib/mlruns]
"""

from __future__ import annotations

import argparse
from pathlib import Path

from a_share._core import experiments, metrics as metric_vocab, paths, yamlio

# Printed in this exact order: signal quality, then the no-cost and with-cost
# portfolio metrics, then qlib's position/turnover diagnostics.
_WITHOUT_COST = "1day.excess_return_without_cost"
_WITH_COST = "1day.excess_return_with_cost"
REPORT_KEYS = [
    *metric_vocab.SIGNAL_METRICS,
    f"{_WITHOUT_COST}.annualized_return",
    f"{_WITHOUT_COST}.information_ratio",
    f"{_WITHOUT_COST}.max_drawdown",
    f"{_WITH_COST}.annualized_return",
    f"{_WITH_COST}.information_ratio",
    f"{_WITH_COST}.max_drawdown",
    *metric_vocab.REPORT_EXTRA_KEYS,
]


def latest_run(mlruns: Path) -> Path | None:
    """Newest run directory, considering only numeric experiment folders."""
    candidates = [
        run.path
        for run in experiments.iter_runs(mlruns)
        if run.experiment_id.isdigit()
    ]
    return max(candidates, key=lambda p: p.stat().st_mtime) if candidates else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mlruns", default=str(paths.MLRUNS))
    args = parser.parse_args()

    run = latest_run(Path(args.mlruns).expanduser())
    if run is None:
        print("no runs found")
        return

    meta = yamlio.safe_yaml().load((run / "meta.yaml").read_text(encoding="utf-8")) or {}
    # mlflow's file store writes each metric to its own file:
    # "<timestamp> <value> <step>".
    metrics = experiments.read_metrics(run)

    print("run:", run)
    print("status:", meta.get("status"), "start_time:", meta.get("start_time"))
    for key in REPORT_KEYS:
        if key in metrics:
            print(f"{key}: {metrics[key]:.6f}")
    others = sorted(k for k in metrics if k not in REPORT_KEYS)
    if others:
        print("other metrics:", ", ".join(others))


if __name__ == "__main__":
    main()
