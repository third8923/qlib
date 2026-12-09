"""Export a tradable daily watchlist from a finished qlib benchmark run.

The workflow run already stores ``pred.pkl`` (scores for every instrument on
every test date).  This module takes the latest date, applies conservative
A-share execution filters (no trading when suspended or near price limits),
and writes a ranked CSV.

The quote-loading and normalization helpers live in :mod:`a_share._core.dataset`
because ``a_share.model_signals`` and ``a_share.repair_signal_prices`` need the
exact same behaviour; they are re-exported here so existing imports keep working.

Usage:
    python -m a_share.predict_latest --topk 50
    python -m a_share.predict_latest --run_id <rid> --output D:/qlib/watchlist.csv
    python -m a_share.predict_latest --no-filter
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from a_share._core import dataset, experiments, paths
from a_share.stock_profile import enrich_rows, order_signal_columns

REPO_ROOT = paths.REPO_ROOT
DEFAULT_MLRUNS = paths.MLRUNS

# Re-exported helpers (unchanged import paths for downstream callers).
QUOTE_FIELDS = dataset.QUOTE_FIELDS
load_quotes = dataset.load_quotes
to_display_quotes = dataset.to_display_quotes


def find_run(mlruns: Path, run_id: str | None) -> Path:
    """Resolve a run directory by id, or the newest *usable* run.

    "Newest" must mean "newest run that has a ``pred.pkl``": interrupted
    trainings and qlib's teardown recorder leave empty run directories, and
    picking one of those made the default ``python -m a_share.predict_latest``
    (and the workbench's predict button) fail with "missing prediction artifact"
    even though perfectly good runs existed a second earlier.
    """
    if run_id:
        return experiments.find_run(run_id, mlruns).path
    for run in experiments.list_runs(mlruns):
        if run.has_pred():
            return run.path
    # Fall back to the newest run at all: its absence of pred.pkl gives a
    # clearer error than "no runs found".
    run = experiments.latest_run(mlruns)
    if run is None:
        raise FileNotFoundError(f"no runs found under {mlruns}")
    return run.path


def load_latest_scores(run: Path) -> tuple[pd.DataFrame, str]:
    return dataset.load_latest_scores(run)


def board_limit_pct(code: str, default: float) -> float:
    """Price-limit band by board; ``default`` is the main-board band."""
    return dataset.board_limit_pct(code, default)


def apply_filters(
    cross: pd.DataFrame,
    date: str,
    provider_uri: str,
    limit_pct: float,
) -> pd.DataFrame:
    """Drop suspended and near-limit names using baseline daily fields."""
    return dataset.filter_tradable(cross, date, provider_uri, limit_pct)


def select_topk(
    cross: pd.DataFrame,
    date: str,
    *,
    topk: int,
    provider_uri: str,
    limit_pct: float = 0.098,
    no_filter: bool = False,
) -> tuple[pd.DataFrame, str]:
    """Pick the top ``topk`` tradable names and return display-ready rows.

    Returns the selected frame (with rank/date inserted, profile-enriched and
    column-ordered) plus the signal date.  Shared by the CLI below and by
    :mod:`a_share.model_signals` so both produce byte-identical watchlists.
    """
    if no_filter:
        selected = cross.head(topk).copy()
        quotes = dataset.load_quotes([str(x) for x in selected.index], date, provider_uri)
        selected = selected.join(quotes, how="left")
    else:
        selected = dataset.filter_tradable(cross, date, provider_uri, limit_pct).head(topk).copy()
    selected = dataset.to_display_quotes(selected)

    # Restore the instrument id before writing (the score index is a MultiIndex
    # with datetime removed, so `instrument` currently sits in the index).
    if [str(x) for x in selected.index.names if x is not None]:
        selected = selected.reset_index()
    selected.insert(0, "rank", range(1, len(selected) + 1))
    selected.insert(1, "date", date)
    ordered = order_signal_columns(enrich_rows(selected.to_dict("records")))
    return pd.DataFrame(ordered), date


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run_id", help="mlflow run id; default: most recent run")
    parser.add_argument("--mlruns", default=str(DEFAULT_MLRUNS))
    parser.add_argument("--topk", type=int, default=50)
    parser.add_argument("--output",
                        help="output CSV path; default: a_share/signals/watchlist_<date>.csv")
    parser.add_argument("--provider_uri", default=paths.DEFAULT_PROVIDER_URI)
    parser.add_argument("--limit_pct", type=float, default=0.098,
                        help="conservative ±9.8%% filter")
    parser.add_argument("--no-filter", action="store_true",
                        help="skip suspension/limit filters")
    args = parser.parse_args()

    run = find_run(Path(args.mlruns).expanduser(), args.run_id)
    cross, date = load_latest_scores(run)
    selected, date = select_topk(
        cross, date,
        topk=args.topk,
        provider_uri=args.provider_uri,
        limit_pct=args.limit_pct,
        no_filter=args.no_filter,
    )
    output = (Path(args.output).expanduser() if args.output
              else paths.SIGNALS_DIR / f"watchlist_{date}.csv")
    dataset.save_signal_csv(selected, output)

    print(f"run: {run}")
    print(f"date: {date}; universe scored: {len(cross)}; selected: {len(selected)}")
    print(f"output: {output}")
    print(selected.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
