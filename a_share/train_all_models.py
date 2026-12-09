"""Train every registry model and generate one real-signal example per run.

Designed for the packaged delivery: everything (runs, metrics, watchlists)
lands inside QuantDesk so the workbench can show reproducible examples.

Usage:
    python -m a_share.train_all_models
    python -m a_share.train_all_models --models transformer_alpha158_ts gru_alpha158_ts
    python -m a_share.train_all_models --skip-trained
"""
from __future__ import annotations

import argparse
import json
import traceback
from datetime import datetime
from typing import Any

from a_share import model_signals
from a_share._core import paths
from a_share.models import zoo
from a_share.models.registry import MODEL_SPECS

REPO_ROOT = paths.REPO_ROOT
SUMMARY = paths.MODEL_TRAIN_SUMMARY

# Practical epoch budgets: the GPU is a Quadro RTX 4000 8GB and qlib's TS
# dataset loads on CPU single-threaded, so cap epochs to keep runs reproducible
# within a reasonable time while still learning a real signal.
NEURAL_OVERRIDES: dict[str, dict] = {
    "gru_alpha158_ts": {"n_epochs": 12, "early_stop": 4, "batch_size": 4096},
    "transformer_alpha158_ts": {"n_epochs": 12, "early_stop": 4, "batch_size": 4096},
    "mgt_dee": {"n_epochs": 12, "early_stop": 4, "batch_size": 4096,
                "hidden_size": 48, "nhead": 4, "num_layers": 2},
}


def _already_trained(model_id: str) -> bool:
    for r in zoo.list_runs():
        if r.get("model_id") == model_id and r.get("IC"):
            return True
    return False


def train_one(model_id: str, *, topk: int = 30) -> dict:
    spec = zoo.get_spec(model_id)
    overrides = dict(spec.params or {})
    overrides.update(NEURAL_OVERRIDES.get(model_id, {}))
    result: dict = {"model_id": model_id, "started": datetime.now().isoformat(timespec="seconds")}
    try:
        run = zoo.train_model(
            model_id, strategy="topk50_drop5", market="csi300",
            overrides=overrides,
        )
        result.update({"status": "ok", "run_id": run.get("run_id", ""),
                       "metrics": run.get("metrics", {}), "log": run.get("log", "")})
    except Exception as exc:  # noqa: BLE001
        result.update({"status": "failed", "error": str(exc),
                       "trace": traceback.format_exc()[-1500:]})
        return result

    # Generate a real signal example from this run's pred.pkl.
    rid = result.get("run_id", "")
    if rid:
        try:
            sig = model_signals.generate_signal(
                rid, model_id=model_id, topk=topk, strategy="topk50_drop5",
            )
            result["signal"] = {k: sig.get(k) for k in ("file", "date", "rows", "avg_score", "up_count")}
        except Exception as exc:  # noqa: BLE001
            result["signal_error"] = str(exc)
    result["finished"] = datetime.now().isoformat(timespec="seconds")
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", nargs="*", help="specific model ids; default: all")
    p.add_argument("--skip-trained", action="store_true")
    p.add_argument("--topk", type=int, default=30)
    args = p.parse_args()

    ids = args.models or list(MODEL_SPECS)
    results: list[dict] = []
    for mid in ids:
        if args.skip_trained and _already_trained(mid):
            results.append({"model_id": mid, "status": "skipped", "reason": "already has metrics"})
            print(f"[skip] {mid}", flush=True)
            continue
        print(f"[train] {mid} ...", flush=True)
        res = train_one(mid, topk=args.topk)
        status = res.get("status")
        ic = (res.get("metrics") or {}).get("IC", "")
        print(f"  -> {status} IC={ic} signal={res.get('signal', {}).get('file', res.get('signal_error', '-'))}", flush=True)
        results.append(res)
        SUMMARY.parent.mkdir(parents=True, exist_ok=True)
        SUMMARY.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
