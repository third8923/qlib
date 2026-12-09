"""Read-side APIs for the model lab."""
from __future__ import annotations

from typing import Any

from a_share import model_signals
from a_share.models.registry import MODEL_SPECS, STRATEGIES
from a_share.models import zoo


def overview() -> dict[str, Any]:
    out: dict[str, Any] = {
        "models": [spec.ui_dict() for spec in MODEL_SPECS.values()],
        "strategies": [{"id": key, **value} for key, value in STRATEGIES.items()],
        "gpu": zoo.gpu_info(),
        "runs": zoo.list_runs(),
    }
    try:
        out["signal_runs"] = model_signals.list_runs()
        out["model_signals"] = model_signals.list_generated()
    except Exception:  # noqa: BLE001 - the model matrix must render regardless
        out["signal_runs"] = []
        out["model_signals"] = []
    return out


def gpu() -> dict[str, Any]:
    return zoo.gpu_info()


def runs() -> list[dict[str, Any]]:
    return zoo.list_runs()


def signal_runs() -> list[dict[str, Any]]:
    return model_signals.list_runs()


def generated_signals() -> list[dict[str, Any]]:
    return model_signals.list_generated()
