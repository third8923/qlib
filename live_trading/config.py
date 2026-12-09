"""Configuration loading for the live-trading subsystem.

All behaviour is driven by YAML so period combinations, indicators, brokers and
risk limits can be changed without touching Python code.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "live_trading" / "config" / "default.yaml"
DEFAULT_BROKERS = REPO_ROOT / "live_trading" / "config" / "brokers.yaml"


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _resolve(path: str | Path) -> Path:
    p = Path(path).expanduser()
    return p if p.is_absolute() else REPO_ROOT / p


def load_yaml(path: str | Path) -> dict[str, Any]:
    with _resolve(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


UI_OVERLAY = DEFAULT_CONFIG.parent / "ui_overlay.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load defaults, the optional UI overlay, then an explicit overlay.

    The UI overlay is applied automatically so the CLI, the task runner and the
    web API all observe the same settings after a user edits them in the
    workbench.  It is intentionally a separate file: the shipped default stays
    untouched and can be restored by deleting the overlay.
    """
    cfg = load_yaml(DEFAULT_CONFIG)
    if path is None and UI_OVERLAY.exists():
        cfg = _deep_merge(cfg, load_yaml(UI_OVERLAY))
    if path:
        cfg = _deep_merge(cfg, load_yaml(path))
    # Resolve all filesystem paths once so the rest of the code can use them.
    cfg["_root"] = str(REPO_ROOT)
    cfg["data"]["cache_dir"] = str(_resolve(cfg["data"]["cache_dir"]))
    for key in ("log_dir", "ledger_file", "signal_export", "order_export",
                "broker_signal_dir"):
        cfg["execution"][key] = str(_resolve(cfg["execution"][key]))
    cfg["broker"]["profiles_file"] = str(_resolve(cfg["broker"]["profiles_file"]))
    return cfg


def load_broker_profile(cfg: dict[str, Any]) -> dict[str, Any]:
    """Return the selected broker profile with safety flags applied."""
    data = load_yaml(cfg["broker"]["profiles_file"])
    profiles = data.get("profiles", {})
    name = cfg["broker"]["profile"]
    if name == "external_qmt" or name not in profiles:
        if not cfg["broker"].get("allow_external_qmt"):
            raise ValueError(
                f"broker profile '{name}' is unavailable; "
                "external/direct QMT access requires allow_external_qmt=true "
                "and written broker approval"
            )
        profile = copy.deepcopy(data.get("external_qmt", {}))
    else:
        profile = copy.deepcopy(profiles[name])
    profile["name"] = name
    profile["dry_run"] = bool(cfg["broker"].get("dry_run", True))
    return profile
