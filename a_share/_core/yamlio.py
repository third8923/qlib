"""YAML helpers.

qlib workflow configs are hand-edited YAML with anchors/aliases and targeted
comments, so round-tripping must use the ``ruamel.yaml`` round-trip loader with
quotes and wide lines preserved.  Reading small policy/state files only needs
the safe loader.  Both used to be re-created inline in half a dozen modules.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from ruamel.yaml import YAML


def roundtrip_yaml() -> YAML:
    """Round-trip loader/dumper that preserves anchors, quotes and long lines."""
    y = YAML(typ="rt")
    y.preserve_quotes = True
    y.width = 4096
    return y


def safe_yaml() -> YAML:
    """Read-only loader for small config objects (policy, manifests)."""
    return YAML(typ="safe", pure=True)


def load_config_text(text: str) -> Any:
    return roundtrip_yaml().load(text)


def load_config_file(path: Path) -> Any:
    return load_config_text(path.read_text(encoding="utf-8"))


def dump_config_file(doc: Any, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        roundtrip_yaml().dump(doc, fp)
    return path


def load_safe(path: Path, default: Any = None) -> Any:
    """Load a small YAML file, returning ``default`` when it is absent.

    A malformed file raises, matching the previous strict behaviour of the
    callers that needed to fail loudly (``a_share.auto_retrain --policy``).
    """
    if not path.exists():
        return {} if default is None else default
    return safe_yaml().load(path.read_text(encoding="utf-8"))
