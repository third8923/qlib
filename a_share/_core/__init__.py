"""Shared infrastructure for the A-share adaptation layer.

This package is deliberately private (leading underscore): it holds the
low-level helpers that every ``a_share`` entry point and the workbench used to
duplicate -- path layout, YAML/CSV/JSONL I/O, mlflow run discovery, trading
calendar math and subprocess launching.

Entry points import from here; nothing here imports an entry point, so the
dependency direction stays acyclic::

    a_share.{tune,walk_forward,auto_retrain,...}  ->  a_share._core  ->  stdlib
    workbench.{app,api.*}                         ->  a_share._core
"""

from __future__ import annotations

__all__ = [
    "dates",
    "dataset",
    "experiments",
    "metrics",
    "paths",
    "proc",
    "tabular",
    "yamlio",
]
