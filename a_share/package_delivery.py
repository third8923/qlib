"""Build a clean, source-only QuantDesk delivery bundle from this working tree.

What it does
------------
1. **Collects** the runtime code: ``qlib`` (with its native extensions), the
   ``a_share`` adaptation layer, ``workbench``, ``live_trading``, ``scripts``
   and the launcher scripts from ``packaging/``.
2. **Excludes** everything that is generated, machine-specific or wasteful:
   ``__pycache__``, ``.pyc``, stock data and signal CSVs, experiment/runtime
   logs (``mlruns``), test fixtures, tuning/walk-forward scratch configs,
   multi-hundred-megabyte data packs and the previous delivery zips.
3. **Stages** the tree under ``delivery/QuantDesk/`` so it can be inspected and
   launched before zipping.
4. **Zips** it to ``delivery/QuantDesk-v<version>.zip`` with a SHA-256 entry in
   ``delivery/交付清单.json``.

The bundle is self-contained except for Python: it ships the cp313 qlib
extensions, so the target machine needs Python 3.13 (the launcher probes for it).

Usage
-----
    python -m a_share.package_delivery                 # stage + zip, auto version
    python -m a_share.package_delivery --version 1.4.0
    python -m a_share.package_delivery --stage-only    # no zip
    python -m a_share.package_delivery --include-data  # also copy the dataset pack
    python -m a_share.package_delivery --list          # show what would be packed
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import zipfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

from a_share._core import paths

# ---------------------------------------------------------------------------
# bundle layout
# ---------------------------------------------------------------------------
REPO_ROOT = paths.REPO_ROOT
PACKAGING_DIR = REPO_ROOT / "packaging"
DELIVERY_DIR = REPO_ROOT / "delivery"
STAGE_DIR = DELIVERY_DIR / "QuantDesk"
MANIFEST = DELIVERY_DIR / "交付清单.json"

BUNDLE_NAME = "QuantDesk"

#: Trees copied verbatim (minus :data:`EXCLUDE_*` matches).
INCLUDE_TREES: tuple[str, ...] = (
    "qlib",
    "a_share",
    "workbench",
    "live_trading",
    "scripts",
)

#: Launcher/support files that come from ``packaging/`` rather than the tree.
PACKAGING_FILES: tuple[str, ...] = (
    "启动工作台.bat",
    "更新数据.bat",
    "python_env.bat",
    "requirements-workbench.txt",
    "requirements-gpu.txt",
    "使用说明.md",
)

#: Directory names skipped anywhere in the tree.
EXCLUDE_DIRS: frozenset[str] = frozenset({
    "__pycache__", ".pytest_cache", ".mypy_cache", ".ipynb_checkpoints",
    ".git", "node_modules", ".trash", "tests", ".cache", "mlruns",
})

#: File suffixes skipped anywhere in the tree.  Data/model/signal artefacts are
#: generated on the target machine and must never leave this one.
EXCLUDE_SUFFIXES: frozenset[str] = frozenset({
    ".pyc", ".pyo", ".pyd.tmp", ".log", ".swp", ".tmp", ".bak",
    ".csv", ".jsonl", ".pkl", ".hd5", ".h5", ".bin", ".npy", ".npz",
    ".parquet", ".feather", ".db", ".sqlite", ".sqlite3",
    ".tar", ".gz", ".zip", ".7z",
})

#: Paths (relative to the repo root) skipped even when they live in an include tree.
EXCLUDE_PATHS: tuple[str, ...] = (
    # Regenerated on first run; the curated configs above stay.
    "a_share/config/walkforward",
    "a_share/config/generated/models",
    # Runtime state and generated market/signal snapshots.
    "a_share/retrain_history.jsonl",
    "a_share/retrain_status.md",
    "a_share/retrain_queue.json",
    "a_share/retrain_state.json",
    "a_share/model_train_summary.json",
    "a_share/signals",
    "a_share/model_logs",
    "a_share/tuning_logs",
    "a_share/walkforward_logs",
    "a_share/data/stock_profile.csv",
    "workbench/tasks.jsonl",
    "workbench/data_packs",
    # Exports are regenerable demo artefacts.
    "workbench/exports",
    # Live-trading runtime state; the shipped configs stay.
    "live_trading/out",
    "live_trading/config/ui_overlay.yaml",
)

#: Large binary artefacts that are delivered separately, never inside the zip.
SEPARATE_ARTEFACTS: tuple[str, ...] = (
    "delivery/cn_data_2026-11-27.tar.gz",
)

DEFAULT_VERSION = "1.4.0"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def _is_excluded(relative: Path) -> bool:
    """True when ``relative`` (repo-root-relative) must stay out of the bundle."""
    if any(part in EXCLUDE_DIRS for part in relative.parts):
        return True
    if relative.suffix.lower() in EXCLUDE_SUFFIXES:
        return True
    posix = relative.as_posix()
    return any(posix == item or posix.startswith(item + "/") for item in EXCLUDE_PATHS)


def _iter_files(root: Path, base: Path) -> Iterable[Path]:
    """Yield files under ``root``, skipping excluded directories early."""
    for dirpath, dirnames, filenames in os.walk(root):
        current = Path(dirpath)
        dirnames[:] = sorted(d for d in dirnames if d not in EXCLUDE_DIRS)
        for name in sorted(filenames):
            candidate = current / name
            if _is_excluded(candidate.relative_to(base)):
                continue
            yield candidate


@dataclass
class Plan:
    """A resolved list of files to copy, plus a summary of what was skipped."""

    files: list[tuple[Path, Path]] = field(default_factory=list)
    skipped_trees: list[str] = field(default_factory=list)
    total_bytes: int = 0

    def add(self, source: Path, destination: Path) -> None:
        self.files.append((source, destination))
        try:
            self.total_bytes += source.stat().st_size
        except OSError:
            pass

    def by_tree(self) -> dict[str, tuple[int, int]]:
        """``tree -> (file count, byte total)`` for the preview table."""
        groups: dict[str, tuple[int, int]] = {}
        for source, relative in self.files:
            name = relative.parts[0]
            count, size = groups.get(name, (0, 0))
            try:
                size += source.stat().st_size
            except OSError:
                pass
            groups[name] = (count + 1, size)
        return groups

    def summary(self) -> dict[str, Any]:
        return {
            "files": len(self.files),
            "size_bytes": self.total_bytes,
            "skipped": list(self.skipped_trees),
        }


def collect_plan() -> Plan:
    """Decide exactly which files go into the bundle.

    Missing include trees are skipped rather than failing the build, so the
    packager also works on a trimmed checkout.
    """
    plan = Plan()

    for tree in INCLUDE_TREES:
        root = REPO_ROOT / tree
        if not root.is_dir():
            plan.skipped_trees.append(f"{tree} (missing)")
            continue
        for source in _iter_files(root, REPO_ROOT):
            plan.add(source, Path(tree) / source.relative_to(root))

    for name in PACKAGING_FILES:
        source = PACKAGING_DIR / name
        if source.is_file():
            plan.add(source, Path(name))
        else:
            plan.skipped_trees.append(f"packaging/{name} (missing)")

    return plan


# ---------------------------------------------------------------------------
# staging
# ---------------------------------------------------------------------------
def stage(plan: Plan, clean: bool = True) -> Path:
    """Copy the planned files into ``delivery/QuantDesk``."""
    if clean and STAGE_DIR.exists():
        shutil.rmtree(STAGE_DIR)
    STAGE_DIR.mkdir(parents=True, exist_ok=True)

    for source, relative in plan.files:
        target = STAGE_DIR / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)

    # Batch files must be CRLF or cmd.exe mangles the Chinese echoes.
    for name in PACKAGING_FILES:
        if name.endswith(".bat"):
            bat = STAGE_DIR / name
            if bat.exists():
                data = bat.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
                bat.write_bytes(data)

    return STAGE_DIR


# ---------------------------------------------------------------------------
# versioning + manifest
# ---------------------------------------------------------------------------
def _existing_versions() -> list[tuple[int, ...]]:
    versions: list[tuple[int, ...]] = []
    for zip_path in DELIVERY_DIR.glob(f"{BUNDLE_NAME}-v*.zip"):
        match = re.fullmatch(rf"{BUNDLE_NAME}-v([\d.]+)\.zip", zip_path.name)
        if match:
            versions.append(tuple(int(x) for x in match.group(1).split(".")))
    return versions


def next_version(existing: list[tuple[int, ...]] | None = None) -> str:
    """Bump the patch component of the highest existing bundle version."""
    versions = _existing_versions() if existing is None else existing
    if not versions:
        return DEFAULT_VERSION
    highest = max(versions, key=lambda v: (v + (0,) * (3 - len(v)))[:3])
    padded = list(highest) + [0] * (3 - len(highest))
    padded[2] += 1
    return ".".join(str(x) for x in padded[:3])


def _read_manifest() -> dict[str, Any]:
    if not MANIFEST.exists():
        return {}
    try:
        data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_manifest(manifest: dict[str, Any]) -> None:
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# zip
# ---------------------------------------------------------------------------
def create_zip(destination: Path, source_dir: Path = STAGE_DIR) -> Path:
    """Zip ``source_dir`` under a single ``QuantDesk/`` top-level folder."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    # compresslevel=6 keeps the ~300 MB mlflow tree reasonable without burning
    # minutes on maximum compression.
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(source_dir.rglob("*")):
            if path.is_file():
                archive.write(path, arcname=Path(BUNDLE_NAME) / path.relative_to(source_dir))
    return destination


def record(destination: Path, *, version: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """Add the finished bundle (and its SHA-256) to the delivery manifest."""
    manifest = _read_manifest()
    entry: dict[str, Any] = {
        "size_bytes": destination.stat().st_size,
        "sha256": sha256_file(destination),
        "version": version,
        "built": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    if extra:
        entry.update(extra)
    manifest[destination.name] = entry
    _write_manifest(manifest)
    return entry


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _print_plan(plan: Plan) -> None:
    print(f"{'tree':24} {'files':>7} {'size':>12}")
    print("-" * 46)
    for tree, (count, size) in sorted(plan.by_tree().items()):
        print(f"{tree:24} {count:>7} {size / 1024:>10.0f} KB")
    print("-" * 46)
    print(f"{'TOTAL':24} {len(plan.files):>7} {plan.total_bytes / 1024 / 1024:>10.1f} MB")
    if plan.skipped_trees:
        print("\nskipped:", ", ".join(plan.skipped_trees))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", help="bundle version, e.g. 1.4.0 (default: bump patch)")
    parser.add_argument("--stage-only", action="store_true", help="stage but do not create a zip")
    parser.add_argument("--no-clean", action="store_true", help="keep an existing staging tree")
    parser.add_argument("--list", action="store_true", help="only show what would be packed")
    parser.add_argument("--include-data", action="store_true",
                        help="also copy the standalone dataset pack into delivery/")
    args = parser.parse_args(argv)

    plan = collect_plan()

    if args.list:
        _print_plan(plan)
        return 0

    if not plan.files:
        print("[error] nothing to pack; is packaging/ present?", file=sys.stderr)
        return 1

    version = args.version or next_version()
    if not re.fullmatch(r"\d+\.\d+\.\d+", version):
        print(f"[error] invalid --version {version!r}; expected e.g. 1.4.0", file=sys.stderr)
        return 1

    print(f"[stage] {len(plan.files)} files, {plan.total_bytes / 1024 / 1024:.1f} MB -> {STAGE_DIR}")
    stage(plan, clean=not args.no_clean)

    if args.include_data and SEPARATE_ARTEFACTS:
        for relative in SEPARATE_ARTEFACTS:
            source = REPO_ROOT / relative
            if source.is_file():
                target = DELIVERY_DIR / source.name
                if source.resolve() != target.resolve():
                    shutil.copy2(source, target)
                print(f"[data] {source.name} ({source.stat().st_size / 1024 / 1024:.0f} MB)")
            else:
                print(f"[data] skipped missing {relative}")

    if args.stage_only:
        print(f"[done] staged at {STAGE_DIR}")
        return 0

    destination = DELIVERY_DIR / f"{BUNDLE_NAME}-v{version}.zip"
    print(f"[zip] {destination}")
    create_zip(destination)
    entry = record(destination, version=version, extra={"files": len(plan.files)})
    print(f"[done] {destination.name}  {entry['size_bytes'] / 1024 / 1024:.1f} MB")
    print(f"       sha256 {entry['sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
