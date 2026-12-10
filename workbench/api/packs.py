"""Offline data-pack management: create and inspect portable dataset packs."""
from __future__ import annotations

import hashlib
import json
import tarfile
from datetime import datetime
from pathlib import Path
from typing import Any

from workbench import paths

MANIFEST_NAME = "manifest.json"
_CHUNK = 1 << 20


def sha256(path: Path, chunk: int = _CHUNK) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fp:
        for block in iter(lambda: fp.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def _is_pack(path: Path) -> bool:
    return path.is_file() and (
        path.suffix in (".zip", ".gz") or path.name.endswith(".tar.gz")
    )


def _read_manifest() -> dict[str, Any]:
    path = paths.DATA_PACKS / MANIFEST_NAME
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def list_packs() -> list[dict[str, Any]]:
    if not paths.DATA_PACKS.exists():
        return []
    manifest = _read_manifest()
    out: list[dict[str, Any]] = []
    for path in sorted(paths.DATA_PACKS.iterdir(), key=lambda p: p.stat().st_mtime,
                       reverse=True):
        if not _is_pack(path):
            continue
        stat = path.stat()
        item = {
            "name": path.name,
            "path": str(path),
            "size_bytes": stat.st_size,
            "mtime": datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
        }
        item.update(manifest.get(path.name, {}))
        out.append(item)
    return out


def create_pack(output_name: str | None = None, source: Path | None = None) -> dict[str, Any]:
    """Create a tar.gz pack of the installed qlib dataset with a manifest."""
    src = Path(source).expanduser().resolve() if source else paths.provider_uri()
    if not (src / "calendars" / "day.txt").exists():
        raise RuntimeError(f"not a qlib dataset: {src}")
    paths.DATA_PACKS.mkdir(parents=True, exist_ok=True)
    calendar = (src / "calendars" / "day.txt").read_text(encoding="utf-8").splitlines()
    end = [x.strip() for x in calendar if x.strip()][-1]
    name = output_name or f"cn_data_{end}.tar.gz"
    if not name.endswith(".tar.gz"):
        name += ".tar.gz"

    out = paths.DATA_PACKS / name
    with tarfile.open(out, "w:gz", compresslevel=6) as archive:
        archive.add(src, arcname="cn_data")

    digest = sha256(out)
    manifest = _read_manifest()
    manifest[name] = {
        "sha256": digest,
        "calendar_end": end,
        "created": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source": str(src),
        "size_bytes": out.stat().st_size,
    }
    (paths.DATA_PACKS / MANIFEST_NAME).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {
        "name": name,
        "path": str(out),
        "sha256": digest,
        "calendar_end": end,
        "size_bytes": out.stat().st_size,
    }
