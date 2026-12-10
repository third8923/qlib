"""
Fast full-market A-share baseline bootstrapper for qlib.

Instead of fetching ~5000 symbols one by one, this module installs the daily
community qlib binary release from ``chenditc/investment_data`` (the dataset
recommended by upstream qlib after the official dataset was disabled).  The
release is ~570 MB, covers the whole A-share market, and is published daily.

Every install is transactional:

1. resolve the release and its manifest;
2. download the archive to a temporary directory;
3. verify size + SHA-256 against the manifest;
4. extract into a staging directory;
5. move the old dataset to a timestamped ``*.bak-*`` sibling;
6. swap the staged dataset into place.

If any step fails, the active dataset is untouched.

Usage:
    python -m a_share.data.bootstrap_cn check
    python -m a_share.data.bootstrap_cn install --target_dir ~/.qlib/qlib_data/cn_data

Mainland-China mirror example (ghfast):
    python -m a_share.data.bootstrap_cn install --mirror https://ghfast.top
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

API_LATEST = "https://api.github.com/repos/chenditc/investment_data/releases/latest"
API_TAG = "https://api.github.com/repos/chenditc/investment_data/releases/tags/{tag}"
MARKER_NAME = "_a_share_baseline.json"
CHUNK = 1024 * 1024


def _open_url(url: str, timeout: int = 60, retries: int = 3):
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "qlib-a-share-bootstrap/1.0"})
            return urllib.request.urlopen(request, timeout=timeout)
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if attempt < retries - 1:
                time.sleep(1)
    raise last_error  # type: ignore[misc]


def _apply_mirror(url: str, mirror: str | None) -> str:
    """Prepend a mirror prefix such as https://ghfast.top to a full URL."""
    if not mirror:
        return url
    return f"{mirror.rstrip('/')}/{url}"


def get_release(tag: str | None = None) -> dict[str, Any]:
    url = API_LATEST if not tag else API_TAG.format(tag=tag)
    with _open_url(url) as response:
        return json.load(response)


def _find_asset(release: dict[str, Any], name: str) -> dict[str, Any]:
    for asset in release.get("assets", []):
        if asset.get("name") == name:
            return asset
    raise RuntimeError(f"release {release.get('tag_name')!r} has no asset named {name!r}")


def _download(url: str, dest: Path, mirror: str | None, expect_bytes: int | None = None) -> Path:
    final_url = _apply_mirror(url, mirror)
    print(f"[download] {final_url}", flush=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    t0 = time.time()
    done = 0
    with _open_url(final_url, timeout=180) as response, tmp.open("wb") as fp:
        while True:
            block = response.read(CHUNK)
            if not block:
                break
            fp.write(block)
            done += len(block)
            if done // (64 * CHUNK) != (done - len(block)) // (64 * CHUNK):
                print(f"  {done / 1024 / 1024:.0f} MB", flush=True)
    if expect_bytes and done != expect_bytes:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"size mismatch: downloaded {done} bytes, expected {expect_bytes}")
    tmp.replace(dest)
    print(f"[download] saved {dest.name} ({done / 1024 / 1024:.1f} MB in {time.time() - t0:.0f}s)", flush=True)
    return dest


def _download_parallel(
    url: str,
    dest: Path,
    mirror: str | None,
    total_size: int,
    parts: int = 8,
    retries: int = 3,
) -> Path:
    """Download a large archive in parallel HTTP range requests via curl."""
    final_url = _apply_mirror(url, mirror)
    part_dir = dest.parent / f"{dest.name}.parts"
    part_dir.mkdir(parents=True, exist_ok=True)
    segment = math.ceil(total_size / parts)
    print(f"[download] {final_url} ({parts} parallel parts)", flush=True)

    def fetch(index: int) -> Path:
        start = index * segment
        end = min(start + segment - 1, total_size - 1)
        if start > end:
            return part_dir / f"{index:04d}.empty"
        expected = end - start + 1
        out = part_dir / f"{index:04d}"
        for attempt in range(retries + 1):
            size = out.stat().st_size if out.exists() else 0
            if size > expected:
                out.unlink(missing_ok=True)
                size = 0
            if size == expected:
                return out
            chunk = out.with_name(out.name + ".new")
            try:
                # Resume by requesting only the missing byte range, then append it.
                result = subprocess.run(
                    [
                        "curl",
                        "-L",
                        "--fail",
                        "--silent",
                        "--show-error",
                        "--retry",
                        "2",
                        "--max-time",
                        "3600",
                        "--range",
                        f"{start + size}-{end}",
                        "-o",
                        str(chunk),
                        "-w",
                        "%{http_code}",
                        final_url,
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                if result.stdout.strip() != "206":
                    raise RuntimeError(f"unexpected HTTP status {result.stdout.strip()} for part {index}")
                with chunk.open("rb") as source, out.open("ab") as target:
                    shutil.copyfileobj(source, target)
                chunk.unlink(missing_ok=True)
                size = out.stat().st_size
                if size == expected:
                    return out
                if size > expected:
                    out.unlink(missing_ok=True)
            except Exception as exc:  # noqa: BLE001
                chunk.unlink(missing_ok=True)
                if attempt == retries:
                    raise RuntimeError(f"part {index} failed after {retries + 1} attempts: {exc}") from exc
            if attempt < retries:
                print(f"  part {index} incomplete; resuming", flush=True)

        raise RuntimeError(f"part {index} failed")  # pragma: no cover

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=parts) as executor:
        part_files = list(executor.map(fetch, range(parts)))

    with dest.open("wb") as target:
        for part in part_files:
            if part.name.endswith(".empty"):
                continue
            with part.open("rb") as source:
                shutil.copyfileobj(source, target)
    shutil.rmtree(part_dir, ignore_errors=True)
    actual = dest.stat().st_size
    if actual != total_size:
        dest.unlink(missing_ok=True)
        raise RuntimeError(f"assembled size mismatch: {actual} != {total_size}")
    print(f"[download] saved {dest.name} ({actual / 1024 / 1024:.1f} MB in {time.time() - t0:.0f}s)", flush=True)
    return dest


def fetch_manifest(release: dict[str, Any], mirror: str | None = None) -> dict[str, Any]:
    asset = _find_asset(release, "qlib_bin.manifest.json")
    with _open_url(_apply_mirror(asset["browser_download_url"], mirror)) as response:
        return json.load(response)


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fp:
        for block in iter(lambda: fp.read(4 * CHUNK), b""):
            digest.update(block)
    return "sha256:" + digest.hexdigest()


def read_installed(target_dir: str | Path) -> dict[str, Any] | None:
    marker = Path(target_dir).expanduser() / MARKER_NAME
    if not marker.exists():
        return None
    try:
        return json.loads(marker.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def _safe_extract(archive: Path, dest: Path) -> None:
    dest = dest.resolve()
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar.getmembers():
            target = (dest / member.name).resolve()
            if target != dest and dest not in target.parents:
                raise RuntimeError(f"unsafe tar member: {member.name}")
        try:
            tar.extractall(dest, filter="data")  # Python >= 3.12
        except TypeError:  # pragma: no cover - older Python
            tar.extractall(dest)


def check(target_dir: str | Path, tag: str | None = None, mirror: str | None = None) -> dict[str, Any]:
    release = get_release(tag)
    manifest = fetch_manifest(release, mirror)
    installed = read_installed(target_dir)
    current_tag = installed.get("release_tag") if installed else None
    return {
        "target_dir": str(Path(target_dir).expanduser().resolve()),
        "latest_tag": manifest.get("release_tag") or release.get("tag_name"),
        "latest_trade_date": manifest.get("target_trade_date"),
        "archive_size_mb": round(manifest.get("archive_size_bytes", 0) / 1024 / 1024, 1),
        "installed_tag": current_tag,
        "installed_trade_date": installed.get("target_trade_date") if installed else None,
        "needs_update": current_tag != (manifest.get("release_tag") or release.get("tag_name")),
    }


def install(
    target_dir: str | Path,
    tag: str | None = None,
    mirror: str | None = None,
    force: bool = False,
    concurrency: int = 8,
    resume_dir: str | Path | None = None,
) -> dict[str, Any]:
    target = Path(target_dir).expanduser().resolve()
    release = get_release(tag)
    manifest = fetch_manifest(release, mirror)
    release_tag = manifest.get("release_tag") or release["tag_name"]
    installed = read_installed(target)
    if installed and installed.get("release_tag") == release_tag and not force:
        return {
            "status": "already-current",
            "release_tag": release_tag,
            "target_trade_date": manifest.get("target_trade_date"),
            "target_dir": str(target),
        }

    asset = _find_asset(release, "qlib_bin.tar.gz")
    expect_size = int(manifest.get("archive_size_bytes") or asset.get("size") or 0)
    expect_sha = manifest.get("archive_sha256") or asset.get("digest")
    if not expect_sha:
        raise RuntimeError("manifest does not contain archive_sha256")

    target.parent.mkdir(parents=True, exist_ok=True)
    created_tmp = resume_dir is None
    if resume_dir:
        tmp_root = Path(resume_dir).expanduser().resolve()
        tmp_root.mkdir(parents=True, exist_ok=True)
        print(f"[resume] reusing {tmp_root}", flush=True)
    else:
        tmp_root = Path(tempfile.mkdtemp(prefix="qlib-baseline-", dir=target.parent))
    success = False
    try:
        archive_path = tmp_root / "qlib_bin.tar.gz"
        if concurrency > 1:
            archive = _download_parallel(
                asset["browser_download_url"], archive_path, mirror, expect_size, parts=concurrency
            )
        else:
            archive = _download(asset["browser_download_url"], archive_path, mirror, expect_size)
        actual = sha256_of(archive)
        if actual.lower() != str(expect_sha).lower():
            raise RuntimeError(f"SHA-256 mismatch: got {actual}, expected {expect_sha}")
        print("[verify] SHA-256 OK", flush=True)

        staging = tmp_root / "stage"
        staging.mkdir()
        print("[extract] staging archive", flush=True)
        _safe_extract(archive, staging)
        payload = staging / "qlib_bin"
        if not (payload / "calendars" / "day.txt").exists():
            raise RuntimeError(f"archive does not contain qlib_bin/calendars/day.txt: {payload}")

        marker = {
            "source": "chenditc/investment_data",
            "release_tag": release_tag,
            "target_trade_date": manifest.get("target_trade_date"),
            "archive_sha256": actual,
            "asset_url": asset["browser_download_url"],
            "installed_at": datetime.now(timezone.utc).isoformat(),
        }
        (payload / MARKER_NAME).write_text(json.dumps(marker, ensure_ascii=False, indent=2), encoding="utf-8")

        backup: Path | None = None
        if target.exists() and any(target.iterdir()):
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            backup = target.with_name(f"{target.name}.bak-{stamp}")
            print(f"[swap] backup -> {backup}", flush=True)
            target.rename(backup)

        try:
            payload.rename(target)
        except Exception:
            if backup is not None and backup.exists() and not target.exists():
                backup.rename(target)
            raise

        success = True
        return {
            "status": "installed" if installed is None else "updated",
            "release_tag": release_tag,
            "target_trade_date": manifest.get("target_trade_date"),
            "target_dir": str(target),
            "backup_dir": str(backup) if backup else None,
        }
    finally:
        if created_tmp or success:
            shutil.rmtree(tmp_root, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["check", "install"], help="check latest release or install it")
    parser.add_argument("--target_dir", default="~/.qlib/qlib_data/cn_data")
    parser.add_argument("--tag", default=None, help="install a specific release tag (default: latest)")
    parser.add_argument("--mirror", default=None, help="mirror prefix, e.g. https://ghfast.top")
    parser.add_argument("--force", action="store_true", help="reinstall even if the tag is already installed")
    parser.add_argument("--concurrency", type=int, default=8, help="parallel range requests (1 = single stream)")
    parser.add_argument("--resume", default=None, help="reuse a partially downloaded qlib-baseline-* directory")
    args = parser.parse_args()

    try:
        if args.action == "check":
            result = check(args.target_dir, tag=args.tag, mirror=args.mirror)
        else:
            result = install(
                args.target_dir,
                tag=args.tag,
                mirror=args.mirror,
                force=args.force,
                concurrency=max(1, args.concurrency),
                resume_dir=args.resume,
            )
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(1) from exc

    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
