"""Download only the locked files and publish a complete local directory atomically."""

import fcntl
import hashlib
import shutil
import time
import urllib.request as http
from concurrent.futures import ThreadPoolExecutor
from http.client import IncompleteRead
from pathlib import Path

from catalog import verify_entry

BLOCK = 4 * 1024 * 1024


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while data := f.read(BLOCK):
            h.update(data)
    return h.hexdigest()


def transfer(url, part, size):
    start = part.stat().st_size if part.exists() else 0
    if start == size:
        return
    if start > size:
        raise ValueError("Oversized partial file")
    request = http.Request(url, headers={"Range": f"bytes={start}-"} if start else {})
    with http.urlopen(request, timeout=90) as response:
        if response.status == 200:
            start = 0
        elif (
            response.status != 206
            or response.headers.get("Content-Range") != f"bytes {start}-{size - 1}/{size}"
        ):
            raise OSError("Invalid range in download")
        remaining = size - start
        with part.open("ab" if start else "wb") as dst:
            while data := response.read(min(remaining + 1, BLOCK)):
                remaining -= len(data)
                if remaining < 0:
                    raise ValueError("Download larger than the lock")
                dst.write(data)
            if remaining:
                raise OSError("Incomplete download")


def fetch(row, name, staging):
    meta = row["files"][name]
    dst = staging / name
    part = staging / (name + ".part")
    if part.is_symlink() or dst.is_symlink():
        raise ValueError("Refusing a symlink in the download cache")
    if dst.is_file() and dst.stat().st_size == meta["size"] and digest(dst) == meta["sha256"]:
        return
    url = f"https://huggingface.co/{row['repo']}/resolve/{row['revision']}/{name}"
    for attempt in range(3):
        try:
            transfer(url, part, meta["size"])
            if part.stat().st_size != meta["size"] or digest(part) != meta["sha256"]:
                part.unlink()
                raise OSError("Checksum mismatch")
            part.chmod(0o644)
            part.replace(dst)
            print("Verified", name, flush=True)
            return
        except (OSError, IncompleteRead):
            if attempt == 2:
                raise RuntimeError(
                    f"Cannot verify {name}. Check network and storage, then retry."
                ) from None
            time.sleep(2**attempt)


def cached(row, cache):
    verify_entry(row)
    return snapshot(row, cache)


def snapshot(row, cache, *, reserve=0):
    """Publish only a previously verified flat lock with a safe cache key."""
    import re

    if not re.fullmatch("[0-9a-f]{40}", row["revision"]) or any(
        not re.fullmatch("[A-Za-z0-9][A-Za-z0-9_.-]*", n) for n in row["files"]
    ):
        raise ValueError("Unexpected snapshot path")
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True, mode=0o700)
    key = row["revision"]
    target = cache / key
    stage = cache / (key + ".partial")
    with (cache / (key + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if any(p.is_symlink() for p in (stage, target)):
            raise ValueError("Refusing a symlinked cache directory")
        if target.is_dir():
            # The container remeasures every byte against the independently pinned root.
            if set(p.name for p in target.iterdir()) != set(row["files"]):
                raise ValueError("Incomplete cache. Choose a new --cache directory.")
            return target
        stage.mkdir(exist_ok=True, mode=0o755)
        names = sorted(row["files"], key=lambda n: -row["files"][n]["size"])
        valid = set(names) | {n + ".part" for n in names}
        if any(f.name not in valid or not f.is_file() or f.is_symlink() for f in stage.iterdir()):
            raise ValueError("Unexpected staging files")
        needed = sum(
            max(
                0,
                row["files"][n]["size"]
                - max(
                    [0]
                    + [f.stat().st_size for f in [stage / n, stage / (n + ".part")] if f.exists()]
                ),
            )
            for n in names
        )
        if needed and shutil.disk_usage(cache).free < needed + reserve:
            raise ValueError(
                f"Model cache needs at least {(needed + reserve) / 1e9:.1f} GB of free space"
            )
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(lambda n: fetch(row, n, stage), names))
        if {f.name for f in stage.iterdir()} != set(names):
            raise ValueError("Unexpected files in staging")
        stage.chmod(0o755)
        stage.rename(target)
    return target
