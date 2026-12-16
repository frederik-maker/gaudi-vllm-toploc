"""Install the small FLOP codec subset from the public amd64 image. No layer is executed."""

import hashlib
import io
import json
import sys
import tarfile
import urllib.request as http
from pathlib import Path
from tempfile import TemporaryDirectory

BASE = Path(__file__).resolve().parent
ROOT = BASE / "_flop"
LOCK = json.loads((BASE / "runtime.lock.json").read_text())
REPO = "flop-labs/flop-core/miner-vllm-toploc"
FILES = {k: v for layer in LOCK["layers"] for k, v in layer["files"].items()}


def verify(root):
    for name, digest in FILES.items():
        path = root / name
        if (
            not path.resolve().is_relative_to(root)
            or path.is_symlink()
            or hashlib.sha256(path.read_bytes()).hexdigest() != digest
        ):
            raise RuntimeError("Module mismatch: " + name)
    if root.is_symlink() or {
        str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()
    } != set(FILES):
        raise RuntimeError("Unexpected runtime files")


def activate():
    verify(ROOT)
    sys.dont_write_bytecode = True
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))


def fetch():
    if ROOT.exists():
        verify(ROOT)
        return
    if LOCK["image"] != "ghcr.io/" + REPO:
        raise RuntimeError("Unexpected source")
    url = "https://ghcr.io/token?service=ghcr.io&scope=repository:" + REPO + ":pull"
    with http.urlopen(url, timeout=30) as r:
        token = json.loads(r.read(65536))["token"]

    def read(kind, digest):
        req = http.Request(
            "https://ghcr.io/v2/" + REPO + "/" + kind + "/" + digest,
            headers={
                "Accept": "application/vnd.oci.image.manifest.v1+json,application/vnd.docker.distribution.manifest.v2+json"
            },
        )
        req.add_unredirected_header("Authorization", "Bearer " + token)
        with http.urlopen(req, timeout=30) as r:
            data = r.read(2**20 + 1)
        if len(data) > 2**20 or "sha256:" + hashlib.sha256(data).hexdigest() != digest:
            raise RuntimeError("Registry digest mismatch")
        return data

    manifest = json.loads(read("manifests", LOCK["manifest"]))
    with TemporaryDirectory(dir=BASE) as tmp:
        root = Path(tmp) / "runtime"
        for layer in LOCK["layers"]:
            if manifest["layers"][layer["index"]]["digest"] != layer["digest"]:
                raise RuntimeError("Layer mismatch")
            data = read("blobs", layer["digest"])
            with tarfile.open(fileobj=io.BytesIO(data)) as archive:
                for name in layer["files"]:
                    item = archive.getmember("opt/flop-toploc/" + name)
                    dst = root / name
                    if (
                        not item.isfile()
                        or item.size > 2**20
                        or not dst.resolve().is_relative_to(root)
                    ):
                        raise RuntimeError("Unexpected layer entry")
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    with dst.open("xb") as f:
                        f.write(archive.extractfile(item).read())
        verify(root)
        root.rename(ROOT)


if __name__ == "__main__":
    fetch()
    print("Verified", len(FILES), "upstream files from", LOCK["manifest"])
