"""Read-only inspection of the two FLOP linux/amd64 public worker releases.

Fetch only manifests, worker layers and the V4.1 execution profile. No container runtime, model, node,
signer, package install or evaluation of downloaded JavaScript is involved.
"""

import hashlib
import io
import json
import tarfile
import urllib.request as http

from catalog import select, verify_entry

REPO = "flop-labs/flop-core/miner-worker"
PINS = {
    "0.1.745": "0ffc7ced8acf954caa9deaa9b9ccc594071085b4f8c7b7d391dcf347ab83374d",
    "0.1.768": "0caebf8125abbb485c38467ae82faddce0c260c8cd6b464f731a3f0cff863fee",
}
WORKER = "miner-worker.mjs"
EXAMPLE = "examples/ready-models.testnet.json"
# Each match is an audit anchor, not a runtime capability test.
ANCHORS = {
    WORKER: {
        "vendor_suffix": b"^0x([0-9a-fA-F]{4})10[dD][eE]$",
        "hardware_fingerprint": b"expected GPU UUID, driver version and VBIOS version from nvidia-smi",
        "probe": b"GPU_PROBE_FILE",
        "declared_inventory_required": b"GPU_INVENTORY_FILE is required for a miner with a declared hardware identity",
        "commitment": b"(Bytes,Option<H256>)",
        "declaration": b'"hwCalibration","declareGpuInventory"',
        "fixed_backend": b'eligible:e.backend==="openai"&&!t&&!i',
        "base_url": b"OPENAI_BASE_URL",
        "deepseek_constraint": b"DeepSeek-V4.1 is metered only for its pinned checkpoint root",
        "kimi_constraint": b"Kimi-K3.1 is metered only for its pinned checkpoint root",
    },
    "controller.mjs": {
        "runtime": b"host NVIDIA container runtime is required",
        "device_tool": b"nvidia-smi",
    },
    "provision-ready.mjs": {
        "device_id": b"^GPU-",
        "docker_selector": b"--gpus",
        "device_tool": b"nvidia-smi",
    },
}


def checked(raw, digest):
    if digest != "sha256:" + hashlib.sha256(raw).hexdigest():
        raise ValueError("Public worker digest mismatch")
    return raw


def layer_bytes(repo, digest, index):
    url = "https://ghcr.io/token?service=ghcr.io&scope=repository:" + repo + ":pull"
    with http.urlopen(url, timeout=30) as r:
        token = json.loads(r.read(65536))["token"]

    def pull(kind, sha, limit):
        req = http.Request("https://ghcr.io/v2/" + repo + "/" + kind + "/" + sha)
        req.add_header(
            "Accept",
            "application/vnd.oci.image.manifest.v1+json,application/vnd.docker.distribution.manifest.v2+json",
        )
        req.add_unredirected_header("Authorization", "Bearer " + token)
        with http.urlopen(req, timeout=40) as r:
            data = r.read(limit + 1)
        if len(data) > limit:
            raise ValueError("Worker artifact exceeds expected size")
        return checked(data, sha)

    layer = json.loads(pull("manifests", digest, 1 << 20))["layers"][index]
    if not 0 < layer["size"] <= 6 << 20:
        raise ValueError("Unexpected worker layer")
    return pull("blobs", layer["digest"], layer["size"])


def fetch(version):
    data = layer_bytes(REPO, "sha256:" + PINS[version], 6)
    out = {}
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        for name in [*ANCHORS, EXAMPLE]:
            item = archive.getmember("repo/sdk/miner-worker/" + name)
            if not item.isfile() or item.size > 3 << 20:
                raise ValueError("Unexpected worker entry")
            out[name] = archive.extractfile(item).read()
    return out


def match_profile(profile, row):
    verify_entry(row)
    expected = {
        "backend_model_name": row["repo"],
        "model_hash": "0x" + row["content_root"],
        "measured_root": "0x" + row["content_root"],
        "decode_policy_hash": row["release"]["policy_hash"],
        "precision": "BF16",
    }
    for field, value in expected.items():
        if profile.get(field) != value:
            raise ValueError("Worker model example mismatch: " + field)


def inspect_release(files):
    offsets = {}
    for name, markers in ANCHORS.items():
        offsets[name] = {}
        for label, marker in markers.items():
            offset = files[name].find(marker)
            if offset < 0:
                raise ValueError("Missing worker anchor: " + label)
            offsets[name][label] = offset
    examples = json.loads(files[EXAMPLE])
    models = []
    for selector in ("8b", "32b-fp8"):
        row = select(selector)
        matched = [m for m in examples if m["backend_model_name"] == row["repo"]]
        if len(matched) != 1:
            raise ValueError("Missing or duplicate worker example")
        match_profile(matched[0], row)
        models.append(row["repo"])
    return {"example_pin_matches": models, "byte_offsets": offsets}


def deepseek_profile():
    from native_tp import CONFIG, MODEL, REVISION
    from runtime import LOCK
    from runtime import REPO as backend_repo

    layer = layer_bytes(backend_repo, LOCK["manifest"], 47)
    path = "opt/flop-toploc/deepseek-v41-execution-profile.json"
    sha = "sha256:3593a4c9fa62fb29fa04e8de25e7622d87f5b36ab42922eb937e0c0215bbcc2a"
    with tarfile.open(fileobj=io.BytesIO(layer), mode="r:gz") as archive:
        item = archive.getmember(path)
        if not item.isfile() or item.size > 65536:
            raise ValueError("Unexpected execution profile")
        profile = json.loads(checked(archive.extractfile(item).read(), sha))
    if profile["publisher"] != dict(repo=MODEL, revision=REVISION, config_sha256=CONFIG):
        raise ValueError("DeepSeek publisher mismatch")
    engine = profile["engine"]
    return dict(
        manifest=LOCK["manifest"],
        profile_sha256=sha,
        model=MODEL,
        engine=engine["name"],
        version=engine["version"],
        commit=engine["commit"],
        parallel=engine["parallel"],
        native_matches_required_engine=False,
    )


def audit():
    report = {}
    for version, pin in PINS.items():
        report[version] = {"linux_amd64": "sha256:" + pin, **inspect_release(fetch(version))}
    return {
        "scope": "static inspection only",
        "paid_serving_verified": False,
        "releases": report,
        "deepseek_v41": deepseek_profile(),
    }


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
