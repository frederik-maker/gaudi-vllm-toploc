"""Public inference profiles from the FLOP Qwen3 release of 2026-12-11."""

import hashlib
import json
import os
import re
import secrets
import tempfile
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, parse_http_list, parse_keqv_list, urlopen


def _public_blob(url, repo):
    try:
        return urlopen(url, timeout=20)
    except HTTPError as err:
        scheme, _, challenge = err.headers.get("WWW-Authenticate", "").partition(" ")
        err.close()
        if err.code != 401 or scheme.lower() != "bearer":
            raise
    options = parse_keqv_list(parse_http_list(challenge))
    realm = options.get("realm", "")
    parts = urlsplit(realm)
    if (
        parts.scheme != "https"
        or parts.netloc != "registry.flop.network"
        or parts.query
        or parts.fragment
    ):
        raise OSError("Unexpected registry token URL")
    query = urlencode(
        dict(service=options.get("service", parts.netloc), scope=f"repository:{repo}:pull")
    )
    with urlopen(realm + "?" + query, timeout=20) as response:
        payload = json.loads(response.read(65536))
    token = payload.get("token") or payload.get("access_token")
    if not token:
        raise OSError("Registry did not grant anonymous pull")
    request = Request(url)
    request.add_unredirected_header("Authorization", "Bearer " + token)
    return urlopen(request, timeout=20)


def profile(row):
    release = row["release"]
    repo = release["repository"]
    sha = release["profile_sha256"]
    if repo not in ("public/qwen3-8b-proof", "public/qwen3-32b-fp8-proof") or not re.fullmatch(
        "[0-9a-f]{64}", sha
    ):
        raise ValueError("Unrecognized public release")
    try:
        with _public_blob(
            f"https://registry.flop.network/v2/{repo}/blobs/sha256:{sha}", repo
        ) as response:
            blob = response.read(1024 * 1024)
    except OSError:
        raise RuntimeError(
            "Cannot read the public profile. Set DECODE_POLICY_FILE to the release bundle's profile.json and retry."
        ) from None
    if hashlib.sha256(blob).hexdigest() != sha:
        raise ValueError("Downloaded profile does not match the release")
    return blob.decode()


def local_credential(cache, port):
    # Use a private per-run directory. Never overwrite an operator credential.
    folder = Path(cache)
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    path = Path(tempfile.mkdtemp(dir=folder, prefix=f"endpoint-{port}-")) / "inference.key"
    value = secrets.token_hex(32)
    with os.fdopen(os.open(path, os.O_CREAT | os.O_WRONLY | os.O_EXCL, 0o600), "w") as f:
        f.write(value + "\n")
    print("Local HTTP credential file:", path, flush=True)
    return value


def env_or_file(key):
    location = os.environ.get(key + "_FILE")
    return Path(location).read_text().strip() if location else os.environ.get(key, "")


def serving_inputs(row, local, *, cache, port):
    fields = {
        k: env_or_file(k)
        for k in ("MODEL_HASH", "DECODE_POLICY_HASH", "DECODE_POLICY", "INFERENCE_API_KEY")
    }
    if "release" in row:
        fields["MODEL_HASH"] = fields["MODEL_HASH"] or row["content_root"]
        fields["DECODE_POLICY_HASH"] = fields["DECODE_POLICY_HASH"] or row["release"]["policy_hash"]
    for key in ("MODEL_HASH", "DECODE_POLICY_HASH"):
        if not re.fullmatch(r"(?:0x)?[A-Fa-f0-9]{64}", fields[key]):
            raise ValueError(
                f"serve needs an operator {key} for this release. Use ./gaudi for local testing."
            )
    if not local and fields["MODEL_HASH"].removeprefix("0x").lower() != row["content_root"]:
        raise ValueError(
            "Operator model hash differs from the pinned download. Provide --model-dir for that release."
        )
    if not fields["DECODE_POLICY"] and "release" in row:
        fields["DECODE_POLICY"] = profile(row)
    if not fields["DECODE_POLICY"] or not isinstance(json.loads(fields["DECODE_POLICY"]), dict):
        raise ValueError("A JSON decode policy is required")
    if not fields["INFERENCE_API_KEY"]:
        fields["INFERENCE_API_KEY"] = local_credential(cache, port)
    if (
        len(fields["INFERENCE_API_KEY"].encode()) < 24
        or fields["INFERENCE_API_KEY"] != fields["INFERENCE_API_KEY"].strip()
    ):
        raise ValueError(
            "Use a private HTTP credential of at least 24 bytes with no surrounding spaces"
        )
    fields["CALIBRATION_ENABLED"] = "1" if os.getenv("CALIBRATION_ENABLED") == "1" else "0"
    return (json.dumps(fields) + "\n").encode()


def qualification_inputs(row):
    """Replay only a published policy, without reading any serving credential."""
    release = row.get("release")
    if not release:
        raise ValueError("release-check requires 8b or 32b-fp8")
    location = os.environ.get("DECODE_POLICY_FILE")
    if location:
        with Path(location).open("rb") as f:
            blob = f.read(1 << 20)
            if f.read(1) or hashlib.sha256(blob).hexdigest() != release["profile_sha256"]:
                raise ValueError("Local profile.json does not match the published release")
        policy = blob.decode()
    else:
        policy = profile(row)
    return json.dumps(
        {
            "MODEL_HASH": row["content_root"],
            "DECODE_POLICY_HASH": release["policy_hash"],
            "DECODE_POLICY": policy,
        }
    ).encode()
