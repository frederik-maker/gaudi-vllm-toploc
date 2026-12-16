"""Offline checkpoint selection. This list contains candidates, not network approvals."""

import hashlib
import json
import re
from pathlib import Path

MODELS = json.loads(Path(__file__).with_name("models.lock.json").read_text())
DEFAULT = "8b"


def select(name):
    for key, row in MODELS.items():
        if name.lower() in (key, row["repo"].lower(), row["repo"].split("/")[1].lower()):
            return row
    raise ValueError("Unknown model. Choose " + ", ".join(MODELS))


def verify_entry(row):
    if not re.fullmatch(r"Qwen/Qwen3-[A-Za-z0-9.-]+", row["repo"]) or not re.fullmatch(
        "[a-f0-9]{40}", row["revision"]
    ):
        raise ValueError("Bad repository or revision")
    root = hashlib.sha256()
    for name, entry in sorted(row["files"].items()):
        if (
            not re.fullmatch(r"[a-zA-Z0-9._-]+", name)
            or name in (".", "..")
            or type(entry["size"]) is not int
            or entry["size"] < 1
            or not re.fullmatch("[a-f0-9]{64}", entry["sha256"])
        ):
            raise ValueError("Bad file lock")
        root.update(len(name).to_bytes(4, "big") + name.encode() + bytes.fromhex(entry["sha256"]))
    if root.hexdigest() != row["content_root"]:
        raise ValueError("File list does not match content root")


def validate_config(name, config):
    row = select(name)
    expected = row["config"]
    for field in set(expected) | {"quantization_config", "num_experts", "num_experts_per_tok"}:
        if config.get(field) != expected.get(field):
            raise ValueError("Unexpected " + field + " for " + row["repo"])
    if config.get("torch_dtype", config.get("dtype")) != "bfloat16":
        raise ValueError("Expected a BF16 activation profile")
    return row


def engine_signature(row):
    cfg = row["config"]
    arch = "HpuQwen3MoeForCausalLM" if cfg["model_type"] == "qwen3_moe" else "Qwen3ForCausalLM"
    return arch, cfg["hidden_size"], cfg.get("quantization_config", {}).get("quant_method")
