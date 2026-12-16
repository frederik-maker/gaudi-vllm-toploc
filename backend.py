"""Request and receipt boundary. The engine stays on its owning thread."""

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

import runtime
from capture import CaptureError, FinalNorm, require
from catalog import validate_config

runtime.activate()
import calibration
import chat_codec
import decode_policy
import flatten
import serving_profile
from flop_model_artifact.decode_policy import checkpoint_decode_policy
from lane_producer import produce_lanes


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def hex32(value):
    check(
        isinstance(value, str) and re.fullmatch(r"(?:0x)?[0-9a-fA-F]{64}", value),
        "Expected a 32-byte hex value",
    )
    return value.removeprefix("0x").lower()


@dataclass(frozen=True)
class Spec:
    """The policy pin is external to the mounted checkpoint."""

    path: Path
    name: str
    root: str
    policy: dict
    policy_hash: str
    width: int
    vocab: int

    @property
    def profile(self):
        return self.policy["serving"]

    @classmethod
    def measure(cls, path, name, root, policy, policy_hash):
        root, policy_hash = hex32(root), hex32(policy_hash)
        check(
            decode_policy.decode_policy_hash(policy) == policy_hash, "Decode policy hash mismatch"
        )
        check(
            policy.get("class") == "TextGeneration"
            and policy.get("output_transform", "Identity") == "Identity",
            "Unsupported policy",
        )
        check(policy.get("version", 1) == 1, "Unsupported policy version")
        sampling = policy["sampling"]
        check(
            sampling["beam_width"] == 1 and sampling["repetition_penalty_ppm"] == 1000000,
            "Unsupported sampling policy",
        )
        config = json.loads((path / "config.json").read_text())
        validate_config(name, config)
        check(
            not any(f.is_symlink() for f in path.rglob("*")),
            "Use a materialized read-only checkpoint",
        )
        # This upstream function re-packs the served files and requires a matching root.
        verified = checkpoint_decode_policy(path, root, policy)
        check(
            hex32(policy["tokenizer_hash"]) == hex32(verified["tokenizer_hash"]),
            "Tokenizer mismatch",
        )
        serving_profile.verify_serving_policy(policy, root, path)
        return cls(
            path, name, root, policy, policy_hash, config["hidden_size"], config["vocab_size"]
        )


class Backend:
    def __init__(self, spec, engine, enable_calibration=False):
        self.spec, self.engine = spec, engine
        self.tokenizer = engine.tokenizer
        serving_profile.require_served_parser(self.tokenizer, spec.profile)
        self.calibration = enable_calibration
        if calibration.logits_plugins():
            raise RuntimeError(
                "Remove installed logits-processor plugins before running this backend"
            )

    def health(self):
        s = self.spec
        image_id = os.environ.get("GAUDI_IMAGE_ID", "")
        revision = image_id if re.fullmatch(r"sha256:[0-9a-f]{64}", image_id) else None
        return dict(
            ok=True,
            model=s.name,
            model_hash=s.root,
            model_identity="measured",
            decode_policy_hash=s.policy_hash,
            serving_profile=s.profile,
            precision="bf16",
            tensor_parallel_size=getattr(self.engine, "tp", 1),
            expert_parallel=False,
            toploc="final-norm",
            calibration=dict(
                available=self.calibration, refusal=None if self.calibration else "disabled"
            ),
            image=dict(version="gaudi-experimental", revision=revision),
            qualification=dict(status="experimental", network_approved=False, **self.engine.report),
            chat_profile=chat_codec.PROFILE if self.engine.report["codec_version_match"] else None,
        )

    def run(self, ids, params, evidence=False):
        from tensor_capture import TensorCapture

        if getattr(self.engine, "tp", 1) > 1:
            context = TensorCapture(self.engine, ids, self.spec.width, evidence)
        else:
            context = FinalNorm(
                self.engine.model,
                ids,
                self.spec.width,
                evidence=evidence,
                projection=self.engine.projection,
            )
        with context as tap:
            try:
                outputs = self.engine.generate(ids, params)
            except CaptureError:
                raise
            except Exception as error:
                raise CaptureError("Generation failed") from error
            require(
                len(outputs) == 1 and list(outputs[0].prompt_token_ids) == ids,
                "Native input differs from receipt",
            )
            require(len(outputs[0].outputs) == 1, "Expected a single completion")
            out = outputs[0].outputs[0]
            tokens = list(out.token_ids)
            require(
                0 < len(tokens) <= params["max_tokens"]
                and all(type(x) is int and 0 <= x < self.spec.vocab for x in tokens),
                "Invalid completion IDs",
            )
            if evidence:
                calibration.calibration_output(outputs, ids, params["max_tokens"])
            return out, tap.finish(tokens)

    def calibrate(self, body):
        if not self.calibration:
            raise PermissionError("Calibration disabled")
        s = self.spec
        ids, n = calibration.calibration_request(
            body, max_model_len=s.profile["max_model_len"], n_vocab=s.vocab
        )
        out, rows = self.run(ids, calibration.calibration_sampling(n), True)
        return dict(
            model=s.name,
            model_hash=s.root,
            prompt_tokens=len(ids),
            output_token_ids=list(out.token_ids),
            evidence=calibration.calibration_evidence(
                rows, prompt_tokens=len(ids), generated_tokens=n, hidden=s.width
            ),
        )

    def chat(self, body):
        s = self.spec
        check(
            body.get("model", s.name) == s.name and body.get("stream", False) is False,
            "Wrong model or streaming request",
        )
        req, render = body, None
        if "chat_request" in body:
            check(
                body.get("model") == s.name
                and set(body) <= {"chat_request", "toploc", "model", "stream"},
                "Bad chat wrapper",
            )
            raw = body["chat_request"]
            req = chat_codec.decode_request(raw)
            check(req["model"] == s.name, "Inner model mismatch")
            _, ids, render = chat_codec.render_request(raw, req, self.tokenizer, s.root)
        else:
            check("version" not in body, "Wrap versioned requests in chat_request")
            raw = body.get("prompt") or flatten.flatten_messages(body.get("messages"))
            check(isinstance(raw, str) and raw.strip(), "Empty prompt")
            ids = self.tokenizer.encode(raw)
        budget = s.profile["max_model_len"] - len(ids)
        check(
            ids and budget > 0 and all(0 <= x < s.vocab for x in ids), "Prompt outside model limits"
        )
        top = body.get("toploc")
        check(isinstance(top, dict), "Missing TOPLOC binding")
        binding = {
            key: hex32(top.get(key))
            for key in ("task_hash", "seed", "model_hash", "decode_policy_hash", "prompt_hash")
        }
        check(
            (binding["model_hash"], binding["decode_policy_hash"], binding["prompt_hash"])
            == (s.root, s.policy_hash, chat_codec.digest(raw)),
            "Request does not match weights, policy or prompt",
        )
        turn = top.get("turn", 0)
        layer = top.get("layer_index", 0xFFFFFFFF)
        check(
            type(turn) is int
            and 0 <= turn <= 0xFFFFFFFF
            and type(layer) is int
            and layer in (-1, 0xFFFFFFFF),
            "Invalid turn or layer",
        )
        check(top.get("precision") == "bf16", "BF16 required")
        binding.update(turn=turn, layer_index=0xFFFFFFFF, precision="bf16")
        k, producer = top.get("k", 8), top.get("producer", "topk")
        check(
            type(k) is int and 1 <= k <= min(64, s.width) and producer in ("topk", "difr"),
            "Invalid lane selection",
        )
        limit = s.profile["max_output_tokens"]
        n = req.get("max_tokens", limit)
        check(type(n) is int and n > 0, "Invalid output length")
        temp, p, cutoff = decode_policy.resolve_sampling(s.policy["sampling"], req)
        seed = binding["seed"]
        params = dict(
            max_tokens=min(limit, budget, n),
            temperature=temp,
            top_p=p,
            seed=decode_policy.vllm_sampling_seed(seed, legacy_unsigned=True),
        )
        if cutoff:
            params["top_k"] = cutoff
        if render:
            params["skip_special_tokens"] = False
        out, rows = self.run(ids, params)
        reason = out.finish_reason
        require(reason in ("length", "stop"), "Unexpected finish reason")
        message = {"role": "assistant", "content": out.text}
        sampling = dict(
            seed=seed, temperature=temp, top_p=p, top_k=cutoff, token_ids=list(out.token_ids)
        )
        proof = dict(
            source="captured",
            precision="bf16",
            producer=producer,
            binding=binding,
            sampling=sampling,
            capture=dict(precision="bf16", shape=[len(ids), s.width]),
            lanes=produce_lanes(rows[0], producer, bytes.fromhex(seed), k=k),
        )
        if render:
            message, tools = chat_codec.parse_output(
                out.text, req, self.tokenizer, render["outputParser"], truncated=reason == "length"
            )
            reason = "tool_calls" if tools else reason
            render["finishReason"] = reason
            sampling["raw_output"] = out.text
            proof["prompt_token_ids"] = ids
        return dict(
            model=s.name,
            choices=[dict(index=0, message=message, finish_reason=reason)],
            usage=dict(prompt_tokens=len(ids), completion_tokens=len(out.token_ids)),
            toploc=proof,
            **({"chat_render": render} if render else {}),
        )
