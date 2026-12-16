"""Exercise the real server in process without any listener, miner, account or network."""

import hashlib
import json
import os
import secrets
from pathlib import Path
from time import monotonic

from fastapi.testclient import TestClient

from server import create_app


def digest(data):
    return hashlib.sha256(data.encode()).hexdigest()


def local_spec(path, name):
    from flop_model_artifact import pack

    from backend import Spec, decode_policy, serving_profile

    root = pack(path).content_root
    # Only an offline test policy. Never exported for use in a miner.
    policy = {
        "class": "TextGeneration",
        "stop_conditions_hash": digest("local qualification"),
        "sampling": dict(
            temperature_milli=0,
            top_p_ppm=1000000,
            top_k=0,
            repetition_penalty_ppm=1000000,
            beam_width=1,
            seed=0,
        ),
    }
    policy = serving_profile.bind_serving_profile(
        path, root, policy, max_model_len=1536, max_output_tokens=16
    )
    return Spec.measure(path, name, root, policy, decode_policy.decode_policy_hash(policy))


def body(h, raw, structured=False, producer="topk"):
    fields = {"chat_request": raw} if structured else dict(prompt=raw, max_tokens=2)
    return dict(
        model=h["model"],
        **fields,
        toploc=dict(
            model_hash=h["model_hash"],
            decode_policy_hash=h["decode_policy_hash"],
            prompt_hash=digest(raw),
            task_hash=digest("offline test"),
            seed=digest("greedy"),
            precision="bf16",
            turn=1,
            producer=producer,
            layer_index=0xFFFFFFFF,
            k=8,
        ),
    )


def exercise(load, *, full_replay=True):
    from backend import calibration, chat_codec
    from capture import require

    key = secrets.token_hex(32)
    with TestClient(create_app(load, key.encode())) as client:
        require(client.get("/health").status_code == 401, "Unprotected health endpoint")
        client.headers["Authorization"] = "Bearer " + key
        health = client.get("/health").raise_for_status().json()
        path = "/v1/chat/completions"
        raw = "The capital of France is"
        prompt = body(health, raw)
        wrong = body(health, raw + "?")
        wrong["prompt"] = raw
        require(client.post(path, json=wrong).status_code == 400, "Invalid binding accepted")
        start = monotonic()
        a = client.post(path, json=prompt).raise_for_status().json()
        b = client.post(path, json=prompt).raise_for_status().json()
        require(a == b, "Cold replay drift")
        t = a["toploc"]
        require(
            t["capture"]["shape"][0] == a["usage"]["prompt_tokens"]
            and len(t["lanes"]) == 8
            and t["source"] == "captured",
            "Invalid receipt",
        )
        raw = json.dumps(
            {
                "version": "flop.chat-turn.v2",
                "model": health["model"],
                "messages": [{"role": "user", "content": "Say hello."}],
                "max_tokens": 2,
            }
        )
        chat = client.post(path, json=body(health, raw, True, "difr")).raise_for_status().json()
        render = chat["chat_render"]
        require(
            render["requestHash"] == digest(raw)
            and render["promptTokenIdsHash"]
            == chat_codec.token_ids_hash(chat["toploc"]["prompt_token_ids"])
            and len(chat["toploc"]["lanes"]) == 8,
            "Invalid structured receipt",
        )
        ids = [23, 17, 49, 9, 13]
        ev = (
            client.post(
                "/v1/calibration/generate", json=dict(prompt_token_ids=ids, generated_tokens=3)
            )
            .raise_for_status()
            .json()
        )
        evidence = ev["evidence"]
        root = calibration.evidence_root(
            evidence["rows"], hidden=evidence["hidden"], prompt_tokens=5
        )
        require(
            len(evidence["rows"]) == 7
            and len(ev["output_token_ids"]) == 3
            and evidence["root"] == root,
            "Incorrect calibration evidence",
        )
        if full_replay:
            from replay import validate

            validate(client, health, client.app.state.backend.spec.path)
        return dict(
            upstream_capture="pass" if full_replay else "not run",
            profile=health["qualification"],
            model=health["model"],
            model_root=health["model_hash"],
            local_policy_hash=health["decode_policy_hash"],
            seconds_after_startup=round(monotonic() - start, 3),
            prefill=t["capture"]["shape"],
            topk=t["lanes"],
            first_tokens=t["sampling"]["token_ids"],
            difr=chat["toploc"]["lanes"],
            replay_equal=True,
            calibration_rows=7,
            evidence_root=root,
        )


if __name__ == "__main__":
    from hpu import Backend, GaudiEngine

    def load():
        spec = local_spec(
            Path(os.environ.get("MODEL_DIR", "/model")),
            os.environ.get("MODEL_NAME", "Qwen/Qwen3-8B"),
        )
        return Backend(spec, GaudiEngine(spec), True)

    print(json.dumps(exercise(load), sort_keys=True))
