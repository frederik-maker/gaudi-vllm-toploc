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


def local_spec(path, name, expected_root=None):
    # Activation verifies the upstream modules before any direct imports.
    import runtime

    runtime.activate()
    from flop_model_artifact import collect_files, content_root
    from flop_model_artifact.members import missing_members

    import backend
    from catalog import validate_config

    # Compute the canonical content identity once. The upstream replay checker
    # independently re-packs the files. Live serving always uses Spec.measure().
    if any(p.is_symlink() for p in path.rglob("*")):
        raise ValueError("Use a materialized checkpoint")
    files = collect_files(path)
    if missing_members(e.path for e in files):
        raise ValueError("Incomplete checkpoint")
    root = content_root(files)
    if expected_root and backend.hex32(expected_root) != root:
        raise ValueError("Model root differs from the locked download")
    config = json.loads((path / "config.json").read_text())
    validate_config(name, config)
    serving_profile = backend.serving_profile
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
    profile = serving_profile.derive_serving_profile(path, max_model_len=1536, max_output_tokens=16)
    policy.update(
        tokenizer_hash="0x" + next(f.sha256 for f in files if f.path == "tokenizer.json"),
        serving=profile,
        class_policy_hash=serving_profile.serving_class_hash(root, profile),
    )
    serving_profile.verify_serving_policy(policy, root, path)
    return backend.Spec(
        path,
        name,
        root,
        policy,
        backend.decode_policy.decode_policy_hash(policy),
        config["hidden_size"],
        config["vocab_size"],
    )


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


def exercise(load, *, full_replay=True, interactive=False):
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
        report = dict(
            upstream_capture="pass" if full_replay else "not run",
            profile=health["qualification"],
            image=health["image"],
            context=health["serving_profile"]["max_model_len"],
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

        print(
            "PASS |",
            health["model"],
            "| cold replay, TOPK, DIFR and seven evidence rows |",
            "full capture checker passed" if full_replay else "short test",
        )
        print("Model completion:", a["choices"][0]["message"]["content"].strip())
        print(json.dumps(report, sort_keys=True))
        if interactive:
            print("Try a sentence to complete. Press Enter on an empty line to leave.")
            while True:
                try:
                    text = input("Prompt > ")
                except EOFError:
                    break
                if not text.strip():
                    break
                payload = body(health, text)
                payload["max_tokens"] = health["serving_profile"]["max_output_tokens"]
                response = client.post(path, json=payload)
                if response.status_code == 400:
                    print("Prompt rejected. Try a shorter prompt.")
                    continue
                result = response.raise_for_status().json()
                print(json.dumps(result["choices"][0]["message"]["content"], ensure_ascii=True))
                print("TOPLOC", result["toploc"]["lanes"])
        return report


def release_check():
    import sys

    import hpu
    from capture import require
    from catalog import select

    row = select(os.environ["MODEL_NAME"])
    data = json.loads(sys.stdin.buffer.read((1 << 21) + 1))
    require(
        set(data) == {"MODEL_HASH", "DECODE_POLICY_HASH", "DECODE_POLICY"}
        and data["MODEL_HASH"] == row["content_root"]
        and data["DECODE_POLICY_HASH"] == row["release"]["policy_hash"]
        and digest(data["DECODE_POLICY"]) == row["release"]["profile_sha256"],
        "Incorrect release inputs",
    )
    os.environ.update(data, CALIBRATION_ENABLED="1")
    result = exercise(hpu.load)
    require(result["profile"]["codec_version_match"], "Unqualified FLOP chat codec version pair")
    print("Release replay passed locally. Paid Testnet admission and settlement remain untested.")


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["--release"]:
        release_check()
        sys.exit(0)

    from hpu import Backend, GaudiEngine

    def load():
        spec = local_spec(
            Path(os.environ.get("MODEL_DIR", "/model")),
            os.environ.get("MODEL_NAME", "Qwen/Qwen3-8B"),
            os.environ.get("EXPECTED_CONTENT_ROOT"),
        )
        return Backend(spec, GaudiEngine(spec), True)

    exercise(load, interactive=os.getenv("INTERACTIVE") == "1")
