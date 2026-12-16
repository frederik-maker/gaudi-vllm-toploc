"""Exercise the private DP endpoint without a miner, RPC client or network listener."""

from concurrent.futures import ThreadPoolExecutor
from time import monotonic, sleep

from fastapi.testclient import TestClient

from qualify import body, digest


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def wait_ready(client, timeout=2400):
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        r = client.get("/health")
        if r.status_code == 200:
            health = r.json()
            require(
                health["data_parallel_size"] == client.app.state.pool.stats()["replicas"],
                "Incomplete replica group",
            )
            return health
        if r.status_code != 503:
            r.raise_for_status()
        sleep(2)
    raise RuntimeError("Timed out waiting for all matching backends")


def burst(client, health):
    # Distinct task hashes exercise demultiplexing. Identical text, seeds and
    # policy let the test compare prefill evidence across replicas.
    def send(i):
        req = body(health, "Name a planet.")
        req["toploc"]["task_hash"] = digest("local-job-" + str(i))
        r = client.post("/v1/chat/completions", json=req).raise_for_status().json()
        proof = r["toploc"]
        require(
            r["model"] == health["model"]
            and proof["source"] == "captured"
            and all(
                proof["binding"][field] == value
                for field, value in req["toploc"].items()
                if field not in ("k", "producer")
            )
            and proof["producer"] == "topk"
            and len(proof["lanes"]) == 8,
            "Missing or mismatched TOPLOC receipt",
        )
        return proof["lanes"], proof["sampling"]["token_ids"]

    before = client.get("/pool").raise_for_status().json()["completed"]
    start = monotonic()
    jobs = 8 * len(before)
    with ThreadPoolExecutor(jobs) as threads:
        proofs = list(threads.map(send, range(jobs)))
    stats = client.get("/pool").raise_for_status().json()
    counts = [a - b for a, b in zip(stats["completed"], before, strict=True)]
    require(
        len(counts) == len(before)
        and min(counts) > 0
        and sum(counts) == jobs
        and stats["peak"] == len(before),
        "Burst did not exercise all replicas simultaneously",
    )
    require(all(p == proofs[0] for p in proofs), "Cross-card replay drift")
    return dict(
        jobs=jobs, peak=stats["peak"], completed=counts, seconds=round(monotonic() - start, 3)
    )


def calibration_burst(client):
    import calibration

    def one(_):
        r = (
            client.post(
                "/v1/calibration/generate",
                json={"prompt_token_ids": [23, 17, 49, 9, 13], "generated_tokens": 3},
            )
            .raise_for_status()
            .json()
        )
        ev = r["evidence"]
        root = calibration.evidence_root(ev["rows"], hidden=ev["hidden"], prompt_tokens=5)
        require(
            len(ev["rows"]) == 7 and root == ev["root"] and len(r["output_token_ids"]) == 3,
            "Incorrect calibration evidence",
        )
        return root, r["output_token_ids"]

    counts = client.get("/pool").raise_for_status().json()["completed"]
    start = monotonic()
    jobs = 8 * len(counts)
    with ThreadPoolExecutor(jobs) as threads:
        traces = list(threads.map(one, range(jobs)))
    after = client.get("/pool").raise_for_status().json()["completed"]
    diff = [a - b for a, b in zip(after, counts, strict=True)]
    require(
        len(diff) == len(counts) and min(diff) > 0 and sum(diff) == jobs,
        "Calibration skipped a replica",
    )
    require(all(t == traces[0] for t in traces), "Cross-card calibration drift")
    return dict(jobs=jobs, completed=diff, seconds=round(monotonic() - start, 3))


def check_node(app, key, path):
    import json

    import runtime

    runtime.activate()

    from replay import validate

    with TestClient(app) as client:
        require(client.get("/pool").status_code == 401, "Unprotected router")
        client.headers["Authorization"] = "Bearer " + key
        health = wait_ready(client)
        print("All replicas agree on the serving profile.", flush=True)
        result = burst(client, health)
        print("Local burst", json.dumps(result), flush=True)
        evidence = calibration_burst(client)
        print("Local calibration burst", json.dumps(evidence), flush=True)
        validate(client, health, path)
        require(
            health["qualification"]["codec_version_match"] and health["chat_profile"],
            "Unqualified FLOP chat codec version pair",
        )
        require(client.get("/health").status_code == 200, "Replica lost during replay")
        print(
            json.dumps(
                dict(
                    scope="local release replay",
                    burst=result,
                    model=health["model"],
                    tp=health["tensor_parallel_size"],
                    dp=health["data_parallel_size"],
                    root=health["model_hash"],
                    decode_policy_hash=health["decode_policy_hash"],
                    image=health["image"],
                    profile=health["qualification"],
                    calibration_burst=evidence,
                    upstream_capture="pass",
                    paid_settlement_verified=False,
                )
            ),
            flush=True,
        )
