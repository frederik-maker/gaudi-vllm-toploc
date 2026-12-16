"""Run FLOP's published capture checker over an in-process HTTP transport."""

import os


def validate(client, h, path):
    os.environ.update(
        MODEL_NAME=h["model"],
        MODEL_HASH=h["model_hash"],
        DECODE_POLICY_HASH=h["decode_policy_hash"],
        MAX_MODEL_LEN=str(h["serving_profile"]["max_model_len"]),
        MAX_NEW_TOKENS=str(h["serving_profile"]["max_output_tokens"]),
        CHAT_REPLAY_MODEL_DIR=str(path),
        TOPLOC_PRECISION="bf16",
    )
    import validate_capture

    def call(route, body=None, timeout=300):
        response = client.get(route) if body is None else client.post(route, json=body)
        if response.status_code != 200:
            return None, f"HTTP {response.status_code}"
        return response.json(), None

    # Only the transport changes. The checker still chooses all requests and assertions.
    validate_capture.call = call
    if validate_capture.main() != 0:
        raise RuntimeError("Upstream capture validation failed")
