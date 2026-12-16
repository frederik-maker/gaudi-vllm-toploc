# Gaudi 2 · vLLM + TOPLOC

An experimental inference backend for FLOP. One Intel Gaudi 2 runs one dense BF16 Qwen3 model. Each chat response includes commitments to the actual hidden state that predicted the first output token.

**[CPU checks passed](VALIDATION.md) · Hardware qualification pending.** FLOP’s capture checker passed on the Qwen3-0.6B CPU reference. The HPU targets are Qwen3-8B and Qwen3-14B. This repository has no network registration, signing, mining account, TPC compiler or host driver. It cannot enable paid serving on FLOP.

## What to review first

- [capture.py](capture.py) hooks the loaded Qwen3 decoder, final RMSNorm and logits processor for one request. It handles the residual tuple and checks the selected BF16 row against the input to the logits processor.
- [hpu.py](hpu.py) runs vLLM's in-process Intel plugin. One synchronous sequence per card, eager execution, cold prefill, no speculative decoding. Startup checks the device and model, then repeats a seven-token prompt.
- [backend.py](backend.py) remeasures the mounted weights, checks the decode policy, renders FLOP chat turns and generates TOPK or DIFR lanes. The optional calibration route checks each decode position and emits evidence for all P + D − 1 token rows.
- [runtime.lock.json](runtime.lock.json) lists every imported FLOP module and SHA-256. [runtime.py](runtime.py) retrieves only those files from the public FLOP image and verifies the manifest, layers and individual files. No upstream binaries run during extraction.
- [qualify.py](qualify.py) runs an offline test with the HTTP service in process. [replay.py](replay.py) routes FLOP's original validation requests through that same service. The checker chooses the prompts and evaluates the responses.

### Why the row matters

For a five-token prompt the Intel runner may execute a larger prefill bucket. The final tensor row can belong to padding. The proof must use row 4.

~~~text
token position       0     1     2     3     4    -1    -1    -1
final norm           ·     ·     ·     ·     X     ·     ·     ·
                                             │
                              compare BF16 bits with logits input
                                             │
                              FLOP lane producer → response
~~~

The capture checks every real token ID and position, requires the expected padding, and refuses a partial prefill, a second sequence, or a projection mismatch. No second forward is used to manufacture evidence. See the pinned [Intel runner](https://github.com/vllm-project/vllm-gaudi/blob/b059f9c95d6a07f19eb00aa06d1ec8b87b296437/vllm_gaudi/v1/worker/hpu_model_runner.py#L2727) and [logits selection](https://github.com/vllm-project/vllm-gaudi/blob/b059f9c95d6a07f19eb00aa06d1ec8b87b296437/vllm_gaudi/v1/worker/hpu_model_runner.py#L3643).

## Test one card offline

Use an idle x86-64 Linux host with a compatible [Intel driver and Habana container runtime](https://docs.habana.ai/en/latest/Installation_Guide/index.html). Start with a trusted local, fully materialized Qwen3-8B safetensors checkpoint. Include config.json, tokenizer files, chat template, generation config and all shards. The non-root container user must be able to read them.

~~~sh
export MODEL_DIR=/absolute/path/to/Qwen3-8B
docker build -t gaudi-toploc:local .
docker run --rm --network none --runtime=habana --shm-size=8g \
  -e HABANA_VISIBLE_DEVICES=0 -e MODEL_NAME=Qwen/Qwen3-8B \
  --mount "type=bind,src=$MODEL_DIR,dst=/model,readonly" \
  gaudi-toploc:local qualify.py
~~~

For 14B change both the directory and MODEL_NAME to match. The build needs internet access. The qualification run generates an ephemeral local credential, listens on no socket and needs no network. It derives a local greedy test policy with a 1,536-token context and 16-token output cap. Never use that policy as a network pin.

A pass requires matching cold replays, both lane producers, a rejected prompt mismatch, an independently reloaded tokenizer, the upstream coherence and long-prefix checks, and a five-token prompt with three output tokens yielding seven calibration rows. Save the final JSON for comparison across runs. Review the output before sharing.

## Run the private HTTP service

Use independent model and policy pins. Set MODEL_HASH and DECODE_POLICY_HASH to their respective 32-byte hex commitments, POLICY_FILE to the bound text-serving JSON, and KEY_FILE to a local file containing a random inference credential of at least 24 bytes. The credential is unrelated to any wallet. Mount all inputs read-only.

~~~sh
docker run --rm --runtime=habana --shm-size=8g \
  -p 127.0.0.1:8000:8000 -e HABANA_VISIBLE_DEVICES=0 \
  -e MODEL_NAME=Qwen/Qwen3-8B -e MODEL_HASH -e DECODE_POLICY_HASH \
  -e DECODE_POLICY_FILE=/run/policy.json -e INFERENCE_API_KEY_FILE=/run/inference \
  --mount "type=bind,src=$MODEL_DIR,dst=/model,readonly" \
  --mount "type=bind,src=$POLICY_FILE,dst=/run/policy.json,readonly" \
  --mount "type=bind,src=$KEY_FILE,dst=/run/inference,readonly" \
  gaudi-toploc:local
~~~

Authenticate all three routes with the HTTP Authorization header using the scheme named `Bearer`. The service accepts one request at a time and returns 503 while busy. A failed capture takes the service out of readiness. Inspect the failure before restarting.

| Route | Contract |
| --- | --- |
| GET /health | Loaded identity, serving profile, runtime versions and qualification state |
| POST /v1/chat/completions | Bound text or a serialized flop.chat-turn.v2 request. See [request builder](qualify.py). No streaming. |
| POST /v1/calibration/generate | Exact token IDs and greedy output count. Off unless CALIBRATION_ENABLED=1. This is separate from the host's first-calibration GPU test. |

## Reproduce the CPU test

Use Python 3.12 in a fresh virtual environment. The optional real-weight test uses a locally materialized Qwen3-0.6B checkpoint and Transformers. No account or network submission is involved.

~~~sh
python -m pip install -r requirements-test.txt
python runtime.py
python -m pytest -q
QWEN_TEST_DIR=/absolute/path/to/Qwen3-0.6B HF_HUB_OFFLINE=1 \
  python -m pytest -s -q tests/test_checkpoint.py
~~~

On CPUs without fast BF16 attention, the full long-prompt replay can take several minutes. Set QWEN_SMOKE_ONLY=1 for just the short real-weight test. Its output says which checks ran. The Gaudi qualification command always runs the full replay.

## Compatibility and next steps

The [Intel v0.26.0 release](https://github.com/vllm-project/vllm-gaudi/releases/tag/v0.26.0) targets Gaudi software 1.24.1. The [Dockerfile](Dockerfile) checks the vLLM and plugin source commits and uses Transformers 5.14.1. The base image tag and some transitive dependencies can change. Set GAUDI_BASE via a Docker build argument to pin a vendor digest.

The [vLLM build](https://github.com/vllm-project/vllm/blob/568afb3a13806beb53bb2e6bd518269357b237c0/setup.py#L1017) can append +empty for out-of-tree accelerators. The FLOP codec checks exact versions. Health reports the installed versions and leaves chat_profile unset on a mismatch. Network approval is always false in this candidate. No version override, registry modification or fallback to CPU is provided.

Before network use, run the hardware test, compare identical inputs against an independent validator, confirm the runtime and model profile with FLOP, and test worker admission and end-to-end settlement. The [published onboarding guide](https://docs.flop.network/docs/run-miner?network=testnet) governs supported hardware. See [test results](VALIDATION.md).
