# Gaudi 2 · vLLM + TOPLOC

**[FLOP Labs · paid Testnet release steps](GAUDI-ENABLEMENT.md)** — worker code locations, Gaudi inventory adapter and one command to test the published 8B profile.

Run Qwen3 on one Intel Gaudi 2, inspect a real answer and its TOPLOC lanes, then replay the request with FLOP’s capture checker.

~~~sh
git clone --depth 1 https://github.com/frederik-maker/gaudi-vllm-toploc.git && ./gaudi-vllm-toploc/gaudi
~~~

Use an idle Gaudi 2 host with x86-64 Linux, Python 3.10+, Git, Docker and [Intel’s driver and Habana runtime](https://docs.habana.ai/en/latest/Installation_Guide/index.html). The command selects HPU 0 and Qwen3-8B. It builds from Intel’s precompiled image while downloading the pinned checkpoint. Allow 16.4 GB for the model plus Docker storage. Interrupted downloads resume.

The demo uses no key, opens no port and runs inference without network access. On success you get a JSON report and an interactive prompt for short completions. Press Enter on an empty line to exit. The first run needs network access for setup. Later runs reuse the Docker layers and weights.

**[CPU validation passed](VALIDATION.md) · Gaudi 2 results pending.** This is an independent candidate. The [testnet guide](https://docs.flop.network/docs/run-miner?network=testnet) currently lists Gaudi 2 for calibration only. This code cannot change that policy.

## Release checks

~~~sh
cd gaudi-vllm-toploc
./gaudi worker-check       # audit both pinned worker images, no Docker or HPU
./gaudi release-check      # real 8B policy and full-context replay on HPU 0
~~~

The default demo and `check` use a short local policy. The release check loads FLOP’s published policy, uses a private in-process test client and checks the installed chat codec. It does not read a serving credential. For an existing proof bundle, set `DECODE_POLICY_FILE` to the original profile.json.

## Pick a model

~~~sh
cd gaudi-vllm-toploc
./gaudi --model 32b-fp8
~~~

| Selector | Checkpoint | Download | Weights | FLOP release match |
| --- | --- | ---: | --- | --- |
| 8b · default | Qwen3-8B | 16.4 GB | BF16 | Yes |
| 32b-fp8 | Qwen3-32B-FP8 | 34.3 GB | Block FP8 | Yes |
| 0.6b | Qwen3-0.6B | 1.5 GB | BF16 | — |
| 1.7b | Qwen3-1.7B | 4.1 GB | BF16 | — |
| 4b | Qwen3-4B | 8.1 GB | BF16 | — |
| 14b | Qwen3-14B | 29.6 GB | BF16 | — |
| 30b-a3b | Qwen3-30B-A3B | 61.1 GB | BF16, MoE | — |
| 32b | Qwen3-32B | 65.5 GB | BF16 | — |

A match means the source revision, byte count and content root agree with the [FLOP catalog](https://github.com/flop-labs/network/blob/2e48fe50659216da76e638284cb6a290d4a26b47/releases/models/qwen3-20261211/catalog.json). Each checkpoint requires its own HPU test. Download sizes describe disk usage. Large models need additional HBM for working memory and KV cache.

~~~sh
./gaudi list                          # sizes
./gaudi plan --model 14b              # inspect pins without downloading
./gaudi check --model 8b --device 1   # noninteractive, exits after replay
./gaudi check --model 8b --model-dir /data/Qwen3-8B
~~~

Pass a fully materialized directory without symlinks for existing weights. The launcher mounts it read-only. The default cache is under XDG_CACHE_HOME or ~/.cache/gaudi-toploc. Use --cache to change it.

## Start the HTTP backend

On a prepared host, run this instead of the demo.

~~~sh
./gaudi serve
~~~

This starts the foreground service on 127.0.0.1:8000 after a real, repeated cold prefill. Use --model 32b-fp8 for the second published profile. The launcher retrieves the release’s profile.json by digest and verifies its bytes. The backend remeasures the checkpoint and checks the decode policy against its independent hash. If registry access fails, point DECODE_POLICY_FILE to the [proof bundle’s profile.json](https://github.com/flop-labs/network/blob/2e48fe50659216da76e638284cb6a290d4a26b47/networks/testnet-oci-models.md).

For an existing worker, set INFERENCE_API_KEY_FILE to its private backend credential before launch. Otherwise the launcher generates a fresh local credential, prints only the path and leaves that file in a private directory. Credentials are passed to the container through stdin. No wallet or chain signing key is needed. A containerized worker needs a private route to the host loopback service.

The service accepts MODEL_NAME, MODEL_DIR, MODEL_HASH, DECODE_POLICY_HASH, DECODE_POLICY_FILE or DECODE_POLICY, and INFERENCE_API_KEY_FILE or INFERENCE_API_KEY. The other six models require independent model and policy pins for serve. The demo’s short greedy test policy is never substituted. For a different release supply all pins together.

| Authenticated route | Response |
| --- | --- |
| GET /health | Model and policy hashes, serving profile, runtime versions, qualification status |
| POST /v1/chat/completions | Bound text or serialized flop.chat-turn.v2 request. See the [request builder](qualify.py). |
| POST /v1/calibration/generate | Exact greedy run with per-position evidence. Enable with CALIBRATION_ENABLED=1. |

Only one sequence runs at a time. A busy backend returns HTTP 503. A failed capture also makes health unavailable. The calibration route is separate from FLOP’s first-calibration GPU test.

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

## Runtime limits

The [image](Dockerfile) pins Intel’s prebuilt [Gaudi vLLM 0.26.0](https://github.com/vllm-project/vllm-gaudi/releases/tag/v0.26.0) for Gaudi software 1.24.1, PyTorch 2.11.0 and Ubuntu 24.04 by digest. The adapter installs Transformers 5.14.1. Transitive Python packages can change.

The [vLLM build](https://github.com/vllm-project/vllm/blob/568afb3a13806beb53bb2e6bd518269357b237c0/setup.py#L1017) may append +empty for accelerator plugins. FLOP’s chat codec compares exact versions. Health reports the installed versions and leaves chat_profile unset on mismatch. Network approval is always false here. The service has no CPU fallback, account registration or transaction signing.
