# Gaudi 2 · vLLM + TOPLOC

Serve one Qwen3 checkpoint across eight Gaudi 2 cards behind a single worker endpoint. Each card runs an independent copy with its own TOPLOC capture. A one-card demo is also available.

**[FLOP Labs · Testnet integration](GAUDI-ENABLEMENT.md)** · [CPU results](VALIDATION.md) · [Eight-card launcher](node_launch.py) · [Router](replica_pool.py)

### Eight-card quick start

On a dedicated, idle x86-64 Linux host with eight Gaudi 2 cards, Python 3.10+, Git, Docker and the [Intel driver and Habana runtime](https://docs.habana.ai/en/latest/Installation_Guide/index.html), run

~~~sh
git clone --depth 1 https://github.com/frederik-maker/gaudi-vllm-toploc.git && ./gaudi-vllm-toploc/gaudi release-check --cards 8
~~~

The local check opens no port. It runs 64 bound requests, 64 short calibration requests and FLOP’s capture checker through the router. It requires matching cold replay and evidence across replicas. To start the private backend after qualification, use

~~~sh
./gaudi-vllm-toploc/gaudi serve --cards 8
~~~

Append `--model 32b-fp8` to both commands to exercise the second published profile. The default is 8B BF16. Use the same model and policy in the worker. For an existing worker, set `INFERENCE_API_KEY_FILE` to its private backend credential before starting the service. Neither command registers a miner or signs a transaction.

**Hardware validation pending.** The eight-replica CPU test covers the router and proof paths. Actual Gaudi inference, signed enrollment and paid settlement require an authorized host and a supported [FLOP Testnet release](https://docs.flop.network/docs/run-miner?network=testnet).

### One-card demo

Run Qwen3 on one Intel Gaudi 2, inspect a real answer and its TOPLOC lanes, then replay the request with FLOP’s capture checker.

~~~sh
git clone --depth 1 https://github.com/frederik-maker/gaudi-vllm-toploc.git && ./gaudi-vllm-toploc/gaudi
~~~

Use an idle Gaudi 2 host with x86-64 Linux, Python 3.10+, Git, Docker and [Intel’s driver and Habana runtime](https://docs.habana.ai/en/latest/Installation_Guide/index.html). The command selects HPU 0 and Qwen3-8B. It builds from Intel’s precompiled image while downloading the pinned checkpoint. Allow 16.4 GB for the model plus Docker storage. Interrupted downloads resume.

The demo uses no key, opens no port and runs inference without network access. On success you get a JSON report and an interactive prompt for short completions. Press Enter on an empty line to exit. The first run needs network access for setup. Later runs reuse the Docker layers and weights.

## How eight-card serving works

~~~text
one worker → 127.0.0.1:8000/v1 → private router
                                  ├─ module 0 · checkpoint + TOPLOC
                                  ├─ module 1 · checkpoint + TOPLOC
                                  ├─ modules 2 through 6
                                  └─ module 7 · checkpoint + TOPLOC
~~~

- The launcher reads [Intel’s index-to-module mapping](https://docs.habana.ai/en/latest/Orchestration/Multiple_Tenants_on_HPU/Multiple_Dockers_each_with_Single_Workload.html) at startup. It requires eight unique bus addresses, indices and module IDs with PCI ID `1da3:1020`. The router uses Docker’s runc runtime. Each decoder has one device, no network, and a private Unix socket. The checkpoint is downloaded once and mounted read-only. Each card needs enough HBM for the complete model and its working memory.
- The router forwards the original request body to one idle replica. It accepts eight simultaneous turns and queues up to 56 more for up to 30 seconds. Saturation returns HTTP 503. No automatic replay follows a failed POST. The scheduler preserves a running job’s slot if its caller disconnects.
- Authenticated `GET /health` requires matching healthy replicas and reports `data_parallel_size=8`, `tensor_parallel_size=1`. Authenticated `GET /pool` shows ready and busy module IDs, queue depth, peak simultaneous work and per-module completions. An unavailable replica takes the group out of full readiness. Existing work can finish on surviving replicas.
- In serving mode a failed decoder may restart twice independently. A third exit ends the node. The release check fails on the first decoder exit. Keep the launcher in the foreground. On SIGTERM it stops the router first and then its own containers.
- The worker owns enrollment, signing, reservations and paid sessions. It must support the measured card layout and send concurrent requests to utilize the group. The local test exercises small deterministic workloads. FLOP’s official hardware benchmark and signed calibration remain separate.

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

Each replica handles one sequence at a time. In single-card mode a busy backend returns HTTP 503. A failed capture makes health unavailable. The calibration route is separate from FLOP’s first-calibration GPU test.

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
