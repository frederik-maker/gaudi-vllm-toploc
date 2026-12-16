# What was tested

## Eight-way tensor split on CPU

[The distributed test](tests/qwen_shards.py) used the real Qwen3-0.6B checkpoint. Eight Gloo processes divided query, key, value, output, MLP and vocabulary projection weights across all 28 layers. Each process ran the same rank hooks used by the vLLM extension. A separate unsplit pass computed the reference. The test uses FP32 compute and a BF16 final projection boundary.

| Check | Recorded result |
| --- | --- |
| First greedy token ID | 358 on both paths |
| Captured rows | 4 per rank, all eight digests equal |
| Repeat prefill | Same SHA-256 on both runs |
| Activation SHA-256 | `f7d0381b41fa333cbc3fa5b39fb9a3aaae4f7e79309ee3a6b390b2f78d1e4582` |

From the repo root, with the CPU test dependencies installed, run

~~~sh
PYTHONPATH=. OMP_NUM_THREADS=1 python -m torch.distributed.run --nnodes=1 \
  --nproc-per-node=8 --master-addr=127.0.0.1 --master-port=29561 \
  tests/qwen_shards.py /path/to/Qwen3-0.6B
~~~

The test compares tokens and minimum per-row cosine similarity against 0.999. The recorded digest can vary by CPU and library version. The independent eager test exercises sharding and capture. HCCL, vLLM worker injection and full HPU replay still require hardware.

## Multi-model and native checks

- Two simultaneous local routers with separate Unix socket trees served five overlapping requests using test backends. All five returned their assigned model and request ID.
- Rank tests rejected stale IDs, missing or duplicate ranks, extra activation payloads, nonfinite values, malformed lengths and conflicting digests.
- The installed external DeepSeek engine ran a miniature model across eight CPU processes. The HTTP calibration path returned seven activation rows for five input and three output tokens. Repeated evidence roots matched. The external engine is required to reproduce that run. The full 501.4 GB checkpoint was neither fetched nor run.
- The worker audit independently verified the V4.1 execution profile and reported vLLM 0.31.0. The local native engine does not meet that pin.

## Real checkpoint, CPU

A local Qwen3-0.6B checkpoint ran with PyTorch 2.11.0 and Transformers 5.14.1 in BF16. The test adapter used a greedy loop and the model's language head. It used the same final-norm hook, binding checks, HTTP handlers and FLOP evidence code as the HPU target. The HPU path uses the vLLM logits processor instead of the Transformers language head.

- Repeated cold completions matched. The test rejected a changed prompt under the old binding.
- For the raw prompt and the structured chat request, TOPK and DIFR respectively matched lanes independently computed from the model's returned hidden states.
- Evidence for five prompt tokens and three generated tokens contained five prefill rows plus two decode rows. The evidence root recomputed from the rows matched.

The values below describe the short CPU fixture. Hardware, kernels or a different checkpoint can change the results.

~~~json
{
  "model": "Qwen/Qwen3-0.6B",
  "model_root": "30fdf46c80228c15530e900d1773d059d244ecb238a883bec4430247306b86f0",
  "local_policy_hash": "c8e6081b0b1ac0a6865b8c95b329d123c66c248fae2c6fd226b7092699ac19a9",
  "prefill": [
    5,
    1024
  ],
  "topk": [
    -32768,
    -28250,
    15562,
    -15000,
    14500,
    12375,
    12125,
    -12000
  ],
  "first_tokens": [
    12095,
    13
  ],
  "difr": [
    32767,
    -9428,
    1635,
    26348,
    -9336,
    -32768,
    32767,
    -32768
  ],
  "replay_equal": true,
  "calibration_rows": 7,
  "evidence_root": "7db0b129ed10ea7b1ab30ebb2bf2394b98cb5cf23a9659340e5170ac17308ce0"
}
~~~

## Upstream capture checker

The full CPU run passed the published validate_capture.py checks with the HTTP transport redirected into FastAPI TestClient. The validator and lane producer are hash-locked in runtime.lock.json. It checked the following results.

| Probe | Observed |
| --- | --- |
| Repeated request | Identical lanes |
| Repeated long prefix | Both passes captured 670 × 1,024 |
| Near context limit | Captured all 1,504 real prompt rows |
| Greedy coherence | First answer word was Paris |
| Wrong prompt hash | Rejected |
| Separate tokenizer load and replay | Identical render hashes |

The short CPU fixture passed. The two runs matched on all fixture values above. Starlette emitted a deprecation warning about the HTTPX test transport. These checks do not run a live chain validator.

## Eight-replica CPU run

Eight independent Qwen3-0.6B model graphs used the same read-only BF16 parameter storage on CPU. Each graph had its own capture hooks, server and Unix socket. The real router dispatched requests through the same HTTP handlers used for the HPU target.

| Local workload | Result |
| --- | --- |
| 64 turns with distinct task hashes | 64 matching bindings, eight jobs in flight at peak |
| Repeated text and seed | Same TOPK lanes and token IDs across replicas |
| 64 calibration requests, five prompt tokens and three generated tokens | Seven rows per request, every evidence root recomputed, identical roots and tokens |
| Distribution in the recorded run | Eight turns and eight calibration requests per replica |

Reproduce with `DP8_QWEN_DIR=/path/to/Qwen3-0.6B OMP_NUM_THREADS=1 python -m pytest -s tests/test_pool.py` after installing the test dependencies and codec. Scheduling can change the per-replica counts. Other tests cover mismatched profiles, invalid device mapping, dropped connections, cancellation, queue deadlines, replica restarts and shutdown order.

These results cover CPU inference and routing. The host launcher, eight-container Habana setup, actual HPU capture, full release replay on HPU and official miner dispatch remain unverified.

## Model headers and launcher

All 59 safetensors shards were checked by range requests against the locked revisions. The shard headers agreed with the file lengths and model indices. The model's final normalization weight was BF16 in every case, including the FP8 checkpoint. This only verifies the saved tensor layout. The live hook separately checks the activation dtype and the row presented to the logits processor.

| Model | Tensors | Final norm width |
| --- | ---: | ---: |
| 0.6B | 311 | 1,024 |
| 1.7B | 311 | 2,048 |
| 4B | 398 | 2,560 |
| 8B | 399 | 4,096 |
| 14B | 443 | 5,120 |
| 30B-A3B | 18,867 | 2,048 |
| 32B | 707 | 5,120 |
| 32B-FP8 | 1,155 | 5,120 |

The launcher verified a complete cached 0.6B snapshot, using a preexisting weight file and downloading the metadata. It reproduced both published content roots for 8B and 32B-FP8 from the per-file digests. The Linux build, public registry policy download, Docker invocation and hardware paths were checked through metadata, source inspection or simulated responses only. The Intel image manifest and configuration were fetched and their digests verified.

## Failure tests

Synthetic tensors use flat and batched shapes, an extra residual, padded rows and a separate projection input. The tests require refusal on changed token IDs, bad positions, an unexpected padding value, an incomplete prompt, FP32 activations, a wrong projected row and a different decode trajectory. Other tests cover busy admission, credential checks, policy mismatch, disabled calibration, request size and runtime file tampering.

## Worker and inventory integration

The read-only inspection downloaded the pinned public 0.1.745 and 0.1.768 worker layers. Both sets of example model names, hashes, measured roots, activation precisions and decode policy hashes matched the two published entries in this repo. The [release note](GAUDI-ENABLEMENT.md) records the NVIDIA-specific checks by byte offset. This is static analysis.

Four Node tests passed using synthetic host observations. The two declaration vectors were checked against @polkadot/types 17.0.2 and @polkadot/util-crypto 14.0.3. The last test runs with `POLKADOT_TEST=1 node --test tests/inventory.test.mjs` when those libraries are available. The other three use only built-in Node modules.

## Still unverified

The Linux image build, live profile retrieval, device allocation, HPU hooks, inference on every HPU candidate, cross-hardware replay tolerance, signed worker interoperability, validator acceptance and paid settlement all need independent tests. No accelerator throughput or reward claim follows from the CPU results.

For a hardware report, retain the image digest, model root, driver and package versions, the final qualification JSON, and the first failing check if any. Exclude host identifiers, tokens and private request data.
