# What was tested

## Real checkpoint, CPU

A local Qwen3-0.6B checkpoint ran with PyTorch 2.11.0 and Transformers 5.14.1 in BF16. The test adapter used a greedy loop and the model's language head. It used the same final-norm hook, binding checks, HTTP handlers and FLOP evidence code as the HPU target. The HPU path uses the vLLM logits processor instead of the Transformers language head.

- Repeated cold completions matched. The test rejected a changed prompt under the old binding.
- For the raw prompt and the structured chat request, TOPK and DIFR respectively matched lanes independently computed from the model's returned hidden states.
- Evidence for five prompt tokens and three generated tokens contained five prefill rows plus two decode rows. The evidence root recomputed from the rows matched.

The values below describe the short CPU fixture. Hardware, kernels or a different checkpoint can change the results.

~~~json
{
  "model": "Qwen/Qwen3-0.6B",
  "model_root": "2a322e8c734faf5cf671f8e2ee5e669dea645a99fbd124b32b359c7aca69a273",
  "local_policy_hash": "4e0e7f2cdb196f69848724ff1c3f9e278503ed6b601d9df2c300507435339ba7",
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

After cleanup, the short CPU suite passed 18 tests. The two runs matched on all fixture values above. Starlette emitted a deprecation warning about the HTTPX test transport. These checks do not run a live chain validator.

## Failure tests

Synthetic tensors use flat and batched shapes, an extra residual, padded rows and a separate projection input. The tests require refusal on changed token IDs, bad positions, an unexpected padding value, an incomplete prompt, FP32 activations, a wrong projected row and a different decode trajectory. Other tests cover busy admission, credential checks, policy mismatch, disabled calibration, request size and runtime file tampering.

## Still unverified

The Linux image build, device allocation, HPU hooks, 8B and 14B inference, cross-hardware replay tolerance, signed worker interoperability, validator acceptance and paid settlement all need independent tests. No accelerator throughput or reward claim follows from the CPU results.

For a hardware report, retain the image digest, model root, driver and package versions, the final qualification JSON, and the first failing check if any. Exclude host identifiers, tokens and private request data.
