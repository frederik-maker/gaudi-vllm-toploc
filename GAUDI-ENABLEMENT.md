# Gaudi 2 · paid Testnet release

**Request to FLOP Labs** — ship one Gaudi 2 miner pack that takes a newly sponsored account from signed TPC measurement through paid inference and renewal on an eight-card node. Use one OpenAI-compatible model route and one account per node. Start with Qwen3-8B on a single route. The backend also supports TP2/4/8 and two isolated Qwen3 routes. DeepSeek requires a separate runtime decision.

The [Testnet installer guide](https://docs.flop.network/docs/run-miner?network=testnet) currently covers first calibration for already bonded Gaudi 2 accounts. New sponsorship, serving and renewal still need FLOP support. The public worker exposes a concrete hardware incompatibility. The private issuer and sponsor configuration cannot be determined from that image.

## Run the candidate

On an idle x86-64 Linux host with eight Gaudi 2 cards with the Intel driver, Habana Docker runtime, Python 3.10+ and Git, run

~~~sh
git clone --depth 1 https://github.com/frederik-maker/gaudi-vllm-toploc.git && ./gaudi-vllm-toploc/gaudi release-check --cards 8
~~~

For 32B-FP8 append `--model 32b-fp8` to both the check and serve commands. Omit `--cards 8` for one card.

The default downloads the pinned 8B weights (16.4 GB), Intel runtime and FLOP profile. Supply an existing checkpoint with `--model-dir` or the exact published profile via `DECODE_POLICY_FILE`. Inference runs offline with no listener or wallet. The test remeasures the checkpoint, validates the policy, launches eight isolated replicas, then runs 64 TOPLOC-bound turns and 64 short calibration requests through one router. It compares output tokens, proof lanes and evidence roots and runs FLOP’s capture checker including near-limit prefill. A mismatched chat codec fails qualification. **Hardware results pending.** A local pass does not grant network access.

## The worker change

Run `./gaudi worker-check` on any Python 3.10+ machine. It checks the pinned linux/amd64 GHCR manifests, both worker layers and the small DeepSeek execution profile layer. It verifies the layer digests, searches the bundle and compares both model examples against this repo. It never runs downloaded JS. The [inspection code](worker_check.py) contains the digests and search strings.

| In /repo/sdk/miner-worker/ | 0.1.745 | 0.1.768 |
| --- | ---: | ---: |
| miner-worker.mjs · NVIDIA PCI regex | 2,055,515 | 2,065,738 |
| miner-worker.mjs · missing inventory for declared miner | 2,057,403 | 2,067,626 |
| miner-worker.mjs · declaration transaction | 2,175,693 | 2,185,950 |
| miner-worker.mjs · fixed backend probe condition | 2,175,873 | 2,186,130 |
| controller.mjs · NVIDIA runtime requirement | 19,364 | 19,364 |
| provision-ready.mjs · Docker GPU selector | 1,690,608 | 1,699,929 |

Offsets are zero-based bytes in the published bundles. 0.1.745 is the documented installer baseline. 0.1.768 is a separate registry build.

1. **Installer and first cap.** Route Gaudi sponsorship or an approved grant through the supported Testnet onboarding path. Use the existing signed Gaudi TPC client on idle hardware before loading weights. Confirm the observer accepted the measurement, finish the 64-job pack and finalize the claim. Keep the same account and verified devices through handoff. Only one signer process should own the account at a time.
2. **Worker hardware check.** Add a Gaudi provider at the hardwareReady inventory read, before the NVIDIA CSV parser. Both `GPU_PROBE_FILE` and `GPU_INVENTORY_FILE` currently lead to a PCI field ending in `10de`. The optional fingerprint parser also expects an NVIDIA UUID, driver and VBIOS. Missing input fails for a declared miner. A differing commitment can trigger `hwCalibration.declareGpuInventory`. Reject a mismatch and preserve the existing declaration.
3. **Serving and renewal.** Qualify the Habana runtime and publish a digest-pinned backend with the fixed route below. Retain the model gate, current worker signing and DA paths. Connect renewals to fresh Gaudi measurement using the same device identity. Confirm admission, routing and settlement for this build.

### Host adapter

[gaudi-inventory.mjs](integration/gaudi-inventory.mjs) reads [hl-smi](https://docs.habana.ai/en/latest/Management_and_Monitoring/Embedded_System_Tools_Guide/System_Management_Interface_Tool.html) and Linux PCI sysfs. It targets homogeneous [1da3:1020](https://devicehunt.com/view/type/pci/vendor/1DA3/device/1020) hosts and rejects duplicate cards. Run `node integration/gaudi-inventory.mjs` to print a grouped candidate remark without serials or bus addresses.

Wire the following into the worker’s hardware check. The worker supplies the authenticated account, finalized storage and the matching verified TPC evidence. The adapter has no signing or submission function.

~~~js
const devices = await readGaudi2()
// Verify each device against the accepted TPC measurement for this account first.
// Use the exact canonical name, memory and fingerprint convention from enrollment.
checkDeclaration({
  devices,
  fingerprint,  // 0x-prefixed H256, or explicitly null if enrolled without one
  finalized,    // declaredGpuInventories(account).unwrap()[0].toHex() at finality
  registry: api.registry,
  blake2AsHex   // from @polkadot/util-crypto
})
~~~

The helper compares the SCALE-encoded remark and optional fingerprint with the finalized commitment. FLOP must confirm the standalone client’s canonical representation. If it differs, use the same upstream encoder on both paths. A grouped inventory alone cannot authenticate individual cards. Never replace a declared identity to make the comparison pass.

### One model route for eight cards

After the GPU test, `./gaudi serve --cards 8` starts the local candidate. Set `CALIBRATION_ENABLED=1` when the worker also needs the private calibration route. Use authenticated `GET /pool` for per-card counts. Confirm all eight replicas are present at `GET /health` before advertising capacity. The following fields are a worker integration fragment for a shared host network. Mount the same read-only weights for the worker and all replicas. Inject the backend credential privately into the worker as `INFERENCE_API_KEY`. Keep the session, account, chain, mailbox and DA configuration in the official installer.

~~~sh
MINER_BACKEND=openai
OPENAI_BASE_URL=http://127.0.0.1:8000/v1
MINER_MODEL=Qwen/Qwen3-8B
OPENROUTER_MODEL_SLUG=qwen/qwen3-8b
MODEL_CHECKPOINT_DIR=/opt/flop-miner/models/qwen3-8b
MODEL_HASH=0x2dc476dabd39fb86d216e04f3c50313a22fa9e5bfa65f8e236557c30ddfaba55
MODEL_PRECISION=BF16
DECODE_POLICY_HASH=0xe991156ea50360c72a72245ce48f13dda2b4fb5a3abf146872abe93b2c0587a9
TOPLOC_ENABLED=1
TOPLOC_PRECISION=bf16
~~~

The worker appends `/chat/completions` and reads authenticated `/health` at the origin. A worker in a separate container needs a private network route. Health reports the experimental build and the local Docker image ID when launched by this repo. FLOP must bind its approved runtime and chat codec to its release. The [public catalog](https://github.com/flop-labs/network/blob/2e48fe50659216da76e638284cb6a290d4a26b47/releases/models/qwen3-20261211/catalog.json) identifies a different runtime image.

## Tensor groups and dual routes

~~~sh
./gaudi release-check --model 32b-fp8 --cards 8 --tp 8
./gaudi release-check --route 8b:4:1:8101 --route 32b-fp8:4:4:8102
~~~

The first layout loads one checkpoint across eight cards. The second keeps both checkpoints resident and serves four 8B turns plus one 32B-FP8 turn concurrently. Use `serve` with the identical arguments to expose those backends privately. Set the measured capacity from the actual layout. One TP8 group handles one sequence at a time.

For [two-model discovery](https://github.com/flop-labs/network/blob/main/networks/testnet-model-routes.md), add Gaudi module groups to the supported provisioner. Keep separate checkpoint roots, policies, session keys and HTTPS endpoints in `SESSION_READY_MODELS_FILE`. Use a single account signer and shared capacity. Verify both admissions, simultaneous requests and cross-model hash rejection. Do not substitute NVIDIA identifiers for Gaudi devices.

## DeepSeek V4.1 execution profile

`./gaudi worker-check` verifies the digest of `/opt/flop-toploc/deepseek-v41-execution-profile.json` from layer 47 of [the pinned miner-vllm-toploc image](runtime.lock.json). It reports the version and commit independently of the hardware.

- FLOP's v0.1.716 profile pins vLLM 0.31.0 at `db9527a46873454610df6dbedf79a36d6bf1a7f6`. It permits TP8 with DP1, PP1 and no expert or sequence parallelism.
- The [Gaudi plugin release notes](https://github.com/vllm-project/vllm-gaudi/releases/tag/v0.33.0) list v0.30.0 as the final supported release for Gaudi 2.
- **Decision for FLOP Labs** — qualify a compatible backport of the pinned engine or specify an alternate Gaudi 2 TP8 execution profile. Validate the [checkpoint](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/08c8657f02291e11b6f6b63e0e16014f8e748518), full 40-layer prefill, quantization, token accounting, capture and validator replay. The separate native TP8 bridge only emits local diagnostics. Qwen qualification can proceed independently.

## Release acceptance

- Verify an eligible new account can enroll, finalize its first cap, restart without changing the declaration and renew.
- Confirm a signed readiness proof and an admitted buyer route. Send one independent paid turn. Verify its captured TOPLOC evidence, DA publication, finalized settlement and actual voucher credit.
- Confirm eight devices were measured, all eight participate under the configured DP/TP layout through the official worker, and the signed capacity matches that layout. Test renewal and a device failure. The local burst does not establish the worker’s actual dispatch concurrency.

**Why start here?** Both worker examples match the 8B BF16 and 32B-FP8 roots and policy hashes. The 8B profile avoids FP8 kernel qualification and the [two-route provisioning path](https://github.com/flop-labs/network/blob/main/networks/testnet-model-routes.md). Use the matching model name, slug, root, precision and policy from the worker’s second example for 32B-FP8. DeepSeek V4.1 and Kimi K3.1 each have explicit checkpoint and architecture requirements in both workers. They need their own compatible runner and capture validation.
