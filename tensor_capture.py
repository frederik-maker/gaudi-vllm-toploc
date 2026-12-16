"""Same-turn TOPLOC capture on every vLLM tensor-parallel worker.

The host receives a digest per rank and BF16 bytes from rank zero only. No
second forward or output reconstruction. A missed or disagreeing rank fails
the request and the serving process.
"""

import hashlib
import secrets

import torch

from capture import CaptureError, FinalNorm, require


def validate_runner(runner, width, architecture, quantization, tp):
    from vllm_gaudi.v1.worker.hpu_model_runner import HPUModelRunner

    require(isinstance(runner, HPUModelRunner), "Wrong worker")
    require(
        "GAUDI2" in torch.hpu.get_device_name(torch.hpu.current_device()).upper().replace(" ", ""),
        "Expected Gaudi 2 on every rank",
    )
    cfg = runner.vllm_config
    p = cfg.parallel_config
    require(
        not cfg.cache_config.enable_prefix_caching
        and not cfg.scheduler_config.async_scheduling
        and cfg.scheduler_config.max_num_seqs == 1
        and cfg.speculative_config is None
        and cfg.model_config.enforce_eager
        and p.world_size == tp
        and p.tensor_parallel_size == tp
        and p.pipeline_parallel_size == 1
        and p.data_parallel_size == 1
        and not p.enable_expert_parallel,
        "Unexpected scheduling or parallel group",
    )
    model = runner.get_model()
    weight = model.model.norm.weight
    require(
        type(model).__name__ == architecture
        and cfg.model_config.quantization == quantization
        and weight.device.type == "hpu"
        and tuple(weight.shape) == (width,)
        and weight.dtype == torch.bfloat16,
        "Wrong final norm",
    )
    return model


class RankHooks:
    """Injected into vLLM's worker class by worker_extension_cls."""

    def gaudi_capture_init(self, width, architecture, quantization, tp):
        self._gc_model = validate_runner(self.model_runner, width, architecture, quantization, tp)
        self._gc_width = width
        self._gc_active = None
        return self.rank

    def gaudi_capture_begin(self, nonce, ids, evidence):
        require(self._gc_active is None, "Stale rank capture")
        capture = FinalNorm(self._gc_model, ids, self._gc_width, evidence=evidence)
        capture.__enter__()
        self._gc_active = (nonce, capture)
        return self.rank

    def gaudi_capture_clear(self):
        active = self._gc_active
        self._gc_active = None
        if active is not None:
            active[1].__exit__(None, None, None)
        return self.rank

    def gaudi_capture_finish(self, nonce, tokens):
        active = self._gc_active
        self.gaudi_capture_clear()
        require(active is not None and active[0] == nonce, "Wrong tensor capture generation")
        tensor = active[1].finish(tokens, as_tensor=True)
        data = tensor.contiguous().view(torch.uint8).numpy().tobytes()
        return (self.rank, nonce, hashlib.sha256(data).digest(), data if self.rank == 0 else None)


def merge(reports, nonce, tp, rows, width):
    require(
        len(reports) == tp and sorted(r[0] for r in reports) == list(range(tp)),
        "Missing or duplicate tensor rank",
    )
    lead = next(r for r in reports if r[0] == 0)
    data = lead[3]
    require(isinstance(data, bytes) and len(data) == 2 * rows * width, "Wrong tensor capture size")
    sha = hashlib.sha256(data).digest()
    require(
        all(
            n == nonce and digest == sha and (rank == 0 or payload is None)
            for rank, n, digest, payload in reports
        ),
        "Tensor rank disagreement",
    )
    host = torch.frombuffer(bytearray(data), dtype=torch.bfloat16).reshape(rows, width)
    require(torch.isfinite(host.float()).all().item(), "Nonfinite tensor receipt")
    return host.float().tolist()


class TensorCapture:
    def __init__(self, engine, ids, width, evidence):
        self.rpc = engine.llm.collective_rpc
        self.tp = engine.tp
        self.ids = ids
        self.width = width
        self.evidence = evidence
        self.nonce = secrets.token_hex(16)
        self.done = False

    def clear(self):
        self.rpc("gaudi_capture_clear", timeout=30)

    def __enter__(self):
        try:
            ranks = self.rpc(
                "gaudi_capture_begin", timeout=30, args=(self.nonce, self.ids, self.evidence)
            )
            require(sorted(ranks) == list(range(self.tp)), "Incomplete capture group")
            return self
        except Exception as exc:
            try:
                self.clear()
            except Exception:
                pass
            raise CaptureError("Cannot arm tensor group") from exc

    def finish(self, tokens):
        try:
            results = self.rpc("gaudi_capture_finish", timeout=120, args=(self.nonce, tokens))
            self.done = True
            rows = len(self.ids) + len(tokens) - 1 if self.evidence else 1
            return merge(results, self.nonce, self.tp, rows, self.width)
        except CaptureError:
            raise
        except Exception as exc:
            raise CaptureError("Failed to collect tensor ranks") from exc

    def __exit__(self, *args):
        if not self.done:
            self.clear()
