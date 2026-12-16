"""Optional Gloo CPU check of real rank hooks on a sharded Qwen3-0.6B prefill.

This is an independent eager reference, not the vLLM HPU executor. Uses FP32
matmuls and a BF16 projection boundary. Run as described in VALIDATION.md.
"""

import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from torch import distributed as dist
from torch import nn
from torch.nn import functional as F

from tensor_capture import RankHooks, merge


def norm(x, w):
    return F.rms_norm(x, (x.shape[-1],), w.float(), eps=1e-6)


class Projection(nn.Module):
    def forward(self, weight, x):
        return F.linear(x.float(), weight.float())


class LastNorm(nn.Module):
    def forward(self, x, weight):
        return norm(x, weight).bfloat16()


class Prefill(nn.Module):
    def __init__(self, store, rank, tp):
        super().__init__()
        self.store, self.rank, self.tp = store, rank, tp
        self.model = nn.Module()
        self.model.norm = LastNorm()
        self.logits_processor = Projection()

    def weight(self, name, axis=None):
        w = self.store.get_tensor("model." + name + ".weight")
        return w if axis is None else w.chunk(self.tp, axis)[self.rank]

    def reduce(self, x):
        if self.tp > 1:
            dist.all_reduce(x)
        return x

    def forward(self, input_ids, positions):
        theta = 1e6 ** (-torch.arange(0, 128, 2) / 128)
        angles = torch.outer(positions.float(), theta).repeat(1, 2)

        def rotary(x):
            a, b = x.chunk(2, dim=-1)
            return x * angles.cos() + torch.cat([-b, a], dim=-1) * angles.sin()

        x = self.weight("embed_tokens")[input_ids].float()
        for i in range(28):

            def weight(name, axis=None):
                return self.weight(f"layers.{i}." + name, axis)

            z = norm(x, weight("input_layernorm"))

            def projection(name):
                w = weight(f"self_attn.{name}_proj", 0)
                return F.linear(z, w.float()).view(len(x), -1, 128).transpose(0, 1)

            q = rotary(norm(projection("q"), weight("self_attn.q_norm")))
            k = rotary(norm(projection("k"), weight("self_attn.k_norm")))
            v = projection("v")
            h = F.scaled_dot_product_attention(
                q, k.repeat_interleave(2, 0), v.repeat_interleave(2, 0), is_causal=True
            )
            x = x + self.reduce(
                F.linear(
                    h.transpose(0, 1).reshape(len(x), -1), weight("self_attn.o_proj", 1).float()
                )
            )
            z = norm(x, weight("post_attention_layernorm"))
            h = F.silu(F.linear(z, weight("mlp.gate_proj", 0).float())) * F.linear(
                z, weight("mlp.up_proj", 0).float()
            )
            x = x + self.reduce(F.linear(h, weight("mlp.down_proj", 1).float()))
        return self.model.norm(x, self.weight("norm"))

    def prefill(self, ids):
        x = self(input_ids=torch.tensor(ids), positions=torch.arange(len(ids)))
        logits = self.logits_processor(self.weight("embed_tokens", 0), x[-1:])
        if self.tp > 1:
            parts = [torch.empty_like(logits) for _ in range(self.tp)]
            dist.all_gather(parts, logits)
            logits = torch.cat(parts, -1)
        return x, int(logits.argmax())


@torch.no_grad()
def run(folder):
    cfg = json.loads((folder / "config.json").read_text())
    if [
        cfg[k]
        for k in (
            "hidden_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "tie_word_embeddings",
        )
    ] != [1024, 28, 16, 8, 128, True]:
        raise ValueError("Expected Qwen3-0.6B")
    rank, tp = dist.get_rank(), dist.get_world_size()
    if tp not in (2, 4, 8):
        raise ValueError("Choose TP2, TP4 or TP8")
    ids = [9707, 11, 1495, 0]
    with safe_open(folder / "model.safetensors", framework="pt", device="cpu") as store:
        worker = RankHooks()
        worker.rank = rank
        worker._gc_width = 1024
        worker._gc_active = None
        worker._gc_model = Prefill(store, rank, tp)
        roots = []
        for nonce in ("first", "repeat"):
            worker.gaudi_capture_begin(nonce, ids, True)
            _, token = worker._gc_model.prefill(ids)
            item = worker.gaudi_capture_finish(nonce, [token])
            reports = [None] * tp
            dist.all_gather_object(reports, item)
            rows = merge(reports, nonce, tp, len(ids), 1024)
            roots.append(item[2].hex())
        if roots[0] != roots[1]:
            raise RuntimeError("Replay mismatch")
        if rank == 0:
            baseline, expected = Prefill(store, 0, 1).prefill(ids)
            cos = F.cosine_similarity(baseline.float(), torch.tensor(rows)).min().item()
            if token != expected or cos < 0.999:
                raise RuntimeError("Reference mismatch")
            print(
                json.dumps(
                    dict(
                        tp=tp,
                        rows=len(ids),
                        token=token,
                        min_cosine=cos,
                        sha256=roots[0],
                        reference_token=expected,
                        replay_equal=True,
                    )
                ),
                flush=True,
            )
        dist.barrier()


if __name__ == "__main__":
    dist.init_process_group("gloo")
    try:
        run(Path(sys.argv[1]))
    finally:
        dist.destroy_process_group()
