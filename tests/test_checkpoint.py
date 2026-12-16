"""Optional integration test with a real local checkpoint and Transformers on CPU."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from backend import Backend, produce_lanes
from qualify import digest, exercise, local_spec


class CPU:
    report = dict(device="CPU reference", codec_version_match=False)

    def __init__(self, path):
        from transformers import AutoTokenizer, Qwen3ForCausalLM

        torch.set_num_threads(3)
        self.model = Qwen3ForCausalLM.from_pretrained(
            path,
            dtype=torch.bfloat16,
            local_files_only=True,
            attn_implementation="eager",
            use_safetensors=True,
        ).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.projection = self.model.lm_head, 0
        self.oracle = []

    @torch.inference_mode()
    def generate(self, ids, params):
        assert params["temperature"] == 0
        tokens = []
        cache = None
        for i in range(params["max_tokens"]):
            inputs = ids if i == 0 else tokens[-1:]
            pos = torch.arange(0, len(ids)) if i == 0 else torch.tensor([len(ids) + i - 1])
            out = self.model(
                input_ids=torch.tensor([inputs]),
                position_ids=pos.unsqueeze(0),
                past_key_values=cache,
                use_cache=True,
                output_hidden_states=True,
                logits_to_keep=1,
            )
            if i == 0:
                self.oracle.append(out.hidden_states[-1][0, -1].float().tolist())
            cache = out.past_key_values
            tokens.append(int(out.logits[0, -1].argmax()))
        result = SimpleNamespace(
            token_ids=tokens,
            text=self.tokenizer.decode(
                tokens, skip_special_tokens=params.get("skip_special_tokens", True)
            ),
            finish_reason="length",
        )
        return [SimpleNamespace(outputs=[result], prompt_token_ids=ids)]


@pytest.mark.skipif(
    not os.getenv("QWEN_TEST_DIR"), reason="Set QWEN_TEST_DIR to a local Qwen3-0.6B checkpoint"
)
def test_real_checkpoint():
    path = Path(os.environ["QWEN_TEST_DIR"])
    engines = []

    def load():
        spec = local_spec(path, "Qwen/Qwen3-0.6B")
        assert spec.width == 1024
        engines.append(CPU(path))
        return Backend(spec, engines[0], True)

    summary = exercise(load, full_replay=os.getenv("QWEN_SMOKE_ONLY") != "1")
    seed = bytes.fromhex(digest("greedy"))
    for field, i in [("topk", 0), ("difr", 2)]:
        assert summary[field] == produce_lanes(engines[0].oracle[i], field, seed, k=8)
    print(json.dumps(summary))
