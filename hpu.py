"""vLLM v1 engine for one group of 1, 2, 4 or 8 HPUs. Import this entry point before importing torch."""

import os

os.environ.update(
    PT_HPU_LAZY_MODE="0",
    VLLM_ENABLE_V1_MULTIPROCESSING="0",
    VLLM_WORKER_MULTIPROC_METHOD="spawn",
    VLLM_NO_USAGE_STATS="1",
    HF_HUB_OFFLINE="1",
    TOKENIZERS_PARALLELISM="false",
)

import json
import threading
from importlib.metadata import version
from pathlib import Path

from backend import Backend, Spec, calibration, chat_codec, check
from capture import require
from catalog import engine_signature, select


class GaudiEngine:
    projection = None

    def __init__(self, spec):
        architecture, width, weight_format = engine_signature(select(spec.name))
        check(spec.width == width, "Unexpected hidden width")
        self.owner = threading.get_ident()
        versions = {p: version(p) for p in ("vllm", "vllm-gaudi", "transformers", "torch")}
        check(
            versions["vllm"] in ("0.26.0", "0.26.0+empty")
            and versions["vllm-gaudi"].split("+")[0] == "0.26.0"
            and versions["transformers"] == "5.14.1"
            and versions["torch"].split("+")[0] == "2.11.0",
            "Wrong inference stack",
        )
        import habana_frameworks.torch.core  # noqa: F401
        import torch
        from vllm import LLM

        from tensor_capture import validate_runner

        self.tp = int(os.getenv("GAUDI_TP", "1"))
        check(self.tp in (1, 2, 4, 8), "Invalid TP size")
        # The parent must not acquire a device before vLLM spawns the HCCL ranks.
        if self.tp == 1:
            check(
                torch.hpu.is_available() and torch.hpu.device_count() == 1, "Expose exactly one HPU"
            )
            device = torch.hpu.get_device_name(0)
            check("GAUDI2" in device.upper().replace(" ", ""), "This profile targets Gaudi 2")
        else:
            device = "Gaudi 2"
            modules = os.environ["HABANA_VISIBLE_MODULES"].split(",")
            check(len(set(modules)) == len(modules) == self.tp, "Wrong module list")
        check(not calibration.logits_plugins(), "Logits processor plugins are unsupported")
        window = spec.profile["max_model_len"]
        self.llm = LLM(
            model=str(spec.path),
            tokenizer=str(spec.path),
            trust_remote_code=False,
            load_format="safetensors",
            dtype="bfloat16",
            quantization=weight_format,
            tensor_parallel_size=self.tp,
            pipeline_parallel_size=1,
            distributed_executor_backend="mp" if self.tp > 1 else "uni",
            enable_expert_parallel=False,
            **({"worker_extension_cls": "tensor_capture.RankHooks"} if self.tp > 1 else {}),
            enable_prefix_caching=False,
            enable_chunked_prefill=False,
            enforce_eager=True,
            async_scheduling=False,
            max_num_seqs=1,
            max_model_len=window,
            max_num_batched_tokens=window,
            disable_log_stats=True,
        )
        signature = (width, architecture, weight_format, self.tp)
        if self.tp > 1:
            ranks = self.llm.collective_rpc("gaudi_capture_init", timeout=120, args=signature)
            require(sorted(ranks) == list(range(self.tp)), "Wrong TP group")
        else:
            core = self.llm.llm_engine.engine_core.engine_core
            self.model = validate_runner(
                core.model_executor.driver_worker.worker.model_runner, *signature
            )
        self.tokenizer = self.llm.get_tokenizer()
        self.report = dict(
            device=device,
            versions=versions,
            architecture=architecture,
            weights=weight_format or "bf16",
            codec_version_match=chat_codec.runtime_pinned(),
        )

    def generate(self, ids, params):
        require(threading.get_ident() == self.owner, "Generate called on wrong thread")
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt

        return self.llm.generate(
            [TokensPrompt(prompt_token_ids=list(ids))], SamplingParams(**params), use_tqdm=False
        )


def load():
    path = Path(os.environ["MODEL_DIR"]).resolve(strict=True)
    policy = json.loads(
        Path(os.environ["DECODE_POLICY_FILE"]).read_text()
        if "DECODE_POLICY_FILE" in os.environ
        else os.environ["DECODE_POLICY"]
    )
    spec = Spec.measure(
        path,
        os.environ["MODEL_NAME"],
        os.environ["MODEL_HASH"],
        policy,
        os.environ["DECODE_POLICY_HASH"],
    )
    service = Backend(spec, GaudiEngine(spec), os.getenv("CALIBRATION_ENABLED") == "1")
    # A non-bucket-aligned cold prompt must replay on the actual loaded engine.
    ids = [42, 17, 31, 11, 37, 13, 43]

    def sample():
        output, rows = service.run(ids, dict(max_tokens=1, temperature=0.0, seed=0))
        return list(output.token_ids), rows

    require(sample() == sample(), "Non-deterministic startup capture")
    return service
