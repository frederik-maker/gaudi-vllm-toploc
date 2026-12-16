"""Experimental text service for an installed V4.1 Flash engine on one TP8 node.

No FLOP model registration or network receipts. The numerical implementation
is a separately supplied dependency. Only rank zero parses client requests.
"""

import hashlib
import json
import os
import sys
from pathlib import Path

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
REVISION = "08c8657f02291e11b6f6b63e0e16014f8e748518"
CONFIG = "8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879"
ENGINE_HASH = "9d11c79308953c22804474e4a9e8edaccf383ccdf653d1012e4708191410801b"


def verify_engine(folder):
    package = Path(folder) / "dsg"
    if package.is_symlink() or not package.is_dir():
        raise ValueError("Provide an installed DeepSeek TP8 engine directory containing dsg/")
    digest = hashlib.sha256()
    for p in sorted(package.iterdir()):
        if p.is_symlink():
            raise ValueError("Unexpected symlink in engine")
        if p.name == "__pycache__":
            continue
        if not p.is_file() or p.suffix not in (".py", ".json", ".gz"):
            raise ValueError("Unexpected engine files")
        digest.update(p.name.encode() + b"\x00" + hashlib.sha256(p.read_bytes()).digest())
    if digest.hexdigest() != ENGINE_HASH:
        raise ValueError("Unrecognized DeepSeek engine version")
    return package


def load_rank(device, miniature, root):
    import torch
    import torch.distributed as dist
    from dsg.checkpoint import LOCK, Vocab, build, config, load
    from dsg.runtime import init

    if (
        LOCK["model"] != MODEL
        or LOCK["revision"] != REVISION
        or LOCK["files"]["config.json"]["sha256"] != CONFIG
    ):
        raise RuntimeError("Wrong publisher checkpoint")
    dev, tp, rank = init(device)
    if tp != 8:
        raise RuntimeError("Eight ranks required")
    if miniature:
        from dsg.smoke import sample_net

        net = sample_net(dev, tp, rank)
        vocab = None
    else:
        if device != "hpu":
            raise RuntimeError("Full model requires HPU")
        vocab = Vocab(root)
        net = load(build(config(2048), vocab), root, rank, tp, dev)
    dist.barrier()
    group = Group(net, vocab, dev, rank)
    # Sanity-check a repeated cold prompt on all ranks before starting HTTP.
    with torch.inference_mode():
        a = group.forward([17, 24, 41, 71, 93], 3, True)
        b = group.forward([17, 24, 41, 71, 93], 3, True)
        if a != b:
            raise RuntimeError("Cold replay drift")
    return group


class Group:
    def __init__(self, net, vocab, device, rank):
        import torch
        import torch.distributed as dist

        self.t = torch
        self.dist = dist
        self.device = device
        self.rank = rank
        self.net = net
        self.vocab = vocab
        self.size = len(vocab) if vocab else 256
        self.eos = vocab.backend_tokenizer.token_to_id("<｜end▁of▁sentence｜>") if vocab else None
        self.stopped = False
        if vocab and (self.size != 129280 or self.eos is None):
            raise RuntimeError("Wrong tokenizer")

    def exchange(self, ids, steps, evidence):
        t = self.t
        header = t.tensor([len(ids), steps, int(evidence)], device=self.device, dtype=t.int32)
        self.dist.broadcast(header, src=0)
        length, steps, exact = header.cpu().tolist()
        if not length:
            self.stopped = True
            return None
        data = t.tensor(ids if self.rank == 0 else [0] * length, device=self.device, dtype=t.int32)
        self.dist.broadcast(data, src=0)
        with t.inference_mode():
            return self.forward(data.cpu().tolist(), steps, bool(exact))

    def forward(self, ids, steps, exact):
        t = self.t
        net = self.net
        tokens = []
        rows = []
        current = []

        def capture(module, args, result):
            current.append(result.detach())

        def projected(module, args):
            current.append(args[0].detach())

        norm = net.norm.register_forward_hook(capture)
        head = net.head.register_forward_pre_hook(projected)
        try:
            pos = 0
            for _ in range(steps):
                inputs = ids if not tokens else tokens[-1:]
                current.clear()
                logits = net(t.tensor([inputs], dtype=t.long, device=self.device), pos)
                if (
                    len(current) != 2
                    or current[0].dtype != t.bfloat16
                    or current[0].shape[:2] != (1, len(inputs))
                ):
                    raise RuntimeError("Unexpected final norm")
                if not t.equal(current[0], current[1]):
                    raise RuntimeError("Projection mismatch")
                if exact:
                    rows.append(current[0][0].clone())
                elif not tokens:
                    rows.append(current[0][0, -1:].clone())
                if not bool(t.isfinite(logits).all().item()):
                    raise RuntimeError("Nonfinite logits")
                pred = logits.argmax(-1).int()
                self.dist.broadcast(pred, src=0)
                token = int(pred.item())
                if not exact and token == self.eos:
                    break
                tokens.append(token)
                pos += len(inputs)
        finally:
            norm.remove()
            head.remove()
        host = t.cat(rows).cpu().contiguous()
        if not t.isfinite(host.float()).all().item():
            raise RuntimeError("Nonfinite activations")
        sha = hashlib.sha256(host.view(t.uint8).numpy().tobytes()).digest()
        part = t.tensor(list(sha), dtype=t.int32, device=self.device)
        hashes = [t.empty_like(part) for _ in range(8)]
        self.dist.all_gather(hashes, part)
        if not all(t.equal(x.cpu(), part.cpu()) for x in hashes):
            raise RuntimeError("Activation mismatch across TP ranks")
        if self.rank == 0:
            return tokens, host.float().tolist(), sha.hex()

    def close(self):
        if not self.stopped:
            self.exchange([], 0, False)
        self.dist.destroy_process_group()

    def health(self):
        return dict(
            ok=True,
            model=MODEL if self.vocab else "miniature",
            tensor_parallel_size=8,
            data_parallel_size=1,
            context=self.net.max_seq_len,
            precision="bf16",
            runtime="native",
            network_approved=False,
            local_only=True,
        )

    def chat(self, body):
        if (
            set(body) - {"messages", "model", "max_tokens", "stream", "temperature"}
            or body.get("model") != MODEL
            or not self.vocab
        ):
            raise ValueError("Expected a single local chat turn")
        messages = body.get("messages")
        steps = body.get("max_tokens", 32)
        if (
            not isinstance(messages, list)
            or len(messages) != 1
            or not isinstance(messages[0], dict)
            or set(messages[0]) != {"role", "content"}
            or messages[0]["role"] != "user"
            or not isinstance(messages[0]["content"], str)
            or body.get("stream", False) is not False
            or body.get("temperature", 0) != 0
            or type(steps) is not int
            or not 1 <= steps <= self.net.max_seq_len
        ):
            raise ValueError("Unsupported request")
        ids = self.vocab.prompt(messages[0]["content"])
        if not ids or len(ids) + steps > self.net.max_seq_len:
            raise ValueError("Prompt out of bounds")
        tokens, rows, sha = self.exchange(ids, steps, False)
        from lane_producer import topk_lanes

        text = self.vocab.backend_tokenizer.decode(tokens, skip_special_tokens=True)
        return dict(
            model=MODEL,
            choices=[
                dict(
                    index=0,
                    message=dict(role="assistant", content=text),
                    finish_reason="length" if len(tokens) == steps else "stop",
                )
            ],
            usage=dict(
                prompt_tokens=len(ids),
                completion_tokens=len(tokens),
                total_tokens=len(ids) + len(tokens),
            ),
            local_capture=dict(sha256=sha, ranks=8, topk=topk_lanes(rows[0], k=8)),
        )

    def calibrate(self, body):
        import calibration

        ids, n = calibration.calibration_request(
            body, max_model_len=self.net.max_seq_len, n_vocab=self.size
        )
        # Bound memory for local evidence responses on the native research route.
        if len(ids) + n > 256:
            raise ValueError("Local probe exceeds 256 positions")
        tokens, rows, _ = self.exchange(ids, n, True)
        return dict(
            output_token_ids=tokens,
            local_only=True,
            evidence=calibration.calibration_evidence(
                rows, prompt_tokens=len(ids), generated_tokens=n, hidden=len(rows[0])
            ),
        )


def main():
    import runtime

    runtime.activate()
    engine = Path(os.environ["ENGINE_DIR"])
    verify_engine(engine)
    sys.path.insert(0, str(engine))
    device, mode = sys.argv[1:]
    if device not in ("cpu", "hpu", "launch") or mode not in ("tiny", "check", "serve"):
        raise ValueError("Unexpected runtime")
    if device == "launch":
        if mode != "tiny":
            from dsg.stage import verify

            verify(Path("/model"))
        os.execv(
            sys.executable,
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--nnodes=1",
                "--nproc-per-node=8",
                "--max-restarts=0",
                "--master-addr=127.0.0.1",
                "--master-port=29537",
                "--module",
                "native_tp",
                "hpu",
                mode,
            ],
        )
    rank = int(os.environ["RANK"])

    def load():
        return load_rank(device, mode == "tiny", Path(os.environ.get("MODEL_DIR", "/model")))

    if rank:
        group = load()
        while not group.stopped:
            group.exchange([], 0, False)
        group.close()
        return

    import secrets

    from server import create_app

    key = (
        sys.stdin.buffer.readline(8192).strip()
        if mode == "serve"
        else secrets.token_hex(32).encode()
    )
    app = create_app(load, key)
    if mode == "serve":
        import uvicorn

        worker = uvicorn.Server(
            uvicorn.Config(app, uds="/channel/engine.sock", proxy_headers=False, access_log=False)
        )
        app.state.on_engine_failure = lambda: setattr(worker, "should_exit", True)
        worker.run()
        if not getattr(app.state, "backend", None) or app.state.failed:
            raise RuntimeError("Native service stopped unexpectedly")
        return
    import calibration
    from fastapi.testclient import TestClient

    with TestClient(app, headers={"Authorization": "Bearer " + key.decode()}) as client:
        report = client.get("/health").raise_for_status().json()
        request = {"prompt_token_ids": [17, 24, 41, 71, 93], "generated_tokens": 3}
        a = client.post("/v1/calibration/generate", json=request).raise_for_status().json()
        b = client.post("/v1/calibration/generate", json=request).raise_for_status().json()
        ev = a["evidence"]
        root = calibration.evidence_root(ev["rows"], hidden=ev["hidden"], prompt_tokens=5)
        if a != b or len(ev["rows"]) != 7 or len(a["output_token_ids"]) != 3 or root != ev["root"]:
            raise RuntimeError("Native replay failed")
        if mode == "check":
            req = dict(
                model=MODEL, messages=[dict(role="user", content="Name a planet.")], max_tokens=8
            )
            report["sample"] = (
                client.post("/v1/chat/completions", json=req)
                .raise_for_status()
                .json()["choices"][0]
            )
        print(
            json.dumps(dict(report, device=device, receipt_rows=7, root=root, replay_equal=True)),
            flush=True,
        )


if __name__ == "__main__":
    main()
