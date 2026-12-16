"""Optional local-only DeepSeek TP8 integration. The engine stays outside this repo."""

import json
import os
import secrets
import subprocess
import tempfile
from pathlib import Path

from native_tp import MODEL, REVISION, verify_engine
from node_launch import detect, packet, supervise
from profiles import env_or_file, local_credential


def text_snapshot(package, cache):
    from weights import snapshot

    lock = json.loads((package / "lock.json").read_text())
    if lock["model"] != MODEL or lock["revision"] != REVISION:
        raise ValueError("Unexpected DeepSeek snapshot")
    files = {
        name: dict(size=meta["bytes"], sha256=meta["sha256"])
        for name, meta in lock["files"].items()
        if meta["text"]
    }
    if len(files) != 48 or sum(d["size"] for d in files.values()) != 501406886543:
        raise ValueError("Unexpected text weights")
    print("Staging 501.4 GB of pinned text weights and metadata", flush=True)
    return snapshot(dict(repo=MODEL, revision=REVISION, files=files), cache, reserve=20_000_000_000)


def configuration(args):
    if not args.engine_dir:
        raise ValueError("Set --engine-dir to the installed TP8 runner containing dsg/")
    package = verify_engine(args.engine_dir.resolve())
    if args.action == "serve" and not (args.model_dir or args.fetch):
        raise ValueError("Supply the staged checkpoint using --model-dir")
    if args.model_dir:
        lock = json.loads((package / "lock.json").read_text())
        root = args.model_dir.resolve()
        for name, meta in lock["files"].items():
            if meta["text"]:
                p = root / name
                if p.is_symlink() or not p.is_file() or p.stat().st_size != meta["bytes"]:
                    raise ValueError("Incomplete DeepSeek checkpoint: " + name)
    if "," in str(package):
        raise ValueError("Use an engine path without commas")
    return package


def run(args, preflight, build, command):
    if args.action == "plan":
        print(MODEL, "| revision", REVISION)
        print("Native local inference | TP=8 DP=1 | 2048 tokens | ~501 GB text files")
        print("Separate runner required. No paid FLOP profile.")
        return
    package = configuration(args)
    preflight()
    devices = detect()
    if set(devices) != set(range(8)):
        raise ValueError("DeepSeek requires eight distinct Gaudi 2 modules")
    if args.fetch:
        args.model_dir = text_snapshot(package, args.cache)
        configuration(args)
    image = build()
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="gaudi-") as tmp:
        folder = Path(tmp)
        channel = folder / "0"
        channel.mkdir(mode=0o700)
        if os.getuid() == 0:
            for p in (channel, folder):
                os.chown(p, 10001, -1)
        indices = ",".join(devices[i] for i in range(8))
        cmd = command(indices, {"repo": MODEL}, args.model_dir or folder, image)
        name = "gaudi-" + secrets.token_hex(8)
        cmd.extend(
            [
                "--init",
                "--name",
                name,
                "--network",
                "none",
                "--mount",
                f"type=bind,src={package},dst=/engine/dsg,readonly",
                "-e",
                "ENGINE_DIR=/engine",
                "-e",
                "PYTHONPYCACHEPREFIX=/tmp/native-cache",
                "-e",
                "HABANA_VISIBLE_MODULES=0,1,2,3,4,5,6,7",
                "-e",
                "GLOO_SOCKET_IFNAME=lo",
                "-e",
                "HCCL_SOCKET_IFNAME=lo",
                "-e",
                "OMP_NUM_THREADS=2",
            ]
        )
        if args.action == "check":
            mode = "check" if args.model_dir else "tiny"
            subprocess.run(cmd + [image, "native_tp.py", "launch", mode], check=True)
            return
        front = env_or_file("INFERENCE_API_KEY") or local_credential(args.cache, args.port)
        if (
            not front.isascii()
            or not front.isprintable()
            or front.strip() != front
            or len(front) < 24
        ):
            raise ValueError("Use a private HTTP credential of at least 24 printable ASCII bytes")
        back = secrets.token_hex(32)
        cmd.extend(
            [
                "-i",
                "--mount",
                f"type=bind,src={channel},dst=/channel",
                image,
                "native_tp.py",
                "launch",
                "serve",
            ]
        )
        router = [
            "docker",
            "run",
            "--rm",
            "-i",
            "--init",
            "--runtime=runc",
            "--name",
            name + "-router",
            "-p",
            f"127.0.0.1:{args.port}:8000",
            "--mount",
            f"type=bind,src={folder},dst=/pool,readonly",
            "-e",
            "GAUDI_TP=8",
            "-e",
            "GAUDI_DP=1",
            "-e",
            "HABANA_VISIBLE_DEVICES=none",
        ]
        if os.getuid() != 0:
            router.extend(["--user", f"{os.getuid()}:{os.getgid()}"])
        router.extend([image, "replica_pool.py", "native"])
        print(
            f"Local DeepSeek TP8 on 127.0.0.1:{args.port} after checkpoint verification and cold replay",
            flush=True,
        )
        supervise(
            [(name, cmd, (back + "\n").encode())],
            (name + "-router", router, packet(dict(INFERENCE_API_KEY=front, REPLICA_KEY=back))),
            False,
            folder,
        )
