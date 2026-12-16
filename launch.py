"""One-host launcher. Requires only Python 3.10+, Docker, and an installed Gaudi stack."""

import argparse
import json
import os
import platform
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from catalog import DEFAULT, MODELS, select, validate_config, verify_entry
from profiles import qualification_inputs, serving_inputs
from weights import cached

BASE = Path(__file__).resolve().parent


def options(argv):
    parser = argparse.ArgumentParser(
        prog="./gaudi",
        description="Run a one-card or eight-card Gaudi 2 TOPLOC candidate. Default: test and try an interactive completion.",
    )
    parser.add_argument(
        "action",
        nargs="?",
        choices=["demo", "check", "serve", "list", "plan", "worker-check", "release-check"],
        default="demo",
    )
    parser.add_argument(
        "--model", help="8b (default), 14b, 32b-fp8, or another model from ./gaudi list"
    )
    devices = parser.add_mutually_exclusive_group()
    devices.add_argument("--device", default="0", help="Physical HPU index, default 0")
    devices.add_argument(
        "--cards",
        type=int,
        choices=(1, 8),
        default=1,
        help="Eight local replicas behind one worker endpoint",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        help="Existing materialized, read-only snapshot. Disables downloading.",
    )
    parser.add_argument(
        "--cache",
        type=Path,
        default=Path(os.getenv("XDG_CACHE_HOME", Path.home() / ".cache")) / "gaudi-toploc",
    )
    parser.add_argument("--port", type=int, default=8000, help="Loopback port for serve")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"0|[1-9][0-9]?", args.device) or not 1024 <= args.port <= 65535:
        parser.error("Expected one numeric device ID and an unprivileged TCP port")
    if args.cards == 8 and args.action not in ("serve", "release-check", "plan"):
        parser.error("--cards 8 supports serve, release-check and plan")
    if args.action == "serve":
        if not args.model_dir and os.getenv("MODEL_DIR"):
            args.model_dir = Path(os.environ["MODEL_DIR"])
        args.model = args.model or os.getenv("MODEL_NAME")
    args.model = args.model or DEFAULT
    return args


def description(key, row):
    size = sum(m["size"] for m in row["files"].values()) / 1e9
    return f"{key:10} {row['repo']:24} {size:5.1f} GB"


def preflight():
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise ValueError("Run on the x86-64 Linux Gaudi host. Use ./gaudi plan to inspect offline.")
    info = json.loads(
        subprocess.check_output(["docker", "info", "--format", "{{json .Runtimes}}"], timeout=20)
    )
    if "habana" not in info:
        raise ValueError(
            "Docker cannot see the habana runtime. Install the Intel driver and container runtime first."
        )


def build():
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        iid = Path(tmp) / "image"
        subprocess.run(["docker", "build", "--iidfile", str(iid), str(BASE)], check=True)
        digest = iid.read_text().strip()
        if not re.fullmatch(r"sha256:[a-f0-9]{64}", digest):
            raise ValueError("Missing Docker image digest")
        return digest


def engine_command(device, row, model_dir, image):
    path = model_dir.resolve()
    if "," in str(path):
        raise ValueError("Choose a model directory without commas")
    cmd = [
        "docker",
        "run",
        "--rm",
        "--runtime=habana",
        "--shm-size=8g",
        "--mount",
        f"type=bind,src={path},dst=/model,readonly",
        "-e",
        f"HABANA_VISIBLE_DEVICES={device}",
        "-e",
        "MODEL_NAME=" + row["repo"],
        "-e",
        "GAUDI_IMAGE_ID=" + image,
    ]
    if os.getuid() != 0:
        cmd.extend(["--user", f"{os.getuid()}:{os.getgid()}"])
    for gid in sorted(
        {p.stat().st_gid for p in Path("/dev/accel").glob("accel*") if p.is_char_device()}
    ):
        cmd.extend(["--group-add", str(gid)])
    return cmd


def command(args, row, model_dir, image, interactive):
    cmd = engine_command(args.device, row, model_dir, image)
    if args.action == "serve":
        return cmd + ["-i", "-p", f"127.0.0.1:{args.port}:8000", image, "server.py"]
    if args.action == "release-check":
        return cmd + ["-i", "--network", "none", image, "qualify.py", "--release"]
    if not args.model_dir:
        cmd += ["-e", "EXPECTED_CONTENT_ROOT=" + row["content_root"]]
    if interactive:
        cmd += ["-it", "-e", "INTERACTIVE=1"]
    return cmd + ["--network", "none", image, "qualify.py"]


def main(argv=None):
    args = options(argv)
    if args.action == "worker-check":
        from worker_check import audit

        print(json.dumps(audit(), indent=2))
        return
    if args.action == "list":
        for key, row in MODELS.items():
            print(description(key, row))
        return
    row = select(args.model)
    verify_entry(row)
    print(description("Selected", row), flush=True)
    if args.action == "plan":
        print("Revision", row["revision"], "\nPinned download root", row["content_root"])
        print(
            "DP=8 | 8 isolated replicas" if args.cards == 8 else "HPU " + args.device,
            "|",
            args.model_dir or args.cache / row["revision"],
        )
        return
    if args.model_dir:
        validate_config(row["repo"], json.loads((args.model_dir / "config.json").read_text()))
    if args.action == "release-check" and "release" not in row:
        raise ValueError("release-check requires 8b or 32b-fp8")
    preflight()
    if args.cards == 8:
        from node_launch import detect, run_node

        devices = detect()
    payload = None
    if args.action == "serve":
        payload = serving_inputs(row, args.model_dir, cache=args.cache, port=args.port)
    elif args.action == "release-check":
        payload = qualification_inputs(row)
    print(
        "Preparing Intel runtime and checkpoint. The first run downloads uncached files.",
        flush=True,
    )
    with ThreadPoolExecutor(1) as pool:
        image = pool.submit(build)
        model_dir = args.model_dir or cached(row, args.cache)
        image_id = image.result()
    if args.cards == 8:
        return run_node(engine_command, args, row, model_dir, image_id, payload, devices)
    cmd = command(
        args,
        row,
        model_dir,
        image_id,
        args.action == "demo" and sys.stdin.isatty() and sys.stdout.isatty(),
    )
    print("Starting", args.action, "on HPU", args.device, flush=True)
    if args.action == "serve":
        print(
            f"Worker on the same host network: OPENAI_BASE_URL=http://127.0.0.1:{args.port}/v1",
            flush=True,
        )
    subprocess.run(cmd, input=payload, check=True)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as error:
        print("Stopped:", error, file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        sys.exit(130)
