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
from layout import Route, assign, validate
from profiles import qualification_inputs, serving_inputs
from weights import cached

BASE = Path(__file__).resolve().parent


def options(argv):
    parser = argparse.ArgumentParser(
        prog="./gaudi",
        allow_abbrev=False,
        description="Run a one to eight card Gaudi 2 TOPLOC candidate. Default: test and try an interactive completion.",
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
        choices=range(1, 9),
        default=1,
        help="Number of Gaudi cards for one model",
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
    parser.add_argument(
        "--tp", type=int, choices=(1, 2, 4, 8), default=1, help="Tensor ranks per model copy"
    )
    parser.add_argument(
        "--route",
        action="append",
        default=[],
        metavar="MODEL:CARDS:TP:PORT",
        help="Repeat for simultaneous independent model routes",
    )
    parser.add_argument(
        "--engine-dir", type=Path, help="Installed native DeepSeek runner (local only)"
    )
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="Explicitly stage the pinned DeepSeek text checkpoint (~501 GB) under --cache",
    )
    parser.add_argument("--port", type=int, default=8000, help="Loopback port for serve")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"0|[1-9][0-9]?", args.device) or not 1024 <= args.port <= 65535:
        parser.error("Expected one numeric device ID and an unprivileged TCP port")
    if args.model in ("deepseek-v41", "deepseek-ai/DeepSeek-V4.1-Flash-1017"):
        if args.action not in ("check", "plan", "serve") or args.route:
            parser.error("DeepSeek supports only local plan, check or serve modes")
        present = {s.split("=", 1)[0] for s in (sys.argv[1:] if argv is None else argv)}
        if (
            "--device" in present
            or ("--cards" in present and args.cards != 8)
            or ("--tp" in present and args.tp != 8)
        ):
            parser.error("DeepSeek requires a full eight-rank group")
        if args.fetch and (args.model_dir or args.action not in ("check", "serve")):
            parser.error("Use --fetch with check or serve and no --model-dir")
        args.model = "deepseek-v41"
        args.cards = args.tp = 8
        if not args.engine_dir and os.environ.get("GAUDI_ENGINE_DIR"):
            args.engine_dir = Path(os.environ["GAUDI_ENGINE_DIR"])
        return args
    if args.engine_dir or args.fetch:
        parser.error("--engine-dir and --fetch are for --model deepseek-v41")
    if (args.cards != 1 or args.tp != 1 or args.route) and args.action not in (
        "serve",
        "release-check",
        "plan",
    ):
        parser.error("Multiple cards or routes require serve, release-check or plan")
    if args.route:
        supplied = sys.argv[1:] if argv is None else argv
        if any(
            v.split("=", 1)[0]
            in ("--model", "--model-dir", "--cards", "--device", "--tp", "--port")
            for v in supplied
        ):
            parser.error("Set model, cards, TP and port on each --route")
    if args.action == "serve" and not args.route:
        if not args.model_dir and os.getenv("MODEL_DIR"):
            args.model_dir = Path(os.environ["MODEL_DIR"])
        args.model = args.model or os.getenv("MODEL_NAME")
    args.model = args.model or DEFAULT
    try:
        args.routes = [Route.parse(r) for r in args.route] or [
            Route(args.model, args.cards, args.tp, args.port)
        ]
        if args.action in ("plan", "serve", "release-check"):
            validate(args.routes)
            if args.route and any(not select(r.model).get("release") for r in args.routes):
                parser.error("Use 8b or 32b-fp8 for published profiles")
    except ValueError as err:
        parser.error(str(err))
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
        "--shm-size=32g" if "," in device else "--shm-size=8g",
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


def node(args):
    from node_launch import detect, run_routes

    if args.route and any(
        key in os.environ
        for var in ("MODEL_HASH", "DECODE_POLICY_HASH", "DECODE_POLICY", "MODEL_DIR", "MODEL_NAME")
        for key in (var, var + "_FILE")
    ):
        raise ValueError("Unset global model and policy overrides for --route")
    entries = []
    for r in args.routes:
        row = select(r.model)
        if (args.action == "release-check" or args.route) and not row.get("release"):
            raise ValueError("Use 8b or 32b-fp8 for published profiles")
        folder = args.model_dir
        if folder:
            validate_config(row["repo"], json.loads((folder / "config.json").read_text()))
        entries.append((r, row, folder))
    preflight()
    hardware = detect()
    groups = assign(args.routes, hardware)

    def prepare(entry):
        r, row, folder = entry
        inputs = (
            qualification_inputs(row)
            if args.action == "release-check"
            else serving_inputs(row, folder, cache=args.cache, port=r.port)
        )
        return r, row, folder or cached(row, args.cache), inputs, groups[r.port]

    with ThreadPoolExecutor(len(entries) + 1) as pool:
        image = pool.submit(build)
        prepared = list(pool.map(prepare, entries))
    return run_routes(engine_command, args.action, image.result(), hardware, prepared)


def main(argv=None):
    args = options(argv)
    if args.model == "deepseek-v41" and not args.route:
        from native_launch import run

        return run(args, preflight, build, engine_command)
    if args.action == "worker-check":
        from worker_check import audit

        print(json.dumps(audit(), indent=2))
        return
    if args.action == "list":
        for key, row in MODELS.items():
            print(description(key, row))
        print("deepseek-v41  native TP8   local only, separate engine")
        return
    if args.action == "plan":
        groups = assign(args.routes, range(8))
        for r in args.routes:
            row = select(r.model)
            print(description("Selected", row), f"| TP={r.tp} DP={r.dp} | port {r.port}")
            print("Revision", row["revision"], "\nPinned download root", row["content_root"])
            print(
                "Module plan",
                groups[r.port] if args.cards > 1 or args.route else "device index " + args.device,
            )
        return
    if args.route or args.cards > 1:
        return node(args)
    row = select(args.model)
    verify_entry(row)
    print(description("Selected", row), flush=True)
    if args.model_dir:
        validate_config(row["repo"], json.loads((args.model_dir / "config.json").read_text()))
    if args.action == "release-check" and "release" not in row:
        raise ValueError("release-check requires 8b or 32b-fp8")
    preflight()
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
