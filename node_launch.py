"""One container per tensor group and one private router per checkpoint."""

import csv
import json
import os
import re
import secrets
import signal
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def detect():
    csv_text = subprocess.check_output(
        ["hl-smi", "--query-aip=index,module_id,bus_id", "--format=csv,noheader,nounits"],
        timeout=10,
        text=True,
    )

    def pci(bus):
        root = Path("/sys/bus/pci/devices") / bus
        return tuple((root / k).read_text().strip().lower() for k in ("vendor", "device"))

    return inventory(csv_text, pci, full=False)


def inventory(csv_text, pci, *, full=True):
    result = {}
    indices = set()
    buses = set()
    for row in csv.reader(csv_text.strip().splitlines()):
        if len(row) != 3:
            raise ValueError("Expected device, module and bus from hl-smi")
        index, module, bus = (s.strip().lower() for s in row)
        if not (
            re.fullmatch(r"0|[1-9][0-9]?", index)
            and re.fullmatch("[0-7]", module)
            and re.fullmatch(r"[0-9a-f]{4}:[0-9a-f]{2}:[01][0-9a-f]\.[0-7]", bus)
        ):
            raise ValueError("Invalid Gaudi device mapping")
        if module in result or index in indices or bus in buses:
            raise ValueError("Duplicate Gaudi device")
        if pci(bus) != ("0x1da3", "0x1020"):
            raise ValueError("Expected dedicated Gaudi 2 hardware")
        indices.add(index)
        buses.add(bus)
        result[module] = index
    if not full:
        return {int(k): v for k, v in result.items()}
    if len(result) != 8:
        raise ValueError("Need eight unique Gaudi 2 devices")
    return [result[str(module)] for module in range(8)]


def packet(inputs):
    return (json.dumps(inputs) + "\n").encode()


def plan(command, args, row, model_dir, image, payload, devices, folder, *, groups=None):
    groups = groups or [(i,) for i in range(args.cards)]
    used = [i for group in groups for i in group]
    if (
        len(used) != args.cards
        or len(set(used)) != args.cards
        or len({devices[i] for i in used}) != args.cards
        or any(
            len(group) != args.tp
            or group[0] % args.tp
            or tuple(group) != tuple(range(group[0], group[0] + args.tp))
            for group in groups
        )
    ):
        raise ValueError("Invalid card mapping")
    inputs = json.loads(payload)
    check = args.action == "release-check"
    if check:
        inputs.update(INFERENCE_API_KEY=secrets.token_hex(32), CALIBRATION_ENABLED="1")
    front = inputs.pop("INFERENCE_API_KEY")
    private = secrets.token_hex(32)
    prefix = "gaudi-" + secrets.token_hex(8)
    engines = []
    for module, group in enumerate(groups):
        cmd = command(",".join(devices[i] for i in group), row, model_dir, image)
        if args.tp == 1:
            cmd += ["-e", f"HLS_MODULE_ID={group[0]}"]
        else:
            cmd += [
                "-e",
                "GAUDI_MODULES=" + ",".join(map(str, group)),
                "-e",
                "HCCL_SOCKET_IFNAME=lo",
                "-e",
                "GLOO_SOCKET_IFNAME=lo",
            ]
        name = f"{prefix}-{module}"
        cmd.extend(
            [
                "--name",
                name,
                "--init",
                "--network",
                "none",
                "-i",
                "--mount",
                f"type=bind,src={folder / str(module)},dst=/channel",
                "-e",
                f"GAUDI_TP={args.tp}",
                "-e",
                "OMP_NUM_THREADS=2",
                image,
                "server.py",
                "--socket",
            ]
        )
        engines.append((name, cmd, packet(dict(inputs, INFERENCE_API_KEY=private))))
    name = prefix + "-router"
    cmd = [
        "docker",
        "run",
        "--rm",
        "--name",
        name,
        "--init",
        "--runtime=runc",
        "-i",
        "--mount",
        f"type=bind,src={folder},dst=/pool,readonly",
        "-e",
        "MODEL_NAME=" + row["repo"],
        "-e",
        "GAUDI_IMAGE_ID=" + image,
        "-e",
        "HABANA_VISIBLE_DEVICES=none",
        "-e",
        f"GAUDI_TP={args.tp}",
        "-e",
        f"GAUDI_DP={len(groups)}",
    ]
    if os.getuid() != 0:
        cmd.extend(["--user", f"{os.getuid()}:{os.getgid()}"])
    if check:
        cmd.extend(
            [
                "--network",
                "none",
                "--mount",
                f"type=bind,src={model_dir.resolve()},dst=/model,readonly",
            ]
        )
    else:
        cmd.extend(["-p", f"127.0.0.1:{args.port}:8000"])
    cmd.extend([image, "replica_pool.py", "check" if check else "serve"])
    return engines, (name, cmd, packet(dict(inputs, INFERENCE_API_KEY=front, REPLICA_KEY=private)))


def start(spec, processes):
    name, cmd, data = spec
    process = subprocess.Popen(cmd, stdin=subprocess.PIPE, start_new_session=True)
    processes[name] = process
    with process.stdin as writer:
        writer.write(data)


def stop(entry):
    name, proc = entry
    if proc.poll() is None:
        # A freshly started CLI can still be creating its named container.
        for _ in range(10):
            stopped = subprocess.run(
                ["docker", "stop", "--time", "270", name],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=285,
            )
            if stopped.returncode == 0 or proc.poll() is not None:
                break
            time.sleep(0.3)
        proc.wait(timeout=15)


def supervise(engines, router, check, folder):
    processes = {}
    routers = router if isinstance(router, list) else [router]
    gateways = {spec[0] for spec in routers}
    retries = {name: 0 for name, _, _ in engines}

    def shutdown(*_):
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGTERM, shutdown)
    try:
        for spec in [*engines, *routers]:
            start(spec, processes)
        while True:
            done = True
            for gateway in gateways:
                status = processes[gateway].poll()
                if status is None:
                    done = False
                elif status or not check:
                    raise RuntimeError(f"Router exited ({status})")
            if done:
                return
            for i, spec in enumerate(engines):
                name = spec[0]
                if processes[name].poll() is None:
                    continue
                if check or retries[name] >= 2:
                    raise RuntimeError(f"Replica {i} exited. Stopping the node.")
                retries[name] += 1
                print(f"Restarting replica {i} only, attempt {retries[name]}", flush=True)
                channel = folder[i] if isinstance(folder, list) else folder / str(i)
                (channel / "engine.sock").unlink(missing_ok=True)
                start(spec, processes)
            time.sleep(0.5)
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        interrupt = signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            try:
                fronts = [(g, processes.pop(g)) for g in gateways if g in processes]
                with ThreadPoolExecutor(8) as pool:
                    list(pool.map(stop, fronts))
            finally:
                with ThreadPoolExecutor(8) as pool:
                    list(pool.map(stop, processes.items()))
        finally:
            signal.signal(signal.SIGTERM, previous)
            signal.signal(signal.SIGINT, interrupt)


def run_routes(command, action, image, hardware, prepared):
    from types import SimpleNamespace

    with tempfile.TemporaryDirectory(dir="/tmp", prefix="gaudi-") as tmp:
        engines, routers, channels = [], [], []
        for route, row, model_dir, payload, groups in prepared:
            folder = Path(tmp) / str(route.port)
            folder.mkdir(mode=0o700)
            for i in range(len(groups)):
                channel = folder / str(i)
                channel.mkdir(mode=0o700)
                channels.append(channel)
            if os.getuid() == 0:
                for path in [*folder.iterdir(), folder]:
                    os.chown(path, 10001, -1)
            opts = SimpleNamespace(action=action, port=route.port, cards=route.cards, tp=route.tp)
            group, front = plan(
                command, opts, row, model_dir, image, payload, hardware, folder, groups=groups
            )
            engines.extend(group)
            routers.append(front)
            print(row["repo"], f"TP={route.tp} DP={route.dp}", "modules", groups, flush=True)
            if action == "serve":
                print(
                    f"Worker on host network: OPENAI_BASE_URL=http://127.0.0.1:{route.port}/v1",
                    flush=True,
                )
        supervise(engines, routers, action == "release-check", channels)
