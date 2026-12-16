import asyncio
import json
import os
import secrets
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import httpx
import pytest
import uvicorn
from fastapi.testclient import TestClient

import launch
import node_launch
from catalog import select
from pool_check import burst, calibration_burst
from replica_pool import CALIBRATE, CHAT, Pool, create_router, make_clients
from server import create_app

KEY = secrets.token_hex(32)
PRIVATE = secrets.token_hex(32)
HEADERS = {"Authorization": "Bearer " + KEY}
REPORT = dict(ok=True, model="test", model_hash="ab" * 32, decode_policy_hash="cd" * 32)


def test_mapping():
    raw = "\n".join(f"{7 - i},{i},0000:0{i}:00.0" for i in range(8))

    def pci(_):
        return ("0x1da3", "0x1020")

    assert node_launch.inventory(raw, pci) == list("76543210")
    for bad in [
        raw.split("\n", 1)[1],
        raw.replace("7,0,", "7,1,"),
        raw.replace("7,0,", "6,0,"),
        raw.replace("0000:00:", "0000:01:"),
        raw.replace("0000:00:", "../"),
    ]:
        with pytest.raises(ValueError):
            node_launch.inventory(bad, pci)
    with pytest.raises(ValueError):
        node_launch.inventory(raw, lambda b: ("0x10de", "0x1020"))


@pytest.mark.parametrize("mode", ["serve", "release-check"])
def test_plan(mode, tmp_path):
    args = launch.options([mode, "--cards", "8", "--model", "32b-fp8"])
    data = json.dumps({"INFERENCE_API_KEY": KEY})
    engines, (name, cmd, packet) = node_launch.plan(
        launch.engine_command,
        args,
        select(args.model),
        tmp_path,
        "image",
        data,
        list("76543210"),
        tmp_path,
    )
    assert len(engines) == 8 and len({e[0] for e in engines} | {name}) == 9
    assert KEY not in str(cmd)
    back = json.loads(packet)["REPLICA_KEY"]
    for i, (_, engine, stdin) in enumerate(engines):
        assert "-p" not in engine and engine[engine.index("--network") + 1] == "none"
        assert f"HLS_MODULE_ID={i}" in engine and f"HABANA_VISIBLE_DEVICES={7 - i}" in engine
        assert "MODEL_NAME=Qwen/Qwen3-32B-FP8" in engine
        assert KEY not in str(engine) + str(stdin) and back not in str(engine)
        assert json.loads(stdin)["INFERENCE_API_KEY"] == back
        assert engine[-2:] == ["server.py", "--socket"]
    if mode == "serve":
        assert "127.0.0.1:8000:8000" in cmd and json.loads(packet)["INFERENCE_API_KEY"] == KEY
    else:
        assert (
            "-p" not in cmd and cmd[cmd.index("--network") + 1] == "none" and KEY not in str(packet)
        )


def test_flag_conflicts():
    for argv in [
        ["--cards", "8"],
        ["serve", "--device", "0", "--cards", "8"],
        ["serve", "--cards", "9"],
    ]:
        with pytest.raises(SystemExit):
            launch.options(argv)


def stub(i, changed, events):
    async def transport(request):
        if request.url.path == "/health":
            return httpx.Response(
                200, json=REPORT if i not in changed else {**REPORT, "model": "wrong"}
            )
        events.append(i)
        if request.content == b"down":
            raise httpx.ReadTimeout("test")
        if request.content == b"rejected":
            return httpx.Response(400, json={"detail": "test"})
        return httpx.Response(200, content=request.content)

    return httpx.AsyncClient(transport=httpx.MockTransport(transport), base_url="http://replica")


def test_health_rotation_no_replay_and_recovery():
    changed = {2}
    events = []
    clients = [stub(i, changed, events) for i in range(8)]
    pool = Pool(clients, REPORT)
    with TestClient(create_router(pool, KEY.encode())) as c:
        assert c.get("/health").status_code == 401
        assert c.get("/pool").status_code == 401
        assert c.post(CHAT, json={}).status_code == 401
        c.headers.update(HEADERS)
        assert c.get("/health").status_code == 503
        assert c.post(CHAT, json={}).status_code == 503
        changed.clear()
        assert c.get("/health").json()["data_parallel_size"] == 8
        assert c.post(CHAT, content=b"down").status_code == 503
        assert events == [0] and 0 not in c.get("/pool").json()["ready"]
        assert c.post(CHAT, content=b"rejected").status_code == 400
        content = b'{"b": 2, "a":"0x1234"}'
        assert c.post(CALIBRATE, content=content).content == content
        assert events == [0, 1, 2]
        changed.add(0)
        assert c.get("/health").status_code == 503
        for i in range(12):
            assert c.post(CHAT, json={}).status_code == 200
        assert 0 not in events[1:]
        changed.clear()
        assert c.get("/health").status_code == 200
        assert c.post(CHAT, content=b"A" * (1024 * 1024 + 1)).status_code == 413


def test_queue_cutoff_and_cancellation():
    async def scenario():
        gate = asyncio.Event()
        called = asyncio.Event()

        async def hold(request):
            called.set()
            await gate.wait()
            return httpx.Response(200)

        async def connected():
            return False

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(hold), base_url="http://replica"
        ) as c:
            pool = Pool([c], {}, queue_limit=1, wait_seconds=0.1)
            pool.good.add(0)
            first = asyncio.create_task(pool.send(CHAT, b"", connected))
            await asyncio.wait_for(called.wait(), 2)
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
            assert pool.busy == {0}
            second = asyncio.create_task(pool.send(CHAT, b"", connected))
            await asyncio.sleep(0)
            from fastapi import HTTPException

            with pytest.raises(HTTPException, match="queue full"):
                await pool.send(CHAT, b"", connected)
            with pytest.raises(HTTPException, match="queue deadline"):
                await second
            gate.set()
            await asyncio.gather(*pool.jobs)
            assert pool.completed == [1] and pool.waiting == 0 and not pool.busy

    asyncio.run(scenario())


@contextmanager
def socket_cluster(load, report, count=8):
    with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
        servers = []
        threads = []
        try:
            for i in range(count):
                d = Path(tmp) / str(i)
                d.mkdir()
                server = uvicorn.Server(
                    uvicorn.Config(
                        create_app(load, PRIVATE.encode()),
                        uds=str(d / "engine.sock"),
                        log_level="error",
                        access_log=False,
                        ws="none",
                    )
                )
                thread = threading.Thread(target=server.run, daemon=True)
                servers.append(server)
                threads.append(thread)
                thread.start()
            deadline = time.monotonic() + 15
            while not all(s.started for s in servers):
                if time.monotonic() > deadline:
                    raise RuntimeError("Test server startup timeout")
                time.sleep(0.03)
            pool = Pool(make_clients(tmp, count, PRIVATE), report)
            with TestClient(create_router(pool, KEY.encode()), headers=HEADERS) as client:
                yield client
        finally:
            for server in servers:
                server.should_exit = True
            for thread in threads:
                thread.join(4)
                assert not thread.is_alive()


def test_socket_burst():
    class Engine:
        def __init__(self):
            self.first = True
            self.owner = threading.get_ident()

        def health(self):
            return REPORT

        def chat(self, body):
            assert self.owner == threading.get_ident()
            if self.first:
                self.first = False
                barrier.wait(8)
            top = body["toploc"]
            return dict(
                model=REPORT["model"],
                toploc=dict(
                    source="captured",
                    lanes=[0] * 8,
                    producer="topk",
                    binding=top,
                    sampling=dict(token_ids=[7]),
                ),
            )

        def calibrate(self, body):
            return body

    barrier = threading.Barrier(8)
    with socket_cluster(Engine, REPORT) as c:
        result = burst(c, c.get("/health").raise_for_status().json())
        print("socket burst", result)
        assert result["jobs"] == 64 and result["peak"] == 8
        assert c.post(CALIBRATE, json={"ids": [0, 1, 2]}).json() == {"ids": [0, 1, 2]}


@pytest.mark.skipif(
    not os.getenv("DP8_QWEN_DIR"), reason="Set DP8_QWEN_DIR to a local 0.6B checkpoint"
)
def test_real_cpu_burst():
    """Independent model graphs and hooks. Share only frozen checkpoint tensor storage."""
    import copy
    import queue

    import torch
    from test_checkpoint import CPU

    from backend import Backend
    from qualify import local_spec

    path = Path(os.environ["DP8_QWEN_DIR"])
    spec = local_spec(path, "Qwen/Qwen3-0.6B")
    cpu = CPU(path)
    torch.set_num_threads(1)
    shared = {id(p): p for p in cpu.model.parameters()}
    engines = queue.SimpleQueue()
    for _ in range(8):
        item = copy.copy(cpu)
        item.model = copy.deepcopy(cpu.model, shared.copy())
        item.projection = (item.model.lm_head, 0)
        item.oracle = []
        engines.put(item)

    def load():
        return Backend(spec, engines.get_nowait(), True)

    with socket_cluster(
        load, {"model_hash": spec.root, "decode_policy_hash": spec.policy_hash}
    ) as c:
        report = burst(c, c.get("/health").raise_for_status().json())
        print("Qwen3 CPU burst", report)
        result = calibration_burst(c)
        print("Qwen3 CPU evidence", result)
        assert result["jobs"] == 64 and c.get("/health").status_code == 200


@pytest.mark.parametrize("check", [False, True])
def test_supervisor_only_restarts_failed_decoder(monkeypatch, tmp_path, check):
    started = []
    stopped = []

    class Child:
        def __init__(self, status):
            self.status = status

        def poll(self):
            return self.status

    def start(spec, processes):
        name = spec[0]
        started.append(name)
        processes[name] = Child(1 if name == "card3" and started.count(name) == 1 else None)

    def interrupt(_):
        raise KeyboardInterrupt

    monkeypatch.setattr(node_launch, "start", start)
    monkeypatch.setattr(node_launch, "stop", lambda entry: stopped.append(entry[0]))
    monkeypatch.setattr(node_launch.time, "sleep", interrupt)
    names = [f"card{i}" for i in range(8)]
    with pytest.raises(RuntimeError if check else KeyboardInterrupt):
        node_launch.supervise(
            [(name, [], b"") for name in names], ("router", [], b""), check, tmp_path
        )
    assert started == names + ["router"] + ([] if check else ["card3"])
    assert stopped[0] == "router" and sorted(stopped[1:]) == names
