"""Layouts, isolated simultaneous routes, rank capture and native profile boundaries."""

import copy
import hashlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import torch
from test_capture import Decoder, send
from test_pool import CHAT, KEY, REPORT, socket_cluster

import launch
import native_launch
import native_tp
import node_launch
from capture import CaptureError
from catalog import select
from layout import Route, assign
from tensor_capture import RankHooks, TensorCapture, merge


@pytest.mark.parametrize("count", range(1, 9))
def test_card_counts(count):
    for tp in (1, 2, 4, 8):
        r = Route("8b", count, tp, 8000)
        if count % tp:
            with pytest.raises(ValueError):
                assign([r], range(8))
        else:
            groups = assign([r], range(8))[8000]
            assert len(groups) == count // tp
            assert [m for g in groups for m in g] == list(range(count))


def test_layout():
    args = launch.options(["serve", "--route", "8b:4:1:8000", "--route", "32b-fp8:4:4:8001"])
    assert assign(args.routes, range(8)) == {8000: [(4,), (5,), (6,), (7,)], 8001: [(0, 1, 2, 3)]}
    devices = node_launch.inventory(
        "4,2,0000:09:00.0\n2,3,0000:03:00.0", lambda b: ("0x1da3", "0x1020"), full=False
    )
    assert devices == {2: "4", 3: "2"}
    r = Route("8b", 2, 2, 8000)
    assert assign([r], devices) == {8000: [(2, 3)]}
    with pytest.raises(ValueError):
        assign([r], [1, 2])


@pytest.mark.parametrize(
    "bad",
    [
        ["--route", "8b:2:2:8000", "--route", "32b-fp8:6:2:8000"],
        ["--route", "8b:2:2:8000", "--route", "8b:6:2:8001"],
        ["--route", "8b:4:1:8000", "--route", "32b-fp8:8:8:8001"],
        ["--route", "8b:3:3:8000"],
        ["--route", "8b:4:2"],
        ["--route", "8b:4:2:80"],
        ["--route", "8b:4:2:8000", "--model", "8b"],
        ["--route", "14b:4:2:8000"],
        ["--cards", "3", "--tp", "2"],
        ["--model", "deepseek-v41", "--tp", "4"],
        ["--model", "deepseek-v41", "--cards", "7"],
    ],
)
def test_conflicts(bad):
    with pytest.raises(SystemExit):
        launch.options(["plan"] + bad)


@pytest.mark.parametrize("tp", [2, 4, 8])
def test_docker_groups(tp, tmp_path):
    args = launch.options(["serve", "--model", "32b-fp8", "--cards", "8", "--tp", str(tp)])
    engines, (_, router, _) = node_launch.plan(
        launch.engine_command,
        args,
        select(args.model),
        tmp_path,
        "image",
        json.dumps({"INFERENCE_API_KEY": KEY}),
        list("76543210"),
        tmp_path,
        groups=assign(args.routes, range(8))[8000],
    )
    assert len(engines) == 8 // tp
    assert f"GAUDI_DP={8 // tp}" in router and f"GAUDI_TP={tp}" in router
    for i, (_, cmd, packet) in enumerate(engines):
        modules = range(i * tp, (i + 1) * tp)
        assert "GAUDI_MODULES=" + ",".join(map(str, modules)) in cmd
        assert "HABANA_VISIBLE_DEVICES=" + ",".join(str(7 - m) for m in modules) in cmd
        assert f"GAUDI_TP={tp}" in cmd
        assert KEY not in str(cmd) + str(packet)
        assert cmd[cmd.index("--network") + 1] == "none"


class Logits(torch.nn.Module):
    def forward(self, head, states):
        return states


def rank_worker(rank):
    w = RankHooks()
    w.rank = rank
    w._gc_width = 8
    w._gc_active = None
    w._gc_model = Decoder()
    w._gc_model.logits_processor = Logits()
    return w


@pytest.mark.parametrize("tp", [2, 4, 8])
@pytest.mark.parametrize("evidence", [True, False])
def test_collective(tp, evidence):
    workers = [rank_worker(i) for i in range(tp)]

    def call(name, timeout, args=()):
        return [getattr(w, name)(*args) for w in reversed(workers)]

    engine = SimpleNamespace(llm=SimpleNamespace(collective_rpc=call), tp=tp)
    with TensorCapture(engine, [4, 5, 6], 8, evidence) as tap:
        for w in workers:
            x = send(w._gc_model)
            y = send(w._gc_model, [7, 0], [3, -1], 0)
        result = tap.finish([7, 8])
        assert result == (x[:3].tolist() + [y[0].tolist()] if evidence else [x[2].tolist()])
    with pytest.raises(RuntimeError):
        with TensorCapture(engine, [4, 5, 6], 8, evidence):
            raise RuntimeError("cancel")
    for w in workers:
        assert w._gc_active is None and not w._gc_model.model.norm._forward_hooks


def test_bad_receipts():
    data = bytes(16)
    sha = hashlib.sha256(data).digest()
    reports = [(i, "current", sha, data if i == 0 else None) for i in range(8)]
    assert merge(reports, "current", 8, 1, 8) == [[0.0] * 8]
    for wrong in [
        reports[:-1],
        reports[:-1] + reports[:1],
        reports[:-1] + [(7, "old", sha, None)],
        reports[:-1] + [(7, "current", b"wrong", None)],
        reports[:-1] + [(7, "current", sha, data)],
        [(0, "current", sha, data[:-1])] + reports[1:],
    ]:
        with pytest.raises(CaptureError):
            merge(wrong, "current", 8, 1, 8)
    nan = torch.full((1, 8), float("nan"), dtype=torch.bfloat16).view(torch.uint8).numpy().tobytes()
    with pytest.raises(CaptureError):
        merge(
            [(i, "x", hashlib.sha256(nan).digest(), nan if i == 0 else None) for i in range(8)],
            "x",
            8,
            1,
            8,
        )


def test_simultaneous_models():
    barrier = threading.Barrier(5)

    def cluster(name, n):
        report = copy.copy(REPORT)
        report.update(model=name, model_hash=hashlib.sha256(name.encode()).hexdigest())

        class Engine:
            def health(self):
                return report

            def chat(self, body):
                barrier.wait(8)
                return dict(model=name, id=body["id"])

            def calibrate(self, body):
                return body

        return socket_cluster(Engine, report, n)

    with cluster("small", 3) as a, cluster("large", 2) as b, ThreadPoolExecutor(5) as pool:
        assert a.get("/health").json()["model"] == "small"
        assert b.get("/health").json()["model"] == "large"
        jobs = [pool.submit(c.post, CHAT, json={"id": i}) for i, c in enumerate((a, b, a, b, a))]
        for i, job in enumerate(jobs):
            assert job.result().raise_for_status().json() == dict(
                model="large" if i % 2 else "small", id=i
            )


def test_native_boundary(tmp_path):
    args = launch.options(["serve", "--model", "deepseek-v41", "--engine-dir", str(tmp_path)])
    assert args.cards == args.tp == 8
    with pytest.raises(ValueError):
        native_launch.configuration(args)
    (tmp_path / "dsg").mkdir()
    with pytest.raises(ValueError):
        native_tp.verify_engine(tmp_path)
    with pytest.raises(SystemExit):
        launch.options(["release-check", "--model", "deepseek-v41"])


def test_native_staging_explicit_only(tmp_path):
    for argv in [
        ["check", "--fetch"],
        ["plan", "--model", "deepseek-v41", "--fetch"],
        ["serve", "--model", "deepseek-v41", "--fetch", "--model-dir", str(tmp_path)],
    ]:
        with pytest.raises(SystemExit):
            launch.options(argv)
    args = launch.options(["serve", "--model", "deepseek-v41", "--fetch"])
    assert args.fetch and not args.model_dir
    args = launch.options(["check", "--model", "deepseek-v41"])
    assert not args.fetch and not args.model_dir


def test_native_plan_and_isolation(tmp_path, monkeypatch):
    folder = tmp_path / "engine"
    folder.mkdir()
    (folder / "lock.json").write_text(json.dumps(dict(files={})))
    monkeypatch.setattr(native_launch, "verify_engine", lambda _: folder)
    monkeypatch.setattr(native_launch, "detect", lambda: {i: str(7 - i) for i in range(8)})
    monkeypatch.setenv("INFERENCE_API_KEY", KEY)
    monkeypatch.delenv("INFERENCE_API_KEY_FILE", raising=False)
    checks = []
    monkeypatch.setattr(native_launch, "supervise", lambda *inputs: checks.append(inputs))
    args = launch.options(
        [
            "serve",
            "--model",
            "deepseek-v41",
            "--engine-dir",
            str(folder),
            "--model-dir",
            str(tmp_path),
            "--port",
            "8866",
        ]
    )
    native_launch.run(args, lambda: None, lambda: "image", launch.engine_command)
    engines, router, check, _ = checks.pop()
    name, cmd, secret = engines[0]
    assert len(engines) == 1 and not check
    assert cmd[-3:] == ["native_tp.py", "launch", "serve"]
    assert cmd[cmd.index("--network") + 1] == "none"
    assert "HABANA_VISIBLE_DEVICES=7,6,5,4,3,2,1,0" in cmd
    assert "HABANA_VISIBLE_MODULES=0,1,2,3,4,5,6,7" in cmd
    assert "127.0.0.1:8866:8000" in router[1] and router[1][-1] == "native"
    assert KEY not in str(cmd) + str(router[1]) + str(secret)
    assert json.loads(router[2])["REPLICA_KEY"] == secret.decode().strip()
    assert json.loads(router[2])["INFERENCE_API_KEY"] == KEY


def test_native_chat_boundary(monkeypatch):
    import runtime

    runtime.activate()
    group = object.__new__(native_tp.Group)
    group.vocab = SimpleNamespace(
        prompt=lambda text: [1, 2],
        backend_tokenizer=SimpleNamespace(decode=lambda ids, skip_special_tokens: "test"),
    )
    group.net = SimpleNamespace(max_seq_len=64)
    body = dict(model=native_tp.MODEL, messages=[dict(role="user", content="Test")])
    for forbidden in [
        dict(toploc={}),
        dict(stream=True),
        dict(max_tokens=63),
        dict(model="other"),
        dict(temperature=0.1),
        dict(max_tokens=True),
    ]:
        with pytest.raises(ValueError):
            group.chat({**body, **forbidden})
    group.exchange = lambda ids, steps, exact: ([4], [[0.5] * 8], "ab" * 32)
    answer = group.chat(body)
    assert answer["local_capture"]["ranks"] == 8 and "toploc" not in answer
    assert answer["choices"][0]["message"]["content"] == "test"


def test_invalid_native_cache_path(tmp_path):
    import weights

    with pytest.raises(ValueError):
        weights.snapshot(dict(revision="a" * 40, files={"../outside": {}}), tmp_path)
    with pytest.raises(ValueError):
        weights.snapshot(dict(revision="../outside", files={}), tmp_path)
