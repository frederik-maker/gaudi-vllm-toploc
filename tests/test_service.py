import secrets
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

import runtime
from capture import CaptureError
from server import MAX_BODY, create_app


class Handler:
    def __init__(self):
        self.owner = threading.get_ident()
        self.started = threading.Event()
        self.release = threading.Event()

    def health(self):
        return {"ok": True}

    def chat(self, body):
        assert self.owner == threading.get_ident()
        if "fail" in body:
            raise CaptureError("internal details")
        self.started.set()
        assert self.release.wait(3)
        return {"ok": True}

    def calibrate(self, body):
        raise PermissionError()


@pytest.fixture
def client():
    key = secrets.token_hex(32)
    with TestClient(create_app(Handler, key.encode())) as c:
        assert c.get("/health").status_code == 401
        c.headers["Authorization"] = "Bearer " + key
        yield c


PATH = "/v1/chat/completions"


def test_busy(client):
    handler = client.app.state.backend
    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(client.post, PATH, json={})
        assert handler.started.wait(3)
        try:
            assert client.post(PATH, json={}).status_code == 503
            assert client.get("/health").status_code == 200
        finally:
            handler.release.set()
        assert fut.result().status_code == 200


def test_refusal(client, caplog):
    assert client.post(PATH, json=[]).status_code == 400
    assert client.post(PATH, content=b"X" * (MAX_BODY + 1)).status_code == 413
    assert client.post("/v1/calibration/generate", json={}).status_code == 404
    failed = threading.Event()
    client.app.state.on_engine_failure = failed.set
    result = client.post(PATH, json={"fail": True})
    assert failed.is_set()
    assert result.status_code == 503 and "internal" not in result.text
    assert client.get("/health").status_code == 503
    assert "internal details" in caplog.text


def test_runtime_rejects_tampering(tmp_path):
    for file in runtime.FILES:
        dst = tmp_path / file
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes((runtime.ROOT / file).read_bytes())
    runtime.verify(tmp_path)
    (tmp_path / "calibration.py").write_bytes(b"")
    with pytest.raises(RuntimeError):
        runtime.verify(tmp_path)


def test_pin_and_policy_rejections(tmp_path):
    from backend import Spec, decode_policy, hex32

    pin = "ff" * 32
    assert hex32("0x" + pin.upper()) == pin
    for bad in ["00", " " * 64, False, None]:
        with pytest.raises(ValueError):
            hex32(bad)
    policy = {
        "tokenizer_hash": pin,
        "class_policy_hash": pin,
        "stop_conditions_hash": pin,
        "class": "TextGeneration",
        "sampling": dict(
            temperature_milli=0,
            top_p_ppm=1000000,
            top_k=0,
            repetition_penalty_ppm=1000000,
            beam_width=2,
            seed=0,
        ),
    }
    with pytest.raises(ValueError, match="hash mismatch"):
        Spec.measure(tmp_path, "Qwen/Qwen3-8B", pin, policy, pin)
    with pytest.raises(ValueError, match="sampling"):
        Spec.measure(
            tmp_path, "Qwen/Qwen3-8B", pin, policy, decode_policy.decode_policy_hash(policy)
        )
    with pytest.raises(ValueError):
        decode_policy.resolve_sampling(policy["sampling"], {"temperature": 1})
