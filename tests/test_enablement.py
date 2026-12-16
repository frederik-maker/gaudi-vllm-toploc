import hashlib
import json

import pytest

import launch
import profiles
import worker_check
from catalog import select


def test_worker_digest_and_model_mismatch():
    raw = b"abc"
    pin = "sha256:" + hashlib.sha256(raw).hexdigest()
    assert worker_check.checked(raw, pin) == raw
    with pytest.raises(ValueError, match="digest"):
        worker_check.checked(b"abc!", pin)
    with pytest.raises(ValueError, match="anchor"):
        worker_check.inspect_release({worker_check.WORKER: b""})
    row = select("8b")
    recipe = dict(
        backend_model_name=row["repo"],
        model_hash="0x" + row["content_root"],
        measured_root="0x" + row["content_root"],
        decode_policy_hash=row["release"]["policy_hash"],
        precision="BF16",
    )
    worker_check.match_profile(recipe, row)
    for field in recipe:
        with pytest.raises(ValueError, match=field):
            worker_check.match_profile({**recipe, field: "wrong"}, row)


def test_read_only_command_does_not_touch_hpu_or_signer(monkeypatch, capsys):
    monkeypatch.setattr(worker_check, "audit", lambda: dict(paid_serving_verified=False))
    monkeypatch.setattr(launch, "preflight", lambda: pytest.fail("Docker preflight"))
    launch.main(["worker-check"])
    assert json.loads(capsys.readouterr().out) == {"paid_serving_verified": False}


@pytest.mark.parametrize("key", ["8b", "32b-fp8"])
def test_release_check_isolated(key, tmp_path, monkeypatch):
    row = select(key)
    args = launch.options(["release-check", "--model", key])
    cmd = launch.command(args, row, tmp_path, "digest", False)
    assert cmd[-6:] == ["-i", "--network", "none", "digest", "qualify.py", "--release"]
    assert "-p" not in cmd
    monkeypatch.delenv("DECODE_POLICY_FILE", raising=False)
    monkeypatch.setenv("INFERENCE_API_KEY_FILE", str(tmp_path / "missing"))
    monkeypatch.setenv("MODEL_HASH", "ignored")
    monkeypatch.setattr(profiles, "profile", lambda _: "{}")
    payload = json.loads(launch.qualification_inputs(row))
    assert payload == dict(
        MODEL_HASH=row["content_root"],
        DECODE_POLICY_HASH=row["release"]["policy_hash"],
        DECODE_POLICY="{}",
    )
    bad = tmp_path / "bad"
    bad.write_text("{}")
    monkeypatch.setenv("DECODE_POLICY_FILE", str(bad))
    with pytest.raises(ValueError, match="profile.json"):
        launch.qualification_inputs(row)


def test_unpublished_model_fails_before_launch(monkeypatch):
    monkeypatch.setattr(launch, "preflight", lambda: pytest.fail("unexpected Docker call"))
    with pytest.raises(ValueError, match="release-check"):
        launch.main(["release-check", "--model", "14b"])


def test_release_input_validation(monkeypatch):
    import io
    import sys
    from types import SimpleNamespace

    import qualify
    from capture import CaptureError

    row = select("8b")
    data = {
        "MODEL_HASH": row["content_root"],
        "DECODE_POLICY_HASH": row["release"]["policy_hash"],
        "DECODE_POLICY": "{}",
    }
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(buffer=io.BytesIO(json.dumps(data).encode())))
    monkeypatch.setitem(
        sys.modules,
        "hpu",
        SimpleNamespace(load=lambda: pytest.fail("HPU used before release check")),
    )
    monkeypatch.setenv("MODEL_NAME", row["repo"])
    with pytest.raises(CaptureError, match="Incorrect release inputs"):
        qualify.release_check()
