import hashlib
import io
import json
import secrets
import subprocess
from pathlib import Path

import pytest

import launch
import weights
from catalog import MODELS, engine_signature, select, validate_config, verify_entry


@pytest.mark.parametrize("key", list(MODELS))
def test_model_lock(key):
    row = select(key)
    verify_entry(row)
    from flop_model_artifact import FileEntry, content_root

    from backend import serving_profile as _profile  # noqa: F401

    assert row["content_root"] == content_root(
        [FileEntry(path=name, **v) for name, v in sorted(row["files"].items())]
    )
    assert select(row["repo"].lower()) == row
    cfg = dict(row["config"], torch_dtype="bfloat16")
    validate_config(key, cfg)
    with pytest.raises(ValueError):
        validate_config(key, dict(cfg, num_hidden_layers=cfg["num_hidden_layers"] + 1))
    arch, width, fmt = engine_signature(row)
    assert width == cfg["hidden_size"]
    assert ("Moe" in arch) == (key == "30b-a3b")
    assert (fmt == "fp8") == (key == "32b-fp8")


def test_official_root():
    assert (
        select("8b")["content_root"]
        == "2dc476dabd39fb86d216e04f3c50313a22fa9e5bfa65f8e236557c30ddfaba55"
    )
    with pytest.raises(ValueError):
        validate_config("32b", dict(select("32b-fp8")["config"], torch_dtype="bfloat16"))
    with pytest.raises(ValueError):
        select("3b")


def test_serve_private(monkeypatch, tmp_path):
    row = select("8b")
    for field in ("INFERENCE_API_KEY", "DECODE_POLICY", "MODEL_HASH", "DECODE_POLICY_HASH"):
        monkeypatch.delenv(field, raising=False)
        monkeypatch.delenv(field + "_FILE", raising=False)
    with pytest.raises(ValueError):
        launch.serving_inputs(select("14b"), None, cache=tmp_path, port=8000)
    key = secrets.token_hex(32)
    keyfile = tmp_path / "key"
    keyfile.write_text(key)
    monkeypatch.setenv("INFERENCE_API_KEY_FILE", str(keyfile))
    monkeypatch.setenv("MODEL_HASH", row["content_root"])
    monkeypatch.setenv("DECODE_POLICY_HASH", "00" * 32)
    monkeypatch.setenv("DECODE_POLICY", '{"serving":{}}')
    monkeypatch.setenv("UNRELATED_SECRET", secrets.token_hex(32))
    inputs = json.loads(launch.serving_inputs(row, None, cache=tmp_path, port=8000))
    assert inputs["INFERENCE_API_KEY"] == key and "UNRELATED_SECRET" not in inputs
    args = launch.options(["serve", "--model", "8b", "--port", "8888"])
    cmd = launch.command(args, row, tmp_path, "image", False)
    assert "127.0.0.1:8888:8000" in cmd and key not in str(cmd) and str(keyfile) not in str(cmd)
    monkeypatch.setenv("MODEL_HASH", "00" * 32)
    with pytest.raises(ValueError):
        launch.serving_inputs(row, None, cache=tmp_path, port=8000)


def test_no_network_check(tmp_path):
    args = launch.options(["check", "--device", "3"])
    cmd = launch.command(args, select(args.model), tmp_path, "image", False)
    assert cmd[cmd.index("--network") + 1] == "none"
    assert "HABANA_VISIBLE_DEVICES=3" in cmd and "-p" not in cmd
    assert "EXPECTED_CONTENT_ROOT=" + select("8b")["content_root"] in cmd
    assert not any("KEY" in x for x in cmd)
    with pytest.raises(SystemExit):
        launch.options(["--device", "all"])


def fixture():
    file = "config.json"
    sha = hashlib.sha256(b"abcdefgh").hexdigest()
    return dict(
        repo="Qwen/Qwen3-8B",
        revision="1" * 40,
        files={file: dict(sha256=sha, size=8)},
        content_root=hashlib.sha256(
            len(file).to_bytes(4, "big") + file.encode() + bytes.fromhex(sha)
        ).hexdigest(),
    )


def test_resume(monkeypatch, tmp_path):
    row = fixture()
    stage = tmp_path / (row["revision"] + ".partial")
    stage.mkdir()
    (stage / "config.json.part").write_bytes(b"abc")

    def download(req, timeout):
        assert req.get_header("Range") == "bytes=3-"
        reply = io.BytesIO(b"defgh")
        reply.headers = {"Content-Range": "bytes 3-7/8"}
        reply.status = 206
        return reply

    monkeypatch.setattr(weights.http, "urlopen", download)
    folder = weights.cached(row, tmp_path)
    assert (folder / "config.json").read_bytes() == b"abcdefgh"
    monkeypatch.setattr(weights.http, "urlopen", None)
    assert weights.cached(row, tmp_path) == folder
    assert not stage.exists()


def test_corrupt_download(monkeypatch, tmp_path):
    def download(req, timeout):
        reply = io.BytesIO(b"wrong123")
        reply.status = 200
        return reply

    monkeypatch.setattr(weights.http, "urlopen", download)
    monkeypatch.setattr(weights.time, "sleep", lambda _: None)
    row = fixture()
    with pytest.raises(RuntimeError):
        weights.cached(row, tmp_path)
    assert not (tmp_path / row["revision"]).exists()


def test_one_command(monkeypatch, tmp_path):
    commands = []

    def docker(cmd, **kw):
        commands.append(cmd)
        if "build" in cmd:
            Path(cmd[cmd.index("--iidfile") + 1]).write_text("sha256:" + "3" * 64)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(launch, "preflight", lambda: None)
    monkeypatch.setattr(launch.subprocess, "run", docker)
    monkeypatch.setattr(launch, "cached", lambda row, cache: tmp_path)
    launch.main([])
    assert [cmd[1] for cmd in commands] == ["build", "run"]
    assert "MODEL_NAME=Qwen/Qwen3-8B" in commands[1]
    assert commands[1][-1] == "qualify.py"


def test_release_download_and_private_key(monkeypatch, tmp_path):
    from copy import deepcopy

    import profiles

    row = deepcopy(select("32b-fp8"))
    blob = b'{"class":"TextGeneration"}'
    row["release"]["profile_sha256"] = hashlib.sha256(blob).hexdigest()
    for name in ("INFERENCE_API_KEY", "MODEL_HASH", "DECODE_POLICY_HASH", "DECODE_POLICY"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name + "_FILE", raising=False)

    def request(url, timeout):
        assert url.startswith(
            "https://registry.flop.network/v2/public/qwen3-32b-fp8-proof/blobs/sha256:"
        )
        return io.BytesIO(blob)

    monkeypatch.setattr(profiles, "urlopen", request)
    config = json.loads(profiles.serving_inputs(row, None, cache=tmp_path, port=8090))
    assert config["MODEL_HASH"] == row["content_root"]
    assert config["DECODE_POLICY_HASH"] == row["release"]["policy_hash"]
    assert config["DECODE_POLICY"] == blob.decode()
    keyfile = next(tmp_path.glob("endpoint-8090-*/inference.key"))
    assert keyfile.read_text().strip() == config["INFERENCE_API_KEY"]
    assert not (keyfile.stat().st_mode & 0o077)
    monkeypatch.setattr(profiles, "urlopen", lambda *a, **kw: io.BytesIO(blob + b"!"))
    with pytest.raises(ValueError, match="profile"):
        profiles.profile(row)


def test_bad_lock_and_missing_runtime(monkeypatch):
    broken = fixture()
    broken["files"]["../escape"] = broken["files"].pop("config.json")
    with pytest.raises(ValueError):
        verify_entry(broken)
    monkeypatch.setattr(launch.platform, "system", lambda: "Linux")
    monkeypatch.setattr(launch.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(launch.subprocess, "check_output", lambda *a, **kw: b'{"runc":{}}')
    with pytest.raises(ValueError, match="habana"):
        launch.preflight()


def test_anonymous_registry_challenge(monkeypatch):
    from urllib.error import HTTPError

    import profiles

    requests = []

    def open_public(req, timeout):
        requests.append(req)
        if len(requests) == 1:
            challenge = 'Bearer realm="https://registry.flop.network/service/token",service="registry.flop.network"'
            raise HTTPError(req, 401, "challenge", {"WWW-Authenticate": challenge}, io.BytesIO())
        if len(requests) == 2:
            assert "scope=repository%3Apublic%2Fqwen3-8b-proof%3Apull" in req
            return io.BytesIO(json.dumps(dict(token=secrets.token_hex(8))).encode())
        assert req.has_header("Authorization") and "Authorization" not in req.headers
        return io.BytesIO(b"profile")

    monkeypatch.setattr(profiles, "urlopen", open_public)
    with profiles._public_blob(
        "https://registry.flop.network/v2/example", "public/qwen3-8b-proof"
    ) as result:
        assert result.read() == b"profile"
