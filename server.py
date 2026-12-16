"""Private HTTP adapter with a single bounded admission slot per replica."""

import asyncio
import json
import logging
import os
import secrets
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request

MAX_BODY = 1024 * 1024


def create_app(load, key):
    if len(key) < 24 or key.strip() != key:
        raise ValueError("A private inference credential of at least 24 bytes is required")

    @asynccontextmanager
    async def lifespan(app):
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="decoder") as pool:
            app.state.executor = pool
            app.state.pending = None
            app.state.failed = False
            app.state.backend = await asyncio.get_running_loop().run_in_executor(pool, load)
            try:
                yield
            finally:
                if close := getattr(app.state.backend, "close", None):
                    await asyncio.get_running_loop().run_in_executor(pool, close)

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    def auth(request):
        scheme, _, token = request.headers.get("authorization", "").partition(" ")
        if scheme.lower() != "bearer" or not secrets.compare_digest(token.encode(), key):
            raise HTTPException(
                401, "Authentication required", headers={"WWW-Authenticate": "Bearer"}
            )
        if app.state.failed:
            raise HTTPException(503, "Engine failed capture or inference")

    @app.get("/health")
    async def health(request: Request):
        auth(request)
        return app.state.backend.health()

    async def invoke(request, fn):
        auth(request)
        data = bytearray()
        async for part in request.stream():
            if len(data) + len(part) > MAX_BODY:
                raise HTTPException(413, "Request too large")
            data.extend(part)
        try:
            body = json.loads(data)
            if not isinstance(body, dict):
                raise ValueError()
        except (ValueError, RecursionError):
            raise HTTPException(400, "Expected a JSON object") from None
        state = app.state
        if state.pending is not None and not state.pending.done():
            raise HTTPException(503, "Single sequence engine busy", headers={"Retry-After": "1"})

        def execute():
            try:
                return fn(body)
            except PermissionError:
                raise HTTPException(404, "Calibration disabled") from None
            except (ValueError, KeyError, TypeError, OverflowError):
                raise HTTPException(400, "Invalid request or binding") from None
            except Exception as err:
                state.failed = True
                if stop := getattr(state, "on_engine_failure", None):
                    stop()
                # CaptureError contains only fixed diagnostics from our own hook.
                from capture import CaptureError

                reason = str(err) if isinstance(err, CaptureError) else type(err).__name__
                logging.error("Backend stopped: %s", reason)
                raise HTTPException(503, "Engine failure") from None

        # A cancelled client must not release the device while generation is running.
        if state.failed:
            raise HTTPException(503, "Engine unavailable")
        state.pending = asyncio.get_running_loop().run_in_executor(state.executor, execute)
        return await asyncio.shield(state.pending)

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        return await invoke(request, app.state.backend.chat)

    @app.post("/v1/calibration/generate")
    async def calibrate(request: Request):
        return await invoke(request, app.state.backend.calibrate)

    return app


def app_factory():
    from hpu import load

    key = (
        Path(os.environ["INFERENCE_API_KEY_FILE"]).read_bytes().strip()
        if "INFERENCE_API_KEY_FILE" in os.environ
        else os.environ["INFERENCE_API_KEY"].encode()
    )
    return create_app(load, key)


if __name__ == "__main__":
    # Only the four inference inputs and calibration flag are passed from the host.
    # Keep credentials out of image metadata, Docker arguments and bind mounts.
    import sys

    import uvicorn

    inputs = json.loads(sys.stdin.buffer.readline(1024 * 1024))
    if set(inputs) != {
        "MODEL_HASH",
        "DECODE_POLICY",
        "DECODE_POLICY_HASH",
        "INFERENCE_API_KEY",
        "CALIBRATION_ENABLED",
    } or any(not isinstance(v, str) for v in inputs.values()):
        raise SystemExit("Bad inference configuration")
    os.environ.update(inputs)
    del inputs
    socket_mode = sys.argv[1:] == ["--socket"]
    if socket_mode:
        # After Docker has restricted the physical device index, select its
        # corresponding module ID before importing any Habana runtime.
        if os.environ.get("GAUDI_TP", "1") == "1":
            os.environ["HABANA_VISIBLE_MODULES"] = os.environ["HLS_MODULE_ID"]
        else:
            os.environ.pop("HLS_MODULE_ID", None)
            os.environ["HABANA_VISIBLE_MODULES"] = os.environ["GAUDI_MODULES"]
    app = app_factory()
    os.environ.pop("INFERENCE_API_KEY", None)
    if socket_mode:
        worker = uvicorn.Server(
            uvicorn.Config(app, uds="/channel/engine.sock", access_log=False, proxy_headers=False)
        )
        app.state.on_engine_failure = lambda: setattr(worker, "should_exit", True)
        worker.run()
    else:
        uvicorn.run(app, host="0.0.0.0", port=8000, access_log=False)
