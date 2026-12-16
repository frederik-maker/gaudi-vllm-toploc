"""One private backend over independent model replicas or tensor groups."""

import asyncio
import json
import os
import secrets
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, Request, Response

from server import MAX_BODY

CHAT = "/v1/chat/completions"
CALIBRATE = "/v1/calibration/generate"
BUSY = {"Retry-After": "1"}


def expected_identity(inputs):
    return {
        "ok": True,
        "model": os.environ["MODEL_NAME"],
        "model_hash": inputs["MODEL_HASH"].removeprefix("0x").lower(),
        "model_identity": "measured",
        "decode_policy_hash": inputs["DECODE_POLICY_HASH"].removeprefix("0x").lower(),
        "serving_profile": json.loads(inputs["DECODE_POLICY"])["serving"],
        "precision": "bf16",
        "tensor_parallel_size": int(os.environ.get("GAUDI_TP", "1")),
        "expert_parallel": False,
        "toploc": "final-norm",
        "image": {"version": "gaudi-experimental", "revision": os.environ["GAUDI_IMAGE_ID"]},
        "calibration": {
            "available": inputs["CALIBRATION_ENABLED"] == "1",
            "refusal": None if inputs["CALIBRATION_ENABLED"] == "1" else "disabled",
        },
    }


class Pool:
    def __init__(self, clients, expected, *, queue_limit=56, wait_seconds=30):
        self.clients = clients
        self.expected = expected
        self.limit = queue_limit
        self.wait_seconds = wait_seconds
        self.condition = asyncio.Condition()
        self.order = list(range(len(clients)))
        self.good = set()
        self.busy = set()
        self.waiting = 0
        self.completed = [0] * len(clients)
        self.peak = 0
        self.reference = None
        self.jobs = set()
        self.refreshing = asyncio.Lock()
        self.epoch = [0] * len(clients)

    async def observe(self, i):
        try:
            reply = await self.clients[i].get("/health", timeout=3)
            report = reply.raise_for_status().json()
            if isinstance(report, dict) and all(
                k in report and report[k] == v for k, v in self.expected.items()
            ):
                return report
        except (httpx.HTTPError, ValueError, RecursionError):
            pass
        return None

    async def refresh(self):
        async with self.refreshing:
            epochs = self.epoch.copy()
            indices = range(len(self.clients))
            reports = await asyncio.gather(*(self.observe(i) for i in indices))
            # Round-robin order can change during a probe. Use stable indices.
            async with self.condition:
                if (
                    self.reference is None
                    and reports
                    and all(r and r == reports[0] for r in reports)
                ):
                    self.reference = reports[0]
                previous = self.good.copy()
                for i, report in zip(indices, reports, strict=True):
                    if self.epoch[i] != epochs[i]:
                        continue
                    if report is not None and report == self.reference:
                        self.good.add(i)
                    else:
                        self.good.discard(i)
                if self.good != previous:
                    print(f"Ready replicas: {len(self.good)}/{len(self.clients)}", flush=True)
                self.condition.notify_all()

    async def monitor(self):
        while True:
            await asyncio.sleep(2)
            await self.refresh()

    def stats(self):
        return {
            "replicas": len(self.clients),
            "tensor_parallel_size": self.expected.get("tensor_parallel_size", 1),
            "ready": sorted(self.good),
            "busy": sorted(self.busy),
            "waiting": self.waiting,
            "peak": self.peak,
            "completed": self.completed.copy(),
        }

    async def reserve(self):
        async with self.condition:
            if not self.good:
                raise HTTPException(503, "No qualified replica", headers=BUSY)
            if not self.good - self.busy:
                if self.waiting >= self.limit:
                    raise HTTPException(503, "Node queue full", headers=BUSY)
                self.waiting += 1
                try:
                    await asyncio.wait_for(
                        self.condition.wait_for(
                            lambda: not self.good or bool(self.good - self.busy)
                        ),
                        self.wait_seconds,
                    )
                except asyncio.TimeoutError:
                    raise HTTPException(503, "Node queue deadline", headers=BUSY) from None
                finally:
                    self.waiting -= 1
            if not self.good:
                raise HTTPException(503, "No qualified replica", headers=BUSY)
            i = next(i for i in self.order if i in self.good and i not in self.busy)
            self.order.remove(i)
            self.order.append(i)
            self.busy.add(i)
            self.peak = max(self.peak, len(self.busy))
            return i

    async def run(self, i, route, data):
        # A failed or timed-out POST has an unknown outcome. Never retry it.
        healthy = False
        try:
            reply = await self.clients[i].post(
                route, content=data, headers={"Content-Type": "application/json"}
            )
            if reply.status_code not in (200, 400, 404, 413, 422):
                return Response(status_code=503, headers=BUSY)
            healthy = True
            if reply.status_code == 200:
                self.completed[i] += 1
            return Response(
                content=reply.content, status_code=reply.status_code, media_type="application/json"
            )
        except httpx.HTTPError:
            return Response(status_code=503, headers=BUSY)
        finally:
            async with self.condition:
                self.busy.remove(i)
                if not healthy:
                    self.epoch[i] += 1
                    self.good.discard(i)
                self.condition.notify_all()

    async def send(self, route, data, disconnected):
        i = await self.reserve()

        # The task owns its slot until the backend replies even if the client disappears.
        async def dispatch():
            try:
                if await disconnected():
                    raise HTTPException(499, "Client disconnected")
            except BaseException:
                async with self.condition:
                    self.busy.remove(i)
                    self.condition.notify_all()
                raise
            return await self.run(i, route, data)

        job = asyncio.create_task(dispatch())
        self.jobs.add(job)
        job.add_done_callback(self.jobs.discard)
        return await asyncio.shield(job)


def create_router(pool, key):
    if len(key) < 24 or key.strip() != key:
        raise ValueError("Invalid node credential")

    @asynccontextmanager
    async def lifespan(app):
        await pool.refresh()
        monitor = asyncio.create_task(pool.monitor())
        try:
            yield
        finally:
            monitor.cancel()
            await asyncio.gather(monitor, *pool.jobs, return_exceptions=True)
            await asyncio.gather(*(c.aclose() for c in pool.clients))

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.pool = pool

    def auth(request):
        scheme, _, token = request.headers.get("authorization", "").partition(" ")
        if scheme.lower() != "bearer" or not secrets.compare_digest(token.encode(), key):
            raise HTTPException(
                401, "Authentication required", headers={"WWW-Authenticate": "Bearer"}
            )

    @app.get("/health")
    async def health(request: Request):
        auth(request)
        await pool.refresh()
        if not pool.reference or len(pool.good) != len(pool.clients):
            raise HTTPException(503, "Waiting for all matching replicas", headers=BUSY)
        return dict(pool.reference, data_parallel_size=len(pool.clients))

    @app.get("/pool")
    async def state(request: Request):
        auth(request)
        return pool.stats()

    @app.post(CHAT)
    @app.post(CALIBRATE)
    async def submit(request: Request):
        auth(request)
        data = bytearray()
        async for part in request.stream():
            if len(data) + len(part) > MAX_BODY:
                raise HTTPException(413, "Request too large")
            data.extend(part)
        return await pool.send(request.url.path, bytes(data), request.is_disconnected)

    return app


def make_clients(directory, count, secret):
    return [
        httpx.AsyncClient(
            base_url="http://replica",
            timeout=httpx.Timeout(255, connect=2),
            trust_env=False,
            transport=httpx.AsyncHTTPTransport(
                uds=str(Path(directory) / str(i) / "engine.sock"), retries=0, trust_env=False
            ),
            headers={"Authorization": "Bearer " + secret},
        )
        for i in range(count)
    ]


if __name__ == "__main__":
    inputs = json.loads(sys.stdin.buffer.readline(2 << 20))
    front = inputs.pop("INFERENCE_API_KEY")
    back = inputs.pop("REPLICA_KEY")
    dp = int(os.environ["GAUDI_DP"])
    tp = int(os.environ["GAUDI_TP"])
    if tp not in (1, 2, 4, 8) or not 1 <= dp * tp <= 8:
        raise SystemExit("Invalid model group")
    if sys.argv[1:] == ["native"]:
        from native_tp import MODEL

        expected = dict(
            model=MODEL,
            ok=True,
            local_only=True,
            network_approved=False,
            runtime="native",
            tensor_parallel_size=8,
            data_parallel_size=1,
        )
    else:
        expected = expected_identity(inputs)
    pool = Pool(make_clients("/pool", dp, back), expected, queue_limit=64 - dp)
    app = create_router(pool, front.encode())
    if sys.argv[1:] == ["check"]:
        from pool_check import check_node

        check_node(app, front, Path(os.environ["MODEL_DIR"]))
    else:
        import uvicorn

        uvicorn.run(app, host="0.0.0.0", port=8000, access_log=False, proxy_headers=False)
