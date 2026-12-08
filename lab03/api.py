from contextlib import asynccontextmanager
import asyncio
import logging
from time import perf_counter
from typing import Annotated, Literal

from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .config import MAX_BATCH, MAX_IMAGE_BYTES, PROJECT, Settings
from .inputs import InvalidImage, read_image
from .store import KeyConflict, QueueFull
from visual_inspection.backend import DATABASE_ERRORS, make_backend
from visual_inspection.logging import configure
from visual_inspection.version import version
from lab04.telemetry import Telemetry

Recipe = Literal["bottle", "screw_bag"]
Key = Annotated[str, Header(alias="Idempotency-Key", min_length=1, max_length=128)]
MAX_REQUEST = MAX_BATCH * MAX_IMAGE_BYTES + 128 * 1024


class Submission(BaseModel):
    batch_id: str
    job_ids: list[str]
    reused: bool


def create_app(settings=None):
    settings = settings or Settings.from_environment()
    store = make_backend(settings)
    telemetry = Telemetry(store.store if not settings.dsn else store)
    logger = logging.getLogger("inspection.api")

    @asynccontextmanager
    async def lifespan(_):
        configure()
        await store.open()
        try:
            yield
        finally:
            await store.close()

    app = FastAPI(title="Visual Inspection API", version=version(), lifespan=lifespan)

    web = PROJECT / "lab05/web"
    app.mount("/ui-assets", StaticFiles(directory=web), name="ui-assets")
    app.mount("/ui-examples", StaticFiles(directory=PROJECT / "lab03/examples"), name="ui-examples")

    @app.get("/", include_in_schema=False)
    def screen():
        return FileResponse(web / "index.html")

    @app.exception_handler(DATABASE_ERRORS[0])
    async def unavailable(_request, exc):
        logger.warning("database operation failed (%s)", type(exc).__name__)
        return JSONResponse({"detail": "Database unavailable."}, status_code=503)

    for error in DATABASE_ERRORS[1:]:
        app.add_exception_handler(error, unavailable)

    @app.get("/healthz")
    async def liveness():
        return {"status": "ok"}

    @app.get("/api/v1/version")
    async def app_version():
        return {"version": version()}

    @app.get("/api/v1/health")
    async def component_health():
        started = perf_counter()
        database = {"name": "postgresql" if settings.dsn else "sqlite", "status": "ok", "version": None}
        response = 200
        try:
            database["version"] = await asyncio.wait_for(store.probe(), timeout=4)
        except DATABASE_ERRORS as exc:
            database["status"] = "unavailable"
            logger.warning("dependency probe failed (%s)", type(exc).__name__)
            response = 503
        database["latency_ms"] = round((perf_counter() - started) * 1000, 3)
        return JSONResponse(
            {"status": "ok" if response == 200 else "degraded", "components": {"database": database}},
            status_code=response,
        )

    @app.middleware("http")
    async def bound_upload(request, call_next):
        if request.method == "POST" and request.url.path in ("/v1/inspections", "/v1/batches"):
            limit = MAX_REQUEST if request.url.path.endswith("/batches") else MAX_IMAGE_BYTES + 128 * 1024
            length = request.headers.get("Content-Length", "")
            if not length.isascii() or not length.isdecimal() or len(length) > 20:
                return JSONResponse({"detail": "Provide a valid Content-Length."}, status_code=411)
            if int(length) > limit:
                return JSONResponse({"detail": "Upload exceeds the request limit."}, status_code=413)
        return await call_next(request)

    @app.middleware("http")
    async def http_metrics(request, call_next):
        started = perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            route = request.scope.get("route")
            template = route.path if route is not None else request.url.path
            if template in (
                "/health",
                "/v1/inspections",
                "/v1/batches",
                "/v1/inspections/{job_id}",
                "/v1/batches/{batch_id}",
                "/v1/models",
                "/api/v1/health",
                "/healthz",
                "/api/v1/version",
            ):
                telemetry.observe(template, status)
                logger.info(
                    "%s %s status=%s latency_ms=%.2f",
                    request.method,
                    template,
                    status,
                    (perf_counter() - started) * 1000,
                )

    async def enqueue(mode, recipe, key, uploads):
        if not 1 <= len(uploads) <= MAX_BATCH:
            raise HTTPException(422, f"Submit between 1 and {MAX_BATCH} valid images.")
        images = []
        for upload in uploads:
            payload = await upload.read(MAX_IMAGE_BYTES + 1)
            if len(payload) > MAX_IMAGE_BYTES:
                raise HTTPException(413, "An image exceeds 5 MiB.")
            try:
                await asyncio.to_thread(read_image, payload)
            except InvalidImage as exc:
                raise HTTPException(422, str(exc)) from exc
            images.append(payload)
        try:
            batch, jobs, reused = await store.submit(key, mode, recipe, None, images)
        except KeyConflict as exc:
            raise HTTPException(409, "This idempotency key has a different request.") from exc
        except QueueFull as exc:
            raise HTTPException(429, "The inspection queue is full.", headers={"Retry-After": "2"}) from exc
        return Submission(batch_id=batch, job_ids=jobs, reused=reused)

    @app.get("/health")
    async def health():
        return {
            "status": "ok",
            "models": await store.active(),
            "queue_capacity": settings.capacity,
            "jobs": await store.counts(),
        }

    @app.get("/v1/models")
    async def models():
        return await store.snapshot()

    @app.get("/metrics")
    async def metrics():
        output = (
            telemetry.format_metrics(*await store.read_metrics())
            if settings.dsn
            else await asyncio.to_thread(telemetry.render)
        )
        return Response(output, headers={"Content-Type": "text/plain; version=0.0.4; charset=utf-8"})

    @app.post("/v1/inspections", response_model=Submission, status_code=202)
    async def submit_inspection(
        recipe: Annotated[Recipe, Form()], image: Annotated[UploadFile, File()], idempotency_key: Key
    ):
        return await enqueue("single", recipe, idempotency_key, [image])

    @app.post("/v1/batches", response_model=Submission, status_code=202)
    async def submit_batch(
        recipe: Annotated[Recipe, Form()], images: Annotated[list[UploadFile], File()], idempotency_key: Key
    ):
        return await enqueue("batch", recipe, idempotency_key, images)

    @app.get("/v1/inspections/{job_id}")
    async def inspection(job_id: str):
        job = await store.get_job(job_id)
        if job is None:
            raise HTTPException(404, "Inspection not found.")
        return job

    @app.get("/v1/batches/{batch_id}")
    async def batch(batch_id: str):
        jobs = await store.get_batch(batch_id)
        if not jobs:
            raise HTTPException(404, "Batch not found.")
        return {"batch_id": batch_id, "jobs": jobs}

    return app


app = create_app()
