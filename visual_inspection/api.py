from contextlib import asynccontextmanager
import asyncio
import logging
from time import perf_counter
from typing import Annotated, Literal

from fastapi import FastAPI, File, Form, Header, HTTPException, Query, Request, UploadFile
from pydantic import BaseModel, Field, ConfigDict
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.exceptions import RequestValidationError

from .config import PROJECT, Settings
from .recipes import load_products
from .security import SecurityMiddleware
from .tracing import configure_tracing, span
from .service import InspectionService, Submission, InvalidSubmission, UploadTooLarge
from .queue import KeyConflict, QueueFull
from visual_inspection.backend import DATABASE_ERRORS, make_backend
from visual_inspection.logging import configure
from visual_inspection.version import version
from lab04.telemetry import Telemetry

Recipe = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_-]{0,63}$")]


class Feedback(BaseModel):
    model_config = ConfigDict(extra="forbid")
    verdict: Literal["pass", "defect", "retake"]
    note: str = Field("", max_length=1000)


Key = Annotated[str, Header(alias="Idempotency-Key", min_length=1, max_length=128)]


def create_app(settings=None):
    settings = settings or Settings.from_environment()
    store = make_backend(settings)
    products = load_products(settings.products_file)
    telemetry = Telemetry(store.store if not settings.dsn else store)
    logger = logging.getLogger("inspection.api")

    @asynccontextmanager
    async def lifespan(_):
        configure()
        configure_tracing("inspection-api")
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

    @app.exception_handler(InvalidSubmission)
    async def invalid_submission(_request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=422)

    @app.exception_handler(UploadTooLarge)
    async def large_upload(_request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=413)

    @app.exception_handler(KeyConflict)
    async def duplicate_key(_request, _exc):
        return JSONResponse({"detail": "This idempotency key has a different request."}, status_code=409)

    @app.exception_handler(QueueFull)
    async def full_queue(_request, _exc):
        return JSONResponse(
            {"detail": "The inspection queue is full."}, status_code=429, headers={"Retry-After": "2"}
        )

    @app.exception_handler(RequestValidationError)
    async def invalid_input(_request, exc):
        return JSONResponse(
            {"detail": [{"loc": error["loc"], "type": error["type"]} for error in exc.errors()]},
            status_code=422,
        )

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
        if settings.environment == "production":
            return JSONResponse({"status": "ok" if response == 200 else "degraded"}, status_code=response)
        return JSONResponse(
            {"status": "ok" if response == 200 else "degraded", "components": {"database": database}},
            status_code=response,
        )

    app.add_middleware(SecurityMiddleware, settings=settings, store=store)

    @app.middleware("http")
    async def http_metrics(request, call_next):
        started = perf_counter()
        status = 500
        try:
            with span("http.request", method=request.method):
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

    service = InspectionService(store)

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
        request: Request,
        recipe: Annotated[Recipe, Form()],
        image: Annotated[UploadFile, File()],
        idempotency_key: Key,
    ):
        product = products.get(recipe)
        if product is None:
            raise HTTPException(422, "Unknown product.")
        return await service.enqueue(
            "single",
            product.adapter,
            idempotency_key,
            [image],
            request.state.owner,
            product_id=recipe if recipe != product.adapter else None,
        )

    @app.post("/v1/batches", response_model=Submission, status_code=202)
    async def submit_batch(
        request: Request,
        recipe: Annotated[Recipe, Form()],
        images: Annotated[list[UploadFile], File()],
        idempotency_key: Key,
    ):
        product = products.get(recipe)
        if product is None:
            raise HTTPException(422, "Unknown product.")
        return await service.enqueue(
            "batch",
            product.adapter,
            idempotency_key,
            images,
            request.state.owner,
            product_id=recipe if recipe != product.adapter else None,
        )

    @app.get("/v1/recipes")
    async def recipes():
        return list(products.values())

    @app.get("/v1/inspections")
    async def history(
        request: Request,
        limit: Annotated[int, Query(ge=1, le=100)] = 25,
        offset: Annotated[int, Query(ge=0, le=100000)] = 0,
    ):
        rows = await store.history(request.state.owner, limit + 1, offset)
        return {"items": rows[:limit], "next_offset": offset + limit if len(rows) > limit else None}

    async def read_feedback(request, job_id, verdict=None, note=""):
        row = await store.feedback(request.state.owner, job_id, verdict, note)
        if row is None:
            raise HTTPException(404, "Inspection not found.")
        if row["state"] != "succeeded":
            raise HTTPException(409, "Feedback requires a completed inspection.")
        return row["feedback"]

    @app.get("/v1/inspections/{job_id}/feedback")
    async def get_feedback(request: Request, job_id: str):
        return await read_feedback(request, job_id)

    @app.put("/v1/inspections/{job_id}/feedback")
    async def put_feedback(request: Request, job_id: str, feedback: Feedback):
        return await read_feedback(request, job_id, feedback.verdict, feedback.note)

    @app.get("/v1/inspections/{job_id}")
    async def inspection(request: Request, job_id: str):
        job = await store.get_job(job_id, owner=request.state.owner)
        if job is None:
            raise HTTPException(404, "Inspection not found.")
        return job

    @app.get("/v1/batches/{batch_id}")
    async def batch(request: Request, batch_id: str):
        jobs = await store.get_batch(batch_id, owner=request.state.owner)
        if not jobs:
            raise HTTPException(404, "Batch not found.")
        return {"batch_id": batch_id, "jobs": jobs}

    return app


app = create_app()
