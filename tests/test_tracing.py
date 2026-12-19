"""Test HTTP-to-queue-to-worker W3C propagation without an external collector."""

import asyncio

from fastapi.testclient import TestClient
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from lab04.releases import worker_versions
from visual_inspection.api import create_app
from visual_inspection.backend import make_backend
from visual_inspection.config import Settings
from visual_inspection.worker import work_one
from io import BytesIO
from PIL import Image


def test_trace_crosses_durable_queue(tmp_path, monkeypatch):
    provider = TracerProvider()
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(trace, "get_tracer", provider.get_tracer)
    settings = Settings(tmp_path / "trace.sqlite")
    payload = BytesIO()
    Image.new("RGB", (10, 10)).save(payload, "PNG")
    with TestClient(create_app(settings)) as client:
        response = client.post(
            "/v1/inspections",
            data={"recipe": "bottle"},
            files={"image": ("a.png", payload.getvalue(), "image/png")},
            headers={"Idempotency-Key": "trace"},
        )
        assert response.status_code == 202

    class Model:
        def inspect(self, recipe, payload, version):
            return {"status": "pass"}

    async def run():
        store = make_backend(settings)
        await store.open()
        try:
            assert await work_one(store, Model(), worker_versions())
        finally:
            await store.close()

    asyncio.run(run())
    spans = {item.name: item for item in exporter.get_finished_spans()}
    assert spans["inspection.inference"].context.trace_id == spans["http.request"].context.trace_id
    assert spans["inspection.inference"].parent.span_id == spans["inspection.enqueue"].context.span_id
    provider.shutdown()
