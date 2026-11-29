"""API contracts, including DB failure and invalid data."""

from io import BytesIO
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from lab03.api import create_app
from lab03.config import Settings
from visual_inspection.version import version


def png(color="white"):
    destination = BytesIO()
    Image.new("RGB", (12, 12), color).save(destination, format="PNG")
    return destination.getvalue()


def submit(client, *, key="one", body=None):
    return client.post(
        "/v1/inspections",
        data={"recipe": "bottle"},
        files={"image": ("sample.png", body if body is not None else png(), "image/png")},
        headers={"Idempotency-Key": key},
    )


def test_liveness_version_and_dependency_health(tmp_path):
    with TestClient(create_app(Settings(tmp_path / "api.db"))) as client:
        assert client.get("/healthz").json() == {"status": "ok"}
        assert client.get("/api/v1/version").json() == {"version": version()}
        probe = client.get("/api/v1/health")
        assert probe.status_code == 200
        assert probe.json()["components"]["database"]["version"]
        assert probe.json()["components"]["database"]["latency_ms"] >= 0
        assert client.get("/").status_code == 200


def test_unavailable_database_keeps_liveness():
    with TestClient(
        create_app(Settings(Path("unused"), dsn="postgresql://localhost:1/inspection"))
    ) as client:
        assert client.get("/healthz").status_code == 200
        response = client.get("/api/v1/health")
        assert response.status_code == 503
        assert response.json()["components"]["database"]["status"] == "unavailable"
        assert submit(client).status_code == 503


def test_http_queue_and_validation(tmp_path):
    with TestClient(create_app(Settings(tmp_path / "api.db", capacity=1))) as client:
        invalid = submit(client, body=b"invalid")
        assert invalid.status_code == 422
        created = submit(client)
        assert created.status_code == 202
        response = created.json()
        assert submit(client).json() == {**response, "reused": True}
        assert submit(client, body=png("red")).status_code == 409
        assert submit(client, key="other").status_code == 429
        job = client.get("/v1/inspections/" + response["job_ids"][0])
        assert job.json()["state"] == "queued"
        batch = client.get("/v1/batches/" + response["batch_id"])
        assert batch.json()["jobs"][0]["model_version"].startswith("bottle-")
        assert client.get("/v1/inspections/missing").status_code == 404
        assert client.get("/v1/batches/missing").status_code == 404
        assert client.get("/v1/models").json()["active"]["bottle"].startswith("bottle-")
        assert (
            'inspection_http_requests_total{route="/v1/inspections",status="429"} 1'
            in client.get("/metrics").text
        )
