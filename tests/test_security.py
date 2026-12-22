"""Regression tests for access boundaries, uploads and legacy migrations."""

import base64
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
import os
import sqlite3

from fastapi.testclient import TestClient
from PIL import Image
import pytest

from lab03.store import SCHEMA
from visual_inspection.api import create_app
from visual_inspection.config import Settings, MAX_IMAGE_BYTES
from visual_inspection.migrate import sqlite_migrate


def headers(name):
    value = base64.b64encode(f"{name}:token-{name}".encode()).decode()
    return {"Authorization": f"Basic {value}"}


def image():
    result = BytesIO()
    Image.new("RGB", (20, 20), "white").save(result, format="PNG")
    return result.getvalue()


def submit(client, name=None, key="same"):
    return client.post(
        "/v1/inspections",
        data={"recipe": "bottle"},
        files={"image": ("a.png", image(), "image/png")},
        headers={"Idempotency-Key": key, **(headers(name) if name else {})},
    )


@pytest.mark.parametrize("use_postgres", [False, True])
def test_ownership(tmp_path, use_postgres):
    users = json.dumps({name: sha256(f"token-{name}".encode()).hexdigest() for name in ("alice", "bob")})
    dsn = os.getenv("TEST_POSTGRES_DSN") if use_postgres else None
    if use_postgres and not dsn:
        pytest.skip("Requires a disposable PostgreSQL instance")
    settings = Settings(
        tmp_path / "auth.sqlite",
        users=users,
        operators="alice",
        dsn=dsn,
        environment="local" if use_postgres else "production",
    )
    with TestClient(create_app(settings)) as client:
        assert client.get("/").status_code == 401
        assert client.get("/healthz").status_code == 200
        assert submit(client).status_code == 401
        from uuid import uuid4

        key = uuid4().hex
        one = submit(client, "alice", key=key).json()
        two = submit(client, "bob", key=key).json()
        assert one["batch_id"] != two["batch_id"]
        assert submit(client, "alice", key=key).json()["reused"]
        for path in (f"/v1/batches/{one['batch_id']}", f"/v1/inspections/{one['job_ids'][0]}"):
            assert client.get(path, headers=headers("alice")).status_code == 200
            assert client.get(path, headers=headers("bob")).status_code == 404
        assert client.get("/metrics", headers=headers("bob")).status_code == 403
        assert client.get("/metrics", headers=headers("alice")).status_code == 200


def test_limits(tmp_path):
    with TestClient(create_app(Settings(tmp_path / "limits.sqlite", requests_per_minute=2))) as client:
        response = client.post("/v1/inspections", content=b"a" * (MAX_IMAGE_BYTES + 128 * 1024 + 1))
        assert response.status_code == 413
        assert client.post("/v1/inspections", headers={"Origin": "https://other.invalid"}).status_code == 403
        assert submit(client).status_code == 429
        assert client.get("/healthz").status_code == 200


def test_production_validation():
    with pytest.raises(ValueError):
        Settings(environment="production")


def test_legacy_migration_round_trip(tmp_path):
    path = tmp_path / "legacy.sqlite"
    with sqlite3.connect(path) as db:
        db.executescript(SCHEMA)
        db.execute("INSERT INTO batches VALUES ('old','old-key','fingerprint',1)")
    sqlite_migrate(path)
    sqlite_migrate(path)
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT id,owner FROM batches").fetchall() == [("old", "__local__")]
        assert (
            db.execute("SELECT version_num FROM alembic_version").fetchone()[0]
            == "0003_inspection_operations"
        )
    sqlite_migrate(path, "0001_baseline", downgrade=True)
    sqlite_migrate(path)
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT id,owner FROM batches").fetchall() == [("old", "__local__")]


def test_concurrent_admission(tmp_path):
    with TestClient(create_app(Settings(tmp_path / "load.sqlite", capacity=4, upload_slots=20))) as client:
        with ThreadPoolExecutor(12) as pool:
            responses = list(pool.map(lambda n: submit(client, key=str(n)), range(12)))
        assert sum(r.status_code == 202 for r in responses) == 4
        assert sum(r.status_code == 429 for r in responses) == 8


def test_chunked_body_limit(tmp_path):
    with TestClient(create_app(Settings(tmp_path / "chunked.sqlite"))) as client:
        chunks = (b"x" * (1024 * 1024) for _ in range(6))
        response = client.post("/v1/inspections", content=chunks)
        assert response.status_code == 413
        assert client.get("/health").json()["jobs"] == {}
