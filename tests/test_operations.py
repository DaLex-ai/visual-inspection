"""Persistent product, access and review tests on both backends."""

import asyncio
import base64
from hashlib import sha256
from io import BytesIO
import json
import os
from uuid import uuid4

from fastapi.testclient import TestClient
from PIL import Image
import pytest

from lab04.releases import worker_versions
from visual_inspection.api import create_app
from visual_inspection.backend import make_backend
from visual_inspection.config import Settings
from visual_inspection.credentials import change


def auth(owner, token):
    return {"Authorization": "Basic " + base64.b64encode(f"{owner}:{token}".encode()).decode()}


@pytest.mark.parametrize("postgres", [False, True])
def test_review_and_rotation(tmp_path, postgres):
    dsn = os.getenv("TEST_POSTGRES_DSN") if postgres else None
    if postgres and not dsn:
        pytest.skip("Requires disposable Postgres")
    owner, other = ("u" + uuid4().hex for _ in range(2))
    credentials = json.dumps({name: sha256(b"initial").hexdigest() for name in (owner, other)})
    config = tmp_path / "products.json"
    config.write_text(json.dumps([{"id": "line_a", "label": "Line A", "adapter": "bottle"}]))
    settings = Settings(
        tmp_path / "operations.sqlite",
        dsn=dsn,
        users=credentials,
        operators=owner,
        products_file=config,
        capacity=100,
    )
    img = BytesIO()
    Image.new("RGB", (20, 20), "white").save(img, format="PNG")
    headers = auth(owner, "initial")

    async def finish(job_id):
        store = make_backend(settings)
        await store.open()
        try:
            # Tests may share a dedicated PG database; isolate the queued job.
            if postgres:
                async with store.transaction(admission=True) as db:
                    await db.execute("UPDATE jobs SET available_at=0 WHERE id=$1", job_id)
            claim = await store.claim(worker_versions())
            assert claim.id == job_id
            assert await store.finish(claim, {"status": "needs_review"})
        finally:
            await store.close()

    with TestClient(create_app(settings)) as client:
        assert any(p["id"] == "line_a" for p in client.get("/v1/recipes", headers=headers).json())
        submitted = client.post(
            "/v1/inspections",
            data={"recipe": "line_a"},
            files={"image": ("image.png", img.getvalue(), "image/png")},
            headers={**headers, "Idempotency-Key": uuid4().hex},
        )
        assert submitted.status_code == 202
        job_id = submitted.json()["job_ids"][0]
        path = f"/v1/inspections/{job_id}/feedback"
        assert client.put(path, headers=headers, json={"verdict": "pass"}).status_code == 409
        assert client.get(path, headers=auth(other, "initial")).status_code == 404
        asyncio.run(finish(job_id))
        assert (
            client.put(path, headers=headers, json={"verdict": "pass", "note": "checked"}).status_code == 200
        )
        assert client.put(path, headers=auth(other, "initial"), json={"verdict": "defect"}).status_code == 404
        assert client.get(path, headers=headers).json()["verdict"] == "pass"
        assert client.put(path, headers=headers, json={"verdict": "bad"}).status_code == 422
        assert (
            client.put(
                path, headers={**headers, "Origin": "https://other.invalid"}, json={"verdict": "pass"}
            ).status_code
            == 403
        )
        history = client.get("/v1/inspections?limit=1", headers=headers).json()["items"]
        assert history[0]["product_id"] == "line_a"
        assert history[0]["recipe"] == "bottle"
        assert history[0]["image_sha256"] == sha256(img.getvalue()).hexdigest()
        assert history[0]["feedback"] == "pass"
        assert client.get("/v1/inspections", headers=auth(other, "initial")).json()["items"] == []
        token = asyncio.run(change(settings, owner, "rotate"))
        assert client.get(path, headers=headers).status_code == 401
        headers = auth(owner, token)
        assert client.get(path, headers=headers).status_code == 200
        from scripts.export_feedback import export

        out = tmp_path / "reviews.jsonl"
        assert asyncio.run(export(owner, out, settings)) == 1
        assert json.loads(out.read_text(encoding="utf-8"))["review"]["note"] == "checked"
        asyncio.run(change(settings, owner, "revoke"))
        assert client.get(path, headers=headers).status_code == 401
    with TestClient(create_app(settings)) as client:
        assert client.get(path, headers=auth(owner, "initial")).status_code == 401
        assert client.get(path, headers=headers).status_code == 401
