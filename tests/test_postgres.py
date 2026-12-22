"""Postgres-only queue and operational integration checks."""

import asyncio
import os
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from lab03.api import create_app
from lab03.config import Settings
from lab03.store import KeyConflict, QueueFull
from lab04.releases import catalog, worker_versions
from lab04.telemetry import Telemetry
from visual_inspection.postgres import PostgresStore


pytestmark = pytest.mark.skipif(
    not os.getenv("TEST_POSTGRES_DSN"), reason="Requires a dedicated Postgres database"
)


def test_postgres_submission_recovery_rollback_and_metrics():
    settings = Settings(Path("unused"), capacity=2, lease_seconds=10, dsn=os.getenv("TEST_POSTGRES_DSN"))

    async def scenario():
        store = PostgresStore(settings)
        releases = {release.method: release for release in catalog()}
        original = releases["patch_statistics"]
        candidate = releases["autoencoder"]
        await store.open()
        try:
            assert await store.probe()
            async with store.transaction(admission=True) as db:
                await db.execute("TRUNCATE inspection_feedback,jobs,batches,model_history")
                await db.execute(
                    "UPDATE active_models SET version=$1 WHERE recipe='bottle'", original.version
                )
            submissions = await asyncio.gather(
                *(store.submit("same", "single", "bottle", None, [b"data"]) for _ in range(8))
            )
            batch, jobs, _ = submissions[0]
            assert all(row[:2] == (batch, jobs) for row in submissions)
            assert sum(not row[2] for row in submissions) == 1
            with pytest.raises(KeyConflict):
                await store.submit("same", "single", "bottle", None, [b"other"])
            with pytest.raises(QueueFull):
                await store.submit("too-big", "batch", "bottle", None, [b"x", b"y"])
            await store.switch("bottle", candidate.version)
            next_batch, next_jobs, _ = await store.submit("next", "single", "bottle", None, [b"data"])
            assert (await store.get_batch(next_batch))[0]["model_version"] == candidate.version
            await store.switch("bottle")
            assert (await store.snapshot())["active"]["bottle"] == original.version
            claimed = await asyncio.gather(*(store.claim(worker_versions()) for _ in range(3)))
            fresh = [claim for claim in claimed if claim]
            assert {claim.id for claim in fresh} == {jobs[0], next_jobs[0]}
            old = next(claim for claim in fresh if claim.id == jobs[0])
            second = next(claim for claim in fresh if claim.id == next_jobs[0])
            assert await store.renew(second)
            assert await store.finish(second, {"status": "retake_required", "quality": {"passed": False}})
            assert (await store.get_job(second.id))["result"]["status"] == "retake_required"
            async with store.transaction() as db:
                await db.execute("UPDATE jobs SET lease_until=0 WHERE id=$1", old.id)
            recovered = await store.claim(worker_versions())
            assert recovered.id == old.id and recovered.attempt == 2
            assert recovered.version == original.version
            assert not await store.finish(old, {"status": "pass"})
            assert await store.finish(recovered, {"status": "needs_review"})
            assert await store.counts() == {"succeeded": 2}
            assert (await store.get_job(old.id))["result"]["status"] == "needs_review"
            metrics = Telemetry(store).format_metrics(*await store.read_metrics())
            assert (
                f'inspection_anomaly_alerts_total{{recipe="bottle",version="{original.version}"}} 1'
                in metrics
            )
            assert (
                f'inspection_image_retakes_total{{recipe="bottle",version="{candidate.version}"}} 1'
                in metrics
            )
            assert f'version="{original.version}"' in metrics
        finally:
            await store.close()

    asyncio.run(scenario())
    with TestClient(create_app(settings)) as client:
        response = client.get("/api/v1/health")
        assert response.status_code == 200
        assert response.json()["components"]["database"]["name"] == "postgresql"
        assert client.get("/metrics").status_code == 200
