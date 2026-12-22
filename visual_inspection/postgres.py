"""Asynchronous Postgres implementation of the inspection queue."""

from contextlib import asynccontextmanager
from hashlib import sha256
import json
from uuid import uuid4

import asyncpg

from visual_inspection.queue import PUBLIC_JOB, Claim, KeyConflict, QueueFull, Store, scoped_key
from sqlalchemy.exc import SQLAlchemyError
from .migrate import postgres_migrate

# Serialize admission, schema initialization and model activation. Claims use row locks.
ADMISSION_LOCK = 92471053


class PostgresStore:
    def __init__(self, settings):
        self.settings = settings
        self.pool: asyncpg.Pool | None = None
        self.initialized = False

    async def open(self):
        pool = await asyncpg.create_pool(
            self.settings.dsn, min_size=0, max_size=8, timeout=3, command_timeout=5
        )
        self.pool = pool
        try:
            await self.initialize()
        except (OSError, TimeoutError, asyncpg.PostgresError, asyncpg.InterfaceError, SQLAlchemyError):
            # Keep the API alive while Postgres starts. Its schema is initialized on a successful health probe.
            pass

    async def close(self):
        await self.pool.close()

    async def initialize(self):
        await postgres_migrate(self.settings.dsn)
        async with self.transaction(admission=True) as conn:
            from lab03.versions import model_versions

            await conn.executemany(
                "INSERT INTO active_models VALUES ($1,$2) ON CONFLICT DO NOTHING",
                list(model_versions().items()),
            )

            await conn.executemany(
                "INSERT INTO inspection_credentials(owner,digest,operator) VALUES ($1,$2,$3) ON CONFLICT DO NOTHING",
                [
                    (name, digest, name in self.settings.operators.split(","))
                    for name, digest in self.settings.credentials.items()
                ],
            )
        self.initialized = True

    @asynccontextmanager
    async def transaction(self, *, admission=False):
        async with self.pool.acquire(timeout=3) as conn, conn.transaction():
            if admission:
                await conn.execute("SELECT pg_advisory_xact_lock($1::bigint)", ADMISSION_LOCK)
            yield conn

    async def probe(self):
        async with self.pool.acquire(timeout=3) as conn:
            row = await conn.fetchrow(
                "SELECT current_setting('server_version') AS version, to_regclass('active_models') AS ready"
            )
        if row["ready"] is None or not self.initialized:
            await self.initialize()
        return row["version"]

    @staticmethod
    async def now(conn):
        return await conn.fetchval("SELECT extract(epoch FROM clock_timestamp())::double precision")

    async def reap(self, conn, now):
        await conn.execute(
            """UPDATE jobs SET state='failed', payload=NULL, token=NULL, lease_until=NULL,
                   finished_at=$1, error='attempts_exhausted'
               WHERE state='running' AND lease_until<=$1 AND attempts>=$2""",
            now,
            self.settings.max_attempts,
        )

    async def submit(
        self, key, mode, recipe, version, images, *, owner="__local__", traceparent=None, product_id=None
    ):
        key = scoped_key(key, owner)
        fingerprint = sha256(
            json.dumps([mode, product_id or recipe, [sha256(image).hexdigest() for image in images]]).encode()
        ).hexdigest()
        async with self.transaction(admission=True) as conn:
            old = await conn.fetchrow(
                "SELECT id,fingerprint,owner FROM batches WHERE idempotency_key=$1", key
            )
            if old:
                if old["fingerprint"] != fingerprint or old["owner"] != owner:
                    raise KeyConflict
                ids = await conn.fetch("SELECT id FROM jobs WHERE batch_id=$1 ORDER BY position", old["id"])
                return old["id"], [row["id"] for row in ids], True
            now = await self.now(conn)
            await self.reap(conn, now)
            active = await conn.fetchval("SELECT count(*) FROM jobs WHERE state IN ('queued','running')")
            if active + len(images) > self.settings.capacity:
                raise QueueFull
            if version is None:
                version = await conn.fetchval("SELECT version FROM active_models WHERE recipe=$1", recipe)
                if version is None:
                    raise ValueError(f"No active model for {recipe}")
            batch = uuid4().hex
            ids = [uuid4().hex for _ in images]
            await conn.execute(
                "INSERT INTO batches(id,idempotency_key,fingerprint,created_at,owner,traceparent,product_id) VALUES ($1,$2,$3,$4,$5,$6,$7)",
                batch,
                key,
                fingerprint,
                now,
                owner,
                traceparent,
                product_id,
            )
            await conn.executemany(
                """INSERT INTO jobs (id,batch_id,position,recipe,model_version,state,payload,available_at,image_sha256)
                   VALUES ($1,$2,$3,$4,$5,'queued',$6,$7,$8)""",
                [
                    (job, batch, n, recipe, version, image, now, sha256(image).hexdigest())
                    for n, (job, image) in enumerate(zip(ids, images))
                ],
            )
            return batch, ids, False

    async def claim(self, versions):
        if not versions:
            return None
        async with self.transaction() as conn:
            now = await self.now(conn)
            await self.reap(conn, now)
            row = await conn.fetchrow(
                """SELECT id,recipe,model_version,payload,attempts,(SELECT traceparent FROM batches WHERE batches.id=jobs.batch_id) AS traceparent FROM jobs
                   WHERE ((state='queued' AND available_at<=$1) OR (state='running' AND lease_until<=$1))
                   AND model_version=ANY($2::text[])
                   ORDER BY available_at,batch_id,position LIMIT 1 FOR UPDATE SKIP LOCKED""",
                now,
                list(versions.values()),
            )
            if row is None:
                return None
            token = uuid4().hex
            await conn.execute(
                """UPDATE jobs SET state='running', attempts=attempts+1, token=$1, lease_until=$2,
                   first_started_at=coalesce(first_started_at,$3), run_started_at=$3 WHERE id=$4""",
                token,
                now + self.settings.lease_seconds,
                now,
                row["id"],
            )
            return Claim(
                row["id"],
                row["recipe"],
                row["model_version"],
                row["payload"],
                token,
                row["attempts"] + 1,
                row["traceparent"],
            )

    async def renew(self, claim):
        return (
            await self.pool.fetchval(
                """UPDATE jobs SET lease_until=extract(epoch FROM clock_timestamp())::double precision+$1
               WHERE id=$2 AND state='running' AND token=$3
               AND lease_until>extract(epoch FROM clock_timestamp()) RETURNING true""",
                self.settings.lease_seconds,
                claim.id,
                claim.token,
            )
            is True
        )

    async def finish(self, claim, result=None, *, error=None, retryable=False):
        if (result is None) == (error is None):
            raise ValueError("Exactly one of result or error is required.")
        state = "succeeded" if error is None else "failed"
        if retryable and claim.attempt < self.settings.max_attempts:
            state = "queued"
        encoded = json.dumps(result, separators=(",", ":"), allow_nan=False) if result is not None else None
        return (
            await self.pool.fetchval(
                """UPDATE jobs SET state=$1, available_at=extract(epoch FROM clock_timestamp())::double precision+$2,
               finished_at=CASE WHEN $1='queued' THEN NULL ELSE extract(epoch FROM clock_timestamp()) END,
               result=$3, error=$4, token=NULL, lease_until=NULL,
               payload=CASE WHEN $1='queued' THEN payload END
               WHERE id=$5 AND state='running' AND token=$6
               AND lease_until>extract(epoch FROM clock_timestamp()) RETURNING true""",
                state,
                float(min(2 ** (claim.attempt - 1), 8)),
                encoded,
                error,
                claim.id,
                claim.token,
            )
            is True
        )

    async def get_job(self, job_id, *, owner=None):
        row = await self.pool.fetchrow(
            PUBLIC_JOB + " WHERE jobs.id=$1 AND ($2::text IS NULL OR batches.owner=$2)", job_id, owner
        )
        return Store.public(row) if row else None

    async def get_batch(self, batch_id, *, owner=None):
        rows = await self.pool.fetch(
            PUBLIC_JOB + " WHERE batch_id=$1 AND ($2::text IS NULL OR batches.owner=$2) ORDER BY position",
            batch_id,
            owner,
        )
        return [Store.public(row) for row in rows]

    async def counts(self):
        return dict(await self.pool.fetch("SELECT state,count(*) FROM jobs GROUP BY state"))

    async def active(self):
        return dict(await self.pool.fetch("SELECT recipe,version FROM active_models"))

    async def snapshot(self):
        from lab04.releases import catalog

        async with (
            self.pool.acquire(timeout=3) as conn,
            conn.transaction(isolation="repeatable_read", readonly=True),
        ):
            active = dict(await conn.fetch("SELECT recipe,version FROM active_models"))
            history = await conn.fetch(
                "SELECT recipe,previous,version,action,changed_at FROM model_history ORDER BY id"
            )
        return {
            "active": active,
            "releases": [vars(release) for release in catalog()],
            "history": list(map(dict, history)),
        }

    async def switch(self, recipe, version=None):
        from lab04.releases import catalog

        releases = {release.version: release for release in catalog()}
        async with self.transaction(admission=True) as conn:
            current = await conn.fetchval("SELECT version FROM active_models WHERE recipe=$1", recipe)
            if current is None:
                raise ValueError(f"Unknown recipe: {recipe}")
            action = "promote"
            if version is None:
                version = await conn.fetchval(
                    "SELECT previous FROM model_history WHERE recipe=$1 ORDER BY id DESC LIMIT 1", recipe
                )
                action = "rollback"
            if version not in releases or releases[version].recipe != recipe:
                raise ValueError(f"Release unavailable for {recipe}: {version}")
            if current != version:
                await conn.execute("UPDATE active_models SET version=$1 WHERE recipe=$2", version, recipe)
                await conn.execute(
                    "INSERT INTO model_history(recipe,previous,version,action,changed_at) VALUES($1,$2,$3,$4,$5)",
                    recipe,
                    current,
                    version,
                    action,
                    await self.now(conn),
                )
            return releases[version]

    async def read_metrics(self):
        from lab04.telemetry import BUCKETS

        bins = ", ".join(
            f"count(*) FILTER (WHERE jobs.finished_at-batches.created_at<=${index}::double precision)"
            for index in range(1, len(BUCKETS) + 1)
        )
        async with (
            self.pool.acquire(timeout=3) as conn,
            conn.transaction(isolation="repeatable_read", readonly=True),
        ):
            states = await conn.fetch("SELECT state,count(*) FROM jobs GROUP BY state")
            terminal = await conn.fetch(
                """SELECT recipe,model_version,state,count(*),
                   count(*) FILTER (WHERE result::jsonb->>'status'='needs_review') AS alerts,
                   count(*) FILTER (WHERE result::jsonb->>'status'='retake_required') AS retakes
                   FROM jobs WHERE state IN ('succeeded','failed') GROUP BY recipe,model_version,state"""
            )
            delays = await conn.fetch(
                f"""SELECT jobs.recipe,jobs.model_version,count(*),sum(jobs.finished_at-batches.created_at),{bins}
                    FROM jobs JOIN batches ON batches.id=jobs.batch_id WHERE state='succeeded'
                    GROUP BY jobs.recipe,jobs.model_version""",
                *map(float, BUCKETS),
            )
        return states, terminal, delays

    async def credential(self, owner):
        row = await self.pool.fetchrow(
            "SELECT digest,operator,revoked FROM inspection_credentials WHERE owner=$1", owner
        )
        return dict(row) if row else None

    async def change_credential(self, owner, digest):
        return (
            await self.pool.fetchval(
                "UPDATE inspection_credentials SET digest=coalesce($1,digest), revoked=$2 WHERE owner=$3 RETURNING true",
                digest,
                digest is None,
                owner,
            )
            is True
        )

    async def history(self, owner, limit, offset):
        rows = await self.pool.fetch(
            """SELECT jobs.id, jobs.recipe, coalesce(batches.product_id, jobs.recipe) AS product_id,
               jobs.model_version, jobs.state, jobs.image_sha256, batches.created_at AS submitted_at, jobs.finished_at,
               jobs.result::jsonb->>'status' AS status, f.verdict AS feedback
               FROM jobs JOIN batches ON jobs.batch_id=batches.id
               LEFT JOIN inspection_feedback f ON jobs.id=f.job_id
               WHERE batches.owner=$1 ORDER BY batches.created_at DESC, jobs.id DESC LIMIT $2 OFFSET $3""",
            owner,
            limit,
            offset,
        )
        return [dict(row) for row in rows]

    async def feedback(self, owner, job_id, verdict=None, note=""):
        async with self.transaction() as conn:
            state = await conn.fetchval(
                "SELECT jobs.state FROM jobs JOIN batches ON jobs.batch_id=batches.id WHERE jobs.id=$1 AND batches.owner=$2",
                job_id,
                owner,
            )
            if state is None:
                return None
            if state != "succeeded":
                return {"state": state}
            if verdict is not None:
                await conn.execute(
                    """INSERT INTO inspection_feedback(job_id,verdict,note,updated_at) VALUES ($1,$2,$3,$4)
                       ON CONFLICT(job_id) DO UPDATE SET verdict=excluded.verdict,note=excluded.note,
                       updated_at=excluded.updated_at""",
                    job_id,
                    verdict,
                    note,
                    await self.now(conn),
                )
            row = await conn.fetchrow("SELECT * FROM inspection_feedback WHERE job_id=$1", job_id)
            return {"state": state, "feedback": dict(row) if row else None}
