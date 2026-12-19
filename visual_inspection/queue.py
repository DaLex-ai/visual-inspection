"""Durable, bounded SQLite queue shared by the HTTP API and workers."""

from contextlib import closing, contextmanager
from dataclasses import dataclass
from hashlib import sha256
import json
import sqlite3
from time import time
from uuid import uuid4

from .config import Settings


class KeyConflict(Exception):
    pass


class QueueFull(Exception):
    pass


@dataclass(frozen=True)
class Claim:
    id: str
    recipe: str
    version: str
    payload: bytes
    token: str
    attempt: int
    traceparent: str | None = None


SCHEMA = """
CREATE TABLE IF NOT EXISTS active_models (
    recipe TEXT PRIMARY KEY,
    version TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS model_history (
    id INTEGER PRIMARY KEY,
    recipe TEXT NOT NULL,
    previous TEXT NOT NULL,
    version TEXT NOT NULL,
    action TEXT NOT NULL,
    changed_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS batches (
    id TEXT PRIMARY KEY,
    idempotency_key TEXT UNIQUE NOT NULL,
    fingerprint TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    batch_id TEXT NOT NULL REFERENCES batches(id),
    position INTEGER NOT NULL,
    recipe TEXT NOT NULL,
    model_version TEXT NOT NULL,
    state TEXT NOT NULL CHECK (state IN ('queued','running','succeeded','failed')),
    payload BLOB,
    attempts INTEGER NOT NULL DEFAULT 0,
    available_at REAL NOT NULL,
    lease_until REAL,
    token TEXT,
    first_started_at REAL,
    run_started_at REAL,
    finished_at REAL,
    result TEXT,
    error TEXT,
    UNIQUE(batch_id, position)
);
CREATE INDEX IF NOT EXISTS jobs_queue ON jobs (state, available_at, lease_until);
"""
PUBLIC_JOB = """
SELECT jobs.id, batch_id, position, recipe, model_version, state, attempts,
       batches.created_at AS submitted_at, first_started_at, run_started_at,
       finished_at, result, error
FROM jobs JOIN batches ON jobs.batch_id = batches.id
"""


def scoped_key(key, owner):
    # Legacy keys stay valid for the local demo. Authenticated clients have isolated namespaces.
    return key if owner == "__local__" else sha256(json.dumps([owner, key]).encode()).hexdigest()


class Store:
    def __init__(self, settings: Settings):
        self.settings = settings

    def connect(self):
        connection = sqlite3.connect(self.settings.database, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def initialize(self):
        from visual_inspection.migrate import sqlite_migrate

        sqlite_migrate(self.settings.database)
        with closing(self.connect()) as db:
            db.execute("PRAGMA journal_mode = WAL")

    @contextmanager
    def write(self):
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            yield db

    def submit(self, key, mode, recipe, version, images, *, owner="__local__", traceparent=None):
        # Retried requests remain bound to the version chosen on first submission.
        fingerprint = sha256(
            json.dumps([mode, recipe, [sha256(image).hexdigest() for image in images]]).encode()
        ).hexdigest()
        key = scoped_key(key, owner)
        with self.write() as db:
            self.reap(db, time())
            previous = db.execute(
                "SELECT id, fingerprint, owner FROM batches WHERE idempotency_key = ?", (key,)
            ).fetchone()
            if previous:
                if previous["fingerprint"] != fingerprint or previous["owner"] != owner:
                    raise KeyConflict
                batch = previous["id"]
                job_ids = db.execute(
                    "SELECT id FROM jobs WHERE batch_id = ? ORDER BY position", (batch,)
                ).fetchall()
                return batch, [row["id"] for row in job_ids], True
            active = db.execute("SELECT count(*) FROM jobs WHERE state IN ('queued', 'running')").fetchone()[
                0
            ]
            if active + len(images) > self.settings.capacity:
                raise QueueFull
            if version is None:
                active_version = db.execute(
                    "SELECT version FROM active_models WHERE recipe=?", (recipe,)
                ).fetchone()
                if not active_version:
                    raise ValueError(f"No active model for {recipe}")
                version = active_version["version"]
            now = time()
            batch = uuid4().hex
            db.execute(
                "INSERT INTO batches(id,idempotency_key,fingerprint,created_at,owner,traceparent) VALUES (?,?,?,?,?,?)",
                (batch, key, fingerprint, now, owner, traceparent),
            )
            job_ids = [uuid4().hex for _ in images]
            db.executemany(
                """INSERT INTO jobs (id,batch_id,position,recipe,model_version,state,payload,available_at)
                   VALUES (?,?,?,?,?,'queued',?,?)""",
                [
                    (job, batch, n, recipe, version, image, now)
                    for n, (job, image) in enumerate(zip(job_ids, images))
                ],
            )
        return batch, job_ids, False

    def reap(self, db, now):
        db.execute(
            """UPDATE jobs SET state='failed', payload=NULL, token=NULL, lease_until=NULL,
                       finished_at=?, error='attempts_exhausted'
               WHERE state='running' AND lease_until<=? AND attempts>=?""",
            (now, now, self.settings.max_attempts),
        )

    def claim(self, versions):
        with self.write() as db:
            now = time()
            self.reap(db, now)
            values = list(versions.values())
            placeholders = ",".join("?" for _ in values)
            job = db.execute(
                f"""SELECT id, recipe, model_version, payload, attempts, (SELECT traceparent FROM batches WHERE batches.id=jobs.batch_id) AS traceparent FROM jobs
                    WHERE ((state='queued' AND available_at<=?) OR
                           (state='running' AND lease_until<=?))
                      AND model_version IN ({placeholders})
                    ORDER BY available_at, batch_id, position LIMIT 1""",
                (now, now, *values),
            ).fetchone()
            if job is None:
                return None
            token = uuid4().hex
            db.execute(
                """UPDATE jobs SET state='running', attempts=attempts+1, token=?, lease_until=?,
                                  first_started_at=coalesce(first_started_at, ?), run_started_at=?
                   WHERE id=?""",
                (token, now + self.settings.lease_seconds, now, now, job["id"]),
            )
            return Claim(
                job["id"],
                job["recipe"],
                job["model_version"],
                job["payload"],
                token,
                job["attempts"] + 1,
                job["traceparent"],
            )

    def renew(self, claim):
        with self.write() as db:
            now = time()
            result = db.execute(
                """UPDATE jobs SET lease_until=? WHERE id=? AND state='running'
                   AND token=? AND lease_until>?""",
                (now + self.settings.lease_seconds, claim.id, claim.token, now),
            )
            return result.rowcount == 1

    def finish(self, claim, result=None, *, error=None, retryable=False):
        if (result is None) == (error is None):
            raise ValueError("Exactly one of result or error is required.")
        now_state = "succeeded" if error is None else "failed"
        if retryable and claim.attempt < self.settings.max_attempts:
            now_state = "queued"
        encoded = json.dumps(result, separators=(",", ":"), allow_nan=False) if result is not None else None
        with self.write() as db:
            now = time()
            updated = db.execute(
                """UPDATE jobs
                   SET state=?, available_at=?, finished_at=?, result=?, error=?,
                       token=NULL, lease_until=NULL, payload=CASE WHEN ?='queued' THEN payload END
                   WHERE id=? AND state='running' AND token=? AND lease_until>?""",
                (
                    now_state,
                    now + min(2 ** (claim.attempt - 1), 8),
                    None if now_state == "queued" else now,
                    encoded,
                    error,
                    now_state,
                    claim.id,
                    claim.token,
                    now,
                ),
            )
            return updated.rowcount == 1

    @staticmethod
    def public(row):
        job = dict(row)
        job["result"] = json.loads(job["result"]) if job["result"] is not None else None
        return job

    def get_job(self, job_id, *, owner=None):
        with closing(self.connect()) as db:
            row = db.execute(
                PUBLIC_JOB + " WHERE jobs.id=? AND (? IS NULL OR batches.owner=?)", (job_id, owner, owner)
            ).fetchone()
        return self.public(row) if row else None

    def get_batch(self, batch_id, *, owner=None):
        with closing(self.connect()) as db:
            rows = db.execute(
                PUBLIC_JOB + " WHERE batch_id=? AND (? IS NULL OR batches.owner=?) ORDER BY position",
                (batch_id, owner, owner),
            ).fetchall()
        return [self.public(row) for row in rows]

    def counts(self):
        with closing(self.connect()) as db:
            counts = db.execute("SELECT state, count(*) FROM jobs GROUP BY state").fetchall()
        return {row[0]: row[1] for row in counts}
