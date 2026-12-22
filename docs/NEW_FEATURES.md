# New features — Visual Inspection

Branch: `feature/new-features`, baseline commit `524db26`. Local work, December 14, 2026.

## Runtime architecture

The supported API and worker entry points are now `visual_inspection.api:app` and
`python -m visual_inspection.worker`. The old lab03 entry points remain compatible.
The application has separate configuration, security middleware, service layer,
storage adapters, queue, migration and tracing modules. The model protocol is shared
by the version-pinned inspector and quality-screening adapters. The experiment source
and baseline model identifiers remain intact.

SQLite is still the native demo backend; PostgreSQL is the Docker backend. Alembic
revisions adopt the existing schema, then add ownership and trace propagation without
discarding rows. Migration runs on startup under a database-specific lock. Back up
the database before an explicit migration. The ownership downgrade refuses to
remove access boundaries from authenticated records.

```powershell
uv sync --locked --group ml --group tracking
uv run --locked --group ml --group tracking python -m lab05.launch
uv run --locked python -m visual_inspection.migrate upgrade head
```

The existing native launcher uses its own configured database. Stop API and workers
before a manual downgrade against the same database. The baseline revision is
deliberately irreversible because it adopts potentially pre-existing user tables.

## Security

Local mode binds to loopback and keeps the demo convenient. For shared access,
configure high-entropy per-user API tokens, operator accounts, a unique database
password and TLS at an ingress. HTTP Basic authentication here uses a generated
token as its password; it must only be sent over a trusted local connection or HTTPS.
The server stores SHA-256 token digests and keeps credentials out of application
logs. Example setup in PowerShell (keep the generated token private):

```powershell
$token = python -c "import secrets; print(secrets.token_urlsafe(32))"
$digest = $token | python -c "import hashlib,sys; print(hashlib.sha256(sys.stdin.read().strip().encode()).hexdigest())"
```

Alternatively use a local Python shell to generate the token and digest together:
```python
import secrets, hashlib
token = secrets.token_urlsafe(32)
digest = hashlib.sha256(token.encode()).hexdigest()
print(token, digest)
```

Set `INSPECTION_USERS` to a JSON mapping from each username to its digest,
`INSPECTION_OPERATORS` to comma-separated operator usernames, and
`INSPECTION_ENVIRONMENT=production`. In Docker set a strong `POSTGRES_PASSWORD`
before provisioning a new database; a changed environment variable does not rotate
an existing account. Use URL-safe credentials for Compose DSN interpolation.
Set `INSPECTION_REQUESTS_PER_MINUTE` (default 300), upload slots (default 4)
and upload timeout (default 15s) as required. Protected requests use Basic auth.
User credentials and production DB configuration are validated at startup.
Health probes remain public and return minimal production details. The operations update seeds account digests and roles in the database; existing accounts are not overwritten on startup. See [Operations and model lifecycle](OPERATIONS_AND_MLOPS.md) for credential rotation and revocation without API restart.

API checks request bytes before multipart parsing, rejects cross-origin uploads,
checks actual decoded JPEG/PNG and pixel limits, isolates results and idempotency
keys by owner and returns sanitized field-validation errors. Operators can read
metrics and model history. Existing rows belong to the legacy local identity.
The current limiter is per API process; shared deployments with several replicas
need a distributed limiter. The Compose observability overlay is for the local
demo; its scrape configuration does not include production operator credentials.

CI audits the locked Python runtime; the audit translates CPU-local wheel suffixes
to the corresponding public package version for advisory lookup and fails on
skipped entries or advisories. This does not constitute a penetration test or
an OS/container-layer vulnerability audit. The containers use non-root users
for application processes, no-new-privileges and drop Linux capabilities.

## Observability

```powershell
docker compose -f compose.yaml -f compose.observability.yaml up --build -d
```

API: http://127.0.0.1:8000. Grafana: http://127.0.0.1:3002.
Prometheus: http://127.0.0.1:9092. Set `VI_GRAFANA_PASSWORD` for the
local Grafana account (username admin). The provisioned dashboard includes queue
depth, capacity, HTTP request rates, p95 end-to-end delay, alerts and retakes.
Tempo receives OTLP traces internally. The traceparent is stored in the same
transaction as submission, and the worker uses it as the parent of inference.

## ML and experiment tracking

```powershell
uv run --locked --group ml --group tracking python -m scripts.calibrate_kit
uv run --locked --group ml --group tracking python -m scripts.track_release
uv run --locked python -m scripts.dataset_manifest data/bottle --output local-reports/bottle-dataset.json
uv run --locked python -m scripts.dataset_manifest data/screw_bag --output local-reports/kit-dataset.json
```

The experiment fixes joint-score formula and calibrates the new thresholds on
60 normal validation images before reading 341 held-out files. The existing
checkpoint is unchanged. The gate requires no increase in false alarms, no
decrease for either anomaly group, and an improvement for at least one group.
It rejected the candidate. The existing model stays active.

| Test group | Baseline | Candidate |
|---|---:|---:|
| Normal false alarms | 4/122 | 4/122 |
| Logical anomalies detected | 43/137 | 38/137 |
| Structural anomalies detected | 16/82 | 18/82 |

The available local kit dataset contains validation and test images but lacks the
training split and annotated masks required for full retraining/localization
evaluation. Do not select a new candidate on this historical test set. Obtain a
fresh held-out dataset for the next model development cycle.

MLflow uses a local SQLite tracking/registry database and logs kit baseline,
rejected candidate, and bottle baseline as three native checkpoint bundles with
metrics and dataset/model digests. The bottle metrics come from the historical
baseline evaluation. The MLflow alias identifies the accepted baseline; the
existing serving registry continues to control the pinned production version.
The bundles are versioned native artifacts, not standalone MLflow pyfunc models.
The runtime does not need connectivity to MLflow to inspect a photo.

Dataset versioning: exact pixel duplicates across available splits were checked
for 125 bottle and 401 kit files: zero conflicts. This does not detect near-duplicates.

## Verification

Baseline: 27 passed, 1 skipped (PostgreSQL not configured).
Updated: **36 passed**, including disposable PostgreSQL integration, covering API/storage,
cross-user ownership, migration rollback, load admission and durable trace
propagation. Both Docker smoke recipes returned inspection results. Prometheus
reported the API target up; Grafana returned all six dashboard panels; Tempo
returned one trace with API, validation, enqueue and worker inference spans. The local headless Chromium E2E passed both recipes, file upload, overlays, mobile layout, history and quality-screening checks.
The Python advisory scan checked 85 entries (Windows environment) with no skipped
entries and no reported advisories at the time of the scan. Ruff, lockfile check and both Compose configurations passed. Two upstream dependency deprecation warnings remain.

Synthetic API admission benchmark (three runs per revision, 100 requests each,
eight concurrent clients, SQLite capacity 16, no worker, same dependency
environment and laptop). Both revisions accepted 16 and returned 84 HTTP 429 per
run. The baseline median run p95 was 271.28 ms and 96.01 requests/s; the updated
median run p95 was 116.44 ms and 146.42 requests/s. This measures admission and
overload rejection, not real CV inference. Early rejection and different timing
of competing workloads affect the comparison.

```powershell
uv run --locked pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked python -m scripts.audit_dependencies
uv run --locked python -m scripts.benchmark_queue --output local-reports/queue-new-features.json
```

Local measurement artifacts are in `local-reports`. MLflow DB and artifact
directories are ignored by Git.
