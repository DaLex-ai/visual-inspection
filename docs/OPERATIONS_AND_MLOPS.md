# Visual Inspection: operations and model lifecycle

## Start and work with the existing models

The existing two adapters and previous model versions are preserved. Schema revision `0003_inspection_operations` adds product IDs, input hashes, feedback and persistent credentials. Back up your existing database before upgrading; the API/worker apply the migration at startup. Existing records have no stored image hash. Downgrade refuses to discard reviews or credential state.

- `GET /v1/recipes` lists configured product IDs.
- `GET /v1/inspections?limit=25&offset=0` lists only the authenticated owner's inspections, including terminal and queued jobs. The response includes `next_offset`.
- `GET /v1/inspections/{job_id}/feedback` retrieves review state.
- `PUT /v1/inspections/{job_id}/feedback` accepts `{"verdict":"pass|defect|retake","note":"..."}`. Only the owner of a completed inspection can review it.
- The web interface restores history after page reload and lets a user review and correct successful inspections.
- Photo payloads are still cleared when inference completes. Feedback includes an input hash so operators can match labels to originals they explicitly retain outside the service; it is not an image dataset. There is no automatic training on feedback.

For native launch, set `INSPECTION_PRODUCTS_FILE=config/products.example.json` before starting. Built-ins remain available; custom product IDs map to one of the two supported adapters. For Docker, mount a trusted configuration JSON file read-only and set the environment variable in an override file. A new physical product family needs its own validated model adapter, training data and evaluation; changing the label does not train a model.

## Token lifecycle

Initialize authenticated mode as documented in the previous release. Credential hashes and roles are seeded once per username: existing accounts are not overwritten on startup. Keep the seed settings configured to enforce authentication; the live database is authoritative for rotation/revocation. Use the same database configuration as the API:

```powershell
uv run --locked --no-sync python -m visual_inspection.credentials rotate alice
uv run --locked --no-sync python -m visual_inspection.credentials revoke alice
# Docker deployment (uses the same DB and seed settings as the live API):
docker compose exec -T api python -m visual_inspection.credentials rotate alice
docker compose exec -T api python -m visual_inspection.credentials revoke alice
```

Rotation prints a new high-entropy token once; protect it like a password. Revocation and rotation take effect on subsequent requests without API restart. No plaintext token is stored. To re-enable an existing revoked account rotate it. This is a local administrative command, not a public HTTP route. Use HTTPS at a reverse proxy for non-local access.

Export reviewed metadata without raw images (choose a local, ignored output path):

```powershell
uv run --locked --no-sync python -m scripts.export_feedback --owner alice --output local-reports/reviews.jsonl
```

## Model training and promotion

The MVTec LOCO AD screw_bag data is licensed CC BY-NC-SA 4.0: research/noncommercial use only, attribution required. Source: https://www.mvtec.com/research-teaching/datasets/mvtec-loco-ad. The original pinned mirror and audited split manifests are defined in lab01/loco.py. For a full download, run the existing `python lab01/loco.py download --data-dir data` command, then point --data-dir at the directory containing screw_bag (default data). The new preflight verifies manifest hashes, decoded image hashes, train/validation/test counts, no exact cross-split duplicates and presence of test masks.

```powershell
uv sync --locked --group ml --group tracking
uv run --locked --group ml --group tracking python -m scripts.train_kit --preflight-only --data-dir data --output local-reports/check
uv run --locked --group ml --group tracking python -m scripts.train_kit --data-dir data --output local-reports/kit-training-v1 --tracking-uri http://127.0.0.1:5001
uv run --locked --group ml --group tracking python -m scripts.kit_global_candidate --output local-reports/kit-global-v1 --tracking-uri http://127.0.0.1:5001
```

Candidate reports/checkpoints are isolated from bundled releases. The independent holdout is absent; the official test has already been used during project development, so historical metrics are regression evidence only. Neither candidate is automatically deployed. The global-embedding candidate fits a five-neighbor memory bank on normal training images, calibrates fusion against normal validation, freezes the profile, then evaluates the historical benchmark once.

Run the full MLflow tracking server and UI locally (keep it loopback-only unless separately configuring authentication):

```powershell
uv run --locked --group ml --group tracking mlflow server --backend-store-uri sqlite:///runtime/mlflow.db --host 127.0.0.1 --port 5001 --workers 1
```

Open http://127.0.0.1:5001. For a clean registry, create its audited baseline records with `scripts.track_release` and its report prerequisites (previous release documentation). Existing tracked versions remain accessible. The following explicit deployment command resolves a trusted alias, verifies run provenance, weight and configuration bytes against the native worker bundle, and atomically updates the existing active release in PostgreSQL or SQLite:

```powershell
uv run --locked --group ml --group tracking python -m scripts.activate_mlflow bottle --tracking-uri http://127.0.0.1:5001
uv run --locked --group ml --group tracking python -m scripts.activate_mlflow screw_bag --tracking-uri http://127.0.0.1:5001
```

Workers continue to serve the pinned version stored with each job. Registry changes take effect after explicit activation, not on every inference. The bridge only supports existing vetted native versions; it refuses unknown runtime adapters and failed kit gates. MLflow does not execute downloaded executable model objects.

## Real-load benchmark

Warm the worker with `python -m scripts.smoke_demo`, then run:

```powershell
docker compose up -d --wait db api worker
uv run --locked --no-sync python -m scripts.benchmark_inference --workers 1 --requests 48 --concurrency 8 --output local-reports/bench-1.json
docker compose up -d --scale worker=2 worker
uv run --locked --no-sync python -m scripts.benchmark_inference --workers 2 --requests 48 --concurrency 8 --output local-reports/bench-2.json
```

Wait for both workers to finish loading models before comparing. The worker count is the actual compose scale supplied by the operator. End-to-end includes polling delay; queue and worker latency are recorded separately. This measures real predictions, not just queue admission. Reports are ignored by Git.

## Image vulnerability scanning

Each CI image job now scans its actual built image using a Trivy image pinned by immutable digest, without mounting the Docker socket. It uploads the JSON vulnerability report as a workflow artifact. Scanner execution failures and fixable critical findings fail CI. Other findings are reported for triage; they are not automatically accepted as safe. The image build applies available Debian package updates. Review findings before deployment. Existing locked Python dependency audit continues to run.

## Measured development results (16 December 2026)

### Kit candidate (historical comparison)

The training and evaluation inputs were restored from the existing pinned MVTec LOCO AD category and independently checked against the repository's manifests. There were 360 normal training, 60 normal validation and 341 test images (122 good, 137 logical, 82 structural); the test masks were present. The benchmark was previously observed and cannot support an independent quality claim.

| Metric | Baseline | Global candidate |
|---|---:|---:|
| Logical detections | 43/137 | 49/137 |
| Structural detections | 16/82 | 29/82 |
| Total detected | 59/219 | 78/219 |
| False alerts | 4/122 | 7/122 |

The increase in false alerts violates the promotion policy. The candidate was registered in MLflow as version 3 with gate=fail; the champion alias was not modified. The candidate bank and full local report are in `local-reports/kit-global-candidate-v1` (not committed). The reported recall gain is historical and does not establish generalization.

### Inference load test

Isolated PostgreSQL + Docker API, two bundled example images, 72 requests, concurrency 12, 16 upload slots and disabled request-rate limiter in **test only**. Default protections are unchanged. Each worker was warmed, and the second worker was checked for readiness. This is a single local run per setting; other evaluation work was running on the same laptop, and polling contributes to end-to-end delay.

| Metric | One worker | Two workers |
|---|---:|---:|
| Successful | 72/72 | 72/72 |
| Rejected or failed | 0 | 0 |
| Throughput (completed/sec) | 17.86 | 17.73 |
| Median end-to-end (ms) | 578 | 609 |
| P95 end-to-end (ms) | 938 | 750 |
| Median queue (ms) | 157 | 88 |
| P95 queue (ms) | 270 | 453 |
| Median inference (ms) | 22.20 | 34.33 |

No consistent throughput or overall latency improvement was established. Full samples: `local-reports/operations-bench-adjusted-1.json` and `operations-bench-adjusted-2.json`. An earlier default-limit test mainly measured upload rejection, so it was not used for this comparison.

### Security baseline

The Python locked dependency audit reported no known vulnerabilities in 112 checked entries. Trivy initially reported 60 HIGH, 95 MEDIUM, 90 LOW and 21 UNKNOWN findings (zero CRITICAL). All 60 HIGH findings were OS packages; 11 had a known fixed version. These are scanner findings, not proof of exploitability. The Dockerfile was updated to install available Debian updates before dropping privileges. The CI gate blocks fixable CRITICAL findings; other findings remain visible in the report.

Rebuilt and rescanned after installing the eight available security-updated packages (including OpenSSL and glibc):

| Trivy severity | Before | After |
|---|---:|---:|
| CRITICAL | 0 | 0 |
| HIGH | 60 | 49 |
| HIGH with known fix | 11 | 0 |
| MEDIUM | 95 | 67 |
| LOW | 90 | 69 |
| UNKNOWN | 21 | 21 |

Both built-in recipes passed real Docker/PostgreSQL inference after the update. The reports are in `local-reports/image-vulnerabilities.json` and `local-reports/image-vulnerabilities-patched.json`. Findings without a known fix still require triage and monitoring. To refresh locally, rebuild with `docker compose build --pull --no-cache api`.

Final regression verification: 39 pytest cases passed including disposable PostgreSQL, Chromium UI review persistence passed, Ruff check/format passed, locked asset verification passed, and the MLflow server returned HTTP 200. MLflow alias activation changed a disposable serving database back to the verified baseline; the rejected candidate and tampered bundle were refused.

### Full training pipeline verification

A complete CPU retraining run (170 epochs, fit and evaluate, approximately 300 seconds excluding preflight and MLflow logging) completed, writing the candidate checkpoint, evaluation protocol, metrics and pipeline report to `local-reports/kit-training-v1`. Its historical regression metrics were 61/137 logical and 16/82 structural detections, with 3/122 false alerts (77/219 detected; baseline 59/219 and 4/122 false alerts). This is a more promising operating point than the global-embedding candidate, but it is not an independent evaluation. The run was recorded and registered as native experimental version 4, with `gate=fail` and `provenance=historical-only`; the champion alias remained version 1. Automatic registration of future training candidates uses the same explicit blocked gate.

The MLflow activation bridge was also verified with a disposable PostgreSQL database; the baseline alias switched the active release from the bundled autoencoder back to the verified bottle baseline. No live application release was changed.
