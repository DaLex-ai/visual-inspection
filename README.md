# Visual Inspection

A portfolio project for defect localization and kit verification. Inspect a bottle or a hardware kit from an image, see the model's evidence, then follow the job and its pinned model version.

| Component | Implementation |
|---|---|
| Web and API | FastAPI, asyncpg, browser UI |
| Jobs and releases | PostgreSQL, separate CPU worker, durable leases, transactional admission |
| Models | PyTorch and TorchVision, independently trained bottle autoencoder, ResNet-18 features and kit detector |
| Build and delivery | uv, Ruff, pre-commit, pytest, Docker Compose, GitHub Actions, GHCR |

## Run locally

Install Docker with Compose. Obtain the original Visual Inspection demo archive that contains the trained model artifacts, then run:

```bash
python -m scripts.prepare_assets /path/to/original/visual-inspection.zip
docker compose up --build -d --wait
```

Open [the inspection screen](http://127.0.0.1:8000). The asset installer checks the bundled model digests. Train the assets independently using the reproducible [bottle baseline](baseline/mvtec-bottle/README.md) and [kit lab](lab02/README.md). Newly trained checkpoints require updating the artifact manifest and versioning them as new releases. PyTorch may download the ResNet-18 feature extractor on first worker startup. Bundled sample photographs are synthetic smoke-test fixtures and are outside the benchmark.

To run the HTTP API and PostgreSQL without an inference worker, use `docker compose up --build -d --wait db api`. For a local SQLite-backed developer session, run `uv sync --locked --group ml`, install assets with `python -m scripts.prepare_assets … --local`, then run `uv run --locked --group ml python -m lab05.launch --open`. Compose defaults use an isolated local DB and a loopback-bound API port. The `INSPECTION_DATABASE_URL` selects PostgreSQL for both processes.

## Image quality

The worker can screen photos for blur before defect inference. Set `INSPECTION_MIN_SHARPNESS_BOTTLE` and/or `INSPECTION_MIN_SHARPNESS_SCREW_BAG` as environment variables for the local worker or in Compose's `.env` file. Leave a variable empty to disable the check for that recipe. The default method is `laplacian_variance_v1`. Set `INSPECTION_SHARPNESS_METHOD=contrast_normalized_laplacian_v1` to use the normalized score and configure thresholds calibrated for that method. Each method uses a different score scale.

When a photo scores below its threshold, the inspection job completes with `result.status = "retake_required"`. The API returns `result.quality` with the method, score, threshold and pass flag. The UI asks for a new photo and displays the sharpness score. Prometheus counts these outcomes as `inspection_image_retakes_total`, with recipe and model version labels. For accepted photos, the same quality fields accompany the usual defect result.

See the [calibration protocol and evaluation](lab04/README.md#image-quality-gate).

## Bottle exposure correction

The registry includes an optional bottle release with exposure correction before the existing defect detector. It keeps the original weights and anomaly threshold. See the [paired test results and promotion instructions](lab04/README.md#bottle-exposure-correction).

## Operations

| URL | What it checks |
|---|---|
| `GET /healthz` | Process liveness without a database call. This infrastructure endpoint is independent of the versioned API contract. |
| `GET /api/v1/version` | Application package version. It comes from `pyproject.toml` via package metadata. |
| `GET /api/v1/health` | Actual database round trip, component server version and elapsed milliseconds. HTTP 503 means degraded. |
| `GET /v1/models` | Loaded release catalogue and active model versions. |
| `GET /metrics` | Job and request counters plus duration histograms. |

Job admission is serialized by a Postgres advisory transaction lock. Workers claim eligible rows with `FOR UPDATE SKIP LOCKED`. An expired attempt can be reclaimed, and the old token cannot overwrite the new result. The requested model version stays with the job through retries and release switches. Application versions, model versions and image tags identify different artifacts.

## Verify and publish

```bash
uv sync --locked
uv run pre-commit install
uv run pre-commit run --all-files
uv run pytest --cov --cov-report=term-missing
```

Set `TEST_POSTGRES_DSN` to a **disposable** PostgreSQL database to run the integration case for admission, concurrent claims, lease recovery, backpressure, release rollback and metrics. Coverage applies to the application API and new platform code. Frozen experiment implementations are excluded from formatting to preserve their reference hashes and remain in their corresponding lab directories.

CI runs pre-commit, tests, coverage and a Docker/Postgres smoke check. Successful pushes to the platform branch and `main` publish the smoke-tested image to GHCR as `sha-<commit>`. A release tag also publishes `vX.Y.Z` when it matches the installed application version. Pull requests compile and test the image without publishing it. Exact-commit tags give reviewers a testable deliverable, while release tags give consumers a deliberate version.

## Experimental results

On 83 bottle test images, the ResNet-18 method reached image AP 0.998. On the kit benchmark, component counting caught 43/137 logical anomalies. Under blur, 122/122 normal kits triggered an alert at the frozen threshold. The [reports](lab04/README.md) explain these limitations and the separate classification/localization measurements.

[MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) and [MVTec LOCO AD](https://www.mvtec.com/research-teaching/datasets/mvtec-loco-ad) are credited in the labs. Their original photographs and derivative screenshots are kept out of this checkout.
