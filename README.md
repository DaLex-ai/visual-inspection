# Visual Inspection

A computer vision portfolio project for localizing defects in bottles and checking the contents of hardware kits. Upload a photo to see the inspection result, an anomaly heatmap and, for kits, part counts and suspected missing or extra components.

![Hardware kit inspection with a heatmap, part counts and the model report](docs/inspection-demo.png)

The screenshot uses the bundled synthetic kit example. The benchmark results below use MVTec test images.

## Quick start

Install Docker with Compose and [Git LFS](https://git-lfs.com/). Run these commands from a terminal.

```bash
git lfs install
git clone https://github.com/DaLex-ai/visual-inspection.git
cd visual-inspection
git lfs pull
docker compose build api
docker compose up -d --wait
```

Open [the inspection screen](http://127.0.0.1:8000). Select **Бутылка** (bottle) or **Комплект деталей** (hardware kit) and click **Проверить снимок** (inspect photo). Use the loaded example to start. For the kit, the result also shows component counts. The first worker startup may download the pretrained ResNet-18 feature extractor, so the first result can take longer. The examples, trained checkpoints and runtime config come from the clone. The full datasets are needed only to reproduce training or evaluation.

```bash
docker compose exec -T api python -m scripts.smoke_demo
docker compose down
```

The smoke check submits both bundled examples to the live worker and verifies the returned evidence. If either job stays queued, inspect `docker compose logs worker`. If checkpoint files are missing or contain Git LFS pointers, run `git lfs pull` again. The optional command `python -m scripts.prepare_assets --verify` checks both bundled SHA-256 digests.

### Run without Docker

With Python 3.11 or 3.12 and uv, install the bundled checkpoints and launch the API and worker with SQLite.

```bash
uv sync --locked --group ml
uv run --locked --group ml python -m scripts.prepare_assets --local
uv run --locked --group ml python -m lab05.launch --db runtime/demo.sqlite3 --open
```

## Results and limitations

| Test | Result |
|---|---|
| Bottle anomaly detection on 83 MVTec AD images | Image AP **0.998**. At the frozen threshold, **62/63** defects detected and **1/20** normal images flagged. |
| Hardware kit inspection on MVTec LOCO AD | Combined detector found **43/137** logical and **16/82** structural anomalies, with **4/122** false alerts. |
| Bottle exposure correction at 65% brightness | False alerts fell from **20/20 to 1/20**, while detected defects fell from **63/63 to 62/63**. Decisions on the original 83 images were identical. |
| Sharpness screening at 65% brightness | Contrast normalization passed **402/424** frames to the model, up from **0/424**. Both methods requested retakes for all frames under the tested Gaussian blur. |

The kit detector still misses many defects. Exposure and blur were simulated, and the optional exposure correction was calibrated for bottles photographed against a bright background. The sharpness check is opt-in. The original bottle detector stays active by default. See the [bottle baseline](baseline/mvtec-bottle/README.md), [kit experiment](lab02/README.md) and [evaluation and rollout reports](lab04/README.md).

In an exploratory pilot, one participant completed 20 different items per mode. Median review time changed from 2.499 s manually to 2.153 s with suggestions. Missed defects increased from 3/10 to 4/10. The fixed order and different item sets limit what the comparison can establish.

## Architecture and verification

The FastAPI service submits jobs to PostgreSQL. A CPU worker claims each job with a durable lease and runs its pinned model version. The browser polls for the result. The model registry supports promotion and rollback, and Prometheus exposes operational counts and latency. Under SQLite the native launcher shares the same API and worker flow for local development.

| Endpoint | Purpose |
|---|---|
| `GET /healthz` | Liveness without a database call |
| `GET /api/v1/version` | Installed package version |
| `GET /api/v1/health` | Database round trip, version and latency |
| `GET /v1/models` | Model catalogue, active releases and rollout history |
| `GET /metrics` | Request, queue, alert, retake and duration metrics |

```bash
uv sync --locked
uv run --locked pre-commit install
uv run --locked pre-commit run --all-files
uv run --locked pytest --cov --cov-report=term-missing
```

Set `TEST_POSTGRES_DSN` to a disposable PostgreSQL database to include the Postgres integration test. CI verifies the checkpoints and executes real inference for both bundled examples against the built image and PostgreSQL. Validated images for `main` use SHA tags in GHCR. Release tags are checked against the application version.

The demo checkpoints and their provenance are documented in [demo-assets](demo-assets/README.md). The datasets are available from [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) and [MVTec LOCO AD](https://www.mvtec.com/research-teaching/datasets/mvtec-loco-ad).


## New features and security

The application's API and worker now live in `visual_inspection` while the experiment modules stay reproducible. See [New features and verification](docs/NEW_FEATURES.md) for Alembic migrations, protected deployments, tracing/Grafana, MLflow tracking, the calibration experiment and the measured admission benchmark.
