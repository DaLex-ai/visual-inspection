"""Verify model selection, rollback and metric exposition with real CPU inference."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient

from lab03.api import create_app
from lab03.config import Settings
from lab04.releases import catalog


def run():
    with TemporaryDirectory() as directory:
        db = Path(directory) / "verify.db"
        configuration = {"INSPECTION_DB": str(db), "INSPECTION_QUEUE_CAPACITY": "3"}
        settings = Settings(db, capacity=3)
        releases = [release for release in catalog() if release.recipe == "bottle"]
        original = next(release.version for release in releases if release.method == "patch_statistics")
        candidate = next(release.version for release in releases if release.method == "autoencoder")
        photo = Path(__file__).resolve().parents[1] / "lab03/examples/bottle.png"
        source = photo.read_bytes()

        def command(*args):
            completed = subprocess.run(
                [sys.executable, *args],
                env={**os.environ, **configuration},
                check=True,
                capture_output=True,
                text=True,
                timeout=100,
            )
            return completed.stdout

        with TestClient(create_app(settings)) as client:

            def submit(key):
                return client.post(
                    "/v1/inspections",
                    data={"recipe": "bottle"},
                    files={"image": ("bottle.png", source, "image/png")},
                    headers={"Idempotency-Key": key},
                )

            def get(job):
                response = client.get(f"/v1/inspections/{job}")
                response.raise_for_status()
                return response.json()

            before = submit("before").json()["job_ids"][0]
            assert get(before)["model_version"] == original
            command("-m", "lab04.registry", "promote", "bottle", candidate)
            during = submit("during").json()["job_ids"][0]
            assert get(during)["model_version"] == candidate
            command("-m", "lab04.registry", "rollback", "bottle")
            after = submit("after").json()["job_ids"][0]
            assert get(after)["model_version"] == original
            assert submit("during").json()["job_ids"] == [during]
            assert submit("capacity-check").status_code == 429
            registry = client.get("/v1/models").json()
            assert registry["active"]["bottle"] == original
            assert [event["action"] for event in registry["history"]] == ["promote", "rollback"]

            command("-m", "lab03.worker", "--drain")
            rows = [get(job) for job in (before, during, after)]
            assert all(row["state"] == "succeeded" and row["attempts"] == 1 for row in rows)
            methods = [row["result"]["model_method"] for row in rows]
            assert methods == ["patch_statistics", "autoencoder", "patch_statistics"]
            scores = [row["result"]["scores"]["local"] for row in rows]
            assert scores[0] == scores[2] and scores[1] != scores[0]
            metrics = client.get("/metrics")
            assert "version=0.0.4" in metrics.headers["content-type"]
            assert 'inspection_http_requests_total{route="/v1/inspections",status="429"} 1' in metrics.text
            assert (
                f'inspection_terminal_jobs_total{{recipe="bottle",version="{candidate}",state="succeeded"}} 1'
                in metrics.text
            )
            assert (
                f'inspection_end_to_end_seconds_bucket{{recipe="bottle",version="{original}",le="+Inf"}} 2'
                in metrics.text
            )

        # A new API process must see the registry and durable counts even though its HTTP counter starts fresh.
        with TestClient(create_app(settings)) as fresh:
            assert fresh.get("/v1/models").json() == registry
            assert "inspection_end_to_end_seconds_count" in fresh.get("/metrics").text

        return {
            "ordered_model_methods": methods,
            "ordered_model_versions": [row["model_version"] for row in rows],
            "ordered_model_scores": scores,
            "registry_history": registry["history"],
            "prometheus_sample": metrics.text.splitlines(),
            "persistent_history": True,
            "persistent_job_metrics": True,
            "idempotent_replay_after_rollback": True,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps({name: value for name, value in report.items() if name != "prometheus_sample"}, indent=2)
    )


if __name__ == "__main__":
    main()
