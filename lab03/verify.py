"""Exercise the HTTP API and CPU worker in separate local processes."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import os
from pathlib import Path
import socket
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic, perf_counter, sleep

import httpx


def wait_for(check, *, seconds=45):
    deadline = monotonic() + seconds
    while monotonic() < deadline:
        result = check()
        if result:
            return result
        sleep(0.10)
    raise TimeoutError("The expected service state did not appear.")


def stop_process(process):
    if process.poll() is None:
        process.kill()
        process.wait(timeout=10)


def run(bottle, kit):
    with TemporaryDirectory() as directory, ExitStack() as cleanup:
        temporary = Path(directory)
        environment = {
            **os.environ,
            "INSPECTION_DB": str(temporary / "jobs.db"),
            "INSPECTION_QUEUE_CAPACITY": "3",
            "INSPECTION_LEASE_SECONDS": "3",
        }
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        log = cleanup.enter_context((temporary / "services.log").open("w+", encoding="utf-8"))

        def spawn(*args):
            process = subprocess.Popen([sys.executable, *args], env=environment, stdout=log, stderr=log)
            cleanup.callback(stop_process, process)
            return process

        client = cleanup.enter_context(
            httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=10, trust_env=False)
        )
        api_args = ("-m", "uvicorn", "lab03.api:app", "--host", "127.0.0.1", "--port", str(port))
        api = spawn(*api_args)

        def api_ready():
            try:
                return client.get("/health").is_success
            except httpx.ConnectError:
                return False

        def send(key, recipe, payloads, batch=False):
            parts = [("images" if batch else "image", ("input.png", data, "image/png")) for data in payloads]
            return client.post(
                "/v1/batches" if batch else "/v1/inspections",
                data={"recipe": recipe},
                files=parts,
                headers={"Idempotency-Key": key},
            )

        def result(job_id, state="succeeded"):
            item = client.get(f"/v1/inspections/{job_id}")
            item.raise_for_status()
            row = item.json()
            return row if row["state"] == state else None

        try:
            wait_for(api_ready)
            bottle_bytes = bottle.read_bytes()
            kit_bytes = kit.read_bytes()
            assert send("invalid", "bottle", [b"broken"]).status_code == 422
            response = send("bottle-1", "bottle", [bottle_bytes])
            assert response.status_code == 202
            single = response.json()
            job = single["job_ids"][0]
            response = send("kit-batch", "screw_bag", [kit_bytes, kit_bytes], batch=True)
            assert response.status_code == 202
            batch = response.json()
            assert send("overflow", "screw_bag", [kit_bytes]).status_code == 429
            replay = send("bottle-1", "bottle", [bottle_bytes])
            assert replay.json() == {**single, "reused": True}
            assert send("bottle-1", "screw_bag", [kit_bytes]).status_code == 409

            dead_worker = spawn(
                "-c",
                "from pathlib import Path; from time import sleep; from lab03.store import Store; "
                "from lab03.config import Settings; from lab03.versions import model_versions; "
                "import sys; s=Store(Settings.from_environment()); c=s.claim(model_versions()); "
                "Path(sys.argv[1]).write_text(c.id); sleep(90)",
                str(temporary / "claimed"),
            )
            wait_for(lambda: (temporary / "claimed").exists())
            assert (temporary / "claimed").read_text() == job
            assert result(job, "running")["attempts"] == 1
            stop_process(dead_worker)

            live_worker = spawn("-m", "lab03.worker")
            report_bottle = wait_for(lambda: result(job))
            assert report_bottle["attempts"] == 2
            assert report_bottle["result"]["local_heatmap"]["width"] == 128
            kit_rows = [wait_for(lambda: result(identifier)) for identifier in batch["job_ids"]]
            api_batch = client.get(f"/v1/batches/{batch['batch_id']}").json()["jobs"]
            assert [row["id"] for row in api_batch] == batch["job_ids"]
            assert all(row["result"]["local_heatmap"]["width"] == 224 for row in kit_rows)
            assert all(row["attempts"] == 1 for row in kit_rows)
            assert live_worker.poll() is None

            started = perf_counter()

            def burst_request(n):
                reply = send(f"burst-{n}", "screw_bag", [kit_bytes])
                assert reply.status_code in (202, 429)
                return reply.json()["job_ids"][0] if reply.status_code == 202 else None

            with ThreadPoolExecutor(max_workers=8) as pool:
                accepted = [item for item in pool.map(burst_request, range(12)) if item]
            burst_rows = [wait_for(lambda: result(identifier)) for identifier in accepted]
            duration = perf_counter() - started
            completed = [report_bottle, *kit_rows, *burst_rows]
            latency = [1000 * (row["finished_at"] - row["submitted_at"]) for row in burst_rows]
            stop_process(api)
            spawn(*api_args)
            wait_for(api_ready)
            assert result(job)["result"] == report_bottle["result"]
            assert send("bottle-1", "bottle", [bottle_bytes]).json() == {**single, "reused": True}
            return {
                "api_restart_preserved_result": True,
                "invalid_image_http_status": 422,
                "idempotency_same_job": True,
                "idempotency_conflict_http_status": 409,
                "queue_full_http_status": 429,
                "queue_capacity": 3,
                "abandoned_job_attempts": report_bottle["attempts"],
                "batch_size": len(kit_rows),
                "burst_requests": 12,
                "burst_accepted": len(burst_rows),
                "burst_rejected": 12 - len(burst_rows),
                "burst_finished_in_seconds": round(duration, 3),
                "burst_median_queue_to_result_ms": round(statistics.median(latency), 2) if latency else None,
                "burst_completed_per_second": round(len(burst_rows) / duration, 2),
                "median_inference_ms": {
                    recipe: round(
                        statistics.median(
                            row["result"]["inference_ms"] for row in completed if row["recipe"] == recipe
                        ),
                        2,
                    )
                    for recipe in ("bottle", "screw_bag")
                },
                "model_versions": {row["recipe"]: row["model_version"] for row in completed},
                "example_outcomes": {
                    recipe: {
                        "status": row["result"]["status"],
                        "reason_status": row["result"]["reason_status"],
                        "reasons": [item["code"] for item in row["result"]["reasons"]],
                    }
                    for recipe, row in (("bottle", report_bottle), ("screw_bag", kit_rows[0]))
                },
                "test_environment": {"platform": sys.platform, "python": sys.version.split()[0]},
            }
        except Exception:
            log.flush()
            log.seek(0)
            print(log.read(), file=sys.stderr)
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    examples = Path(__file__).resolve().with_name("examples")
    parser.add_argument("--bottle", type=Path, default=examples / "bottle.png")
    parser.add_argument("--kit", type=Path, default=examples / "screw_bag.png")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.bottle, args.kit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
