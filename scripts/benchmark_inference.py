"""Measure real HTTP submissions through a live API and actual workers."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from math import ceil
from pathlib import Path
from statistics import median
from time import monotonic
from urllib.error import HTTPError

from scripts.smoke_demo import submit, wait_for_result


def quantile(values, q):
    values = sorted(values)
    return values[min(ceil(len(values) * q) - 1, len(values) - 1)] if values else None


def benchmark(url, count, concurrency, timeout):
    def one(index):
        recipe = "bottle" if index % 2 == 0 else "screw_bag"
        started = monotonic()
        try:
            job = submit(url, recipe)
        except HTTPError as exc:
            try:
                detail = json.loads(exc.read()).get("detail", "")
            except (ValueError, AttributeError):
                detail = ""
            return {
                "status": "rejected" if exc.code == 429 else "failed",
                "http_status": exc.code,
                "detail": detail,
                "recipe": recipe,
            }
        except Exception as exc:
            return {"status": "error", "error": type(exc).__name__, "recipe": recipe}
        admitted = monotonic()
        try:
            row = wait_for_result(url, job, timeout)
            return {
                "status": "succeeded",
                "recipe": recipe,
                "admission_ms": (admitted - started) * 1000,
                "end_to_end_ms": (monotonic() - started) * 1000,
                "queue_ms": (row["first_started_at"] - row["submitted_at"]) * 1000,
                "worker_ms": row["result"].get("inference_ms"),
                "version": row["model_version"],
            }
        except Exception as exc:
            return {"status": "failed", "error": type(exc).__name__, "recipe": recipe}

    start = monotonic()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        rows = list(pool.map(one, range(count)))
    seconds = monotonic() - start
    successes = [r for r in rows if r["status"] == "succeeded"]
    stats = {}
    for key in ("admission_ms", "end_to_end_ms", "queue_ms", "worker_ms"):
        values = [r[key] for r in successes if r[key] is not None]
        stats[key] = {"median": median(values) if values else None, "p95": quantile(values, 0.95)}
    return {
        "requests": count,
        "concurrency": concurrency,
        "seconds": seconds,
        "succeeded": len(successes),
        "rejected": sum(r["status"] == "rejected" for r in rows),
        "failed": count - len(successes) - sum(r["status"] == "rejected" for r in rows),
        "throughput_per_second": len(successes) / seconds,
        "latency": stats,
        "samples": rows,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--requests", type=int, default=32)
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument(
        "--workers", type=int, required=True, help="Number of running workers, recorded as metadata"
    )
    p.add_argument("--timeout", type=int, default=180)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if min(args.requests, args.concurrency, args.workers, args.timeout) < 1:
        p.error("Positive values required.")
    report = benchmark(args.url, args.requests, args.concurrency, args.timeout)
    report["workers"] = args.workers
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "samples"}, indent=2))
    if report["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
