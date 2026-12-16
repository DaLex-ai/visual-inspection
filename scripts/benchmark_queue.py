"""Compare API admission under identical synthetic load without a running worker."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from pathlib import Path
from statistics import median, quantiles
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from fastapi.testclient import TestClient
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.source.resolve()))
    from lab03.api import create_app
    from lab03.config import Settings

    buffer = BytesIO()
    Image.new("RGB", (128, 128), "white").save(buffer, "PNG")
    payload = buffer.getvalue()
    runs = []
    for _ in range(3):
        with TemporaryDirectory() as temporary:
            with TestClient(create_app(Settings(Path(temporary) / "bench.db", capacity=16))) as client:

                def request(index):
                    start = perf_counter()
                    response = client.post(
                        "/v1/inspections",
                        data={"recipe": "bottle"},
                        files={"image": ("a.png", payload, "image/png")},
                        headers={"Idempotency-Key": str(index)},
                    )
                    return response.status_code, (perf_counter() - start) * 1000

                start = perf_counter()
                with ThreadPoolExecutor(max_workers=8) as pool:
                    results = list(pool.map(request, range(100)))
                elapsed = perf_counter() - start
        status = dict(Counter(code for code, _ in results))
        latencies = [duration for _, duration in results]
        runs.append(
            {"status": status, "p95_ms": quantiles(latencies, n=20)[18], "requests_per_second": 100 / elapsed}
        )
        assert status.get(202) == 16 and status.get(429) == 84, status
    report = {
        "requests_per_run": 100,
        "concurrency": 8,
        "queue_capacity": 16,
        "runs": runs,
        "median_p95_ms": median(r["p95_ms"] for r in runs),
        "median_requests_per_second": median(r["requests_per_second"] for r in runs),
    }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
