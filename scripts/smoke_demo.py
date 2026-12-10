"""Submit the bundled examples to a running API and read real worker results."""

import argparse
import json
from time import monotonic, sleep
from urllib.request import Request, urlopen
from uuid import uuid4

from lab03.config import PROJECT, RECIPES


def request(base_url, path, *, data=None, headers=None):
    call = Request(f"{base_url.rstrip('/')}{path}", data=data, headers=headers or {})
    with urlopen(call, timeout=10) as response:
        return json.load(response)


def submit(base_url, recipe):
    fixture = PROJECT / "lab03" / "examples" / f"{recipe}.png"
    boundary = uuid4().hex
    data = (
        (
            f'--{boundary}\r\nContent-Disposition: form-data; name="recipe"\r\n\r\n{recipe}\r\n'
            f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="{fixture.name}"\r\n'
            "Content-Type: image/png\r\n\r\n"
        ).encode()
        + fixture.read_bytes()
        + f"\r\n--{boundary}--\r\n".encode()
    )
    return request(
        base_url,
        "/v1/inspections",
        data=data,
        headers={
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "Idempotency-Key": uuid4().hex,
        },
    )["job_ids"][0]


def wait_for_result(base_url, job_id, timeout):
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        job = request(base_url, f"/v1/inspections/{job_id}")
        if job["state"] == "failed":
            raise RuntimeError(f"Job {job_id} failed: {job.get('error')}")
        if job["state"] == "succeeded":
            return job
        sleep(0.5)
    raise TimeoutError(f"Job {job_id} did not finish in {timeout}s.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()
    jobs = {recipe: submit(args.url, recipe) for recipe in RECIPES}
    for recipe, job_id in jobs.items():
        job = wait_for_result(args.url, job_id, args.timeout)
        result = job["result"]
        if not result.get("local_heatmap") or (recipe == "screw_bag" and not result.get("counts")):
            raise RuntimeError(f"Missing evidence for {recipe}: {job_id}")
        print(f"{recipe}: {result['status']} ({job['model_version']})")


if __name__ == "__main__":
    main()
