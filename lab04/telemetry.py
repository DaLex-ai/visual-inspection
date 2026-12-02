"""Prometheus exposition for a single API process and durable job statistics."""

from collections import Counter
from contextlib import closing
import json
from threading import Lock

BUCKETS = (0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60)


def metric(name, value, **labels):
    encoded = ",".join(f"{k}={json.dumps(str(v))}" for k, v in labels.items())
    return f"{name}{{{encoded}}} {value}" if labels else f"{name} {value}"


class Telemetry:
    def __init__(self, store):
        self.store = store
        self.requests = Counter()
        self.lock = Lock()

    def observe(self, route, status):
        with self.lock:
            self.requests[route, status] += 1

    def render(self):
        bins = ", ".join(
            "sum(CASE WHEN jobs.finished_at - batches.created_at <= ? THEN 1 ELSE 0 END)" for _ in BUCKETS
        )
        with closing(self.store.connect()) as db:
            db.execute("BEGIN")
            states = db.execute("SELECT state, count(*) AS count FROM jobs GROUP BY state").fetchall()
            terminal = db.execute(
                """SELECT recipe, model_version, state, count(*) AS count,
                          sum(json_extract(result, '$.status') = 'needs_review') AS alerts,
                          sum(json_extract(result, '$.status') = 'retake_required') AS retakes
                   FROM jobs WHERE state IN ('succeeded', 'failed')
                   GROUP BY recipe, model_version, state"""
            ).fetchall()
            delays = db.execute(
                f"""SELECT jobs.recipe, jobs.model_version, count(*),
                           sum(jobs.finished_at - batches.created_at), {bins}
                    FROM jobs JOIN batches ON batches.id=jobs.batch_id
                    WHERE state='succeeded' GROUP BY jobs.recipe,jobs.model_version""",
                BUCKETS,
            ).fetchall()

        return self.format_metrics(states, terminal, delays)

    def format_metrics(self, states, terminal, delays):
        totals = ["# TYPE inspection_http_requests_total counter"]
        with self.lock:
            request_counts = list(self.requests.items())
        for (route, status), value in sorted(request_counts):
            totals.append(metric("inspection_http_requests_total", value, route=route, status=status))

        totals.extend(["# TYPE inspection_jobs gauge", "# TYPE inspection_queue_capacity gauge"])
        statuses = {row["state"]: row["count"] for row in states}
        for state in ("queued", "running", "succeeded", "failed"):
            totals.append(metric("inspection_jobs", statuses.get(state, 0), state=state))
        totals.append(metric("inspection_queue_capacity", self.store.settings.capacity))
        totals.append("# TYPE inspection_terminal_jobs_total counter")
        for row in terminal:
            totals.append(
                metric(
                    "inspection_terminal_jobs_total",
                    row["count"],
                    recipe=row["recipe"],
                    version=row["model_version"],
                    state=row["state"],
                )
            )
        totals.append("# TYPE inspection_anomaly_alerts_total counter")
        for row in terminal:
            if row["state"] == "succeeded":
                totals.append(
                    metric(
                        "inspection_anomaly_alerts_total",
                        row["alerts"] or 0,
                        recipe=row["recipe"],
                        version=row["model_version"],
                    )
                )
        totals.append("# TYPE inspection_image_retakes_total counter")
        for row in terminal:
            if row["state"] == "succeeded":
                totals.append(
                    metric(
                        "inspection_image_retakes_total",
                        row["retakes"] or 0,
                        recipe=row["recipe"],
                        version=row["model_version"],
                    )
                )
        base = "inspection_end_to_end_seconds"
        totals.append(f"# TYPE {base} histogram")
        for recipe, version, count, total, *bucket_counts in delays:
            labels = {"recipe": recipe, "version": version}
            for threshold, value in zip((*BUCKETS, "+Inf"), (*bucket_counts, count)):
                totals.append(metric(f"{base}_bucket", value, **labels, le=threshold))
            totals.append(metric(f"{base}_sum", total, **labels))
            totals.append(metric(f"{base}_count", count, **labels))
        return "\n".join(totals) + "\n"
