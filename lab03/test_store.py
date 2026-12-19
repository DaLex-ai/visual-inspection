"""Regression checks for retries, atomic batches, and concurrent idempotency."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from .config import Settings
from .store import KeyConflict, QueueFull, Store


class StoreTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.store = Store(
            Settings(Path(temporary.name) / "queue.db", capacity=2, lease_seconds=5, max_attempts=2)
        )
        self.store.initialize()
        self.versions = {"bottle": "model-v1"}
        self.clock = 10.0
        timer = patch("lab03.store.time", side_effect=lambda: self.clock)
        timer.start()
        self.addCleanup(timer.stop)

    def submit(self, key="key", images=(b"first",), version="model-v1"):
        return self.store.submit(key, "batch", "bottle", version, images)

    def test_concurrent_retries_share_one_batch(self):
        with ThreadPoolExecutor(max_workers=6) as pool:
            results = list(pool.map(lambda _: self.submit(), range(12)))
        self.assertEqual(len({batch for batch, _, _ in results}), 1)
        self.assertEqual(len({ids[0] for _, ids, _ in results}), 1)
        self.assertEqual(sum(not reused for _, _, reused in results), 1)
        self.assertEqual(self.store.counts(), {"queued": 1})
        _, ids, reused = self.submit(version="model-v2")
        self.assertTrue(reused)
        self.assertEqual(self.store.get_job(ids[0])["model_version"], "model-v1")
        with self.assertRaises(KeyConflict):
            self.submit(images=(b"changed",))

    def test_overflow_is_all_or_nothing_and_can_be_retried(self):
        self.submit()
        with self.assertRaises(QueueFull):
            self.submit("pair", [b"first", b"second"])
        self.assertEqual(self.store.counts(), {"queued": 1})
        self.store.finish(self.store.claim(self.versions), {"ok": True})
        batch, ids, reused = self.submit("pair", [b"first", b"second"])
        self.assertFalse(reused)
        self.assertEqual([row["id"] for row in self.store.get_batch(batch)], ids)

    def test_expired_worker_cannot_commit_over_a_new_attempt(self):
        self.submit()
        original = self.store.claim(self.versions)
        self.clock += 6
        recovered = self.store.claim(self.versions)
        self.assertEqual(recovered.id, original.id)
        self.assertEqual(recovered.attempt, 2)
        self.assertFalse(self.store.renew(original))
        self.assertFalse(self.store.finish(original, {"worker": "old"}))
        self.assertTrue(self.store.finish(recovered, {"worker": "new"}))
        self.assertEqual(self.store.get_job(recovered.id)["result"], {"worker": "new"})

    def test_inference_error_retries_once_and_then_fails(self):
        self.submit()
        job = self.store.claim(self.versions)
        self.store.finish(job, error="inference_error", retryable=True)
        self.assertIsNone(self.store.claim(self.versions))
        self.clock += 2
        replay = self.store.claim(self.versions)
        self.assertEqual(replay.attempt, 2)
        self.store.finish(replay, error="inference_error", retryable=True)
        self.assertEqual(self.store.get_job(job.id)["state"], "failed")

    def test_last_crash_releases_capacity_after_exhaustion(self):
        self.submit()
        self.store.claim(self.versions)
        self.clock += 6
        last = self.store.claim(self.versions)
        self.clock += 6
        self.assertIsNone(self.store.claim(self.versions))
        self.assertEqual(self.store.get_job(last.id)["error"], "attempts_exhausted")
        self.submit("pair", (b"a", b"b"))
        self.assertEqual(self.store.counts(), {"failed": 1, "queued": 2})


if __name__ == "__main__":
    unittest.main()
