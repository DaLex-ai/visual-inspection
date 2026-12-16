"""CPU inference worker with asynchronous leases and storage."""

import argparse
import asyncio
from contextlib import suppress
import logging
from pathlib import Path
from time import perf_counter

from .config import Settings
from lab03.quality import QualityInspector, method_from_environment, thresholds_from_environment
from lab03.versions import validate_weights
from .tracing import configure_tracing, span, parent_context
from .model import InspectionModel
from lab04.releases import catalog, worker_versions
from visual_inspection.backend import DATABASE_ERRORS, make_backend
from visual_inspection.logging import configure

LOGGER = logging.getLogger("inspection.worker")


async def work_one(store, inspector: InspectionModel, versions):
    claim = await store.claim(versions)
    if claim is None:
        return False

    async def heartbeat():
        try:
            while True:
                await asyncio.sleep(store.settings.lease_seconds / 3)
                if not await store.renew(claim):
                    return
        except DATABASE_ERRORS as exc:
            LOGGER.warning("lease renewal failed job=%s error=%s", claim.id, type(exc).__name__)

    renewer = asyncio.create_task(heartbeat())
    started = perf_counter()
    try:
        try:
            with span(
                "inspection.inference",
                context=parent_context(claim.traceparent),
                recipe=claim.recipe,
                model_version=claim.version,
            ):
                result = await asyncio.to_thread(
                    inspector.inspect, claim.recipe, claim.payload, claim.version
                )
            if result.get("status") != "retake_required":
                result["inference_ms"] = round((perf_counter() - started) * 1000, 2)
        except Exception:
            LOGGER.exception("inference failed job=%s attempt=%s", claim.id, claim.attempt)
            stored = await store.finish(claim, error="inference_error", retryable=True)
        else:
            stored = await store.finish(claim, result)
    finally:
        renewer.cancel()
        with suppress(asyncio.CancelledError):
            await renewer

    LOGGER.info(
        "job=%s recipe=%s attempt=%s persisted=%s elapsed_ms=%.2f",
        claim.id,
        claim.recipe,
        claim.attempt,
        stored,
        (perf_counter() - started) * 1000,
    )
    return True


async def run(args):
    from lab04.exposure_serving import ExposureReleaseInspector
    from lab04.serving import ReleaseInspector

    thresholds = thresholds_from_environment()
    method = method_from_environment()
    validate_weights()
    store = make_backend(Settings.from_environment())
    await store.open()
    try:
        await store.probe()
        release_inspector = await asyncio.to_thread(ReleaseInspector, catalog())
        inspector = QualityInspector(ExposureReleaseInspector(release_inspector), thresholds, method)
        versions = worker_versions()
        LOGGER.info("worker ready")
        if args.ready_file is not None:
            args.ready_file.touch()
        while True:
            try:
                if await work_one(store, inspector, versions):
                    continue
                if args.drain:
                    return
            except DATABASE_ERRORS as exc:
                if args.drain:
                    raise
                LOGGER.warning("queue unavailable (%s)", type(exc).__name__)
                await asyncio.sleep(1)
            await asyncio.sleep(0.15)
    finally:
        await store.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drain", action="store_true")
    parser.add_argument("--ready-file", type=Path, help=argparse.SUPPRESS)
    configure()
    configure_tracing("inspection-worker")
    try:
        asyncio.run(run(parser.parse_args()))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
