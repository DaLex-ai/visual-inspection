"""Inspection submission use case, independent of HTTP routes."""

import asyncio

from pydantic import BaseModel

from lab03.inputs import InvalidImage, read_image
from .config import MAX_BATCH, MAX_IMAGE_BYTES
from .tracing import span, traceparent


class InvalidSubmission(ValueError):
    pass


class UploadTooLarge(ValueError):
    pass


class Submission(BaseModel):
    batch_id: str
    job_ids: list[str]
    reused: bool


class InspectionService:
    def __init__(self, store):
        self.store = store

    async def enqueue(self, mode, recipe, key, uploads, owner, product_id=None):
        if not 1 <= len(uploads) <= MAX_BATCH:
            raise InvalidSubmission(f"Submit between 1 and {MAX_BATCH} valid images.")
        images = []
        with span("inspection.validate_images", recipe=recipe):
            for upload in uploads:
                payload = await upload.read(MAX_IMAGE_BYTES + 1)
                if len(payload) > MAX_IMAGE_BYTES:
                    raise UploadTooLarge("An image exceeds 5 MiB.")
                try:
                    await asyncio.to_thread(read_image, payload)
                except InvalidImage as exc:
                    raise InvalidSubmission(str(exc)) from exc
                images.append(payload)
        with span("inspection.enqueue", recipe=recipe):
            batch, jobs, reused = await self.store.submit(
                key, mode, recipe, None, images, owner=owner, traceparent=traceparent(), product_id=product_id
            )
        return Submission(batch_id=batch, job_ids=jobs, reused=reused)
