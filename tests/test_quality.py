"""Exercise the image quality gate without model weights."""

import asyncio
from io import BytesIO
from unittest.mock import Mock

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFilter
import pytest

from lab03.api import create_app
from lab03.config import Settings
from lab03.quality import (
    METHOD,
    THRESHOLD_VARIABLES,
    QualityInspector,
    sharpness,
    thresholds_from_environment,
)
from lab03.worker import work_one
from lab04.releases import worker_versions
from visual_inspection.backend import make_backend


@pytest.fixture
def photos():
    clear = Image.new("RGB", (256, 256))
    draw = ImageDraw.Draw(clear)
    for x in range(0, 256, 16):
        for y in range(0, 256, 16):
            if (x + y) % 32:
                draw.rectangle((x, y, x + 15, y + 15), fill="white")
    return clear, clear.filter(ImageFilter.GaussianBlur(4))


def png(image):
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def test_sharpness_orders_clear_and_blurred(photos):
    clear, blurred = photos
    assert sharpness(clear) > sharpness(blurred) > sharpness(Image.new("RGB", (256, 256))) == 0
    assert sharpness(Image.new("RGB", (1024, 1))) == 0


@pytest.mark.parametrize("invalid", ["invalid", "0", "-1", "inf", "nan"])
def test_threshold_rejects_invalid_configuration(monkeypatch, invalid):
    key = THRESHOLD_VARIABLES["bottle"]
    monkeypatch.setenv(key, invalid)
    with pytest.raises(ValueError, match=key):
        thresholds_from_environment()


def test_threshold_is_opt_in_per_recipe(monkeypatch, photos):
    monkeypatch.delenv(THRESHOLD_VARIABLES["bottle"], raising=False)
    threshold = sharpness(photos[0])
    monkeypatch.setenv(THRESHOLD_VARIABLES["screw_bag"], str(threshold))
    model = Mock()
    model.inspect.return_value = {"status": "needs_review"}
    thresholds = thresholds_from_environment()
    assert thresholds == {"screw_bag": threshold}
    inspector = QualityInspector(model, thresholds)
    assert inspector.inspect("bottle", b"unread", "v1") == {"status": "needs_review"}
    clear = png(photos[0])
    result = inspector.inspect("screw_bag", clear, "v2")
    assert result["status"] == "needs_review"
    assert result["quality"] == {"method": METHOD, "score": threshold, "threshold": threshold, "passed": True}
    model.inspect.assert_called_with("screw_bag", clear, "v2")


def test_mixed_batch_persists_retakes_without_inference_or_anomaly_alerts(tmp_path, photos):
    clear, blurred = photos
    threshold = (sharpness(clear) + sharpness(blurred)) / 2
    settings = Settings(tmp_path / "jobs.db")
    versions = worker_versions()
    model = Mock()
    model.inspect.return_value = {"status": "pass", "scores": {"local": 0.1}}
    inspector = QualityInspector(model, {"bottle": threshold})
    files = [
        ("images", ("blur.png", png(blurred), "image/png")),
        ("images", ("ok.png", png(clear), "image/png")),
    ]

    async def process_batch():
        store = make_backend(settings)
        await store.open()
        try:
            assert await work_one(store, inspector, versions)
            assert await work_one(store, inspector, versions)
            assert not await work_one(store, inspector, versions)
        finally:
            await store.close()

    with TestClient(create_app(settings)) as client:
        created = client.post(
            "/v1/batches", data={"recipe": "bottle"}, files=files, headers={"Idempotency-Key": "mix"}
        )
        assert created.status_code == 202
        batch_id = created.json()["batch_id"]
        asyncio.run(process_batch())
        retake, accepted = client.get(f"/v1/batches/{batch_id}").json()["jobs"]
        assert retake["state"] == accepted["state"] == "succeeded"
        retake_result = retake["result"]
        assert retake_result == {
            "status": "retake_required",
            "image": {"width": 256, "height": 256},
            "quality": {
                "method": METHOD,
                "score": sharpness(blurred),
                "threshold": threshold,
                "passed": False,
            },
        }
        assert accepted["result"]["status"] == "pass"
        assert accepted["result"]["quality"]["passed"] is True
        assert accepted["result"]["inference_ms"] >= 0
        model.inspect.assert_called_once_with("bottle", png(clear), versions["patch_statistics"])
        metrics = client.get("/metrics").text
        labels = f'recipe="bottle",version="{versions["patch_statistics"]}"'
        assert f"inspection_image_retakes_total{{{labels}}} 1" in metrics
        assert f"inspection_anomaly_alerts_total{{{labels}}} 0" in metrics
