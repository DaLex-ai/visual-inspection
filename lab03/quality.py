"""Optionally require a sharper photo before running defect inference."""

from math import isfinite
import os

from PIL import Image, ImageFilter, ImageStat

from .inputs import read_image

METHOD = "laplacian_variance_v1"
# Divide by eight and center at 128 to keep the signed response in an 8-bit image.
LAPLACIAN = ImageFilter.Kernel((3, 3), (0, 1, 0, 1, -4, 1, 0, 1, 0), scale=8, offset=128)
THRESHOLD_VARIABLES = {
    "bottle": "INSPECTION_MIN_SHARPNESS_BOTTLE",
    "screw_bag": "INSPECTION_MIN_SHARPNESS_SCREW_BAG",
}


def sharpness(image: Image.Image) -> float:
    # Fit the long edge to 256 px and keep the aspect ratio for consistent scoring.
    factor = 256 / max(image.size)
    size = tuple(max(1, round(edge * factor)) for edge in image.size)
    if min(size) < 3:
        return 0.0
    gray = image.convert("L").resize(size, Image.Resampling.BILINEAR)
    response = gray.filter(LAPLACIAN).crop((1, 1, gray.width - 1, gray.height - 1))
    return ImageStat.Stat(response).var[0]


def thresholds_from_environment() -> dict[str, float]:
    thresholds = {}
    for recipe, variable in THRESHOLD_VARIABLES.items():
        raw = os.getenv(variable)
        if raw is None or raw == "":
            continue
        try:
            threshold = float(raw)
        except ValueError as exc:
            raise ValueError(f"{variable} must be a positive finite number.") from exc
        if not isfinite(threshold) or threshold <= 0:
            raise ValueError(f"{variable} must be a positive finite number.")
        thresholds[recipe] = threshold
    return thresholds


class QualityInspector:
    def __init__(self, inspector, thresholds: dict[str, float]):
        self.inspector = inspector
        self.thresholds = thresholds

    def inspect(self, recipe, payload, version):
        threshold = self.thresholds.get(recipe)
        if threshold is None:
            return self.inspector.inspect(recipe, payload, version)

        image = read_image(payload)
        score = sharpness(image)
        quality = {"method": METHOD, "score": score, "threshold": threshold, "passed": score >= threshold}
        if not quality["passed"]:
            return {
                "status": "retake_required",
                "quality": quality,
                "image": {"width": image.width, "height": image.height},
            }
        result = self.inspector.inspect(recipe, payload, version)
        return {**result, "quality": quality}
