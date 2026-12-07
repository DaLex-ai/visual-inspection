"""Optionally require a sharper photo before running defect inference."""

from math import isfinite
import os

from PIL import Image, ImageFilter, ImageStat

from .inputs import read_image

METHOD = "laplacian_variance_v1"
NORMALIZED_METHOD = "contrast_normalized_laplacian_v1"
METHOD_VARIABLE = "INSPECTION_SHARPNESS_METHOD"
# Divide by eight and center at 128 to keep the signed response in an 8-bit image.
LAPLACIAN = ImageFilter.Kernel((3, 3), (0, 1, 0, 1, -4, 1, 0, 1, 0), scale=8, offset=128)
THRESHOLD_VARIABLES = {
    "bottle": "INSPECTION_MIN_SHARPNESS_BOTTLE",
    "screw_bag": "INSPECTION_MIN_SHARPNESS_SCREW_BAG",
}


def _grayscale(image: Image.Image) -> Image.Image:
    # Fit the long edge to 256 px and keep the aspect ratio for consistent scoring.
    factor = 256 / max(image.size)
    size = tuple(max(1, round(edge * factor)) for edge in image.size)
    return image.convert("L").resize(size, Image.Resampling.BILINEAR)


def sharpness_scores(image: Image.Image) -> dict[str, float]:
    gray = _grayscale(image)
    variance = normalized = 0.0
    if min(gray.size) >= 3:
        interior = (1, 1, gray.width - 1, gray.height - 1)
        variance = ImageStat.Stat(gray.filter(LAPLACIAN).crop(interior)).var[0]
        contrast = ImageStat.Stat(gray.crop(interior)).var[0]
        # Recover the squared kernel scale before normalizing by grayscale variance.
        if contrast > 0:
            normalized = 64 * variance / contrast
    return {METHOD: variance, NORMALIZED_METHOD: normalized}


def sharpness(image: Image.Image, method: str = METHOD) -> float:
    return sharpness_scores(image)[method]


def method_from_environment() -> str:
    method = os.getenv(METHOD_VARIABLE) or METHOD
    if method not in (METHOD, NORMALIZED_METHOD):
        raise ValueError(f"{METHOD_VARIABLE} must be {METHOD} or {NORMALIZED_METHOD}.")
    return method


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
    def __init__(self, inspector, thresholds: dict[str, float], method: str = METHOD):
        self.inspector = inspector
        self.thresholds = thresholds
        self.method = method

    def inspect(self, recipe, payload, version):
        threshold = self.thresholds.get(recipe)
        if threshold is None:
            return self.inspector.inspect(recipe, payload, version)

        image = read_image(payload)
        score = sharpness(image, self.method)
        quality = {
            "method": self.method,
            "score": score,
            "threshold": threshold,
            "passed": score >= threshold,
        }
        if not quality["passed"]:
            return {
                "status": "retake_required",
                "quality": quality,
                "image": {"width": image.width, "height": image.height},
            }
        result = self.inspector.inspect(recipe, payload, version)
        return {**result, "quality": quality}
