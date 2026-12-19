"""Exposure correction for bottle photos captured against a bright background."""

from dataclasses import dataclass
from math import ceil
from pathlib import Path

from PIL import Image, ImageOps

METHOD = "patch_statistics_exposure"
PROFILE_PATH = Path(__file__).with_name("results") / "bottle_exposure_profile.json"


@dataclass(frozen=True)
class ExposureProfile:
    target_luma: float
    trigger_below: float
    max_gain: float


def highlight_luma(image: Image.Image) -> int:
    rank = ceil(0.90 * image.width * image.height)
    for value, count in enumerate(ImageOps.grayscale(image).histogram()):
        rank -= count
        if rank <= 0:
            return value
    raise ValueError("An exposure estimate requires a nonempty image.")


def correct_exposure(image: Image.Image, profile: ExposureProfile) -> tuple[Image.Image, dict]:
    luma = highlight_luma(image)
    gain = profile.target_luma / luma if 0 < luma < profile.trigger_below else 1.0
    if gain <= 1 or gain > profile.max_gain:
        return image, {"highlight_luma": luma, "gain": 1.0}
    lookup = [min(255, round(value * gain)) for value in range(256)]
    return image.point(lookup * 3), {"highlight_luma": luma, "gain": gain}
