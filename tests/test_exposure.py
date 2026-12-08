"""Regression checks for the optional exposure-corrected release."""

from io import BytesIO
from unittest.mock import Mock

from PIL import Image, ImageEnhance
import pytest

from lab03.versions import model_versions
from lab04.exposure import METHOD, ExposureProfile, correct_exposure, highlight_luma
from lab04.exposure_serving import ExposureReleaseInspector
from lab04.releases import catalog


def test_exposure_restores_synthetic_white_background():
    profile = ExposureProfile(255, 210, 1.6)
    original = Image.new("RGB", (16, 16), "white")
    original.paste((50, 100, 150), (4, 4, 12, 12))
    dark = ImageEnhance.Brightness(original).enhance(0.65)
    corrected, exposure = correct_exposure(dark, profile)
    assert exposure == {"highlight_luma": 165, "gain": pytest.approx(255 / 165)}
    assert highlight_luma(corrected) == highlight_luma(original)
    assert corrected.getpixel((8, 8)) == pytest.approx(original.getpixel((8, 8)), abs=1)
    assert highlight_luma(dark) == 165


@pytest.mark.parametrize("luma", [0, 100, 159, 210, 255])
def test_exposure_does_not_change_frames_outside_profile(luma):
    profile = ExposureProfile(255, 210, 1.6)
    image = Image.new("RGB", (16, 16), (luma, luma, luma))
    corrected, exposure = correct_exposure(image, profile)
    assert corrected is image
    assert exposure == {"highlight_luma": luma, "gain": 1.0}


def test_exposure_routes_only_the_candidate_release():
    releases = catalog()
    original = next(release for release in releases if release.method == "patch_statistics")
    candidate = next(release for release in releases if release.method == METHOD)
    assert original.version == model_versions()["bottle"]
    assert candidate.version.startswith("bottle-exposure-")
    assert candidate.recipe == "bottle"

    base = Mock()
    base.releases = {release.version: release for release in releases}
    base.core.inspect_bottle.return_value = {"status": "pass"}
    inspector = ExposureReleaseInspector(base)
    output = BytesIO()
    Image.new("RGB", (16, 16), (165, 165, 165)).save(output, format="PNG")
    payload = output.getvalue()

    assert inspector.inspect("bottle", payload, original.version) is base.inspect.return_value
    base.inspect.assert_called_once_with("bottle", payload, original.version)
    base.core.inspect_bottle.assert_not_called()
    with pytest.raises(ValueError, match="does not match"):
        inspector.inspect("screw_bag", payload, candidate.version)

    result = inspector.inspect("bottle", payload, candidate.version)
    base.core.inspect_bottle.assert_called_once()
    corrected = base.core.inspect_bottle.call_args.args[0]
    assert highlight_luma(corrected) == 255
    assert result == {
        "status": "pass",
        "image": {"width": 16, "height": 16},
        "model_method": METHOD,
        "exposure": {"highlight_luma": 165, "gain": pytest.approx(255 / 165)},
    }
