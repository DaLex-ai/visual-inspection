"""Serve the optional bottle release while preserving the previous release paths."""

import json

from lab03.inputs import read_image
from lab04.exposure import METHOD, PROFILE_PATH, ExposureProfile, correct_exposure


class ExposureReleaseInspector:
    def __init__(self, base_inspector):
        self.base = base_inspector
        self.profile = ExposureProfile(**json.loads(PROFILE_PATH.read_text(encoding="utf-8")))

    def inspect(self, recipe, payload, version):
        release = self.base.releases[version]
        if release.method != METHOD:
            return self.base.inspect(recipe, payload, version)
        if recipe != release.recipe:
            raise ValueError(f"Version {version} does not match {recipe}.")
        image = read_image(payload)
        corrected, exposure = correct_exposure(image, self.profile)
        return {
            **self.base.core.inspect_bottle(corrected),
            "image": {"width": image.width, "height": image.height},
            "model_method": METHOD,
            "exposure": exposure,
        }
