"""Adapters around the pinned experiments. Only the worker imports PyTorch."""
import base64
from io import BytesIO
import sys

import numpy as np
from PIL import Image

from .inputs import read_image
from .versions import BOTTLE, KIT, TAXONOMY


def heatmap(array, display_max):
    scaled = np.clip(array / max(display_max, 1e-8), 0, 1)
    destination = BytesIO()
    Image.fromarray(np.rint(scaled * 255).astype(np.uint8)).save(destination, format="PNG")
    height, width = array.shape
    return {"width": width, "height": height, "display_max": display_max,
            "png_base64": base64.b64encode(destination.getvalue()).decode("ascii")}


class Inspector:
    def __init__(self):
        # Keep the experiment files and their verified hashes intact.
        sys.path.insert(0, str(BOTTLE))
        sys.path.insert(0, str(KIT))
        import run as bottle
        import experiment as kit

        self.bottle = bottle
        self.kit = kit
        self.bottle_state = bottle.load_checkpoint(BOTTLE / "results", "cpu")
        self.kit_state = kit.load_models(KIT / "results", "cpu")
        self.allowed = {entry["defect_name"] for entry in kit.read(TAXONOMY)}

    def tensor(self, image, size):
        torch = self.bottle_state[0]
        resized = np.asarray(image.resize(size, Image.Resampling.BILINEAR))
        return torch.from_numpy(resized.transpose(2, 0, 1)[None].astype(np.float32) / 255)

    def inspect_bottle(self, image):
        _, config, device, _, patch, statistics = self.bottle_state
        side = self.bottle.SIDE
        maps = self.bottle.predict_maps(self.tensor(image, (side, side)), patch, device, statistics)
        key = "patch_statistics"
        score = float(self.bottle.image_scores(maps)[0])
        threshold = config["thresholds"][key]
        alert = score > threshold
        return {"status": "needs_review" if alert else "pass",
                "reason_status": "undetermined" if alert else "not_applicable",
                "scores": {"local": score}, "thresholds": {"local": threshold},
                "alarms": {"local": alert}, "reasons": [],
                "counts": {}, "parts": {}, "coordinates": None,
                "local_heatmap": heatmap(maps[0], config["heatmap_limits"][key])}

    def inspect_kit(self, image):
        config, detector, patch, statistics = self.kit_state
        kit = self.kit
        maps = kit.get_maps(patch, self.tensor(image, kit.LOCAL_SIZE), statistics, "cpu")
        probabilities = kit.predict(detector, self.tensor(image, (kit.WIDTH, kit.HEIGHT)), "cpu")
        result, = kit.summarize_predictions(probabilities, maps, config, self.allowed)
        return {**result, "thresholds": config["alarm_thresholds"],
                "local_heatmap": heatmap(maps[0], config["heatmap_max"])}

    def inspect(self, recipe, payload):
        image = read_image(payload)
        result = self.inspect_bottle(image) if recipe == "bottle" else self.inspect_kit(image)
        return {**result, "image": {"width": image.width, "height": image.height}}
