"""Run the pinned version of each requested model."""
from lab03.inference import Inspector, heatmap
from lab03.inputs import read_image


class ReleaseInspector:
    def __init__(self, releases):
        self.core = Inspector()
        self.releases = {release.version: release for release in releases}

    def inspect(self, recipe, payload, version):
        release = self.releases[version]
        if release.recipe != recipe:
            raise ValueError(f"Version {version} does not match {recipe}.")
        if release.method != "autoencoder":
            result = self.core.inspect(recipe, payload)
        else:
            image = read_image(payload)
            result = self.inspect_autoencoder(image)
            result["image"] = {"width": image.width, "height": image.height}
        return {**result, "model_method": release.method}

    def inspect_autoencoder(self, image):
        bottle = self.core.bottle
        _, config, device, autoencoder, _, _ = self.core.bottle_state
        tensor = self.core.tensor(image, (bottle.SIDE, bottle.SIDE))
        maps = bottle.predict_maps(tensor, autoencoder, device)
        score = float(bottle.image_scores(maps)[0])
        threshold = config["thresholds"]["autoencoder"]
        alert = score > threshold
        return {"status": "needs_review" if alert else "pass",
                "reason_status": "undetermined" if alert else "not_applicable",
                "scores": {"local": score}, "thresholds": {"local": threshold},
                "alarms": {"local": alert}, "reasons": [], "counts": {}, "parts": {},
                "coordinates": None,
                "local_heatmap": heatmap(maps[0], config["heatmap_limits"]["autoencoder"])}
