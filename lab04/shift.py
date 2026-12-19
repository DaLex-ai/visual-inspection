"""Measure score drift and quality on the published test sets with frozen thresholds."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
from scipy.stats import ks_2samp
from sklearn.metrics import average_precision_score, roc_auc_score

from lab03.inference import Inspector
from lab03.versions import BOTTLE
from lab04.releases import worker_versions

CONDITIONS = ("original", "dark_0_65", "blur_1_2pct")


def change(image, condition):
    if condition == "dark_0_65":
        return ImageEnhance.Brightness(image).enhance(0.65)
    if condition == "blur_1_2pct":
        return image.filter(ImageFilter.GaussianBlur(radius=0.012 * min(image.size)))
    return image


def score(core, recipe, images):
    torch = core.bottle_state[0]

    def tensors(size):
        return torch.cat([core.tensor(image, size) for image in images])

    if recipe == "bottle":
        bottle = core.bottle
        _, config, device, _, patch, stats = core.bottle_state
        maps = bottle.predict_maps(tensors((bottle.SIDE, bottle.SIDE)), patch, device, stats)
        return bottle.image_scores(maps), config["thresholds"]["patch_statistics"]

    kit = core.kit
    config, detector, patch, stats = core.kit_state
    maps = kit.get_maps(patch, tensors(kit.LOCAL_SIZE), stats, "cpu")
    probabilities = kit.predict(detector, tensors((kit.WIDTH, kit.HEIGHT)), "cpu")
    rows = kit.summarize_predictions(probabilities, maps, config, core.allowed)
    return [row["scores"]["combined"] for row in rows], config["alarm_thresholds"]["combined"]


def evaluate_data(core, recipe, root):
    records = (
        core.bottle.read_records(BOTTLE / "results", "test")
        if recipe == "bottle"
        else core.kit.manifest("test")
    )
    truth = np.array([Path(record["path"]).parts[1] != "good" for record in records])
    scores = defaultdict(list)
    thresholds = {}
    for first in range(0, len(records), 16):
        photos = []
        for record in records[first : first + 16]:
            path = root / record["path"]
            with Image.open(path) as image:
                photos.append(image.convert("RGB"))
        for condition in CONDITIONS:
            values, threshold = score(core, recipe, [change(image, condition) for image in photos])
            scores[condition].extend(values)
            thresholds[condition] = threshold

    baseline = np.asarray(scores["original"])
    output = {}
    for condition in CONDITIONS:
        values = np.asarray(scores[condition])
        alerts = values > thresholds[condition]
        output[condition] = {
            "n": len(values),
            "threshold": thresholds[condition],
            "median_score": float(np.median(values)),
            "alarm_rate": float(alerts.mean()),
            "score_ks_vs_original": float(ks_2samp(baseline, values).statistic),
            "image_ap": float(average_precision_score(truth, values)),
            "image_auroc": float(roc_auc_score(truth, values)),
            "false_alarms": int((alerts & ~truth).sum()),
            "normal_count": int((~truth).sum()),
            "detected": int((alerts & truth).sum()),
            "anomaly_count": int(truth.sum()),
        }
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bottle", type=Path, required=True, help="Path to the bottle category directory")
    parser.add_argument("--kit", type=Path, required=True, help="Path to the screw_bag category directory")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    core = Inspector()
    results = {}
    for recipe, root in (("bottle", args.bottle), ("screw_bag", args.kit)):
        results[recipe] = evaluate_data(core, recipe, root)
        print(recipe, json.dumps(results[recipe]), flush=True)
    report = {
        "dataset_scope": "Previously evaluated official tests; paired retrospective stress test.",
        "conditions": {
            "original": "unchanged",
            "dark_0_65": "brightness multiplied by 0.65",
            "blur_1_2pct": "Gaussian radius 1.2% of the shorter image edge",
        },
        "score_unit": "model score, not a probability",
        "versions": worker_versions(),
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
