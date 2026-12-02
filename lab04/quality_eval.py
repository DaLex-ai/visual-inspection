"""Calibrate photo quality on validation and measure abstention on the frozen tests."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from PIL import Image, ImageOps

from lab03.config import PROJECT
from lab03.inference import Inspector
from lab03.quality import METHOD, sharpness
from lab03.versions import BOTTLE, validate_weights
from lab04.releases import worker_versions
from lab04.shift import CONDITIONS, change, score

CALIBRATION_FRACTION = 0.05


def read_record(recipe, root, record):
    path = root / record["path"]
    with Image.open(path) as source:
        image = source.convert("RGB")
        prefix = f"{image.size}:RGB:".encode() if recipe == "bottle" else b""
        if sha256(prefix + image.tobytes()).hexdigest() != record["pixel_sha256"]:
            raise ValueError(f"Image differs from the audited manifest: {path}")
        return ImageOps.exif_transpose(source).convert("RGB")


def records_for(core, recipe):
    if recipe == "bottle":
        split = BOTTLE / "results"
        return core.bottle.read_records(split, "val"), core.bottle.read_records(split, "test")
    return core.kit.manifest("validation"), core.kit.manifest("test")


def is_defective(record):
    return Path(record["path"]).parts[1] != "good"


def summarize(rows, threshold):
    normal = [row for row in rows if not row[0]]
    defective = [row for row in rows if row[0]]
    return {
        "normal_count": len(normal),
        "defective_count": len(defective),
        "accepted": sum(quality >= threshold for _, quality, _ in rows),
        "normal_retakes": sum(quality < threshold for _, quality, _ in normal),
        "defective_retakes": sum(quality < threshold for _, quality, _ in defective),
        "false_alerts_before": sum(alert for _, _, alert in normal),
        "false_alerts_after": sum(quality >= threshold and alert for _, quality, alert in normal),
        "detected_defects_before": sum(alert for _, _, alert in defective),
        "detected_defects_after": sum(quality >= threshold and alert for _, quality, alert in defective),
        "defective_without_alert": sum(quality >= threshold and not alert for _, quality, alert in defective),
    }


def evaluate(core, recipe, root):
    validation, test = records_for(core, recipe)
    validation = [record for record in validation if not is_defective(record)]
    if not validation or not test:
        raise ValueError(f"Missing validation or test records for {recipe}.")
    if {r["pixel_sha256"] for r in validation} & {r["pixel_sha256"] for r in test}:
        raise ValueError(f"Calibration/test overlap for {recipe}.")
    calibration = sorted(sharpness(read_record(recipe, root, record)) for record in validation)
    threshold = calibration[int(len(calibration) * CALIBRATION_FRACTION)]
    if threshold <= 0:
        raise ValueError(f"Validation produced an unusable threshold for {recipe}.")

    rows = {condition: [] for condition in CONDITIONS}
    for first in range(0, len(test), 16):
        batch = test[first : first + 16]
        originals = [read_record(recipe, root, record) for record in batch]
        truth = [is_defective(record) for record in batch]
        for condition, outcomes in rows.items():
            photos = [change(image, condition) for image in originals]
            scores, model_threshold = score(core, recipe, photos)
            outcomes.extend(
                (defective, sharpness(photo), bool(value > model_threshold))
                for defective, photo, value in zip(truth, photos, scores, strict=True)
            )

    return {
        "threshold": threshold,
        "calibration_count": len(calibration),
        "conditions": {condition: summarize(outcomes, threshold) for condition, outcomes in rows.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bottle", type=Path, default=PROJECT / "data/bottle")
    parser.add_argument("--kit", type=Path, default=PROJECT / "data/screw_bag")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    validate_weights()
    core = Inspector()
    torch = core.bottle_state[0]
    torch.set_num_threads(4)
    results = {}
    with torch.inference_mode():
        for recipe, root in (("bottle", args.bottle), ("screw_bag", args.kit)):
            results[recipe] = evaluate(core, recipe, root)
            print(recipe, json.dumps(results[recipe]), flush=True)
    report = {
        "method": METHOD,
        "calibration": "Lower empirical 5th percentile of original normal validation photos per recipe.",
        "dataset_scope": "Previously evaluated official tests, paired retrospective stress test.",
        "model_versions": worker_versions(),
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
