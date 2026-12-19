"""Calibrate bottle exposure correction and compare paired test predictions."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from statistics import median

import numpy as np

from lab03.config import PROJECT
from lab03.inference import Inspector
from lab03.versions import BOTTLE, model_versions, validate_weights
from lab04.exposure import ExposureProfile, correct_exposure, highlight_luma
from lab04.quality_eval import is_defective, read_record
from lab04.shift import change, score

CONDITIONS = ("original", "dark_0_65")
MAX_GAIN = 1.6


def calibrate(root, validation):
    originals = [read_record("bottle", root, record) for record in validation]
    normal_luma = [highlight_luma(image) for image in originals]
    dark_luma = [highlight_luma(change(image, "dark_0_65")) for image in originals]
    if max(dark_luma) >= min(normal_luma):
        raise ValueError("Validation exposures overlap. The profile needs a separate calibration strategy.")
    return ExposureProfile(median(normal_luma), (min(normal_luma) + max(dark_luma)) / 2, MAX_GAIN)


def counts(truth, alerts):
    return {
        "normal_count": int((~truth).sum()),
        "defective_count": int(truth.sum()),
        "false_alerts": int((~truth & alerts).sum()),
        "detected_defects": int((truth & alerts).sum()),
    }


def evaluate(core, root, records, profile):
    results = {}
    truth = np.asarray([is_defective(record) for record in records], dtype=bool)
    for condition in CONDITIONS:
        baseline_alerts = []
        corrected_alerts = []
        applied = 0
        for first in range(0, len(records), 16):
            batch = records[first : first + 16]
            photos = [change(read_record("bottle", root, record), condition) for record in batch]
            raw, threshold = score(core, "bottle", photos)
            baseline = raw > threshold
            candidate = baseline.copy()
            changed = []
            changed_indexes = []
            for index, photo in enumerate(photos):
                corrected, exposure = correct_exposure(photo, profile)
                if exposure["gain"] > 1:
                    changed.append(corrected)
                    changed_indexes.append(index)
            if changed:
                adjusted, _ = score(core, "bottle", changed)
                candidate[changed_indexes] = adjusted > threshold
            applied += len(changed)
            baseline_alerts.extend(baseline)
            corrected_alerts.extend(candidate)
        baseline = np.asarray(baseline_alerts)
        candidate = np.asarray(corrected_alerts)
        results[condition] = {
            "correction_applied": applied,
            "baseline": counts(truth, baseline),
            "candidate": counts(truth, candidate),
            "normal_alerts_removed": int((~truth & baseline & ~candidate).sum()),
            "normal_alerts_added": int((~truth & ~baseline & candidate).sum()),
            "defect_alerts_removed": int((truth & baseline & ~candidate).sum()),
            "defect_alerts_added": int((truth & ~baseline & candidate).sum()),
        }
    return results


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bottle", type=Path, default=PROJECT / "data/bottle")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    args = parser.parse_args()
    validate_weights()
    core = Inspector()
    torch = core.bottle_state[0]
    torch.set_num_threads(4)
    split = BOTTLE / "results"
    validation = [record for record in core.bottle.read_records(split, "val") if not is_defective(record)]
    test = core.bottle.read_records(split, "test")
    if not validation or not test:
        raise ValueError("Bottle validation and test manifests must be nonempty.")
    if {r["pixel_sha256"] for r in validation} & {r["pixel_sha256"] for r in test}:
        raise ValueError("Calibration/test overlap for bottles.")

    profile = calibrate(args.bottle, validation)
    write_json(args.profile, asdict(profile))
    print("Exposure profile frozen:", profile, flush=True)
    with torch.inference_mode():
        results = evaluate(core, args.bottle, test, profile)
    write_json(
        args.output,
        {
            "dataset_scope": "Previously evaluated official bottle test, paired retrospective stress test.",
            "calibration_count": len(validation),
            "model_version": model_versions()["bottle"],
            "model_threshold": core.bottle_state[1]["thresholds"]["patch_statistics"],
            "sharpness_gate": "disabled for both arms to isolate detector behavior",
            "profile": asdict(profile),
            "results": results,
        },
    )
    print(json.dumps(results), flush=True)


if __name__ == "__main__":
    main()
