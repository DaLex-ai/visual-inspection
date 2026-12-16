"""Predeclared validation-only calibration and holdout comparison for screw bags."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch

from visual_inspection.config import PROJECT

sys.path.insert(0, str(PROJECT / "lab02"))
import experiment as kit  # noqa: E402

METHOD = "joint_evidence_v1"


def scores(root, split, config, detector, patch, params):
    records = kit.manifest(split)
    allowed = {entry["defect_name"] for entry in kit.read(PROJECT / "lab01/reports/reason_taxonomy.json")}
    rows = []
    for start in range(0, len(records), 16):
        batch = records[start : start + 16]
        images = kit.load_images(root, batch, (kit.WIDTH, kit.HEIGHT))
        local = kit.load_images(root, batch, kit.LOCAL_SIZE)
        maps = kit.get_maps(patch, local, params, "cpu")
        rows.extend(kit.summarize_predictions(kit.predict(detector, images, "cpu"), maps, config, allowed))
        if start % 64 == 0:
            print(split, start, "/", len(records), flush=True)
    return records, rows


def matrix(rows):
    return np.array([[row["scores"]["local"], row["scores"]["composition"]] for row in rows])


def calibrated_score(values, center, scale):
    normalized = (values - center) / scale
    return np.max(normalized, axis=1) + 0.5 * np.maximum(0, np.min(normalized, axis=1))


def evaluate_groups(records, flags):
    groups = np.array([Path(record["path"]).parts[1] for record in records])
    return {
        name: {"detected": int(flags[groups == name].sum()), "count": int((groups == name).sum())}
        for name in ("good", "logical_anomalies", "structural_anomalies")
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=PROJECT / "data/screw_bag")
    parser.add_argument("--output", type=Path, default=PROJECT / "local-reports/kit-calibration.json")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(42)
    config, detector, patch, params = kit.load_models(PROJECT / "lab02/results", "cpu")
    validation, rows = scores(args.data, "validation", config, detector, patch, params)
    values = matrix(rows)
    center = np.median(values, axis=0)
    scale = np.maximum(np.quantile(values, 0.95, axis=0) - center, 1e-6)
    threshold = float(np.quantile(calibrated_score(values, center, scale), 0.95, method="higher"))
    profile = {
        "method": METHOD,
        "center": center.tolist(),
        "scale": scale.tolist(),
        "threshold": threshold,
        "weights_sha256": config["checkpoint_sha256"],
        "validation_manifest_sha256": kit.digest(PROJECT / "lab01/reports/development_manifest.json"),
    }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    profile_path = args.output.with_suffix(".profile.json")
    profile_path.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
    print("Frozen profile", sha256(profile_path.read_bytes()).hexdigest(), flush=True)
    records, rows = scores(args.data, "test", config, detector, patch, params)
    baseline = evaluate_groups(records, np.array([row["alarms"]["combined"] for row in rows]))
    candidate = evaluate_groups(records, calibrated_score(matrix(rows), center, scale) > threshold)
    pass_gate = (
        candidate["good"]["detected"] <= baseline["good"]["detected"]
        and all(
            candidate[group]["detected"] >= baseline[group]["detected"]
            for group in ("logical_anomalies", "structural_anomalies")
        )
        and sum(candidate[group]["detected"] for group in ("logical_anomalies", "structural_anomalies"))
        > sum(baseline[group]["detected"] for group in ("logical_anomalies", "structural_anomalies"))
    )
    report = {
        "profile": profile,
        "validation_count": len(validation),
        "evaluation_manifest_sha256": kit.digest(PROJECT / "lab01/reports/evaluation_manifest.json"),
        "baseline": baseline,
        "candidate": candidate,
        "promotion_gate_passed": bool(pass_gate),
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
