"""Experimental global-embedding complement to the kit's local/count evidence.

Fit only on audited normal training images. Calibrate only on normal validation images.
The previously observed official test is a regression benchmark, not an independent holdout.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torchvision.models import resnet18, ResNet18_Weights

from scripts.calibrate_kit import kit, scores, evaluate_groups
from visual_inspection.config import PROJECT


def embeddings(root, records, backbone):
    vectors = []
    means = torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
    stds = torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
    with torch.inference_mode():
        for start in range(0, len(records), 16):
            images = kit.load_images(root, records[start : start + 16], (224, 154))
            images = (images - means) / stds
            x = backbone.maxpool(backbone.relu(backbone.bn1(backbone.conv1(images))))
            x = backbone.layer4(backbone.layer3(backbone.layer2(backbone.layer1(x))))
            # Global mean and maximum capture complementary composition evidence.
            vec = torch.cat((x.mean(dim=(2, 3)), x.amax(dim=(2, 3))), dim=1)
            vectors.append(F.normalize(vec, dim=1).cpu().numpy())
    return np.concatenate(vectors)


def knn(vectors, bank):
    distances = 1 - np.clip(vectors @ bank.T, -1, 1)
    return np.partition(distances, 4, axis=1)[:, :5].mean(axis=1)


def scaled(values, center, scale):
    return (values - center) / scale


def run(root, output):
    torch.set_num_threads(4)
    torch.manual_seed(42)
    backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1).eval()
    train = kit.manifest("train")
    validation = kit.manifest("validation")
    bank = embeddings(root, train, backbone)
    val_global = knn(embeddings(root, validation, backbone), bank)
    config, detector, patch, params = kit.load_models(PROJECT / "lab02/results", "cpu")
    _, val_rows = scores(root, "validation", config, detector, patch, params)
    val_local = np.array([row["scores"]["combined"] for row in val_rows])
    vals = np.column_stack((val_local, val_global))
    center = np.median(vals, axis=0)
    scale = np.maximum(np.quantile(vals, 0.95, axis=0) - center, 1e-6)
    # Fixed fusion selected before looking at the official test.
    threshold = float(np.quantile(scaled(vals, center, scale).max(axis=1), 0.95, method="higher"))
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        output / "global_bank.npz", bank=bank, center=center, scale=scale, threshold=threshold
    )
    profile = {
        "method": "resnet18_avgmax_knn5_fusion_v1",
        "train_count": len(train),
        "validation_count": len(validation),
        "threshold": threshold,
        "center": center.tolist(),
        "scale": scale.tolist(),
        "bank_sha256": sha256((output / "global_bank.npz").read_bytes()).hexdigest(),
        "development_manifest_sha256": kit.digest(PROJECT / "lab01/reports/development_manifest.json"),
        "checkpoint_sha256": config["checkpoint_sha256"],
    }
    (output / "profile.json").write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
    print("Candidate frozen", flush=True)
    test = kit.manifest("test")
    records, rows = scores(root, "test", config, detector, patch, params)
    assert [r["path"] for r in test] == [r["path"] for r in records]
    test_global = knn(embeddings(root, test, backbone), bank)
    test_values = np.column_stack(([r["scores"]["combined"] for r in rows], test_global))
    baseline = evaluate_groups(records, np.array([r["alarms"]["combined"] for r in rows]))
    candidate = evaluate_groups(records, scaled(test_values, center, scale).max(axis=1) > threshold)
    regression_gate = (
        candidate["good"]["detected"] <= baseline["good"]["detected"]
        and all(
            candidate[k]["detected"] >= baseline[k]["detected"]
            for k in ("logical_anomalies", "structural_anomalies")
        )
        and any(
            candidate[k]["detected"] > baseline[k]["detected"]
            for k in ("logical_anomalies", "structural_anomalies")
        )
    )
    report = {
        "profile": profile,
        "baseline": baseline,
        "candidate": candidate,
        "historical_gate_passed": bool(regression_gate),
        "promotion_gate_passed": False,
        "reason": "Historical benchmark only; independent labeled test required.",
    }
    (output / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


def track(output, uri):
    import mlflow
    from mlflow import MlflowClient
    from mlflow.exceptions import MlflowException

    report = json.loads((output / "evaluation.json").read_text(encoding="utf-8"))
    profile = json.loads((output / "profile.json").read_text(encoding="utf-8"))
    if (
        report["profile"] != profile
        or sha256((output / "global_bank.npz").read_bytes()).hexdigest() != profile["bank_sha256"]
    ):
        raise ValueError("Candidate artifacts differ from the frozen profile.")
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    mlflow.set_experiment("visual-inspection-kit-training")
    client = MlflowClient()
    registry = "visual-inspection-screw-bag"
    try:
        client.get_registered_model(registry)
    except MlflowException as exc:
        if exc.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise
        client.create_registered_model(registry)
    with mlflow.start_run(run_name=profile["method"]) as run:
        mlflow.log_params(profile)
        for group in ("good", "logical_anomalies", "structural_anomalies"):
            mlflow.log_metric(group + "_detected", report["candidate"][group]["detected"])
        mlflow.set_tag("promotion_gate_passed", False)
        mlflow.set_tag("bundle_format", "experimental-embedding-bank")
        for name in ("global_bank.npz", "profile.json", "evaluation.json"):
            mlflow.log_artifact(str(output / name), "bundle")
        version = client.create_model_version(registry, mlflow.get_artifact_uri("bundle"), run.info.run_id)
        client.set_model_version_tag(registry, version.version, "gate", "fail")
        print("Experimental registry version:", version.version, "gate: fail")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=PROJECT / "data/screw_bag")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tracking-uri")
    parser.add_argument("--track-only", action="store_true")
    args = parser.parse_args()
    if args.track_only and not args.tracking_uri:
        parser.error("--track-only requires --tracking-uri")
    if not args.track_only:
        run(args.data, args.output)
    if args.tracking_uri:
        track(args.output, args.tracking_uri)


if __name__ == "__main__":
    main()
