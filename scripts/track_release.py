"""Record audited model releases, evaluation metrics and dataset provenance in MLflow."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from visual_inspection.config import PROJECT
from lab03.versions import model_versions, validate_weights


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def track(report_path, tracking_uri):
    import mlflow
    from mlflow import MlflowClient
    from mlflow.exceptions import MlflowException

    validate_weights()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)
    experiment = mlflow.set_experiment("visual-inspection-kit")
    client = MlflowClient()
    registry = "visual-inspection-screw-bag"
    try:
        client.get_registered_model(registry)
    except MlflowException as exc:
        if exc.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise
        client.create_registered_model(registry)
    baseline_version = model_versions()["screw_bag"]
    manifest_paths = [
        PROJECT / "lab01/reports/development_manifest.json",
        PROJECT / "lab01/reports/evaluation_manifest.json",
    ]
    profile_path = report_path.with_suffix(".profile.json")
    if json.loads(profile_path.read_text(encoding="utf-8")) != report["profile"]:
        raise ValueError("Calibration profile differs from evaluation report")
    if (
        digest(manifest_paths[0]) != report["profile"]["validation_manifest_sha256"]
        or digest(manifest_paths[1]) != report["evaluation_manifest_sha256"]
    ):
        raise ValueError("Dataset manifest differs from evaluation report")
    weights = PROJECT / "lab02/results/checkpoint.pt"
    if digest(weights) != report["profile"]["weights_sha256"]:
        raise ValueError("Checkpoint differs from evaluation report")
    if report["promotion_gate_passed"] != gate(report):
        raise ValueError("Inconsistent evaluation gate")
    for kind in ("baseline", "candidate"):
        with mlflow.start_run(experiment_id=experiment.experiment_id, run_name=kind) as run:
            mlflow.log_params(
                {
                    "base_version": baseline_version,
                    "weights_sha256": digest(weights),
                    "method": "combined" if kind == "baseline" else report["profile"]["method"],
                }
            )
            for path in manifest_paths:
                mlflow.log_param(path.stem + "_sha256", digest(path))
                mlflow.log_artifact(str(path), "datasets")
            for name, result in report[kind].items():
                mlflow.log_metric(name + "_detected", result["detected"])
                mlflow.log_metric(name + "_rate", result["detected"] / result["count"])
            mlflow.log_artifact(str(report_path), "evaluation")
            mlflow.log_artifact(str(weights), "bundle")
            mlflow.log_artifact(str(PROJECT / "lab02/results/fit.json"), "bundle")
            if kind == "candidate":
                mlflow.log_artifact(str(profile_path), "bundle")
            mlflow.set_tag("promotion_gate_passed", kind == "baseline" or gate(report))
            mlflow.set_tag("bundle_format", "vi-native-checkpoint")
            version = client.create_model_version(
                registry, mlflow.get_artifact_uri("bundle"), run.info.run_id
            )
            client.set_model_version_tag(
                registry, version.version, "gate", "pass" if kind == "baseline" or gate(report) else "fail"
            )
            if kind == "baseline":
                try:
                    client.get_model_version_by_alias(registry, "champion")
                except MlflowException:
                    client.set_registered_model_alias(registry, "champion", version.version)
            print(f"{kind}: run={run.info.run_id}, registry_version={version.version}")


def track_bottle(tracking_uri):
    import mlflow
    from mlflow import MlflowClient
    from mlflow.exceptions import MlflowException

    validate_weights()
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)
    experiment = mlflow.set_experiment("visual-inspection-bottle")
    client = MlflowClient()
    registry = "visual-inspection-bottle"
    try:
        client.get_registered_model(registry)
    except MlflowException as exc:
        if exc.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise
        client.create_registered_model(registry)
    folder = PROJECT / "baseline/mvtec-bottle/results"
    metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))["models"]["patch_statistics"]
    with mlflow.start_run(experiment_id=experiment.experiment_id, run_name="patch_statistics") as run:
        mlflow.log_params(
            {
                "base_version": model_versions()["bottle"],
                "weights_sha256": digest(folder / "models.pt"),
                "split_sha256": digest(folder / "split.json"),
            }
        )
        mlflow.log_metrics(
            {
                name: metrics[name]
                for name in (
                    "image_average_precision",
                    "image_auroc",
                    "pixel_average_precision",
                    "false_alarms",
                )
            }
        )
        mlflow.set_tag("metric_provenance", "historical baseline evaluation")
        mlflow.set_tag("bundle_format", "vi-native-checkpoint")
        for filename in ("models.pt", "training.json", "split.json"):
            mlflow.log_artifact(str(folder / filename), "bundle")
        mlflow.log_artifact(str(folder / "metrics.json"), "evaluation")
        version = client.create_model_version(registry, mlflow.get_artifact_uri("bundle"), run.info.run_id)
        try:
            client.get_model_version_by_alias(registry, "champion")
        except MlflowException:
            client.set_registered_model_alias(registry, "champion", version.version)
        print(f"bottle baseline: run={run.info.run_id}, registry_version={version.version}")


def gate(report):
    baseline, candidate = report["baseline"], report["candidate"]
    anomalies = ("logical_anomalies", "structural_anomalies")
    if any(baseline[group]["count"] != candidate[group]["count"] for group in (*anomalies, "good")):
        return False
    return (
        candidate["good"]["detected"] <= baseline["good"]["detected"]
        and all(candidate[group]["detected"] >= baseline[group]["detected"] for group in anomalies)
        and any(candidate[group]["detected"] > baseline[group]["detected"] for group in anomalies)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=PROJECT / "local-reports/kit-calibration.json")
    parser.add_argument("--tracking-uri", default="sqlite:///runtime/mlflow.db")
    args = parser.parse_args()
    (PROJECT / "runtime").mkdir(exist_ok=True)
    track(args.report, args.tracking_uri)
    track_bottle(args.tracking_uri)


if __name__ == "__main__":
    main()
