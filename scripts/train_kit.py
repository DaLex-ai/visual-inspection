"""Run a reproducible candidate training and historical benchmark, without promotion."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from time import time

from PIL import Image

from visual_inspection.config import PROJECT


def preflight(root):
    hashes = json.loads((PROJECT / "lab01/reports/manifest_sha256.json").read_text(encoding="utf-8"))
    seen = {}
    counts = {}
    for kind in ("development", "evaluation"):
        path = PROJECT / f"lab01/reports/{kind}_manifest.json"
        if sha256(path.read_bytes()).hexdigest() != hashes[path.name]:
            raise ValueError("Manifest integrity failure: " + path.name)
        for record in json.loads(path.read_text(encoding="utf-8")):
            relative = record["path"]
            with Image.open(root / relative) as img:
                digest = sha256(img.convert("RGB").tobytes()).hexdigest()
            if digest != record["pixel_sha256"]:
                raise ValueError("Unexpected image: " + relative)
            split = record["split"]
            if digest in seen and seen[digest] != split:
                raise ValueError("Identical image in different splits.")
            seen[digest] = split
            counts[split] = counts.get(split, 0) + 1
            if split == "test" and Path(relative).parent.name != "good":
                folder = root / "ground_truth" / Path(relative).parent.name / Path(relative).stem
                if not list(folder.glob("*.png")):
                    raise ValueError("Missing test masks: " + relative)
    if counts != {"train": 360, "validation": 60, "test": 341}:
        raise ValueError("Unexpected split counts.")
    return counts


def register_candidate(client, run):
    """Record an experimental checkpoint without making it eligible for serving."""
    from mlflow.exceptions import MlflowException

    if run.data.tags.get("promotion_gate_passed", "").lower() != "false":
        raise ValueError("Experimental candidate must explicitly fail the deployment gate.")
    name = "visual-inspection-screw-bag"
    try:
        client.get_registered_model(name)
    except MlflowException as exc:
        if exc.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise
        client.create_registered_model(name)
    model = client.create_model_version(
        name, run.info.artifact_uri.rstrip("/") + "/candidate", run.info.run_id
    )
    client.set_model_version_tag(name, model.version, "gate", "fail")
    client.set_model_version_tag(name, model.version, "provenance", "historical-only")
    return str(model.version)


def train(data_dir, output, device, tracking_uri=None):
    counts = preflight(data_dir / "screw_bag")
    output.mkdir(parents=True, exist_ok=False)
    started = time()
    for stage in ("fit", "evaluate"):
        subprocess.run(
            [
                sys.executable,
                str(PROJECT / "lab02/experiment.py"),
                stage,
                "--data-dir",
                str(data_dir),
                "--output",
                str(output),
                "--device",
                device,
            ],
            cwd=PROJECT,
            check=True,
        )
    baseline = json.loads((PROJECT / "lab02/results/metrics.json").read_text(encoding="utf-8"))
    candidate = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    report = {
        "counts": counts,
        "seconds": time() - started,
        "baseline": baseline["detection"]["combined"],
        "candidate": candidate["detection"]["combined"],
        "independent_holdout": False,
        "promotion_gate_passed": False,
        "reason": "Historical evaluation already used; no independent holdout or approved runtime adapter.",
    }
    (output / "pipeline.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if tracking_uri:
        import mlflow

        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_registry_uri(tracking_uri)
        mlflow.set_experiment("visual-inspection-kit-training")
        with mlflow.start_run() as run:
            mlflow.log_params({"device": device, **counts})
            for name in ("logical_anomalies", "structural_anomalies"):
                mlflow.log_metric(name + "_detected", report["candidate"][name]["detected"])
            mlflow.log_metric("false_alarms", report["candidate"]["false_alarms"])
            mlflow.set_tag("promotion_gate_passed", False)
            mlflow.set_tag("bundle_format", "experimental-native-checkpoint")
            for name in (
                "fit.json",
                "metrics.json",
                "pipeline.json",
                "checkpoint.pt",
                "evaluation_protocol.json",
            ):
                mlflow.log_artifact(str(output / name), "candidate")
            client = mlflow.MlflowClient()
            print(
                "Experimental registry version:", register_candidate(client, client.get_run(run.info.run_id))
            )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT / "data")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--tracking-uri")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    print(
        preflight(args.data_dir / "screw_bag")
        if args.preflight_only
        else train(args.data_dir.resolve(), args.output.resolve(), args.device, args.tracking_uri)
    )


if __name__ == "__main__":
    main()
