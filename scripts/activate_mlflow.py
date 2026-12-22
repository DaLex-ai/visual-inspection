"""Deploy a trusted MLflow champion that matches a supported native worker release.

Artifact downloads are verified as bytes; no pickle/pyfunc from MLflow is executed.
"""

import argparse
import asyncio
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from lab03.versions import WEIGHT_DIGESTS, model_versions, validate_weights
from lab04.releases import catalog
from visual_inspection.backend import make_backend
from visual_inspection.config import PROJECT, RECIPES, Settings


def resolve(client, recipe, alias="champion"):
    registry = "visual-inspection-" + recipe.replace("_", "-")
    version = client.get_model_version_by_alias(registry, alias)
    if version.status != "READY" or not version.run_id:
        raise ValueError("MLflow model is not ready.")
    run = client.get_run(version.run_id)
    params, tags = run.data.params, run.data.tags
    native = model_versions()[recipe]
    expected_method = "combined" if recipe == "screw_bag" else "patch_statistics"
    if tags.get("bundle_format") != "vi-native-checkpoint" or params.get("base_version") != native:
        raise ValueError("MLflow artifact does not match the deployed native release.")
    if recipe == "screw_bag":
        if (
            version.tags.get("gate") != "pass"
            or tags.get("promotion_gate_passed") != "True"
            or params.get("method") != expected_method
        ):
            raise ValueError("Model did not pass the gate or has no supported runtime adapter.")
        folder = PROJECT / "lab02/results"
        names = ("checkpoint.pt", "fit.json")
    else:
        if (
            version.tags.get("gate") == "fail"
            or tags.get("metric_provenance") != "historical baseline evaluation"
        ):
            raise ValueError("Bottle release lacks approved baseline provenance.")
        folder = PROJECT / "baseline/mvtec-bottle/results"
        names = ("models.pt", "training.json", "split.json")
    validate_weights()
    if params.get("weights_sha256") != WEIGHT_DIGESTS[folder / names[0]]:
        raise ValueError("MLflow weight digest differs from the native release.")
    with TemporaryDirectory(prefix="vi-model-") as directory:
        for name in names:
            artifact = Path(client.download_artifacts(version.run_id, "bundle/" + name, directory))
            if sha256(artifact.read_bytes()).digest() != sha256((folder / name).read_bytes()).digest():
                raise ValueError("MLflow bundle does not match native files: " + name)
    if not any(r.recipe == recipe and r.version == native and r.method == expected_method for r in catalog()):
        raise ValueError("Worker catalog has no compatible release.")
    return native, str(version.version), version.run_id


async def activate(uri, recipe, alias="champion", settings=None):
    from mlflow import MlflowClient

    client = MlflowClient(tracking_uri=uri, registry_uri=uri)
    native, version, run_id = await asyncio.to_thread(resolve, client, recipe, alias)
    store = make_backend(settings or Settings.from_environment())
    await store.open()
    try:
        await store.switch(recipe, native)
    finally:
        await store.close()
    return {"recipe": recipe, "native_version": native, "registry_version": version, "run_id": run_id}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", choices=RECIPES)
    parser.add_argument("--tracking-uri", default="http://127.0.0.1:5001")
    parser.add_argument("--alias", default="champion")
    args = parser.parse_args()
    print(asyncio.run(activate(args.tracking_uri, args.recipe, args.alias)))


if __name__ == "__main__":
    main()
