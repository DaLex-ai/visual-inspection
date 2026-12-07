from hashlib import sha256

from .config import PROJECT

BOTTLE = PROJECT / "baseline/mvtec-bottle"
KIT = PROJECT / "lab02"
TAXONOMY = PROJECT / "lab01/reports/reason_taxonomy.json"
WEIGHT_DIGESTS = {
    BOTTLE / "results/models.pt": "6276cf4b55eb717c898b9517ca0d3b4b6eb5c7788616d36ec75faeb91f3d2c29",
    KIT / "results/checkpoint.pt": "5e730e781a8f262c6482f59e2154bf5c41e26a637d1973c70f1a66c1fb619d89",
}


def artifact_digest(path):
    expected = WEIGHT_DIGESTS.get(path)
    if expected is not None and not path.exists():
        return bytes.fromhex(expected)
    return sha256(path.read_bytes()).digest()


def validate_weights():
    for path, expected in WEIGHT_DIGESTS.items():
        if not path.is_file():
            raise FileNotFoundError(f"Model weights missing at {path}. See the public README for setup.")
        if artifact_digest(path).hex() != expected:
            raise ValueError(f"Unexpected model weights at {path}.")


def model_versions():
    files_by_recipe = {
        "bottle": [
            BOTTLE / path for path in ("run.py", "models.py", "results/models.pt", "results/training.json")
        ],
        "screw_bag": [
            KIT / path
            for path in ("experiment.py", "keypoints.py", "results/checkpoint.pt", "results/fit.json")
        ],
    }
    files_by_recipe["screw_bag"] += [BOTTLE / "models.py", TAXONOMY]
    versions = {}
    for recipe, paths in files_by_recipe.items():
        digest = sha256()
        for path in [*paths, PROJECT / "lab03/inference.py"]:
            digest.update(artifact_digest(path))
        versions[recipe] = f"{recipe}-{digest.hexdigest()[:20]}"
    return versions
