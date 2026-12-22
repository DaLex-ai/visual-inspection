"""Registry activation rejects unaudited or modified native checkpoint bundles."""

from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import activate_mlflow as activation


def test_registry_validation(monkeypatch, tmp_path):
    folder = tmp_path / "lab02/results"
    folder.mkdir(parents=True)
    artifact = folder / "checkpoint.pt"
    artifact.write_bytes(b"native weights")
    (folder / "fit.json").write_text("{}", encoding="utf-8")
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    for name in ("checkpoint.pt", "fit.json"):
        (bundle / name).write_bytes((folder / name).read_bytes())
    version = SimpleNamespace(status="READY", run_id="run", version="1", tags={"gate": "pass"})
    run = SimpleNamespace(
        data=SimpleNamespace(
            params={
                "base_version": "kit-v1",
                "method": "combined",
                "weights_sha256": sha256(artifact.read_bytes()).hexdigest(),
            },
            tags={"bundle_format": "vi-native-checkpoint", "promotion_gate_passed": "True"},
        )
    )
    client = SimpleNamespace(
        get_model_version_by_alias=lambda *_: version,
        get_run=lambda *_: run,
        download_artifacts=lambda _, name, destination: bundle / Path(name).name,
    )
    monkeypatch.setattr(activation, "PROJECT", tmp_path)
    monkeypatch.setattr(activation, "model_versions", lambda: {"screw_bag": "kit-v1"})
    monkeypatch.setattr(activation, "WEIGHT_DIGESTS", {artifact: sha256(artifact.read_bytes()).hexdigest()})
    monkeypatch.setattr(activation, "validate_weights", lambda: None)
    monkeypatch.setattr(
        activation,
        "catalog",
        lambda: [SimpleNamespace(recipe="screw_bag", version="kit-v1", method="combined")],
    )
    assert activation.resolve(client, "screw_bag") == ("kit-v1", "1", "run")
    version.tags["gate"] = "fail"
    with pytest.raises(ValueError, match="gate"):
        activation.resolve(client, "screw_bag")
    version.tags["gate"] = "pass"
    (bundle / "fit.json").write_text("tampered", encoding="utf-8")
    with pytest.raises(ValueError, match="bundle"):
        activation.resolve(client, "screw_bag")
