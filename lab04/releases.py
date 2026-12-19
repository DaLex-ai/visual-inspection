"""Known pretrained releases and persistent promotion history."""

from contextlib import closing
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from time import time

from lab03.versions import artifact_digest, model_versions
from lab04.exposure import METHOD as EXPOSURE_METHOD
from lab04.exposure import PROFILE_PATH


@dataclass(frozen=True)
class Release:
    recipe: str
    version: str
    method: str


def catalog():
    baseline = model_versions()
    # The candidate is the independently trained Autoencoder from the bottle experiment.
    digest = sha256()
    digest.update(baseline["bottle"].encode())
    digest.update(Path(__file__).with_name("serving.py").read_bytes())
    candidate = f"bottle-ae-{digest.hexdigest()[:20]}"
    exposure_digest = sha256(baseline["bottle"].encode())
    for path in (
        Path(__file__).with_name("exposure.py"),
        Path(__file__).with_name("exposure_serving.py"),
        PROFILE_PATH,
    ):
        exposure_digest.update(artifact_digest(path))
    exposure = f"bottle-exposure-{exposure_digest.hexdigest()[:20]}"
    return (
        Release("bottle", baseline["bottle"], "patch_statistics"),
        Release("screw_bag", baseline["screw_bag"], "combined"),
        Release("bottle", candidate, "autoencoder"),
        Release("bottle", exposure, EXPOSURE_METHOD),
    )


def worker_versions():
    return {release.method: release.version for release in catalog()}


class Registry:
    def __init__(self, store):
        self.store = store
        self.releases = {release.version: release for release in catalog()}

    def initialize(self):
        with self.store.write() as db:
            for recipe, version in model_versions().items():
                db.execute("INSERT OR IGNORE INTO active_models VALUES (?, ?)", (recipe, version))
            for row in db.execute("SELECT recipe, version FROM active_models"):
                release = self.releases.get(row["version"])
                if release is None or release.recipe != row["recipe"]:
                    raise ValueError(f"Active release {row['version']} is not bundled.")

    def active(self):
        with closing(self.store.connect()) as db:
            return dict(db.execute("SELECT recipe, version FROM active_models"))

    def snapshot(self):
        with closing(self.store.connect()) as db:
            db.execute("BEGIN")
            active = dict(db.execute("SELECT recipe, version FROM active_models"))
            history = [
                dict(row)
                for row in db.execute(
                    "SELECT recipe, previous, version, action, changed_at FROM model_history ORDER BY id"
                )
            ]
        return {
            "active": active,
            "releases": [vars(release) for release in self.releases.values()],
            "history": history,
        }

    def switch(self, recipe, version=None):
        with self.store.write() as db:
            current_row = db.execute("SELECT version FROM active_models WHERE recipe=?", (recipe,)).fetchone()
            if not current_row:
                raise ValueError(f"Unknown recipe: {recipe}")
            current = current_row["version"]
            action = "promote"
            if version is None:
                previous = db.execute(
                    "SELECT previous FROM model_history WHERE recipe=? ORDER BY id DESC LIMIT 1",
                    (recipe,),
                ).fetchone()
                if not previous:
                    raise ValueError(f"No previous release for {recipe}.")
                version = previous["previous"]
                action = "rollback"
            release = self.releases.get(version)
            if release is None or release.recipe != recipe:
                raise ValueError(f"Release {version} is not available for {recipe}.")
            if version != current:
                db.execute("UPDATE active_models SET version=? WHERE recipe=?", (version, recipe))
                db.execute(
                    "INSERT INTO model_history (recipe,previous,version,action,changed_at) VALUES (?,?,?,?,?)",
                    (recipe, current, version, action, time()),
                )
            return release
