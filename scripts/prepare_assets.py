"""Verify bundled demo checkpoints or install them for a local worker."""

import argparse
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

from lab03.config import PROJECT
from lab03.versions import WEIGHT_DIGESTS

ARCHIVE_NAMES = ("baseline/mvtec-bottle/results/models.pt", "lab02/results/checkpoint.pt")


def bundled_assets():
    for path in WEIGHT_DIGESTS:
        source = PROJECT / "demo-assets" / path.name
        if not source.is_file():
            raise ValueError(f"{source.name} is missing. Run git lfs pull from the repository root.")
        yield source.read_bytes()


def archived_assets(archive):
    with ZipFile(archive) as bundle:
        for name in ARCHIVE_NAMES:
            yield bundle.read("visual-inspection/" + name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, nargs="?", help="Use the original demo ZIP as the source.")
    destination = parser.add_mutually_exclusive_group()
    destination.add_argument("--local", action="store_true", help="Install into the native worker paths.")
    destination.add_argument("--verify", action="store_true", help="Check all hashes without copying files.")
    args = parser.parse_args()
    assets = archived_assets(args.archive) if args.archive else bundled_assets()
    try:
        verified = []
        for (local_path, expected), data in zip(WEIGHT_DIGESTS.items(), assets, strict=True):
            if sha256(data).hexdigest() != expected:
                hint = (
                    " Run git lfs pull."
                    if data.startswith(b"version https://git-lfs.github.com/spec/v1")
                    else ""
                )
                raise ValueError(f"Unexpected checksum for {local_path.name}.{hint}")
            verified.append((local_path, data))
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    for local_path, data in verified:
        if args.verify:
            print(f"Verified {local_path.name}")
            continue
        target = local_path if args.local else PROJECT / "model-assets" / local_path.name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        print(target)


if __name__ == "__main__":
    main()
