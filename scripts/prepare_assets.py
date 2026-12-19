"""Install the trained artifacts from the original demo bundle without redistributing them."""

import argparse
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

from lab03.versions import WEIGHT_DIGESTS

ARCHIVE_NAMES = ("baseline/mvtec-bottle/results/models.pt", "lab02/results/checkpoint.pt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--local", action="store_true", help="Install into paths used by the local worker.")
    args = parser.parse_args()
    with ZipFile(args.archive) as bundle:
        for name, (local, expected) in zip(ARCHIVE_NAMES, WEIGHT_DIGESTS.items(), strict=True):
            data = bundle.read("visual-inspection/" + name)
            if sha256(data).hexdigest() != expected:
                raise ValueError(f"Unexpected checksum for {name}")
            destination = local if args.local else Path("model-assets") / local.name
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(data)
            print(destination)


if __name__ == "__main__":
    main()
