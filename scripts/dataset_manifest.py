"""Create content-addressed image manifests and flag identical pixels across splits."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

from PIL import Image

SPLITS = {"train", "validation", "test"}


def manifest(root):
    records = []
    by_digest = defaultdict(list)
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if not path.is_file() or path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
            continue
        if not relative.parts or relative.parts[0] not in SPLITS:
            continue
        with Image.open(path, formats=("PNG", "JPEG")) as img:
            rgb = img.convert("RGB")
            pixels = sha256(f"{rgb.width}x{rgb.height}:".encode() + rgb.tobytes()).hexdigest()
        record = {"path": relative.as_posix(), "split": relative.parts[0], "pixel_sha256": pixels}
        records.append(record)
        by_digest[pixels].append(record)
    if not records:
        raise ValueError("No images found in train/validation/test")
    content = json.dumps(records, sort_keys=True, separators=(",", ":")).encode()
    conflicts = [group for group in by_digest.values() if len({r["split"] for r in group}) > 1]
    return {
        "dataset_sha256": sha256(content).hexdigest(),
        "records": records,
        "cross_split_duplicates": conflicts,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = manifest(args.root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        "images:",
        len(result["records"]),
        "sha256:",
        result["dataset_sha256"],
        "cross-split duplicates:",
        len(result["cross_split_duplicates"]),
    )
    if result["cross_split_duplicates"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
