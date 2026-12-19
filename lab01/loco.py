"""Download or audit the MVTec LOCO AD screw bag category."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image

REPOSITORY = "Rafa612/mvtec_loco"
REVISION = "839fee8178c10d2e50afddc671238ba85d9975d9"
CATEGORY = "screw_bag"
EXPECTED_COUNTS = {
    ("train", "good"): 360,
    ("validation", "good"): 60,
    ("test", "good"): 122,
    ("test", "structural_anomalies"): 82,
    ("test", "logical_anomalies"): 137,
}
SIZE = (1600, 1100)
NEAR_RMSE = 2 / 255


def download(destination):
    from huggingface_hub import HfApi, hf_hub_download
    from huggingface_hub.hf_api import RepoFile

    entries = HfApi().list_repo_tree(
        REPOSITORY, CATEGORY, recursive=True, repo_type="dataset", revision=REVISION
    )
    filenames = [
        entry.path for entry in entries if isinstance(entry, RepoFile)
        and entry.path.endswith((".png", "/defects_config.json", "/readme.txt", "/license.txt"))
    ]

    def fetch(filename):
        hf_hub_download(
            repo_id=REPOSITORY, repo_type="dataset", revision=REVISION,
            filename=filename, local_dir=destination,
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        for count, _ in enumerate(pool.map(fetch, filenames), 1):
            if count % 50 == 0 or count == len(filenames):
                print(f"Downloaded or cached {count}/{len(filenames)} files", flush=True)


def save_result(output, filename, content):
    output.mkdir(parents=True, exist_ok=True)
    path = output / filename
    path.write_text(json.dumps(content, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def image_inventory(root):
    return sorted(path for split in ("train", "validation", "test")
                  for path in (root / split).glob("*/*.png"))


def verify_inventory(images):
    actual = Counter((p.parent.parent.name, p.parent.name) for p in images)
    if actual != EXPECTED_COUNTS:
        raise ValueError(f"Image inventory does not match the paper: {actual}")
    return {
        f"{split}/{label}": actual[split, label]
        for split, label in EXPECTED_COUNTS
    }


def read_taxonomy(root):
    config = json.loads((root / "defects_config.json").read_text(encoding="utf-8"))
    taxonomy = {item["pixel_value"]: item for item in config}
    if len(config) != 20 or len(taxonomy) != 20 or 0 in taxonomy:
        raise ValueError("Expected 20 unique reason codes, with zero reserved for background.")
    if len({item["defect_name"] for item in config}) != len(taxonomy):
        raise ValueError("Reason names must be unique.")
    return taxonomy


def mask_audit(root, images, taxonomy):
    masks_root = root / "ground_truth"
    seen_masks = set()
    reason_frequency = Counter()
    label_count = Counter()
    region_count = 0
    for path in images:
        if path.parent.parent.name != "test" or path.parent.name == "good":
            continue
        masks = sorted((masks_root / path.parent.name / path.stem).glob("*.png"))
        if not masks:
            raise ValueError(f"Missing mask group for {path}")
        seen_masks.update(masks)
        sample_codes = set()
        for mask in masks:
            with Image.open(mask) as image:
                if image.format != "PNG" or image.size != SIZE:
                    raise ValueError(f"Unexpected mask format or dimensions: {mask}")
                values = np.asarray(image)
                if values.ndim != 2:
                    raise ValueError(f"Expected a single-channel indexed or grayscale mask: {mask}")
                codes = set(np.unique(values).tolist()) - {0}
                if not codes or codes - taxonomy.keys():
                    raise ValueError(f"Empty mask or unrecognized reason code: {mask}: {codes}")
            sample_codes.update(codes)

        missing = [code for code in sample_codes if "_missing_" in taxonomy[code]["defect_name"]]
        if missing:
            region_count += 1
        reason_frequency.update(taxonomy[code]["defect_name"] for code in sample_codes)
        label_count[len(sample_codes)] += 1
    if seen_masks != set(masks_root.glob("*/*/*.png")):
        raise ValueError("Some masks did not match a test photo by its exact stem.")
    return {
        "mask_png_files": len(seen_masks),
        "masked_test_images": sum(label_count.values()),
        "images_with_one_reason": label_count[1],
        "images_with_multiple_reasons": sum(count for k, count in label_count.items() if k > 1),
        "observed_reasons": len(reason_frequency),
        "images_with_missing_components": region_count,
    }


def check_test_separation(records, thumbnails):
    by_digest = defaultdict(list)
    for record in records:
        by_digest[record["pixel_sha256"]].append(record)
    exact = []
    for group in by_digest.values():
        if len({record["split"] for record in group}) > 1:
            exact.append([record["path"] for record in group])

    near = []
    pixels = np.stack(thumbnails).reshape(len(thumbnails), -1).astype(np.float64)
    squared = np.einsum("ij,ij->i", pixels, pixels)
    for split_a, split_b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        left = [i for i, record in enumerate(records) if record["split"] == split_a]
        right = [i for i, record in enumerate(records) if record["split"] == split_b]
        mse = (squared[left, None] + squared[None, right] - 2 * pixels[left] @ pixels[right].T)
        mse = np.maximum(mse, 0) / pixels.shape[1]
        for a, b in np.argwhere(mse <= NEAR_RMSE ** 2):
            i, j = left[a], right[b]
            if records[i]["pixel_sha256"] != records[j]["pixel_sha256"]:
                near.append({"first": records[i]["path"], "second": records[j]["path"],
                             "rmse": float(np.sqrt(mse[a, b]))})
    return exact, near


def image_audit(root, images):
    records, thumbnails = [], []
    for path in images:
        with Image.open(path) as image:
            if image.format != "PNG" or image.size != SIZE:
                raise ValueError(f"Unexpected image format or dimensions: {path}")
            rgb = image.convert("RGB")
            digest = sha256(rgb.tobytes()).hexdigest()
            miniature = rgb.resize((32, 32), Image.Resampling.LANCZOS)
            thumbnails.append(np.asarray(miniature, dtype=np.float32) / 255)
        records.append({"path": path.relative_to(root).as_posix(),
                        "split": path.parent.parent.name, "pixel_sha256": digest})
    return records, check_test_separation(records, thumbnails)


def audit(root, output, masks_only):
    images = image_inventory(root)
    inventory = verify_inventory(images)
    taxonomy = read_taxonomy(root)
    annotations = mask_audit(root, images, taxonomy)
    report = {"category": CATEGORY, "counts": inventory, "annotations": annotations,
              "taxonomy_codes": len(taxonomy), "image_dimensions": list(SIZE)}
    if masks_only:
        report["image_separation"] = "not run in masks-only mode"
    else:
        records, (exact, near) = image_audit(root, images)
        report["image_separation"] = {
            "exact_decoded_rgb_duplicate_groups": exact,
            "near_pairs": near,
            "near_thumbnail_rmse_max": NEAR_RMSE,
            "physical_item_and_batch_ids_verified": False,
        }
        if not exact and not near:
            save_result(output, "development_manifest.json", [r for r in records if r["split"] != "test"])
            save_result(output, "evaluation_manifest.json", [r for r in records if r["split"] == "test"])
    save_result(output, "reason_taxonomy.json", list(taxonomy.values()))
    save_result(output, "loco_audit.json", report)
    print(json.dumps(report, indent=2))
    if not masks_only and (exact or near):
        raise ValueError("Review cross-split duplicate candidates before fitting.")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("download", "audit"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/loco"))
    parser.add_argument("--output", type=Path, default=Path("lab01/reports"))
    parser.add_argument("--masks-only", action="store_true",
                        help="Check mask metadata and primary files by path, without decoding photos.")
    args = parser.parse_args()
    if args.action == "download":
        download(args.data_dir)
    else:
        audit(args.data_dir / CATEGORY, args.output, args.masks_only)


if __name__ == "__main__":
    main()
