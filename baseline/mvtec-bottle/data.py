"""Download, audit and partition the MVTec AD bottle category."""
import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image

MIRROR = "foersben/mvtec-ad"
REVISION = "c75b39616f84db43677bcc8228caaafaf5096d7f"
TEST_COUNTS = {"good": 20, "broken_large": 20, "broken_small": 22, "contamination": 21}
NEAR_RMSE = 2 / 255


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def download(destination):
    from huggingface_hub import HfApi, hf_hub_download
    from huggingface_hub.hf_api import RepoFile

    entries = HfApi().list_repo_tree(
        MIRROR, path_in_repo="bottle", recursive=True, repo_type="dataset", revision=REVISION
    )
    filenames = [entry.path for entry in entries if isinstance(entry, RepoFile)]

    def fetch(filename):
        hf_hub_download(
            repo_id=MIRROR, repo_type="dataset", revision=REVISION,
            filename=filename, local_dir=destination,
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        for index, _ in enumerate(pool.map(fetch, filenames), start=1):
            if index % 50 == 0 or index == len(filenames):
                print(f"Downloaded or cached {index}/{len(filenames)} files", flush=True)


def pixel_digest(rgb):
    return hashlib.sha256(f"{rgb.size}:RGB:".encode() + rgb.tobytes()).hexdigest()


def image_fingerprint(path):
    with Image.open(path) as source:
        if source.format != "PNG":
            raise ValueError(f"Expected a PNG image: {path}")
        rgb = source.convert("RGB")
        image_size = rgb.size
        digest = pixel_digest(rgb)
        thumbnail = np.asarray(rgb.resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32)
    return digest, thumbnail / 255, image_size


def audit(root, output, seed):
    files = sorted(root.glob("train/*/*.png")) + sorted(root.glob("test/*/*.png"))
    counts = Counter((path.parent.parent.name, path.parent.name) for path in files)
    expected = {("train", "good"): 209, **{("test", kind): n for kind, n in TEST_COUNTS.items()}}
    if counts != expected:
        raise ValueError(f"Unexpected image counts. Download the complete bottle category: {dict(counts)}")

    records, thumbnails, used_masks = [], [], set()
    for path in files:
        original_split = path.parent.parent.name
        kind = path.parent.name
        digest, thumbnail, size = image_fingerprint(path)
        thumbnails.append(thumbnail)
        relative_path = path.relative_to(root).as_posix()
        mask_path = None
        if original_split == "test" and kind != "good":
            mask = root / "ground_truth" / kind / f"{path.stem}_mask.png"
            with Image.open(mask) as source:
                pixels = np.asarray(source.convert("L"))
                if source.size != size or not np.any(pixels) or not np.isin(pixels, [0, 255]).all():
                    raise ValueError(f"Invalid binary mask: {mask}")
            used_masks.add(mask)
            mask_path = mask.relative_to(root).as_posix()
        records.append({"path": relative_path, "split": original_split, "kind": kind,
                        "mask": mask_path, "pixel_sha256": digest, "size": list(size)})
    if used_masks != set(root.glob("ground_truth/*/*.png")):
        raise ValueError("Unexpected masks with no corresponding defective image.")

    dev_count = sum(record["split"] == "train" for record in records)
    groups = list(range(dev_count))
    near_pairs = []
    cross_split_exact = []
    for i, j in combinations(range(len(records)), 2):
        if i >= dev_count:
            continue
        first, second = records[i], records[j]
        exact = first["pixel_sha256"] == second["pixel_sha256"]
        rmse = float(np.sqrt(np.mean((thumbnails[i] - thumbnails[j]) ** 2)))
        if exact and j >= dev_count:
            cross_split_exact.append([first["path"], second["path"]])
        if rmse <= NEAR_RMSE and not exact:
            near_pairs.append({"first": first["path"], "second": second["path"], "rmse": rmse})
        if j < dev_count and (exact or rmse <= NEAR_RMSE):
            group_to_merge = groups[j]
            groups = [groups[i] if group == group_to_merge else group for group in groups]

    group_order = np.random.default_rng(seed).permutation(sorted(set(groups)))
    group_counts = Counter(groups)
    val_groups = set()
    val_count = 0
    for group in group_order:
        if val_count >= 42:
            break
        val_groups.add(group)
        val_count += group_counts[group]
    if not 0 < val_count < dev_count:
        raise ValueError("Duplicate groups prevent a usable train/validation split.")
    for index, group in enumerate(groups):
        records[index]["split"] = "val" if group in val_groups else "train"

    partition = {record["path"]: record["split"] for record in records}
    report = {
        "seed": seed,
        "counts": dict(Counter(record["split"] for record in records)),
        "test_counts": TEST_COUNTS,
        "mask_count": len(used_masks),
        "mirror": MIRROR,
        "revision": REVISION,
        "near_duplicate_rule": "RMSE on 32x32 RGB thumbnails with pixel values in [0, 1]",
        "near_rmse_max": NEAR_RMSE,
        "exact_dev_test_pairs": cross_split_exact,
        "near_pairs_between_partitions": [
            pair for pair in near_pairs if partition[pair["first"]] != partition[pair["second"]]
        ],
        "limitations": "No verified batch or physical bottle IDs. Thumbnail matching is a heuristic.",
    }
    save_json(output / "audit.json", report)
    if cross_split_exact:
        raise ValueError("Identical decoded images span development and official test. See audit.json.")
    if report["near_pairs_between_partitions"]:
        raise ValueError("Review suspected cross-partition near duplicates in audit.json before fitting.")
    save_json(output / "split.json", records)
    return report


def load_images(root, records, side):
    images = []
    for record in records:
        with Image.open(root / record["path"]) as image:
            rgb = image.convert("RGB")
            if pixel_digest(rgb) != record["pixel_sha256"]:
                raise ValueError(f"Image changed after the audit: {record['path']}")
            images.append(np.asarray(rgb.resize((side, side), Image.Resampling.BILINEAR)))
    return np.stack(images).transpose(0, 3, 1, 2).astype(np.float32) / 255


def load_masks(root, records, side):
    masks = []
    for record in records:
        if record["mask"] is None:
            masks.append(np.zeros((side, side), dtype=bool))
        else:
            with Image.open(root / record["mask"]) as image:
                resized = image.convert("L").resize((side, side), Image.Resampling.NEAREST)
                masks.append(np.asarray(resized) > 0)
    return np.stack(masks)
