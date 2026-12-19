"""Fit and evaluate localization and exact count-based reasons on screw_bag."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import perf_counter

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
from PIL import Image
import torch

from keypoints import EXPECTED, HEIGHT, LABELS, PART_INDEX, PARTS, WIDTH
from keypoints import ComponentDetector, annotated, fit_detector, peaks, predict

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "baseline/mvtec-bottle"))
from models import PatchStatistics

SEED = 42
EPOCHS = 170
ALARM_RATE = 0.05
THRESHOLDS = tuple(np.arange(0.08, 0.91, 0.02).round(2))
MATCH_RADIUS = 12
LOCAL_SIZE = (224, 154)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def manifest(split):
    name = "evaluation" if split == "test" else "development"
    path = PROJECT / "lab01/reports" / f"{name}_manifest.json"
    hashes = read(path.with_name("manifest_sha256.json"))
    if digest(path) != hashes[path.name]:
        raise ValueError(f"Unrecognized revision of {path.name}")
    return [record for record in read(path) if record["split"] == split]


def load_images(root, records, size):
    images = []
    for record in records:
        with Image.open(root / record["path"]) as source:
            rgb = source.convert("RGB")
            if sha256(rgb.tobytes()).hexdigest() != record["pixel_sha256"]:
                raise ValueError(f"Image differs from the audited version: {record['path']}")
            images.append(np.asarray(rgb.resize(size, Image.Resampling.BILINEAR)))
    return torch.from_numpy(np.stack(images).transpose(0, 3, 1, 2).astype(np.float32) / 255)


def named_records(records, labels):
    by_path = {record["path"]: record for record in records}
    return [by_path[name] for name, _ in labels], torch.from_numpy(np.stack([p for _, p in labels]))


def center_metrics(predictions, points, thresholds):
    stats = {}
    for i, part in enumerate(PARTS):
        tp = fp = fn = 0
        for sample, truth in zip(predictions, points):
            remaining = truth[np.array(PART_INDEX) == i].tolist()
            for point in sample[part]:
                if point["confidence"] < thresholds[part]:
                    continue
                distances = [(point["x"] - x)**2 + (point["y"] - y)**2 for x, y in remaining]
                if distances and min(distances) <= MATCH_RADIUS**2:
                    tp += 1
                    remaining.pop(int(np.argmin(distances)))
                else:
                    fp += 1
            fn += len(remaining)
        stats[part] = {"tp": tp, "fp": fp, "fn": fn, "f1": 2 * tp / max(1, 2 * tp + fp + fn)}
    return stats


def calibrate_part_thresholds(predictions, annotated_points):
    thresholds = {}
    for part in PARTS:
        thresholds[part] = max(THRESHOLDS, key=lambda cutoff: (
            center_metrics(predictions, annotated_points, dict.fromkeys(PARTS, cutoff))[part]["f1"],
            cutoff,
        ))
    return thresholds


def components(predicted, thresholds):
    return {part: [point for point in samples if point["confidence"] >= thresholds[part]]
            for part, samples in predicted.items()}


def part_anomaly_evidence(points, thresholds):
    """Score using evidence both for an extra part and against an expected part."""
    evidence = {}
    for part, expected_count in EXPECTED.items():
        scores = [p["confidence"] for p in points[part]]
        cutoff = thresholds[part]
        weakest_required = scores[expected_count - 1] if len(scores) >= expected_count else 0.0
        strongest_extra = scores[expected_count] if len(scores) > expected_count else 0.0
        missing = (cutoff - weakest_required) / cutoff
        extra = (strongest_extra - cutoff) / (1 - cutoff)
        evidence[part] = max(missing, extra)
    return evidence


@torch.inference_mode()
def get_maps(patch_model, images, params, device):
    tensors = {key: value.to(device) for key, value in params.items()}
    return torch.cat([patch_model.anomaly_maps(batch.to(device), tensors).cpu()
                      for batch in images.split(12)]).numpy()


@torch.inference_mode()
def fit_patch_statistics(patch_model, images, device):
    total = total_square = None
    count = 0
    for batch in images.split(12):
        features = patch_model.features(batch.to(device)).cpu().double()
        summed = features.sum(dim=0)
        squared = features.square().sum(dim=0)
        total = summed if total is None else total + summed
        total_square = squared if total_square is None else total_square + squared
        count += len(features)
    mean = total / count
    variance = (total_square / count - mean.square()).clamp_min(0)
    pooled = variance.mean(dim=(1, 2), keepdim=True)
    return {"mean": mean.float(), "variance": (0.85 * variance + 0.15 * pooled).clamp_min(0.001).float()}


def local_score(maps):
    values = maps.reshape(len(maps), -1)
    k = max(1, values.shape[1] // 100)
    return np.partition(values, -k, axis=1)[:, -k:].mean(axis=1)


def calibrate_scores(candidates, local_maps, thresholds_by_part):
    validation = [part_anomaly_evidence(points, thresholds_by_part) for points in candidates]

    def upper_tail(values):
        return float(np.quantile(values, 1 - ALARM_RATE, method="higher"))

    margins = {part: upper_tail([row[part] for row in validation]) for part in PARTS}
    count_scores = np.array([max(row[part] - margins[part] for part in PARTS) for row in validation])
    baseline_scores = local_score(local_maps)
    normalizers = {"local": max(upper_tail(baseline_scores), 0.01),
                   "composition": max(0.10, max(margins.values()))}
    fused = np.maximum(baseline_scores / normalizers["local"],
                       1 + count_scores / normalizers["composition"])
    return {
        "reason_margins": margins,
        "normalizers": normalizers,
        "alarm_thresholds": {"local": upper_tail(baseline_scores),
                             "composition": upper_tail(count_scores),
                             "combined": upper_tail(fused)},
    }


def fit(root, output, device):
    started = perf_counter()
    train, validation = manifest("train"), manifest("validation")
    train_records, points = named_records(train, annotated("train"))
    val_records, val_points = named_records(validation, annotated("validation"))
    train_imgs = load_images(root, train_records, (WIDTH, HEIGHT))
    val_imgs = load_images(root, validation, (WIDTH, HEIGHT))
    val_index = {record["path"]: i for i, record in enumerate(validation)}
    label_indices = [val_index[record["path"]] for record in val_records]

    model, losses = fit_detector(train_imgs, points, val_imgs[label_indices], val_points, EPOCHS, device, SEED)
    all_candidates = [peaks(prob, 0.01) for prob in predict(model, val_imgs, device)]
    labelled_candidates = [all_candidates[i] for i in label_indices]
    thresholds = calibrate_part_thresholds(labelled_candidates, val_points.numpy())
    val_centers = center_metrics(labelled_candidates, val_points.numpy(), thresholds)
    val_counts = [
        all(len(items) == EXPECTED[part] for part, items in components(sample, thresholds).items())
        for sample in all_candidates
    ]
    print("component validation", val_centers, sum(val_counts), "of", len(val_counts),
          "complete counts correct", flush=True)

    baseline = PatchStatistics().to(device)
    norm_train = load_images(root, train, LOCAL_SIZE)
    patch_params = fit_patch_statistics(baseline, norm_train, device)
    patch_val = load_images(root, validation, LOCAL_SIZE)
    val_maps = get_maps(baseline, patch_val, patch_params, device)
    calibration = calibrate_scores(all_candidates, val_maps, thresholds)
    config = {
        "version": 1, "seed": SEED, "epochs": EPOCHS, "torch_version": torch.__version__,
        "device": str(device), "thresholds_by_part": thresholds,
        **calibration, "best_epoch": int(np.argmin(losses)) + 1,
        "loss_history": losses, "target_normal_alert_rate": ALARM_RATE,
        "normal_validation_count": len(validation), "validation_exact_count": sum(val_counts),
        "labelled_train_images": len(train_imgs), "labelled_validation_images": len(val_points),
        "validation_center_metrics": val_centers, "fit_seconds": perf_counter() - started,
        "label_sha256": digest(LABELS),
        "heatmap_max": float(np.quantile(val_maps, 0.999)),
    }
    output.mkdir(parents=True, exist_ok=True)
    torch.save({"detector": model.cpu().state_dict(), "patch": patch_params}, output / "checkpoint.pt")
    config["checkpoint_sha256"] = digest(output / "checkpoint.pt")
    save(output / "fit.json", config)


def load_models(output, device):
    config = read(output / "fit.json")
    if config["checkpoint_sha256"] != digest(output / "checkpoint.pt"):
        raise ValueError("Weights changed since training and calibration.")
    weights = torch.load(output / "checkpoint.pt", map_location="cpu", weights_only=True)
    model = ComponentDetector().to(device)
    model.load_state_dict(weights["detector"])
    return config, model, PatchStatistics().to(device), weights["patch"]


def reason_predictions(parts, evidence, allowed):
    reasons = []
    for part, expected in EXPECTED.items():
        points = parts[part]
        difference = len(points) - expected
        if difference == 0 or evidence[part] <= 0:
            continue
        quantity = abs(difference)
        noun = part + ("s" if quantity > 1 else "")
        code = f"{quantity}_{'additional' if difference > 0 else 'missing'}_{noun}"
        if code not in allowed:
            continue
        location = ({"kind": "component_candidates", "centers": points}
                    if difference > 0 else {"kind": "whole_package"})
        reasons.append({"code": code, "evidence": location})
    return reasons


def summarize_predictions(probabilities, maps, config, allowed):
    result = []
    threshold = config["alarm_thresholds"]
    for probability, local in zip(probabilities, local_score(maps)):
        proposals = peaks(probability, 0.01)
        parts = components(proposals, config["thresholds_by_part"])
        evidence = part_anomaly_evidence(proposals, config["thresholds_by_part"])
        evidence = {part: value - config["reason_margins"][part] for part, value in evidence.items()}
        composition_score = max(evidence.values())
        values = {
            "local": float(local),
            "composition": composition_score,
            "combined": max(float(local) / config["normalizers"]["local"],
                            1 + composition_score / config["normalizers"]["composition"]),
        }
        alarms = {name: score > threshold[name] for name, score in values.items()}
        needs_review = alarms["combined"]
        reasons = reason_predictions(parts, evidence, allowed) if needs_review else []
        reason_status = "predicted" if reasons else ("undetermined" if needs_review else "not_applicable")
        result.append({
            "status": "needs_review" if needs_review else "pass",
            "reason_status": reason_status,
            "scores": values, "alarms": alarms, "reasons": reasons,
            "counts": {part: len(points) for part, points in parts.items()},
            "parts": parts, "coordinates": {"width": WIDTH, "height": HEIGHT},
        })
    return result


def ground_truth(root, record, taxonomy):
    _, category, stem = Path(record["path"]).parts
    if category == "good":
        return {}
    targets = {}
    for file in sorted((root / "ground_truth" / category / Path(stem).stem).glob("*.png")):
        with Image.open(file) as image:
            if image.size != (1600, 1100):
                raise ValueError(f"Mask size changed after audit: {file}")
            values = np.asarray(image)
            for number in np.unique(values):
                if number:
                    code = taxonomy[int(number)]["defect_name"]
                    region = values == number
                    targets[code] = (targets[code] | region) if code in targets else region
    if not targets:
        raise ValueError(f"No reason masks for {record['path']}")
    return targets


def reason_metrics(stats, exact, defective_exact, covered, count, defective_count, paired):
    by_type = {}
    for code, (tp, fp, fn) in stats.items():
        by_type[code] = {"tp": tp, "fp": fp, "fn": fn, "support": tp + fn,
                         "f1": 2 * tp / max(1, 2 * tp + fp + fn)}
    totals = np.array(list(stats.values())).sum(axis=0)
    tp, fp, fn = (int(value) for value in totals)
    supported = [row["f1"] for code, row in by_type.items()
                 if "_additional_" in code or "_missing_" in code]
    return {"micro_f1": 2 * tp / max(1, 2 * tp + fp + fn),
            "macro_f1": float(np.mean([row["f1"] for row in by_type.values()])),
            "macro_f1_count_based_reasons": float(np.mean(supported)) or 0.0,
            "exact_match_all": exact / count, "exact_match_defective": defective_exact / defective_count,
            "coverage_on_defective": covered / defective_count,
            "additional_part_reason_and_location": paired, "by_type": by_type}


def evaluate(root, output, device):
    from sklearn.metrics import average_precision_score, roc_auc_score

    config, model, patch_model, params = load_models(output, device)
    taxonomy_config = PROJECT / "lab01/reports/reason_taxonomy.json"
    taxonomy_hash = read(taxonomy_config.with_name("manifest_sha256.json"))[taxonomy_config.name]
    if digest(taxonomy_config) != taxonomy_hash:
        raise ValueError("Changed reason taxonomy.")
    taxonomy = {row["pixel_value"]: row for row in read(taxonomy_config)}
    allowed = {row["defect_name"] for row in taxonomy.values()}
    save(output / "evaluation_protocol.json", {
        "checkpoint_sha256": config["checkpoint_sha256"],
        "calibration_sha256": digest(output / "fit.json"),
        "evaluation_code_sha256": digest(Path(__file__)),
        "component_code_sha256": digest(Path(__file__).with_name("keypoints.py")),
        "evaluation_manifest_sha256": digest(PROJECT / "lab01/reports/evaluation_manifest.json"),
    })
    test = manifest("test")
    images = load_images(root, test, (WIDTH, HEIGHT))
    local_images = load_images(root, test, LOCAL_SIZE)
    maps = get_maps(patch_model, local_images, params, device)
    rows = summarize_predictions(predict(model, images, device), maps, config, allowed)

    stats = {code: [0, 0, 0] for code in sorted(allowed)}
    paired = {"correct_reason_and_center": 0, "correct_reason_and_neighborhood": 0,
              "neighborhood_radius_at_320x220": 10, "positive_additional_part_reasons": 0}
    diagnostic_radius = paired["neighborhood_radius_at_320x220"] * 5
    offset_y, offset_x = np.ogrid[-diagnostic_radius:diagnostic_radius + 1,
                                 -diagnostic_radius:diagnostic_radius + 1]
    disk = offset_x**2 + offset_y**2 <= diagnostic_radius**2
    exact = defective_exact = covered = 0
    pixel_truth, pixel_scores = [], []
    for index, (row, record) in enumerate(zip(rows, test)):
        target = ground_truth(root, record, taxonomy)
        found = {reason["code"]: reason["evidence"] for reason in row["reasons"]}
        row["image"] = record["path"]
        row["ground_truth_reasons"] = sorted(target)
        row["group"] = Path(record["path"]).parts[1]
        exact += set(target) == set(found)
        defective_exact += bool(target) and set(target) == set(found)
        covered += bool(target) and bool(found)
        for code in target.keys() | found.keys():
            stats[code][0] += code in target and code in found
            stats[code][1] += code not in target
            stats[code][2] += code not in found
        for code, region in target.items():
            if "_additional_" not in code:
                continue
            paired["positive_additional_part_reasons"] += 1
            centers = found.get(code, {}).get("centers", [])
            positions = [(min(1099, round(p["y"] * 1100 / HEIGHT)),
                          min(1599, round(p["x"] * 1600 / WIDTH))) for p in centers]
            if any(region[y, x] for y, x in positions):
                paired["correct_reason_and_center"] += 1
            if positions:
                padded = np.pad(region, diagnostic_radius)
                size = 2 * diagnostic_radius + 1
                if any(np.any(padded[y:y + size, x:x + size] & disk) for y, x in positions):
                    paired["correct_reason_and_neighborhood"] += 1
        if row["group"] != "logical_anomalies":
            if target:
                union = np.logical_or.reduce(list(target.values()))
                label = Image.fromarray(union).resize(LOCAL_SIZE, Image.Resampling.NEAREST)
                pixel_truth.append(np.asarray(label))
            else:
                pixel_truth.append(np.zeros(maps.shape[1:], dtype=bool))
            pixel_scores.append(maps[index])

    groups = np.array([row["group"] for row in rows])
    normal = groups == "good"
    metrics = {
        "normal_test_count": int(normal.sum()),
        "test_count": len(rows),
        "structural_local_pixel_ap": average_precision_score(
            np.stack(pixel_truth).ravel(), np.stack(pixel_scores).ravel()),
        "detection": {},
    }
    for name in config["alarm_thresholds"]:
        values = np.array([row["scores"][name] for row in rows])
        alarms = np.array([row["alarms"][name] for row in rows])
        method = {"false_alarms": int(alarms[normal].sum())}
        for group in ("structural_anomalies", "logical_anomalies"):
            positive = groups == group
            subset = positive | normal
            method[group] = {
                "auroc_vs_good": roc_auc_score(positive[subset], values[subset]),
                "ap_vs_good": average_precision_score(positive[subset], values[subset]),
                "detected": int(alarms[positive].sum()), "count": int(positive.sum()),
            }
        metrics["detection"][name] = method
    metrics["reasons"] = reason_metrics(stats, exact, defective_exact, covered, len(rows),
                                        int((~normal).sum()), paired)
    save(output / "metrics.json", metrics)
    save(output / "predictions.json", rows)
    render_examples(output, rows, root, maps, taxonomy, config)
    print(json.dumps(metrics, indent=2), flush=True)


def render_examples(output, rows, root, maps, taxonomy, config):
    import matplotlib
    from textwrap import fill

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    options = [
        ("Additional part", lambda row: any("_additional_" in code for code in row["ground_truth_reasons"])),
        ("Missing part", lambda row: any("_missing_" in code for code in row["ground_truth_reasons"])),
        ("Structural defect", lambda row: row["group"] == "structural_anomalies"),
    ]
    selected = []
    for title, predicate in options:
        candidates = [i for i, row in enumerate(rows) if predicate(row) and i not in selected]
        if title == "Structural defect":
            index = max(candidates, key=lambda i: rows[i]["scores"]["local"])
        else:
            def agreement(i):
                truth = set(rows[i]["ground_truth_reasons"])
                predicted = {reason["code"] for reason in rows[i]["reasons"]}
                return (truth == predicted, len(truth & predicted), -len(predicted - truth))

            index = max(candidates, key=agreement)
        selected.append(index)

    colors = {"long_screw":"#0df3e0", "short_screw":"#ffe081", "nut":"#6fed83", "washer":"#fc88de"}
    figure, axes = plt.subplots(3, 3, figsize=(13, 12))
    for line, (index, (title, _)) in enumerate(zip(selected, options)):
        row = rows[index]
        mask = ground_truth(root, {"path": row["image"]}, taxonomy)
        truth = np.logical_or.reduce(list(mask.values()))
        with Image.open(root / row["image"]) as photo:
            rgb = np.asarray(photo.resize((WIDTH, HEIGHT)).convert("RGB"))
        axes[line, 0].imshow(rgb)
        axes[line, 1].imshow(np.asarray(Image.fromarray(truth).resize((WIDTH, HEIGHT))))
        axes[line, 2].imshow(rgb)
        for part, points in row["parts"].items():
            for pt in points:
                axes[line, 0].scatter(pt["x"], pt["y"], s=25,
                                      facecolors="none", edgecolors=colors[part])
        local_map = Image.fromarray(maps[index]).resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR)
        limit = max(config["heatmap_max"], 0.01)
        alpha = np.clip(np.asarray(local_map) / limit, 0, 1) * 0.8
        axes[line, 2].imshow(local_map, cmap="magma", alpha=alpha, vmin=0, vmax=limit)
        for axis in axes[line]:
            axis.set_xticks([])
            axis.set_yticks([])
        exact = ", ".join(item["code"] for item in row["reasons"]) or "undetermined"
        caption = fill("Prediction: " + exact.replace("_", " "), 47)
        axes[line, 0].set_xlabel(f"{title} · {row['image'].split('/')[-1]}\n{caption}", fontsize=9)
        axes[line, 1].set_xlabel(fill(", ".join(row["ground_truth_reasons"]).replace("_", " "), 45), fontsize=9)
    for axis, title in zip(axes[0], ["Predicted component centres", "Reference mask", "Local anomaly score"]):
        axis.set_title(title)
    figure.suptitle("MVTec LOCO AD · screw_bag · selected test examples")
    figure.tight_layout(h_pad=2.6)
    figure.savefig(output / "examples.png", dpi=135)
    plt.close(figure)


def predict_image(image_path, output, device):
    config, model, patch_model, params = load_models(output, device)
    taxonomy = read(PROJECT / "lab01/reports/reason_taxonomy.json")
    with Image.open(image_path) as source:
        rgb = source.convert("RGB")

    def image_tensor(size):
        image = np.asarray(rgb.resize(size, Image.Resampling.BILINEAR))
        return torch.from_numpy(image.transpose(2, 0, 1)[None].astype(np.float32) / 255)

    maps = get_maps(patch_model, image_tensor(LOCAL_SIZE), params, device)
    row, = summarize_predictions(predict(model, image_tensor((WIDTH, HEIGHT)), device), maps,
                                 config, {x["defect_name"] for x in taxonomy})
    row["local_heatmap"] = {"width": LOCAL_SIZE[0], "height": LOCAL_SIZE[1], "max_display": config["heatmap_max"],
                            "values": maps[0].tolist()}
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["fit", "evaluate", "predict"])
    parser.add_argument("--data-dir", type=Path, default=Path("data/loco"))
    parser.add_argument("--output", type=Path, default=Path("lab02/results"))
    parser.add_argument("--device", choices=["cpu", "cuda"])
    parser.add_argument("--image", type=Path)
    parser.add_argument("--json", type=Path, help="Destination for predict result")
    args = parser.parse_args()
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if args.stage == "fit":
        fit(args.data_dir / "screw_bag", args.output, device)
    elif args.stage == "evaluate":
        evaluate(args.data_dir / "screw_bag", args.output, device)
    else:
        if args.image is None or args.json is None:
            parser.error("predict requires --image and --json")
        save(args.json, predict_image(args.image, args.output, device))


if __name__ == "__main__":
    main()
