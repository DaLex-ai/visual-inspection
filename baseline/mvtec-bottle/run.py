"""Run the bottle inspection experiment in explicit audit, fit and test stages."""
import argparse
import hashlib
import json
import os
import platform
from pathlib import Path
from time import perf_counter

import numpy as np

from data import audit, download, load_images, load_masks, save_json

SEED = 42
SIDE = 128
BATCH_SIZE = 16
EPOCHS = 18
TOP_FRACTION = 0.01
NORMAL_PERCENTILE = 0.95


def manifest_digest(output):
    return hashlib.sha256((output / "split.json").read_bytes()).hexdigest()


def read_records(output, split):
    records = json.loads((output / "split.json").read_text(encoding="utf-8"))
    return [record for record in records if record["split"] == split]


def setup_torch():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    torch.manual_seed(SEED)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    torch.use_deterministic_algorithms(True)
    return torch


def predict_maps(images, model, device, statistics=None):
    import torch

    model.eval()
    with torch.inference_mode():
        return torch.cat([
            (model.anomaly_maps(batch.to(device)) if statistics is None else
             model.anomaly_maps(batch.to(device), statistics)).cpu()
            for batch in images.split(BATCH_SIZE)
        ]).numpy()


def image_scores(maps):
    scores = maps.reshape(len(maps), -1)
    k = max(1, int(scores.shape[1] * TOP_FRACTION))
    return np.partition(scores, -k, axis=1)[:, -k:].mean(axis=1)


def fit(root, output, requested_device):
    torch = setup_torch()
    import torchvision

    from models import Autoencoder, PatchStatistics, fit_autoencoder

    started = perf_counter()
    device = torch.device(requested_device or ("cuda" if torch.cuda.is_available() else "cpu"))
    train = torch.from_numpy(load_images(root, read_records(output, "train"), SIDE))
    val = torch.from_numpy(load_images(root, read_records(output, "val"), SIDE))
    autoencoder = Autoencoder().to(device)
    best_epoch, history = fit_autoencoder(autoencoder, train, val, EPOCHS, BATCH_SIZE, device, SEED)
    patches = PatchStatistics().to(device)
    statistics = patches.fit(train, BATCH_SIZE, device)
    val_maps = {
        "autoencoder": predict_maps(val, autoencoder, device),
        "patch_statistics": predict_maps(
            val, patches, device, {key: value.to(device) for key, value in statistics.items()}
        ),
    }
    torch.save({"autoencoder": autoencoder.cpu().state_dict(), "patch_statistics": statistics},
               output / "models.pt")
    save_json(output / "training.json", {
        "manifest_sha256": manifest_digest(output),
        "seed": SEED,
        "side": SIDE,
        "batch_size": BATCH_SIZE,
        "top_fraction": TOP_FRACTION,
        "normal_percentile": NORMAL_PERCENTILE,
        "resnet_weights": "ResNet18_Weights.IMAGENET1K_V1",
        "best_epoch": best_epoch,
        "history": history,
        "thresholds": {
            name: float(np.quantile(image_scores(maps), NORMAL_PERCENTILE))
            for name, maps in val_maps.items()
        },
        "heatmap_limits": {
            name: float(np.quantile(maps, 0.999)) for name, maps in val_maps.items()
        },
        "device": str(device),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "fit_seconds": round(perf_counter() - started, 2),
    })


def summarize(records, maps, masks, scores, threshold):
    from sklearn.metrics import average_precision_score, roc_auc_score

    kinds = np.array([record["kind"] for record in records])
    defective = kinds != "good"
    alerts = scores > threshold
    worst_normal = int(np.argmax(np.where(defective, -np.inf, scores)))
    easiest_to_miss = int(np.argmin(np.where(defective, scores, np.inf)))
    return {
        "image_average_precision": float(average_precision_score(defective, scores)),
        "image_auroc": float(roc_auc_score(defective, scores)),
        "pixel_average_precision": float(average_precision_score(masks.ravel(), maps.ravel())),
        "threshold": threshold,
        "false_alarms": int((alerts & ~defective).sum()),
        "normal_test_count": int((~defective).sum()),
        "detected_by_kind": {
            kind: {"detected": int(alerts[kinds == kind].sum()), "count": int((kinds == kind).sum())}
            for kind in sorted(set(kinds) - {"good"})
        },
        "highest_scoring_normal": records[worst_normal]["path"],
        "lowest_scoring_defect": records[easiest_to_miss]["path"],
    }


def plot_examples(output, records, images, masks, maps, summary, limits):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    selected = []
    for result in summary.values():
        for field in ("highest_scoring_normal", "lowest_scoring_defect"):
            path = result[field]
            if path not in selected:
                selected.append(path)
    for kind in ("broken_large", "broken_small", "contamination"):
        if not any(path.split("/")[1] == kind for path in selected):
            selected.append(next(record["path"] for record in records if record["kind"] == kind))
    by_path = {record["path"]: i for i, record in enumerate(records)}
    figure, axes = plt.subplots(len(selected), 4, figsize=(10, 2.25 * len(selected)), squeeze=False)
    for row, path in enumerate(selected):
        i = by_path[path]
        axes[row, 0].imshow(images[i].transpose(1, 2, 0))
        axes[row, 0].set_xlabel(path, fontsize=8)
        axes[row, 1].imshow(masks[i], cmap="gray", vmin=0, vmax=1)
        for column, (name, values) in enumerate(maps.items(), start=2):
            axes[row, column].imshow(values[i], cmap="magma", vmin=0, vmax=limits[name])
        for axis in axes[row]:
            axis.set_xticks([])
            axis.set_yticks([])
    for axis, title in zip(axes[0], ["Input", "Reference mask", "Autoencoder", "CNN patch statistics"]):
        axis.set_title(title, fontsize=11)
    figure.suptitle("MVTec AD · Bottle · fixed heatmap scale for each method")
    figure.tight_layout()
    figure.savefig(output / "heatmaps.png", dpi=155)
    plt.close(figure)


def load_checkpoint(output, requested_device):
    torch = setup_torch()
    from models import Autoencoder, PatchStatistics

    device = torch.device(requested_device or ("cuda" if torch.cuda.is_available() else "cpu"))
    training = json.loads((output / "training.json").read_text(encoding="utf-8"))
    if training["manifest_sha256"] != manifest_digest(output):
        raise ValueError("The split changed after fitting. Restore it or rerun fit.")
    if (training["side"], training["top_fraction"]) != (SIDE, TOP_FRACTION):
        raise ValueError("The scoring configuration differs from the fitted configuration.")
    state = torch.load(output / "models.pt", weights_only=True, map_location="cpu")
    autoencoder = Autoencoder().to(device)
    autoencoder.load_state_dict(state["autoencoder"])
    patches = PatchStatistics().to(device)
    statistics = {key: value.to(device) for key, value in state["patch_statistics"].items()}
    return torch, training, device, autoencoder, patches, statistics


def evaluate(root, output, requested_device):
    started = perf_counter()
    torch, training, device, autoencoder, patches, statistics = load_checkpoint(output, requested_device)
    records = read_records(output, "test")
    images = load_images(root, records, SIDE)
    masks = load_masks(root, records, SIDE)
    test = torch.from_numpy(images)
    maps = {"autoencoder": predict_maps(test, autoencoder, device),
            "patch_statistics": predict_maps(test, patches, device, statistics)}
    scores = {name: image_scores(values) for name, values in maps.items()}
    summary = {
        name: summarize(records, values, masks, scores[name], training["thresholds"][name])
        for name, values in maps.items()
    }
    save_json(output / "predictions.json", [
        {"path": record["path"], "kind": record["kind"],
         "scores": {name: float(values[index]) for name, values in scores.items()}}
        for index, record in enumerate(records)
    ])
    plot_examples(output, records, images, masks, maps, summary, training["heatmap_limits"])
    result = {
        "test_count": len(records),
        "anomaly_prevalence": sum(record["kind"] != "good" for record in records) / len(records),
        "positive_pixel_fraction": float(masks.mean()),
        "evaluation_seconds": round(perf_counter() - started, 2),
        "models": summary,
    }
    save_json(output / "metrics.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def predict(image_path, output, requested_device):
    import matplotlib
    from PIL import Image

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    torch, training, device, autoencoder, patches, statistics = load_checkpoint(output, requested_device)
    with Image.open(image_path) as source:
        image = np.asarray(source.convert("RGB").resize((SIDE, SIDE), Image.Resampling.BILINEAR))
    batch = torch.from_numpy(image.transpose(2, 0, 1)[None].astype(np.float32) / 255)
    maps = {"autoencoder": predict_maps(batch, autoencoder, device),
            "patch_statistics": predict_maps(batch, patches, device, statistics)}
    figure, axes = plt.subplots(1, 3, figsize=(9, 3.2))
    axes[0].imshow(image)
    axes[0].set_title("Input")
    result = {}
    for axis, (name, values) in zip(axes[1:], maps.items()):
        score = float(image_scores(values)[0])
        threshold = training["thresholds"][name]
        result[name] = {"score": score, "threshold": threshold, "alert": score > threshold}
        axis.imshow(image)
        axis.imshow(values[0], cmap="magma", vmin=0, vmax=training["heatmap_limits"][name], alpha=0.5)
        axis.set_title(f"{name.replace('_', ' ')}\nscore {score:.3g}")
    for axis in axes:
        axis.set_axis_off()
    figure.tight_layout()
    figure.savefig(output / "prediction.png", dpi=150)
    plt.close(figure)
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["download", "audit", "fit", "evaluate", "predict"])
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--device", choices=["cpu", "cuda"])
    parser.add_argument("--image", type=Path, help="Path to one photograph for predict")
    args = parser.parse_args()
    root = args.data_dir / "bottle"
    if args.stage == "download":
        download(args.data_dir)
    elif args.stage == "audit":
        print(json.dumps(audit(root, args.output, SEED), indent=2))
    elif args.stage == "fit":
        fit(root, args.output, args.device)
    elif args.stage == "evaluate":
        evaluate(root, args.output, args.device)
    else:
        if args.image is None:
            parser.error("predict requires --image")
        predict(args.image, args.output, args.device)


if __name__ == "__main__":
    main()
