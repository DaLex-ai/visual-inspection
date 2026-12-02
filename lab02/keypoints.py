"""A compact heatmap detector trained on component centres from normal photographs."""
import csv
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

PARTS = ("long_screw", "short_screw", "nut", "washer")
EXPECTED = dict(zip(PARTS, (1, 1, 2, 2)))
PART_INDEX = (0, 1, 2, 2, 3, 3)
WIDTH, HEIGHT = 320, 220
STRIDE = 4
LABELS = Path(__file__).with_name("normal_keypoints.csv")


def annotated(split):
    with LABELS.open(newline="", encoding="utf-8") as source:
        return [
            (f"{split}/good/{row['id']}.png", np.array([
                [float(row[f"{label}_x"]), float(row[f"{label}_y"])]
                for label in ("long", "short", "nut1", "nut2", "washer1", "washer2")
            ], dtype=np.float32))
            for row in csv.DictReader(source) if row["split"] == split
        ]


def conv(in_channels, out_channels, stride=1):
    groups = 4
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
        nn.GroupNorm(groups, out_channels),
        nn.ReLU(),
    )


class ComponentDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.high = nn.Sequential(conv(3, 16, 2), conv(16, 24, 2), conv(24, 24))
        self.middle = nn.Sequential(conv(24, 32, 2), conv(32, 32))
        self.low = nn.Sequential(conv(32, 48, 2), conv(48, 48), conv(48, 48))
        self.head = nn.Sequential(conv(24 + 32 + 48, 32), conv(32, 24), nn.Conv2d(24, 4, 1))

    def forward(self, image):
        high = self.high(image)
        middle = self.middle(high)
        low = self.low(middle)
        features = [high, *(F.interpolate(layer, size=high.shape[-2:], mode="bilinear",
                                          align_corners=False) for layer in (middle, low))]
        return self.head(torch.cat(features, dim=1))


def transform(images, points, generator):
    size = torch.tensor([WIDTH, HEIGHT], dtype=points.dtype)
    batch = len(images)
    theta = torch.eye(2, 3).expand(batch, 2, 3).clone()
    rand = torch.rand(batch, 6, generator=generator)
    angle = (rand[:, 0] - 0.5) * 0.78
    scale = 0.91 + rand[:, 1] * 0.18
    theta[:, 0, 0] = angle.cos() * scale
    theta[:, 1, 1] = theta[:, 0, 0]
    theta[:, 0, 1] = -angle.sin() * scale * HEIGHT / WIDTH
    theta[:, 1, 0] = angle.sin() * scale * WIDTH / HEIGHT
    theta[:, :, 2] = (rand[:, 2:4] - 0.5) * 0.12
    grid = F.affine_grid(theta, images.shape, align_corners=False)
    altered = F.grid_sample(images, grid, padding_mode="border", align_corners=False)
    altered = altered * (0.85 + 0.30 * rand[:, 4, None, None, None])
    altered = (altered + (rand[:, 5, None, None, None] - 0.5) * 0.08).clamp(0, 1)
    normalized = (2 * points + 1) / size - 1
    inverse = torch.linalg.inv(theta[:, :, :2])
    moved = torch.einsum("bij,bnj->bni", inverse, normalized - theta[:, None, :, 2])
    return altered, ((moved + 1) * size - 1) / 2


def heatmaps(points):
    x = torch.arange(WIDTH // STRIDE, dtype=points.dtype) * STRIDE
    y = torch.arange(HEIGHT // STRIDE, dtype=points.dtype) * STRIDE
    squared = (x[None, None, None, :] - points[:, :, 0, None, None]).square()
    squared = squared + (y[None, None, :, None] - points[:, :, 1, None, None]).square()
    kernels = torch.exp(-squared / (2 * 4.4 ** 2))
    return torch.stack(
        [kernels[:, [j for j, cls in enumerate(PART_INDEX) if cls == i]].amax(dim=1)
         for i in range(len(PARTS))], dim=1,
    )


def fit_detector(train, points, validation, val_points, epochs, device, seed):
    model = ComponentDetector().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    generator = torch.Generator().manual_seed(seed)
    best_loss = float("inf")
    history = []
    val_target = heatmaps(val_points).to(device)

    def loss(images, targets):
        logits = model(images)
        errors = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        # A visible part is a hard negative for competing part types.
        object_neighborhood = targets.amax(dim=1, keepdim=True)
        return (errors * (1 + 32 * targets + 48 * object_neighborhood)).mean()

    for epoch in range(1, epochs + 1):
        model.train()
        for indices in torch.randperm(len(train), generator=generator).split(6):
            images, adjusted = transform(train[indices], points[indices], generator)
            optimizer.zero_grad()
            loss(images.to(device), heatmaps(adjusted).to(device)).backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            val_loss = loss(validation.to(device), val_target).item()
        history.append(val_loss)
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {key: tensor.detach().cpu().clone() for key, tensor in model.state_dict().items()}
        if epoch % 10 == 0:
            print(f"keypoints epoch {epoch}/{epochs} | validation loss {val_loss:.4f}", flush=True)
    model.load_state_dict(best_state)
    return model, history


@torch.inference_mode()
def predict(model, images, device):
    model.eval()
    return torch.cat([model(batch.to(device)).sigmoid().cpu() for batch in images.split(12)])


def peaks(probability, minimum):
    pooled = F.max_pool2d(probability[None], 5, stride=1, padding=2)[0]
    candidates = torch.nonzero((probability == pooled) & (probability >= minimum))
    by_part = {part: [] for part in PARTS}
    for i, y, x in candidates.tolist():
        by_part[PARTS[i]].append({
            "x": x * STRIDE, "y": y * STRIDE, "confidence": float(probability[i, y, x]),
        })
    for family in (PARTS[:2], PARTS[2:]):
        candidates = sorted(
            ((part, point) for part in family for point in by_part[part]),
            key=lambda candidate: -candidate[1]["confidence"],
        )
        for part in family:
            by_part[part] = []
        kept = []
        for part, point in candidates:
            if all((point["x"] - other["x"])**2 + (point["y"] - other["y"])**2 > 12**2
                   for other in kept):
                by_part[part].append(point)
                kept.append(point)
    return by_part

