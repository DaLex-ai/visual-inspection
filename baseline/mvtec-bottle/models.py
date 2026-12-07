"""Two anomaly detectors fitted exclusively on normal photographs."""
import copy

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, resnet18


class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 4, 4, stride=2, padding=1),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(4, 32, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 32, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(16, 3, 4, stride=2, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, images):
        return self.decoder(self.encoder(images))

    def anomaly_maps(self, images):
        return (images - self(images)).abs().mean(dim=1)


def fit_autoencoder(model, train, val, epochs, batch_size, device, seed):
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    order = torch.Generator().manual_seed(seed)
    best_loss = float("inf")
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for indices in torch.randperm(len(train), generator=order).split(batch_size):
            images = train[indices].to(device)
            optimizer.zero_grad()
            loss = F.l1_loss(model(images), images)
            loss.backward()
            optimizer.step()
            train_loss += float(loss.detach()) * len(images)
        model.eval()
        with torch.inference_mode():
            val_loss = sum(
                float(model.anomaly_maps(batch.to(device)).mean()) * len(batch)
                for batch in val.split(batch_size)
            ) / len(val)
        history.append({"epoch": epoch, "train_mae": train_loss / len(train), "val_mae": val_loss})
        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
        print(f"epoch {epoch:02d}/{epochs} | val MAE {val_loss:.5f}", flush=True)
    model.load_state_dict(best_state)
    return best_epoch, history


class PatchStatistics(nn.Module):
    """Fit a diagonal Gaussian on normal CNN features at each spatial position."""

    def __init__(self):
        super().__init__()
        network = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        self.stem = nn.Sequential(network.conv1, network.bn1, network.relu, network.maxpool)
        self.layer1 = network.layer1
        self.layer2 = network.layer2
        self.requires_grad_(False).eval()
        self.register_buffer("rgb_mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer("rgb_std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])

    def features(self, images):
        shallow = self.layer1(self.stem((images - self.rgb_mean) / self.rgb_std))
        deeper = self.layer2(shallow)
        deeper = F.interpolate(deeper, size=shallow.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat([shallow, deeper], dim=1)

    @torch.inference_mode()
    def fit(self, images, batch_size, device):
        features = torch.cat([self.features(batch.to(device)).cpu() for batch in images.split(batch_size)])
        mean = features.mean(dim=0)
        local_variance = features.var(dim=0, unbiased=False)
        pooled_variance = local_variance.mean(dim=(1, 2), keepdim=True)
        variance = (0.85 * local_variance + 0.15 * pooled_variance).clamp_min_(0.001)
        return {"mean": mean, "variance": variance}

    def anomaly_maps(self, images, statistics):
        residual = self.features(images) - statistics["mean"]
        squared_distance = (residual.square() / statistics["variance"]).mean(dim=1)
        return F.interpolate(
            squared_distance[:, None], size=images.shape[-2:], mode="bilinear", align_corners=False
        )[:, 0]
