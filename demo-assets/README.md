# Demo checkpoints

These checkpoints were produced by the [bottle baseline](../baseline/mvtec-bottle/README.md) and [hardware kit experiment](../lab02/README.md). The bottle experiment used MVTec AD and the kit experiment used MVTec LOCO AD, both credited to MVTec Software GmbH. See the [MVTec AD terms](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) and [MVTec LOCO AD terms](https://www.mvtec.com/research-teaching/datasets/mvtec-loco-ad) for dataset use. The photographs shipped with the application are synthetic examples.

Git LFS pulls `models.pt` and `checkpoint.pt` into this directory. The worker verifies their pinned SHA-256 hashes before loading them. To verify the files directly, run `python -m scripts.prepare_assets --verify` from the repository root. The worker also obtains its initial ResNet-18 feature extractor through TorchVision.

Compose mounts these files read-only. Checkpoints installed in `model-assets/` from the original demo archive have precedence and are checked against the same digests.
