#!/bin/sh
set -eu
if [ -f /model-assets/models.pt ]; then
    ln -sf /model-assets/models.pt /app/baseline/mvtec-bottle/results/models.pt
fi
if [ -f /model-assets/checkpoint.pt ]; then
    ln -sf /model-assets/checkpoint.pt /app/lab02/results/checkpoint.pt
fi
exec "$@"
