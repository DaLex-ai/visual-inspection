#!/bin/sh
set -eu
link_model() {
    filename=$1
    destination=$2
    for directory in /model-assets /demo-assets; do
        if [ -f "$directory/$filename" ]; then
            ln -sf "$directory/$filename" "$destination"
            return
        fi
    done
}

link_model models.pt /app/baseline/mvtec-bottle/results/models.pt
link_model checkpoint.pt /app/lab02/results/checkpoint.pt
exec "$@"
