#!/usr/bin/env bash
# Mobile-bandwidth-safe sync: pull ONLY lightweight numerical metrics, JSON summaries,
# archived YAML configs, and small text logs from Young (no bulky GIFs, PNGs, or model weights).
set -euo pipefail
mkdir -p logs models/prediction_outputs
rsync -avz --prune-empty-dirs \
  --include='*/' \
  --include='*.csv' \
  --include='*.json' \
  --include='*.yaml' \
  --include='latest_run.txt' \
  --include='young_train.*.out' \
  --exclude='*' \
  young:~/Scratch/roymurali/openfan_rom_esn/logs/ ./logs/

rsync -avz --prune-empty-dirs \
  --include='evaluation_summary.json' \
  --exclude='*' \
  young:~/Scratch/roymurali/openfan_rom_esn/models/prediction_outputs/ ./models/prediction_outputs/
