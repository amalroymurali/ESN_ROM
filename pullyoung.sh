#!/usr/bin/env bash
set -euo pipefail
mkdir -p logs models
rsync -avz young:~/Scratch/roymurali/openfan_rom_esn/logs/ ./logs/
rsync -avz young:~/Scratch/roymurali/openfan_rom_esn/models/prediction_outputs/ ./models/prediction_outputs/
