#!/usr/bin/env bash
set -euo pipefail
rsync -avz --exclude '.git' --exclude 'madhavam' --exclude 'logs' --exclude 'models' --exclude 'data/processed' \
  ./ young:~/Scratch/roymurali/openfan_rom_esn/
