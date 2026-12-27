#!/bin/bash -l
# Young HPC SGE batch script — ALWAYS submit via: qsub young_train.qsub.sh
# NEVER run compute jobs directly on Young login nodes (login01/login02).
# All files, caches, and environments stay strictly inside ~/Scratch/roymurali/.
#$ -N openfan_esn
#$ -A Brunel_allocation
#$ -P Gold
#$ -l h_rt=01:00:00
#$ -l mem=2G
#$ -pe smp 8
#$ -cwd
#$ -j y
#$ -o logs/young_train.$JOB_ID.out

set -euo pipefail

if [ -z "${JOB_ID:-}" ]; then
  echo "ERROR: Do not run directly on a login node. Submit with: qsub young_train.qsub.sh" >&2
  exit 1
fi

BASE="$HOME/Scratch/roymurali"
export TMPDIR="$BASE/.tmp"
export XDG_CACHE_HOME="$BASE/.cache"
export MPLCONFIGDIR="$BASE/.config/matplotlib"
export JAX_COMPILATION_CACHE_DIR="$BASE/.cache/jax"
export OMP_NUM_THREADS="${NSLOTS:-8}"
export OPENBLAS_NUM_THREADS="${NSLOTS:-8}"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$JAX_COMPILATION_CACHE_DIR" logs models

echo "Job $JOB_ID started on compute node $(hostname) with ${NSLOTS:-1} slots at $(date)"

if ! command -v module >/dev/null 2>&1; then
  for modules_init in /etc/profile.d/modules.sh /usr/share/Modules/init/bash /etc/profile.d/lmod.sh; do
    if [ -r "$modules_init" ]; then
      source "$modules_init"
      break
    fi
  done
fi

module purge
module load python/miniconda3/24.3.0-0
source "$UCL_CONDA_PATH/etc/profile.d/conda.sh"
conda activate "$BASE/madhavam"

python -m scripts.preprocess
python -m scripts.train
python -m scripts.predict

echo "Job $JOB_ID finished cleanly at $(date)"
