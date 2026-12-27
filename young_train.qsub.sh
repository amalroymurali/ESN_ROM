#!/bin/bash -l
#$ -N openfan_esn
#$ -A Brunel_allocation
#$ -P Gold
#$ -l h_rt=02:00:00
#$ -l mem=2G
#$ -pe smp 8
#$ -cwd
#$ -j y
#$ -o young_train.$JOB_ID.out

set -euo pipefail

BASE="$HOME/Scratch/roymurali"
export TMPDIR="$BASE/.tmp"
export XDG_CACHE_HOME="$BASE/.cache"
export MPLCONFIGDIR="$BASE/.config/matplotlib"
export JAX_COMPILATION_CACHE_DIR="$BASE/.cache/jax"
export OMP_NUM_THREADS="${NSLOTS:-1}"
export OPENBLAS_NUM_THREADS="${NSLOTS:-1}"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$JAX_COMPILATION_CACHE_DIR" logs models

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

echo "Job $JOB_ID finished at $(date)"
