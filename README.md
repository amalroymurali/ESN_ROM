# ESN_ROM

Autonomous Echo State Network (ESN) reduced-order modeling for open-fan aeroacoustics (JAX `float64`).

## Cluster Rules (Young HPC)

1. **Strict directory isolation:** Keep all code, environments (`madhavam`), caches, data, and outputs strictly inside `~/Scratch/roymurali/`. Never modify shared directories or files outside `~/Scratch/roymurali/`.
2. **Never run compute on login nodes:** Always submit training, preprocessing, and prediction via SGE batch scheduling:

```bash
cd ~/Scratch/roymurali/openfan_rom_esn
qsub young_train.qsub.sh
qstat -u $USER
```
