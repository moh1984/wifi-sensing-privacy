#!/usr/bin/env bash
# End-to-end reproduction: download WiAR, preprocess, run all experiments, build tables, diagnostics and figures.
# CPU only. Expect roughly 1-1.5 h per seed for the main configurations on 2 cores (most time is CNN/LSTM training).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
mkdir -p data work results figures
# 1. Dataset (not redistributed here)
[ -d data/wiar ] || GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 https://github.com/linteresa/WiAR data/wiar
[ -d data/wiar_raw ] || python src/extract.py data/wiar/data data/wiar_raw
[ -f work/wiar.npz ] || python src/prep.py data/wiar_raw work/wiar.npz | tee results/prep_log.txt   # source of article Table 2
# 2. Experiments (seed 0: full grid; seed 1: full grid except the adaptive "none" job; seeds 2-4: main configurations)
ALL="static none csi_rand irshield beamdancer dp_noise dp_noise0 adv_pert keycloak keycloak_strong keycloak_nospatial keycloak_white"
scripts/run_seed.sh 0 $ALL
scripts/run_seed.sh 1 static keycloak csi_rand irshield beamdancer keycloak_strong dp_noise dp_noise0 adv_pert keycloak_nospatial keycloak_white
for S in 2 3 4; do scripts/run_seed.sh $S static keycloak keycloak_strong csi_rand irshield beamdancer; done
# 3. Tables, diagnostics, design-history reproduction, figures
cd src
python tables.py ../results
python diagnostics.py
python v1_reproduce.py
python pilot.py  > ../results/pilot_validation.txt
python pilot2.py > ../results/pilot2_validation.txt
python figures.py ../results ../figures
python fig1.py ../figures/fig1_architecture.png
echo "Done. Tables: results/tables.md  Figures: figures/"
