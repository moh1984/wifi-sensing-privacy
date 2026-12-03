#!/usr/bin/env bash
# Run experiment jobs for one seed. Resumable: finished jobs (results/<seed>_<job>.json) are skipped.
# Usage: scripts/run_seed.sh SEED JOB [JOB ...]
set -euo pipefail
cd "$(dirname "$0")/../src"
S=$1; shift
for J in "$@"; do
  [ -f "../results/${S}_${J}.json" ] && { echo "skip ${S}_${J}"; continue; }
  echo "running seed=${S} job=${J}"
  python run.py ../work/wiar.npz ../results "$S" "$J" > "../results/log_${S}_${J}.txt" 2>&1
done
