#!/bin/bash
# The whole study. Usage: run_study.sh OUTPUT_DIR [repetitions]
# See run.sh for the environment variables. Takes about 15 minutes per repetition on
# an 8-core machine and needs about 20 GB of free memory.
here="$(cd "$(dirname "$0")" && pwd)"
out="${1:?output directory}"
for rep in $(seq 1 "${2:-1}"); do
  # Strong scaling: the finest mesh (about 400k cells) on 1, 2, 4, 8 ranks.
  for n in 8 4 2 1; do
    bash "$here/run.sh" $n 0.0229 "$out/rep$rep"
  done
  # Weak scaling: about 50k cells per rank. The 8-rank case is the one above.
  bash "$here/run.sh" 1 0.08 "$out/rep$rep"
  bash "$here/run.sh" 2 0.04 "$out/rep$rep"
  bash "$here/run.sh" 4 0.03 "$out/rep$rep"
done
echo "study finished"
