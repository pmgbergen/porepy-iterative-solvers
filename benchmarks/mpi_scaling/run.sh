#!/bin/bash
# One run of the scaling study with a memory watchdog.
# Usage: run.sh NUM_RANKS CELL_SIZE OUTPUT_DIR [extra arguments of run_case.py]
# Needs PORE_PATH (PYTHONPATH for porepy and pp_solvers) and optionally MPIEXEC.
here="$(cd "$(dirname "$0")" && pwd)"
n="$1" h="$2" out="$3"
shift 3
mkdir -p "$out"
export PYTHONPATH="${PORE_PATH:+$PORE_PATH:}$PYTHONPATH"
# One thread per rank, so that ranks do not compete for cores.
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
name="n${n}_h${h}"
cd "$out" || exit 1
"${MPIEXEC:-mpiexec}" -n "$n" python "$here/run_case.py" \
  --cell-size "$h" --out "$name.json" "$@" > "$name.log" 2>&1 &
job=$!
# Kill the run before the machine runs out of memory (there may be no swap).
min_free=1000000
while kill -0 $job 2>/dev/null; do
  free_gb=$(awk '/MemAvailable/ {printf "%d", $2 / 1048576}' /proc/meminfo)
  [ "$free_gb" -lt "$min_free" ] && min_free=$free_gb
  if [ "$free_gb" -lt "${MIN_FREE_GB:-2}" ]; then
    echo "watchdog: only ${free_gb} GB available, killing $name" >> "$name.log"
    kill $job
    break
  fi
  sleep 1
done
wait $job
status=$?
echo "$name exit $status, lowest available memory ${min_free} GB"
exit $status
