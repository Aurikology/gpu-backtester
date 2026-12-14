#!/usr/bin/env bash
# A/B for the launch block size of the shared-scan kernel on one binary. Arms alternate
# inside every run so drift hits all of them equally. Prints the sim_grouped span (kernel ms)
# and the sweep wall time, then each arm's full-grid checksum (block size must not move it).
# Usage: scripts/ab-block.sh [build-dir] [grid]   env: RUNS=5 BLOCKS="64 128 256 512" DATA=...
set -euo pipefail
BUILD=${1:-$HOME/build}
GRID=${2:-default}
SRC=$(cd "$(dirname "$0")/.." && pwd)
DATA=${DATA:-$SRC/data/nq_2019_2026.gbt}
BLOCKS=${BLOCKS:-"64 128 256 512"}
DATA_ARG=()
[ -f "$DATA" ] && DATA_ARG=(--data "$DATA")
k() {
  "$BUILD/gbt" sweep "${DATA_ARG[@]}" --grid "$GRID" --top 1 --block "$1" |
    awk '/^sim_grouped/{s=$4} / session simulations in /{w=$(NF-4)} END{printf "%7.2f ms (wall %s)", s, w}'
}
"$BUILD/gbt" sweep "${DATA_ARG[@]}" --grid "$GRID" --top 1 >/dev/null  # warm-up
echo "grid $GRID: sim_grouped span per block size"
for i in $(seq "${RUNS:-5}"); do
  line="run $i"
  for b in $BLOCKS; do line="$line   b$b $(k "$b")"; done
  echo "$line"
done
for b in $BLOCKS; do
  echo "checksum b$b $("$BUILD/gbt" bench "${DATA_ARG[@]}" --grid "$GRID" --variants 100000000 \
    --backends gpu --block "$b" --json | sed -n 's/.*"checksum":"\([0-9a-f]*\)".*/\1/p')"
done
