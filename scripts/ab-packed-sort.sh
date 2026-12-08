#!/usr/bin/env bash
# A/B for the packed-key host sort on one binary: alternate --tuple-sort and the default so
# drift hits both arms equally. Prints the "sort variants (host)" span and the sweep wall time.
# Usage: scripts/ab-packed-sort.sh [build-dir] [grid]     env: RUNS=7 DATA=data/nq_2019_2026.gbt
set -euo pipefail
BUILD=${1:-$HOME/build}
GRID=${2:-default}
SRC=$(cd "$(dirname "$0")/.." && pwd)
DATA=${DATA:-$SRC/data/nq_2019_2026.gbt}
DATA_ARG=()
[ -f "$DATA" ] && DATA_ARG=(--data "$DATA")
k() {
  "$BUILD/gbt" sweep "${DATA_ARG[@]}" --grid "$GRID" --top 1 "$@" |
    awk '/^sort variants/{s=$6} / session simulations in /{w=$(NF-4)} END{printf "%7.2f ms  (wall %s)", s, w}'
}
"$BUILD/gbt" sweep "${DATA_ARG[@]}" --grid "$GRID" --top 1 >/dev/null  # warm-up
echo "grid $GRID: sort variants (host) span"
for i in $(seq "${RUNS:-7}"); do
  printf 'run %d  tuple %s   packed %s\n' "$i" "$(k --tuple-sort)" "$(k)"
done
sum() { "$BUILD/gbt" bench "${DATA_ARG[@]}" --grid "$GRID" --variants 100000000 --backends gpu --json "$@" |
        sed -n 's/.*"checksum":"\([0-9a-f]*\)".*/\1/p'; }
echo "checksum tuple  $(sum --tuple-sort)"
echo "checksum packed $(sum)"
