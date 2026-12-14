#!/bin/bash
# Submit all Zarr stores not built yet, as NCHAINS chains run one after the other
# (each store waits for the final step of the previous store in its chain), so that
# at most NCHAINS stores (NCHAINS x 10 load tasks) run at the same time.
# Run on the login node in the repository folder, with the anemoi profile:
#
#   source ~/etc/profile_anemoi.sh
#   scripts/submit_zarr_all.sh            # 2 chains, decades from the most recent back
#   scripts/submit_zarr_all.sh 3          # 3 chains
#   DRY=1 scripts/submit_zarr_all.sh      # only list what would be submitted
#
# Order: 2011-2020 of 0606, 1818, 0000, then 2001-2010, ... 1961-1970.
# A failed step exits with 100 (Eqw) and its chain stops there; the other chains go on.
# After fixing: qdel the held jobs of that chain and run this script again (finished
# stores are skipped). About 1.5 h per decade store.
set -euo pipefail
NCHAINS=${1:-2}
REPO=${NORA3_6H_REPO:-$HOME/projects/NORA3_postproc}
ROOT=${NORA3_ZARR_ROOT:-/lustre/storeB/project/metkl/klinogrid/archive/nora3/zarr}
MZ="python3 $REPO/scripts/make_zarr.py --root $ROOT ${NORA3_ZARR_ARGS:-}"

todo=()
for y in 2021 2011 2001 1991 1981 1971 1961; do
    for d in 0606 1818 0000; do
        eval "$($MZ paths "$d" "$y")"
        if [ -e "$FINAL/zarr.json" ]; then echo "done     $d $y"; else todo+=("$d $y"); fi
    done
done
echo "to build: ${#todo[@]} stores in $NCHAINS chains"
declare -a last
for i in "${!todo[@]}"; do
    c=$(( i % NCHAINS ))
    read -r d y <<< "${todo[$i]}"
    echo "chain $c: $d $y${last[$c]:+ (after job ${last[$c]})}"
    [ -n "${DRY:-}" ] && { last[$c]="?"; continue; }
    out=$(NORA3_ZARR_HOLD="${last[$c]:-}" "$REPO/scripts/submit_zarr.sh" "$d" "$y")
    echo "$out" | sed 's/^/    /'
    last[$c]=$(echo "$out" | awk '/^final/{print $2}')
done
