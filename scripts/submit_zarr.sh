#!/bin/bash
# Build the Zarr store of one day definition and decade with three chained SGE jobs:
# init -> load (array, NPARTS tasks) -> final (finalise, Zarr v3 with shards, check).
# Run on the login node, in the repository folder:
#
#   scripts/submit_zarr.sh 0606 2011          # decade 2011-2020 of definition 0606
#   scripts/submit_zarr.sh 0606 2021 6        # 2021-2026, 6 load tasks
#   for d in 0606 1818 0000; do scripts/submit_zarr.sh $d 2021; done
#   scripts/submit_zarr.sh 0606 2021 10 final # only the final step (the loaded Zarr v2 store is kept
#                                             # until the final step succeeds); FROM: init, load, final
#
# NPARTS (default 10, about one year per task) load tasks run at the same time; keep
# the total of running tasks within the queue limit (20-30) by submitting at most two
# stores at a time. Logs: $NORA3_ZARR_ROOT/logs/<def>/.
set -euo pipefail
DEF=$1; PERIOD=$2; NPARTS=${3:-10}; FROM=${4:-init}
REPO=${NORA3_6H_REPO:-$HOME/projects/NORA3_postproc}
JOB=$REPO/scripts/zarr_job.sh
N="z${DEF}_${PERIOD}"

case $FROM in init|load|final) ;; *) echo "FROM must be init, load or final"; exit 2 ;; esac
hold=()                                     # NORA3_ZARR_HOLD: job the first step waits for (submit_zarr_all.sh)
[ -n "${NORA3_ZARR_HOLD:-}" ] && hold=(-hold_jid "$NORA3_ZARR_HOLD")
if [ "$FROM" = init ]; then
    j1=$(qsub -terse -N "${N}_init" "${hold[@]}" "$JOB" init "$DEF" "$PERIOD")
    hold=(-hold_jid "$j1"); echo "init  $j1"
fi
if [ "$FROM" != final ]; then
    j2=$(qsub -terse -N "${N}_load" "${hold[@]}" -t "1-$NPARTS" -tc "$NPARTS" "$JOB" load "$DEF" "$PERIOD" "$NPARTS")
    j2=${j2%%.*}; hold=(-hold_jid "$j2"); echo "load  $j2 (tasks 1-$NPARTS)"
fi
j3=$(qsub -terse -N "${N}_final" "${hold[@]}" -l h_rss=8G,mem_free=8G,h_data=8G -l h_rt=24:00:00 \
     "$JOB" final "$DEF" "$PERIOD")
echo "final $j3   ($DEF $PERIOD)"
