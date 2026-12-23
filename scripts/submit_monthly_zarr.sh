#!/bin/bash
# Build the monthly Zarr store with three chained SGE jobs: init -> load (array) -> final.
# Run on the login node, in the repository folder:
#
#   scripts/submit_monthly_zarr.sh            # 10 load tasks
#   scripts/submit_monthly_zarr.sh 10 final   # only the final step (FROM: init, load, final)
#
# Logs: $NORA3_ZARR_ROOT/logs/monthly/.  Then: python3 scripts/make_monthly_zarr.py list
set -euo pipefail
NPARTS=${1:-10}; FROM=${2:-init}
REPO=${NORA3_6H_REPO:-$HOME/projects/NORA3_postproc}
JOB=$REPO/scripts/monthly_zarr_job.sh

case $FROM in init|load|final) ;; *) echo "FROM must be init, load or final"; exit 2 ;; esac
hold=()
if [ "$FROM" = init ]; then
    j1=$(qsub -terse -N zmonthly_init "$JOB" init)
    hold=(-hold_jid "$j1"); echo "init  $j1"
fi
if [ "$FROM" != final ]; then
    j2=$(qsub -terse -N zmonthly_load "${hold[@]}" -t "1-$NPARTS" -tc "$NPARTS" "$JOB" load "$NPARTS")
    j2=${j2%%.*}; hold=(-hold_jid "$j2"); echo "load  $j2 (tasks 1-$NPARTS)"
fi
j3=$(qsub -terse -N zmonthly_final "${hold[@]}" "$JOB" final)
echo "final $j3"
