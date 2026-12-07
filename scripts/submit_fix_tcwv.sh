#!/bin/bash
#$ -N nora3_fixtcwv
#$ -P NVE-Flom
#$ -l h_rss=1G,mem_free=1G,h_data=1G
#$ -l h_rt=02:00:00
#$ -pe shmem-1 1
#$ -q research-r8.q
#$ -S /bin/bash
#$ -t 1-66
#$ -tc 25
#$ -j y
#$ -o /dev/null
#
# Correct the tcwv units attribute in the existing sfc files, one year per task
# (task 1 = 1961 ... task 66 = 2026). Only metadata is changed; rerun is safe.
#   qsub -t 60 scripts/submit_fix_tcwv.sh     # test: 2020
#   qsub scripts/submit_fix_tcwv.sh           # all years
# Log: $OUT/logs/fix_tcwv/fix_YYYY.log

REPO=${NORA3_6H_REPO:-$HOME/projects/NORA3_postproc}
PROFILE=${NORA3_6H_PROFILE:-$HOME/etc/profile_rhel8_python.sh}
OUT=${NORA3_6H_OUT:-/lustre/storeB/project/metkl/klinogrid/archive/nora3/6hourly}

YEAR=$(( 1960 + SGE_TASK_ID ))
mkdir -p "$OUT/logs/fix_tcwv" && exec >>"$OUT/logs/fix_tcwv/fix_${YEAR}.log" 2>&1
echo "===== $(date -u +%Y-%m-%dT%H:%M:%SZ)  host $(hostname)  job ${JOB_ID}  year ${YEAR}"

# shellcheck disable=SC1090
source "$PROFILE" || { echo "ERROR: could not source $PROFILE"; exit 1; }

python3 "$REPO/scripts/fix_tcwv_units.py" --year "$YEAR" --out "$OUT"
rc=$?
echo "===== exit code $rc"
exit $rc
