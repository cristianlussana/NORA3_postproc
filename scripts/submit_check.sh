#!/bin/bash
#$ -N nora3_check
#$ -P NVE-Flom
#$ -l h_rss=2G,mem_free=2G,h_data=2G
#$ -l h_rt=12:00:00
#$ -pe shmem-1 1
#$ -q research-r8.q
#$ -S /bin/bash
#$ -t 1-66
#$ -tc 25
#$ -j y
#$ -o /dev/null
#
# Full value check of the 6-hourly archive, one year per task (task 1 = 1961,
# task 60 = 2020, task 66 = 2026). Reads every file: slow, hence in the queue.
#
#   qsub -t 60 scripts/submit_check.sh          # test: 2020
#   qsub scripts/submit_check.sh                # all years
#   qsub -v LEVEL=open scripts/submit_check.sh  # cheaper: structure only
#
# Results: $OUT/checks/check_YYYY01-YYYY12_<level>.txt (one per year),
# job output: $OUT/logs/checks/check_YYYY.log

REPO=${NORA3_6H_REPO:-$HOME/projects/NORA3_postproc}
PROFILE=${NORA3_6H_PROFILE:-$HOME/etc/profile_rhel8_python.sh}
VENV=${NORA3_6H_VENV:-}
OUT=${NORA3_6H_OUT:-/lustre/storeB/project/metkl/klinogrid/archive/nora3/6hourly}
LEVEL=${LEVEL:-values}

YEAR=$(( 1960 + SGE_TASK_ID ))
mkdir -p "$OUT/logs/checks" && exec >>"$OUT/logs/checks/check_${YEAR}.log" 2>&1
echo "===== $(date -u +%Y-%m-%dT%H:%M:%SZ)  host $(hostname)  job ${JOB_ID}  year ${YEAR}  level ${LEVEL}"

# shellcheck disable=SC1090
source "$PROFILE" $VENV || { echo "ERROR: could not source $PROFILE"; exit 1; }

python3 "$REPO/scripts/check_archive.py" --year "$YEAR" --level "$LEVEL" --out "$OUT"
rc=$?
echo "===== exit code $rc (0 = OK, 1 = problems found)"
exit $rc
