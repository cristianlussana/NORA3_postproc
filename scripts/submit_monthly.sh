#!/bin/bash
#$ -N nora3_monthly
#$ -P NVE-Flom
#$ -l h_rss=2G,mem_free=2G,h_data=2G
#$ -l h_rt=06:00:00
#$ -pe shmem-1 1
#$ -q research-r8.q
#$ -S /bin/bash
#$ -t 1-66
#$ -tc 25
#$ -j y
#$ -o /dev/null
#
# Monthly files (sfc + pl) from the daily datasets, one year per task:
# task = year - 1960.  1961 -> 1, 2020 -> 60, 2026 -> 66.  Needs climagg in the anemoi venv.
#
#   qsub -t 60 scripts/submit_monthly.sh               # test: 2020
#   qsub scripts/submit_monthly.sh                     # everything (existing files are skipped)
#   qsub -v MODE=check -N nora3_monthly_check scripts/submit_monthly.sh   # check every year
#
# Log: $OUT/logs/nora3_monthly_YYYY.log (check: nora3_monthly_check_YYYY.log)

REPO=${NORA3_6H_REPO:-$HOME/projects/NORA3_postproc}
PROFILE=${NORA3_ANEMOI_PROFILE:-$HOME/etc/profile_anemoi.sh}
DAILY=${NORA3_DAILY_OUT:-/lustre/storeB/project/metkl/klinogrid/archive/nora3/daily}
OUT=${NORA3_MONTHLY_OUT:-/lustre/storeB/project/metkl/klinogrid/archive/nora3/monthly}
MODE=${MODE:-build}

YEAR=$(( 1960 + SGE_TASK_ID ))
tag=$([ "$MODE" = check ] && echo "check_" || echo "")
mkdir -p "$OUT/logs" && exec >>"$OUT/logs/nora3_monthly_${tag}${YEAR}.log" 2>&1
echo "===== $(date -u +%Y-%m-%dT%H:%M:%SZ)  host $(hostname)  job ${JOB_ID}  task ${SGE_TASK_ID}  year ${YEAR}  mode ${MODE}"

# shellcheck disable=SC1090
source "$PROFILE" || { echo "ERROR: could not source $PROFILE"; exit 1; }
export MALLOC_ARENA_MAX=2

extra=()
[ "$MODE" = check ] && extra=(--check)
python3 "$REPO/scripts/make_monthly.py" --start "$YEAR" --daily "$DAILY" --out "$OUT" "${extra[@]}"
rc=$?
echo "===== exit code $rc"
exit $rc
