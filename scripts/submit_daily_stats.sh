#!/bin/bash
#$ -N nora3_dstats
#$ -P NVE-Flom
#$ -l h_rss=2G,mem_free=2G,h_data=2G
#$ -l h_rt=04:00:00
#$ -pe shmem-1 1
#$ -q research-r8.q
#$ -S /bin/bash
#$ -t 1-66
#$ -tc 25
#$ -j y
#$ -o /dev/null
#
# Check of the daily datasets + yearly statistics for the report, one year per task:
# task = year - 1960 (1961 -> 1, 2026 -> 66).  Then, on the login node:
#   python3 scripts/daily_stats.py --combine
#
#   qsub -t 60 scripts/submit_daily_stats.sh   # test: 2020
#   qsub scripts/submit_daily_stats.sh         # all years
#   grep -h "^CHECK" $OUT/logs/*/nora3_daily_stats_*.log
#
# Log: $OUT/logs/YYYY/nora3_daily_stats_YYYY.log

REPO=${NORA3_6H_REPO:-$HOME/projects/NORA3_postproc}
PROFILE=${NORA3_6H_PROFILE:-$HOME/etc/profile_rhel8_python.sh}
SIXH=${NORA3_6H_OUT:-/lustre/storeB/project/metkl/klinogrid/archive/nora3/6hourly}
OUT=${NORA3_DAILY_OUT:-/lustre/storeB/project/metkl/klinogrid/archive/nora3/daily}

YEAR=$(( 1960 + SGE_TASK_ID ))
mkdir -p "$OUT/logs/$YEAR" && exec >"$OUT/logs/$YEAR/nora3_daily_stats_${YEAR}.log" 2>&1
echo "===== $(date -u +%Y-%m-%dT%H:%M:%SZ)  host $(hostname)  job ${JOB_ID}  task ${SGE_TASK_ID}  year ${YEAR}"

# shellcheck disable=SC1090
source "$PROFILE" || { echo "ERROR: could not source $PROFILE"; exit 1; }

python3 "$REPO/scripts/daily_stats.py" --year "$YEAR" --daily "$OUT" --sixh "$SIXH"
rc=$?
echo "===== exit code $rc"
exit $rc
