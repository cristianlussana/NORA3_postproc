#!/bin/bash
#$ -N nora3_daily
#$ -P NVE-Flom
#$ -l h_rss=2G,mem_free=2G,h_data=2G
#$ -l h_rt=06:00:00
#$ -pe shmem-1 1
#$ -q research-r8.q
#$ -S /bin/bash
#$ -t 1-790
#$ -tc 25
#$ -j y
#$ -o /dev/null
#
# Daily files (0606, 1818, 0000; sfc and pl) from the 6-hourly archive, one month
# per task: task = (year - 1961) * 12 + month.  2020-01 -> 709, 2026-10 -> 790.
#
#   qsub -t 709 scripts/submit_daily.sh     # test: 2020-01
#   qsub scripts/submit_daily.sh            # everything (existing files are skipped)
#
# Log: $OUT/logs/YYYY/nora3_daily_YYYYMM.log

REPO=${NORA3_6H_REPO:-$HOME/projects/NORA3_postproc}
PROFILE=${NORA3_6H_PROFILE:-$HOME/etc/profile_rhel8_python.sh}
SRC=${NORA3_6H_OUT:-/lustre/storeB/project/metkl/klinogrid/archive/nora3/6hourly}
OUT=${NORA3_DAILY_OUT:-/lustre/storeB/project/metkl/klinogrid/archive/nora3/daily}
FIRST_MONTH=${FIRST_MONTH:-1961-01}

fy=${FIRST_MONTH%-*}
fm=${FIRST_MONTH#*-}
k=$(( 10#$fy * 12 + 10#$fm - 1 + SGE_TASK_ID - 1 ))
YEAR=$(( k / 12 ))
YM=$(printf "%04d%02d" "$YEAR" $(( k % 12 + 1 )))
mkdir -p "$OUT/logs/$YEAR" && exec >>"$OUT/logs/$YEAR/nora3_daily_${YM}.log" 2>&1
echo "===== $(date -u +%Y-%m-%dT%H:%M:%SZ)  host $(hostname)  job ${JOB_ID}  task ${SGE_TASK_ID}  month ${YM}"

# shellcheck disable=SC1090
source "$PROFILE" || { echo "ERROR: could not source $PROFILE"; exit 1; }

python3 "$REPO/scripts/make_daily.py" --task-id "${SGE_TASK_ID}" --first-month "$FIRST_MONTH" \
    --src "$SRC" --out "$OUT"
rc=$?
echo "===== exit code $rc"
exit $rc
