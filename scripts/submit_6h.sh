#!/bin/bash
#$ -N nora3_6h
#$ -P NVE-Flom
#$ -l h_rss=2G,mem_free=2G,h_data=2G
#$ -l h_rt=06:00:00
#$ -pe shmem-1 1
#$ -q research-r8.q
#$ -S /bin/bash
#$ -t 1-792
#$ -tc 25
#$ -j y
#$ -o /dev/null
#
# SGE array job: task N processes month FIRST_MONTH + N - 1 (default 1961-01),
# i.e. task = (year - 1961) * 12 + month.   1961-01 -> 1,  2020-01 -> 709,  2026-12 -> 792
# At most 25 tasks run at the same time (-tc 25).
#
#   qsub -t 709 submit_6h.sh              # test: one month (2020-01)
#   qsub submit_6h.sh                     # everything, 1961-01 .. 2026-12
#   qsub -t 709-720 submit_6h.sh          # one year (2020)
#   qsub -t 709 -v WHAT=sfc submit_6h.sh  # only surface files
#
# Options on the command line override the #$ lines above. Existing output files
# are skipped, so a failed or killed task can simply be resubmitted.
#
# Logs: SGE's own output file is discarded (-o /dev/null). Instead each task
# writes to  $OUT/logs/YYYY/nora3_6h_YYYYMM.log  (12 files per year folder);
# a resubmitted task appends to the same log.

REPO=${NORA3_6H_REPO:-$HOME/projects/NORA3_postproc}
PROFILE=${NORA3_6H_PROFILE:-$HOME/etc/profile_rhel8_python.sh}
VENV=${NORA3_6H_VENV:-}
OUT=${NORA3_6H_OUT:-/lustre/storeB/project/metkl/klinogrid/archive/nora3/6hourly}
FIRST_MONTH=${FIRST_MONTH:-1961-01}
WHAT=${WHAT:-both}

# --- month of this task and its log file ------------------------------------
fy=${FIRST_MONTH%-*}
fm=${FIRST_MONTH#*-}
k=$(( 10#$fy * 12 + 10#$fm - 1 + SGE_TASK_ID - 1 ))
YEAR=$(( k / 12 ))
YM=$(printf "%04d%02d" "$YEAR" $(( k % 12 + 1 )))
LOGDIR=$OUT/logs/$YEAR
if mkdir -p "$LOGDIR"; then
    exec >>"$LOGDIR/nora3_6h_${YM}.log" 2>&1
else
    # without a log directory the output would be lost: write to the home directory
    exec >>"$HOME/nora3_6h_${YM}.log" 2>&1
    echo "WARNING: could not create $LOGDIR"
fi

echo "===== $(date -u +%Y-%m-%dT%H:%M:%SZ)  host $(hostname)  job ${JOB_ID}  task ${SGE_TASK_ID}  month ${YM}"

# shellcheck disable=SC1090
source "$PROFILE" $VENV || { echo "ERROR: could not source $PROFILE"; exit 1; }
echo "python $(command -v python3)  repo $REPO"

python3 "$REPO/scripts/make_6h.py" \
    --task-id "${SGE_TASK_ID}" --first-month "$FIRST_MONTH" --what "$WHAT" --out "$OUT"
rc=$?
echo "===== exit code $rc"
exit $rc
