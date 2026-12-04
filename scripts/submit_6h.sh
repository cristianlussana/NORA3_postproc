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
#$ -o /lustre/storeB/project/metkl/klinogrid/archive/nora3/6hourly/logs/sge/
#
# SGE array job: task N processes month FIRST_MONTH + N - 1 (default 1961-01),
# i.e. task = (year - 1961) * 12 + month.   1961-01 -> 1,  2020-01 -> 709,  2026-12 -> 792
# At most 25 tasks run at the same time (-tc 25).
#
#   qsub -t 709 submit_6h.sh            # test: one month (2020-01)
#   qsub submit_6h.sh                   # everything, 1961-01 .. 2026-12
#   qsub -t 709-720 submit_6h.sh        # one year (2020)
#   qsub -t 709 -v WHAT=sfc submit_6h.sh  # only surface files
#
# Options on the command line override the #$ lines above. Existing output files
# are skipped, so a failed or killed task can simply be resubmitted.
# The -o directory must exist before submitting (see README).

REPO=${NORA3_6H_REPO:-$HOME/scripts/nora3-6h}
PROFILE=${NORA3_6H_PROFILE:-$HOME/etc/profile_rhel8_python.sh}
VENV=${NORA3_6H_VENV:-}
FIRST_MONTH=${FIRST_MONTH:-1961-01}
WHAT=${WHAT:-both}

# shellcheck disable=SC1090
source "$PROFILE" $VENV || { echo "ERROR: could not source $PROFILE" >&2; exit 1; }

echo "host $(hostname)  job ${JOB_ID}  task ${SGE_TASK_ID}  python $(command -v python3)  repo $REPO"
exec python3 "$REPO/scripts/make_6h.py" \
    --task-id "${SGE_TASK_ID}" --first-month "$FIRST_MONTH" --what "$WHAT"
