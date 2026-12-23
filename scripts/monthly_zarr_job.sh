#!/bin/bash
#$ -P NVE-Flom
#$ -l h_rss=4G,mem_free=4G,h_data=4G
#$ -l h_rt=12:00:00
#$ -pe shmem-1 1
#$ -q research-r8.q
#$ -S /bin/bash
#$ -j y
#$ -o /dev/null
#
# One step of building the monthly Zarr store (submitted by submit_monthly_zarr.sh):
#   monthly_zarr_job.sh init            recipe + anemoi-datasets init (Zarr v2 build store)
#   monthly_zarr_job.sh load <nparts>   anemoi-datasets load, part SGE_TASK_ID of nparts
#   monthly_zarr_job.sh final           loaded check (+ repair), finalise (statistics), check
#                                       against the monthly NetCDF files, move into place
# No copy to Zarr v3: anemoi-datasets copy fails on stores with missing dates.
# Log: $ROOT/logs/monthly/<name>_<step>[_<part>].log. A failed step exits with 100 (Eqw).

STEP=$1; NPARTS=${2:-1}
REPO=${NORA3_6H_REPO:-$HOME/projects/NORA3_postproc}
PROFILE=${NORA3_ZARR_PROFILE:-$HOME/etc/profile_anemoi.sh}
ROOT=${NORA3_ZARR_ROOT:-/lustre/storeB/project/metkl/klinogrid/archive/nora3/zarr}
EXTRA=${NORA3_ZARR_ARGS:-}        # extra options of make_monthly_zarr.py (tests: --monthly, --first, ...)

# shellcheck disable=SC1090
source "$PROFILE" || { echo "ERROR: could not source $PROFILE"; exit 100; }
export MALLOC_ARENA_MAX=2
export ZARR_THREADING__MAX_WORKERS=2
export ZARR_ASYNC__CONCURRENCY=4
export ANEMOI_CONFIG_DATASETS_STATISTICS_THREADS=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLOSC_NTHREADS=1
MZ="python3 $REPO/scripts/make_monthly_zarr.py --root $ROOT $EXTRA"
AD="python3 $REPO/scripts/anemoi_cli.py"
eval "$($MZ paths)" || exit 100

LOG=$ROOT/logs/monthly/${NAME}_${STEP}.log
[ "$STEP" = load ] && LOG=$ROOT/logs/monthly/${NAME}_load_${SGE_TASK_ID}.log
mkdir -p "$(dirname "$LOG")" && exec >"$LOG" 2>&1
echo "===== $(date -u +%Y-%m-%dT%H:%M:%SZ)  host $(hostname)  job ${JOB_ID}  task ${SGE_TASK_ID}  $STEP monthly"
echo "store $NAME ($NMONTHS months)"
set -x

case $STEP in
init)
    $MZ recipe || exit 100
    mkdir -p "$(dirname "$BUILD")"
    $AD init "$RECIPE" "$BUILD" --overwrite || exit 100
    ;;
load)
    $AD load "$BUILD" --parts "$SGE_TASK_ID/$NPARTS" || exit 100
    ;;
final)
    if ! $MZ loaded; then
        echo "repair: anemoi-datasets load --parts 1/1"
        $AD load "$BUILD" --parts 1/1 || exit 100
        $MZ loaded || exit 100
    fi
    anemoi-datasets finalise "$BUILD" || exit 100
    $MZ check --path "$BUILD" || exit 100
    mkdir -p "$(dirname "$FINAL")"
    if [ -e "$FINAL" ]; then mv "$FINAL" "$FINAL.old" && rm -rf "$FINAL.old"; fi
    mv "$BUILD" "$FINAL" || exit 100
    rm -rf "$BUILD.work_dir"
    echo "files in $FINAL: $(find "$FINAL" | wc -l)   size: $(du -sh "$FINAL" | cut -f1)"
    true
    ;;
*)
    echo "unknown step $STEP"; exit 2 ;;
esac
rc=$?
set +x
echo "===== exit code $rc"
exit $rc
