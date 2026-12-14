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
# One step of building a Zarr store of the daily data (submitted by submit_zarr.sh):
#   zarr_job.sh init  <def> <period>           recipe + anemoi-datasets init (temporary Zarr v2 store)
#   zarr_job.sh load  <def> <period> <nparts>  anemoi-datasets load, part SGE_TASK_ID of nparts
#   zarr_job.sh final <def> <period>           finalise (statistics), copy to Zarr v3 with shards,
#                                              check against the NetCDF files, move into place,
#                                              remove the temporary store
# Log: $ROOT/logs/<def>/<name>_<step>[_<part>].log
# A failed step exits with 100: SGE puts it in error state (Eqw) and the jobs waiting
# for it stay on hold (hqw) instead of running on an incomplete store.

STEP=$1; DEF=$2; PERIOD=$3; NPARTS=${4:-1}
REPO=${NORA3_6H_REPO:-$HOME/projects/NORA3_postproc}
PROFILE=${NORA3_ZARR_PROFILE:-$HOME/etc/profile_anemoi.sh}
ROOT=${NORA3_ZARR_ROOT:-/lustre/storeB/project/metkl/klinogrid/archive/nora3/zarr}
SHARD=${NORA3_ZARR_SHARD:-10}
TRANSFERS=${NORA3_ZARR_TRANSFERS:-1}   # parallel blocks in copy: each holds 10 dates (1.9 GB) in memory
EXTRA=${NORA3_ZARR_ARGS:-}        # extra options of make_zarr.py (tests: --daily, --sixh, --periods, ...)

# shellcheck disable=SC1090
source "$PROFILE" || { echo "ERROR: could not source $PROFILE"; exit 100; }

# One slot per job, but the nodes have 64 cores: without limits, zarr, anemoi and
# glibc create pools of 32-64 threads, each with its own malloc arena, and the
# virtual memory (h_data) is exhausted ("Unable to allocate 47.7 MiB").
export MALLOC_ARENA_MAX=2
export ZARR_THREADING__MAX_WORKERS=2
export ZARR_ASYNC__CONCURRENCY=4
export ANEMOI_CONFIG_DATASETS_STATISTICS_THREADS=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLOSC_NTHREADS=1
MZ="python3 $REPO/scripts/make_zarr.py --root $ROOT $EXTRA"
AD="python3 $REPO/scripts/anemoi_cli.py"      # anemoi-datasets with small NetCDF caches (init, load)
eval "$($MZ paths "$DEF" "$PERIOD")" || exit 100

LOG=$ROOT/logs/$DEF/${NAME}_${STEP}.log
[ "$STEP" = load ] && LOG=$ROOT/logs/$DEF/${NAME}_load_${SGE_TASK_ID}.log
mkdir -p "$(dirname "$LOG")" && exec >"$LOG" 2>&1
echo "===== $(date -u +%Y-%m-%dT%H:%M:%SZ)  host $(hostname)  job ${JOB_ID}  task ${SGE_TASK_ID}  $STEP $DEF $PERIOD"
echo "store $NAME ($NDAYS days)"
set -x

case $STEP in
init)
    $MZ recipe "$DEF" "$PERIOD" || exit 100
    mkdir -p "$(dirname "$BUILD")"
    $AD init "$RECIPE" "$BUILD" --overwrite || exit 100
    ;;
load)
    $AD load "$BUILD" --parts "$SGE_TASK_ID/$NPARTS" || exit 100
    ;;
final)
    if ! $MZ loaded "$DEF" "$PERIOD"; then
        # Parallel load tasks share one array of "group done" flags and can overwrite each
        # other's flags; load whatever is missing once more (only groups not flagged done).
        echo "repair: anemoi-datasets load --parts 1/1"
        $AD load "$BUILD" --parts 1/1 || exit 100
        $MZ loaded "$DEF" "$PERIOD" || exit 100
    fi
    anemoi-datasets finalise "$BUILD" || exit 100
    rm -rf "$TMPFINAL"; mkdir -p "$(dirname "$TMPFINAL")"
    anemoi-datasets copy "$BUILD" "$TMPFINAL" --format zarr3 --reshard "$SHARD" --block-size "$SHARD" \
        --transfers "$TRANSFERS" || exit 100
    $MZ check "$DEF" "$PERIOD" --path "$TMPFINAL" || exit 100
    if [ -e "$FINAL" ]; then mv "$FINAL" "$FINAL.old" && rm -rf "$FINAL.old"; fi
    mv "$TMPFINAL" "$FINAL" || exit 100
    rm -rf "$BUILD" "$BUILD.work_dir"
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
