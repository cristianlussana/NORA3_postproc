#!/bin/bash
#$ -P NVE-Flom
#$ -l h_rss=3G,mem_free=3G,h_data=3G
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

STEP=$1; DEF=$2; PERIOD=$3; NPARTS=${4:-1}
REPO=${NORA3_6H_REPO:-$HOME/projects/NORA3_postproc}
PROFILE=${NORA3_ZARR_PROFILE:-$HOME/etc/profile_anemoi.sh}
ROOT=${NORA3_ZARR_ROOT:-/lustre/storeB/project/metkl/klinogrid/archive/nora3/zarr}
SHARD=${NORA3_ZARR_SHARD:-10}
TRANSFERS=${NORA3_ZARR_TRANSFERS:-1}   # parallel blocks in copy: each holds 10 dates (1.9 GB) in memory
EXTRA=${NORA3_ZARR_ARGS:-}        # extra options of make_zarr.py (tests: --daily, --sixh, --periods, ...)

# shellcheck disable=SC1090
source "$PROFILE" || { echo "ERROR: could not source $PROFILE"; exit 1; }
MZ="python3 $REPO/scripts/make_zarr.py --root $ROOT $EXTRA"
eval "$($MZ paths "$DEF" "$PERIOD")" || exit 1

LOG=$ROOT/logs/$DEF/${NAME}_${STEP}.log
[ "$STEP" = load ] && LOG=$ROOT/logs/$DEF/${NAME}_load_${SGE_TASK_ID}.log
mkdir -p "$(dirname "$LOG")" && exec >"$LOG" 2>&1
echo "===== $(date -u +%Y-%m-%dT%H:%M:%SZ)  host $(hostname)  job ${JOB_ID}  task ${SGE_TASK_ID}  $STEP $DEF $PERIOD"
echo "store $NAME ($NDAYS days)"
set -x

case $STEP in
init)
    $MZ recipe "$DEF" "$PERIOD" || exit 1
    mkdir -p "$(dirname "$BUILD")"
    anemoi-datasets init "$RECIPE" "$BUILD" --overwrite
    ;;
load)
    anemoi-datasets load "$BUILD" --parts "$SGE_TASK_ID/$NPARTS"
    ;;
final)
    anemoi-datasets finalise "$BUILD" || exit 1
    rm -rf "$TMPFINAL"; mkdir -p "$(dirname "$TMPFINAL")"
    anemoi-datasets copy "$BUILD" "$TMPFINAL" --format zarr3 --reshard "$SHARD" --block-size "$SHARD" \
        --transfers "$TRANSFERS" || exit 1
    $MZ check "$DEF" "$PERIOD" --path "$TMPFINAL" || exit 1
    if [ -e "$FINAL" ]; then mv "$FINAL" "$FINAL.old" && rm -rf "$FINAL.old"; fi
    mv "$TMPFINAL" "$FINAL" || exit 1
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
