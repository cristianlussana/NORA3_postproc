#!/usr/bin/env python3
"""Create 6-hourly NORA3 surface and pressure-level files for a range of months.

Examples
--------
  # one month, interactively
  python scripts/make_6h.py --start 2020-01 --end 2020-01

  # inside an SGE array job: task N -> month (first-month + N - 1)
  python scripts/make_6h.py --task-id $SGE_TASK_ID --first-month 1961-01

  # only list what would be done and which inputs are missing
  python scripts/make_6h.py --start 2020-01 --end 2020-01 --dry-run
"""
from __future__ import annotations

import argparse
import datetime as dt
import logging
import resource
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import netCDF4  # noqa: E402

from nora3_6h import config as C  # noqa: E402
from nora3_6h import domain  # noqa: E402
from nora3_6h.process import MissingInput, build_step, required_files  # noqa: E402
from nora3_6h.winds import rotation_from_dataset  # noqa: E402
from nora3_6h.writer import Grid, write_pl, write_sfc  # noqa: E402

log = logging.getLogger("make_6h")


def parse_month(s: str) -> tuple[int, int]:
    y, m = s.split("-")
    return int(y), int(m)


def add_months(ym: tuple[int, int], n: int) -> tuple[int, int]:
    k = ym[0] * 12 + (ym[1] - 1) + n
    return k // 12, k % 12 + 1


def months_between(a, b):
    out = []
    while a <= b:
        out.append(a)
        a = add_months(a, 1)
    return out


def steps_in_month(y: int, m: int):
    t = dt.datetime(y, m, 1)
    while t.month == m:
        yield t
        t += dt.timedelta(hours=6)


def peak_mem_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", help="first month YYYY-MM")
    ap.add_argument("--end", help="last month YYYY-MM (inclusive, default = start)")
    ap.add_argument("--task-id", type=int, help="SGE array task id (1-based)")
    ap.add_argument("--first-month", default="1961-01", help="month of task 1 (default 1961-01)")
    ap.add_argument("--months-per-task", type=int, default=1)
    ap.add_argument("--what", choices=("both", "sfc", "pl"), default="both")
    ap.add_argument("--src", default=C.SRC_ROOT, help="NORA3 root directory")
    ap.add_argument("--out", default=C.OUT_ROOT, help="output root directory")
    ap.add_argument("--overwrite", action="store_true", help="recreate existing output files")
    ap.add_argument("--dry-run", action="store_true", help="only report steps and missing inputs")
    ap.add_argument("--complevel", type=int, default=C.COMPLEVEL)
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout)

    if args.task_id is not None:
        first = add_months(parse_month(args.first_month), (args.task_id - 1) * args.months_per_task)
        last = add_months(first, args.months_per_task - 1)
    elif args.start:
        first = parse_month(args.start)
        last = parse_month(args.end) if args.end else first
    else:
        ap.error("give --start [--end] or --task-id")

    want_sfc = args.what in ("both", "sfc")
    want_pl = args.what in ("both", "pl")
    out = Path(args.out)
    tag = f"{first[0]:04d}{first[1]:02d}" + ("" if first == last else f"-{last[0]:04d}{last[1]:02d}")
    missing_log = out / "logs" / f"{first[0]:04d}" / f"missing_{tag}.txt"

    log.info("months %04d-%02d .. %04d-%02d  what=%s  src=%s  out=%s",
             *first, *last, args.what, args.src, args.out)
    log.info("domain: %s", domain.describe())

    rot = grid = None
    n_done = n_skip = n_miss = 0
    t_start = time.time()
    missing_lines = []

    for y, m in months_between(first, last):
        for valid in steps_in_month(y, m):
            p_sfc = C.out_path(out, "sfc", valid)
            p_pl = C.out_path(out, "pl", valid)
            do_sfc = want_sfc and (args.overwrite or not p_sfc.exists())
            do_pl = want_pl and (args.overwrite or not p_pl.exists())
            if not (do_sfc or do_pl):
                n_skip += 1
                continue

            if args.dry_run:
                miss = [p for p in required_files(args.src, valid, do_sfc, do_pl) if not p.exists()]
                log.info("%s  sfc=%s pl=%s  missing inputs: %d", f"{valid:%Y-%m-%d %H}", do_sfc, do_pl, len(miss))
                for p in miss:
                    log.info("    %s", p)
                continue

            if rot is None:
                # grid and wind rotation from the first available input file
                ref = required_files(args.src, valid, do_sfc, do_pl)[-1]
                if ref.exists():
                    with netCDF4.Dataset(ref) as ds:
                        rot = rotation_from_dataset(ds)
                        grid = Grid(ds)
                    log.info("grid %s from %s; grid bearing %.1f..%.1f deg",
                             grid.shape, ref.name, float(rot.beta_deg.min()), float(rot.beta_deg.max()))

            t0 = time.time()
            try:
                if rot is None:
                    raise MissingInput("no reference file for the grid yet")
                res = build_step(args.src, valid, rot, want_sfc=do_sfc, want_pl=do_pl)
            except MissingInput as exc:
                n_miss += 1
                log.warning("%s MISSING input -> step skipped: %s", f"{valid:%Y-%m-%d %H}", exc)
                missing_lines += [f"{valid:%Y-%m-%dT%H} {f}" for f in exc.files] or [f"{valid:%Y-%m-%dT%H} {exc}"]
                continue

            if do_sfc:
                write_sfc(p_sfc, valid, res.sfc, grid, res.source_files, args.complevel,
                          var_attrs={"tcc": {"source": res.tcc_source}})
            if do_pl:
                write_pl(p_pl, valid, res.pl, grid, res.source_files[-1:], args.complevel)
            n_done += 1
            neg = {k: v for k, v in res.n_negative.items() if v}
            log.info("%s done in %.1fs  wind-check rms=%.3f m/s%s%s  peak mem %.0f MB",
                     f"{valid:%Y-%m-%d %H}", time.time() - t0, res.wind_check_rms,
                     f"  negatives clipped: {neg}" if neg else "",
                     "  tcc DERIVED from L/M/H" if res.tcc_source.startswith("DERIVED") else "",
                     peak_mem_mb())

    if missing_lines:
        missing_log.parent.mkdir(parents=True, exist_ok=True)
        missing_log.write_text("\n".join(missing_lines) + "\n")
        log.warning("missing inputs listed in %s", missing_log)

    log.info("finished: %d written, %d already existed, %d skipped for missing input, %.1f min, peak mem %.0f MB",
             n_done, n_skip, n_miss, (time.time() - t_start) / 60, peak_mem_mb())
    return 0


if __name__ == "__main__":
    sys.exit(main())
