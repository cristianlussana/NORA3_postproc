#!/usr/bin/env python3
"""Daily NORA3 fields for three day definitions, from the 6-hourly archive.

One task = one month. All three definitions (0606, 1818, 0000) and both kinds
(sfc, pl) are produced in one pass, so each 6-hourly file is read only once.
Output: one NetCDF file per definition, kind and month:

  <out>/<def>/<kind>/YYYY/nora3_daily_<def>_<kind>_YYYYMM.nc   time = days of the month

Days whose five 6-hourly input files are not all present are not written
(listed in <out>/logs/YYYY/daily_missing_YYYYMM.txt). See nora3_6h/daily.py
for the day definitions and the aggregation rules.

  python3 scripts/make_daily.py --start 2020-01                 # one month
  python3 scripts/make_daily.py --task-id 709                   # SGE: task -> month (1961-01 = 1)
  python3 scripts/make_daily.py --start 2020-01 --dry-run       # what would be done
"""
from __future__ import annotations

import argparse
import datetime as dt
import logging
import os
import resource
import socket
import sys
import time
from calendar import monthrange
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import netCDF4  # noqa: E402
import numpy as np  # noqa: E402

from nora3_6h import __version__  # noqa: E402
from nora3_6h import config as C  # noqa: E402
from nora3_6h import daily as D  # noqa: E402
from nora3_6h.compress import bitround  # noqa: E402
from nora3_6h.winds import speed_direction  # noqa: E402

log = logging.getLogger("make_daily")
KINDS = ("sfc", "pl")
META = {"sfc": C.SFC_META, "pl": C.PL_META}
RULES = {"sfc": D.SFC_RULES, "pl": D.PL_RULES}

DAILY_LONG_NAME = {
    "t2m": "Daily mean 2 metre temperature", "mx2t": "Daily maximum 2 metre temperature",
    "mn2t": "Daily minimum 2 metre temperature", "fg10": "Daily maximum 10 metre wind gust",
    "tp": "Daily total precipitation", "sf": "Daily solid precipitation (snow+graupel+hail)",
    "ssrd": "Daily surface downwelling shortwave radiation",
    "strd": "Daily surface downwelling longwave radiation",
    "e": "Daily water evaporation amount, NORA3 sign convention (negative = evaporation)",
    "es": "Daily snow sublimation amount, NORA3 sign convention",
}


def add_months(ym, n):
    k = ym[0] * 12 + ym[1] - 1 + n
    return k // 12, k % 12 + 1


def peak_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def hours(t: dt.datetime) -> float:
    return (t - C.TIME_REF).total_seconds() / 3600.0


class Grid:
    """x, y, projection from a 6-hourly file; lat/lon from the invariant file."""

    def __init__(self, sixh_file: Path, invariant: Path):
        with netCDF4.Dataset(sixh_file) as ds:
            self.x = ds.variables["x"][:]
            self.y = ds.variables["y"][:]
            self.xattrs = {a: ds.variables["x"].getncattr(a) for a in ds.variables["x"].ncattrs()}
            self.yattrs = {a: ds.variables["y"].getncattr(a) for a in ds.variables["y"].ncattrs()}
            p = ds.variables["projection_lambert"]
            self.proj = {a: p.getncattr(a) for a in p.ncattrs()}
            self.domain = getattr(ds, "domain", "")
        with netCDF4.Dataset(invariant) as ds:
            self.lat = ds.variables["latitude"][:]
            self.lon = ds.variables["longitude"][:]
        if self.lat.shape != (self.y.size, self.x.size):
            raise RuntimeError(f"invariant grid {self.lat.shape} != 6-hourly grid {(self.y.size, self.x.size)}")


def read_field(path: Path, name: str, level: int | None):
    """One 2-D field from a 6-hourly file, plus the variable's 'source' attribute.

    The file is opened and closed for every read: netCDF/HDF5 keeps decompressed
    chunks in a cache per open file, so keeping a month of files open makes the
    memory grow with every variable (and ends in 'NetCDF: HDF error' when the
    job's memory limit is reached).
    """
    try:
        with netCDF4.Dataset(path) as ds:
            v = ds.variables[name]
            a = v[0, level] if level is not None else v[0]
            src = getattr(v, "source", "")
    except Exception as exc:
        raise RuntimeError(f"cannot read {name}{'' if level is None else f'[level {level}]'} "
                           f"from {path}: {exc}") from exc
    a = a.astype(np.float32).filled(np.nan) if np.ma.isMaskedArray(a) else np.asarray(a, dtype=np.float32)
    return a, src


def create_output(path: Path, defn: str, kind: str, days: list, grid: Grid, src_root: str, complevel: int):
    """Open a temporary output file with coordinates and empty variables."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    ds = netCDF4.Dataset(tmp, "w", format="NETCDF4")
    ny, nx = grid.lat.shape
    ds.createDimension("time", len(days))
    ds.createDimension("bnds", 2)
    ds.createDimension("y", ny)
    ds.createDimension("x", nx)
    t = ds.createVariable("time", "f8", ("time",))
    t.setncatts({"units": C.TIME_UNITS, "calendar": "standard", "standard_name": "time", "axis": "T",
                 "long_name": "day label D at 00 UTC; the aggregation window is given by time_bnds",
                 "bounds": "time_bnds"})
    t[:] = [hours(dt.datetime(d.year, d.month, d.day)) for d in days]
    tb = ds.createVariable("time_bnds", "f8", ("time", "bnds"))
    tb.setncatts({"units": C.TIME_UNITS, "calendar": "standard"})
    tb[:] = [[hours(a) for a in D.window(defn, d)] for d in days]
    for name, vals, attrs in (("x", grid.x, grid.xattrs), ("y", grid.y, grid.yattrs)):
        v = ds.createVariable(name, "f4", (name,))
        v.setncatts({k: a for k, a in attrs.items() if k != "_FillValue"})
        v[:] = vals
    for name, vals, std, units in (("latitude", grid.lat, "latitude", "degree_north"),
                                   ("longitude", grid.lon, "longitude", "degree_east")):
        v = ds.createVariable(name, "f8", ("y", "x"), zlib=True, complevel=complevel, shuffle=True)
        v.setncatts({"standard_name": std, "units": units, "long_name": std})
        v[:] = vals
    p = ds.createVariable("projection_lambert", "i4")
    p.setncatts(grid.proj)
    dims = ("time", "y", "x")
    if kind == "pl":
        ds.createDimension("pressure_level", len(C.PRESSURE_LEVELS))
        lev = ds.createVariable("pressure_level", "f4", ("pressure_level",))
        lev.setncatts({"units": "hPa", "standard_name": "air_pressure", "long_name": "pressure",
                       "positive": "down", "axis": "Z"})
        lev[:] = np.asarray(C.PRESSURE_LEVELS, dtype=np.float32)
        dims = ("time", "pressure_level", "y", "x")
    for name, rule in RULES[kind].items():
        meta = META[kind][name]
        chunks = (1, ny, nx) if kind == "sfc" else (1, 1, ny, nx)
        v = ds.createVariable(name, "f4", dims, zlib=True, complevel=complevel, shuffle=True,
                              chunksizes=chunks, fill_value=np.float32(C.FILL_VALUE))
        # a cache smaller than one chunk: each day is written straight to disk. With the
        # default cache, the open output files keep every written field in memory
        # (measured: ~3.8 GB for one month of 3 definitions x 20 variables).
        v.set_var_chunk_cache(size=1024 * 1024, nelems=1)
        attrs = {k: a for k, a in meta.items() if k not in ("keepbits", "cell_methods")}
        if kind == "sfc" and name in DAILY_LONG_NAME:
            attrs["long_name"] = DAILY_LONG_NAME[name]
        elif rule == "trap":
            attrs["long_name"] = f"Daily mean {meta['long_name'][0].lower()}{meta['long_name'][1:]}"
        attrs.update({"cell_methods": D.CELL_METHODS[rule], "aggregation_rule": rule,
                      "grid_mapping": "projection_lambert", "coordinates": "latitude longitude",
                      "precision_kept_mantissa_bits": int(meta["keepbits"])})
        v.setncatts(attrs)
    ds.setncatts({
        "Conventions": "CF-1.8",
        "title": f"NORA3 daily {'surface' if kind == 'sfc' else 'pressure-level'} fields, day definition {defn}",
        "day_definition": f"{defn}: {D.DEFINITIONS[defn][2]}",
        "time_label": f"time = D 00 UTC where D is the {D.DEFINITIONS[defn][1]} date of the window; "
                      "exact window in time_bnds",
        "aggregation": "sums/means/max/min of 6-hour windows use the four 6-hourly files ending in the "
                       "window (the file at the window start covers the 6 hours before it and is skipped); "
                       "instantaneous fields use the five 6-hourly values from window start to end with "
                       "the trapezoidal rule",
        "source": f"NORA3 6-hourly archive {src_root} (HARMONIE-AROME 3 km hindcast, MET Norway)",
        "references": "NORA3: doi:10.1175/JAMC-D-21-0029.1, doi:10.1175/JAMC-D-22-0005.1",
        "license": "https://www.met.no/en/free-meteorological-data/Licensing-and-crediting",
        "wind_convention": "u/v are true eastward/northward components; wind direction is the direction "
                           "the wind blows FROM, clockwise from true north (ERA5 convention)",
        "domain": grid.domain,
        "software": f"nora3_6h {__version__}",
        "history": f"{dt.datetime.now(dt.timezone.utc):%Y-%m-%dT%H:%M:%SZ} created on "
                   f"{socket.gethostname()} by make_daily.py",
    })
    return ds, tmp


def process_kind(kind, year, month, defs, args, grid, missing_lines):
    """All requested definitions for one kind and month. Returns number of files written."""
    ndays = monthrange(year, month)[1]
    days = [dt.date(year, month, d) for d in range(1, ndays + 1)]
    todo = [d for d in defs if args.overwrite or not D.daily_path(args.out, d, kind, year, month).exists()]
    if not todo:
        return 0
    needed = sorted({t for d in todo for day in days for t in D.stamps(d, day)})
    files = {t: C.out_path(args.src, kind, t) for t in needed}
    exists = {t: f.exists() for t, f in files.items()}
    valid = {}
    for d in todo:
        valid[d] = []
        for day in days:
            miss = [t for t in D.stamps(d, day) if not exists[t]]
            if miss:
                missing_lines.append(f"{d} {kind} {day} missing 6-hourly: "
                                     + " ".join(f"{t:%Y-%m-%dT%H}" for t in miss))
            else:
                valid[d].append(day)
    todo = [d for d in todo if valid[d]]
    if args.dry_run:
        for d in todo:
            log.info("%s %s %04d-%02d: %d of %d days", d, kind, year, month, len(valid[d]), ndays)
        return 0
    if not todo:
        return 0

    used = sorted({t for d in todo for day in valid[d] for t in D.stamps(d, day)})
    outs = {d: create_output(D.daily_path(args.out, d, kind, year, month), d, kind, valid[d],
                             grid, args.src, args.complevel) for d in todo}
    try:
        derived = set()
        nlev = len(C.PRESSURE_LEVELS) if kind == "pl" else 1
        for name, rule in RULES[kind].items():
            if rule == "uvdir":
                continue
            keepbits = int(META[kind][name]["keepbits"])
            for k in range(nlev):
                cache = {}
                for t in used:
                    cache[t], src = read_field(files[t], name, k if kind == "pl" else None)
                    if name == "tcc" and src.startswith("DERIVED"):
                        derived.add(t)
                for d in todo:
                    var = outs[d][0].variables[name]
                    for i, day in enumerate(valid[d]):
                        val = bitround(D.aggregate(rule, [cache[t] for t in D.stamps(d, day)]), keepbits)
                        if kind == "pl":
                            var[i, k] = np.ma.masked_invalid(val)
                        else:
                            var[i] = np.ma.masked_invalid(val)
                del cache
        if kind == "sfc":
            kb = int(META["sfc"]["wdir10"]["keepbits"])
            for d in todo:
                ds = outs[d][0]
                for i in range(len(valid[d])):
                    u = ds.variables["u10"][i].filled(np.nan)
                    v = ds.variables["v10"][i].filled(np.nan)
                    ds.variables["wdir10"][i] = np.ma.masked_invalid(bitround(speed_direction(u, v)[1], kb))
                days_derived = [day for day in valid[d] if any(t in derived for t in D.stamps(d, day))]
                if days_derived:
                    ds.tcc_derived_days = " ".join(f"{x}" for x in days_derived)
                    ds.warning = ("tcc is derived from low/medium/high cloud cover for the days listed in "
                                  "tcc_derived_days (NORA3 has no total cloud cover there)")
    except BaseException:
        for ds, tmp in outs.values():      # do not leave half-written temporary files
            ds.close()
            tmp.unlink(missing_ok=True)
        raise
    for d, (ds, tmp) in outs.items():
        ds.close()
        os.replace(tmp, D.daily_path(args.out, d, kind, year, month))
    return len(outs)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", help="first month YYYY-MM")
    ap.add_argument("--end", help="last month YYYY-MM (default = start)")
    ap.add_argument("--task-id", type=int, help="SGE array task id (1-based)")
    ap.add_argument("--first-month", default="1961-01")
    ap.add_argument("--defs", default=",".join(D.DEFINITIONS), help="comma list of day definitions")
    ap.add_argument("--kinds", default="sfc,pl")
    ap.add_argument("--src", default=C.OUT_ROOT, help="6-hourly archive root")
    ap.add_argument("--out", default=C.DAILY_ROOT, help="daily output root")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--complevel", type=int, default=C.COMPLEVEL)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout)

    if args.task_id is not None:
        y, m = map(int, args.first_month.split("-"))
        first = last = add_months((y, m), args.task_id - 1)
    elif args.start:
        first = tuple(map(int, args.start.split("-")))
        last = tuple(map(int, args.end.split("-"))) if args.end else first
    else:
        ap.error("give --start [--end] or --task-id")
    defs = [d for d in args.defs.split(",") if d]
    for d in defs:
        if d not in D.DEFINITIONS:
            ap.error(f"unknown definition {d}; known: {', '.join(D.DEFINITIONS)}")
    kinds = [k for k in args.kinds.split(",") if k]

    inv = Path(args.src) / C.INVARIANT_NAME
    log.info("months %04d-%02d .. %04d-%02d  defs %s  kinds %s  src %s  out %s",
             *first, *last, ",".join(defs), ",".join(kinds), args.src, args.out)
    grid = None
    n_written = 0
    t0 = time.time()
    ym = first
    while ym <= last:
        y, m = ym
        missing = []
        for kind in kinds:
            if grid is None and not args.dry_run:
                ref = next((p for p in sorted((Path(args.src) / kind / f"{y:04d}").glob("*/*.nc"))), None)
                if ref is None:
                    log.warning("%04d-%02d %s: no 6-hourly files", y, m, kind)
                    continue
                grid = Grid(ref, inv)
            t1 = time.time()
            n = process_kind(kind, y, m, defs, args, grid, missing)
            n_written += n
            if n:
                log.info("%04d-%02d %s: %d file(s) in %.0fs, peak mem %.0f MB",
                         y, m, kind, n, time.time() - t1, peak_mb())
        if missing and not args.dry_run:
            p = Path(args.out) / "logs" / f"{y:04d}" / f"daily_missing_{y:04d}{m:02d}.txt"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("\n".join(missing) + "\n")
            log.warning("%04d-%02d: %d day/definition/kind combinations not written, see %s",
                        y, m, len(missing), p)
        elif missing:
            for line in missing:
                log.info("   %s", line)
        ym = add_months(ym, 1)
    log.info("finished: %d files written in %.1f min, peak mem %.0f MB", n_written, (time.time() - t0) / 60,
             peak_mb())
    return 0


if __name__ == "__main__":
    sys.exit(main())
