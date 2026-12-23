#!/usr/bin/env python3
"""Monthly NORA3 fields and climate indices from the daily datasets (package climagg).

One task = one year. Output, one file per kind and year:

  <out>/<sfc|pl>/nora3_monthly_<kind>_YYYY.nc       time = months of the year in
                                                     [MONTHLY_FIRST, MONTHLY_LAST]

Every monthly variable comes from the daily definition given by the climagg
catalogue: t2m, tp and their indices from 0606; mx2t, mn2t and their indices from
1818; everything else, including the pressure levels, from 0000. Month m = the daily
values whose label day falls in m; the exact window of each variable is in its
`monthly_window` attribute. time = 1st of the month 00 UTC, time_bnds = calendar month.

  python3 scripts/make_monthly.py --start 2020                 # one year
  python3 scripts/make_monthly.py --task-id 60                 # SGE: task -> year (1961 = 1)
  python3 scripts/make_monthly.py --start 2020 --check         # check a year (CHECK YYYY: OK)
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

try:
    import climagg  # noqa: E402
except ImportError:  # pragma: no cover
    sys.exit("ERROR: package climagg not found; install it in this environment (see README, Monthly files)")

from nora3_6h import __version__  # noqa: E402
from nora3_6h import config as C  # noqa: E402
from nora3_6h import daily as D  # noqa: E402
from nora3_6h.compress import bitround  # noqa: E402

log = logging.getLogger("make_monthly")
KINDS = ("sfc", "pl")
BLOCK = 100_000                    # points per block in climagg.compute (memory)
CACHE = dict(size=1024 * 1024, nelems=1)


def hours(t: dt.datetime) -> float:
    return (t - C.TIME_REF).total_seconds() / 3600.0


def ym(s: str) -> tuple:
    y, m = s.split("-")
    return int(y), int(m)


def months_of_year(year: int, first: str, last: str) -> list:
    a, b = ym(first), ym(last)
    return [m for m in range(1, 13) if a <= (year, m) <= b]


def monthly_path(root, kind: str, year: int) -> Path:
    return Path(root) / kind / f"nora3_monthly_{kind}_{year:04d}.nc"


def peak_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


# --------------------------------------------------------------------------- variables
def sfc_variables() -> list:
    return list(climagg.CATALOGUE.values())


def pl_variables() -> list:
    return [climagg.mean_variable(n, m["units"], m["long_name"], "0000") for n, m in C.PL_META.items()]


def keepbits(var, kind: str):
    """Precision of a monthly variable: that of its (first) daily input; None = exact."""
    if var.is_count:
        return None
    meta = C.SFC_META if kind == "sfc" else C.PL_META
    return int(meta[var.inputs[0]]["keepbits"])


# --------------------------------------------------------------------------- reading
def read_daily(daily_root, defn: str, kind: str, year: int, month: int, name: str,
               level: int | None = None) -> np.ndarray:
    """Daily values (ndays, ny, nx) of one month; all label days of the month must be there."""
    path = D.daily_path(daily_root, defn, kind, year, month)
    if not path.exists():
        raise RuntimeError(f"daily file missing: {path}")
    with netCDF4.Dataset(path) as ds:
        t = netCDF4.num2date(ds.variables["time"][:], ds.variables["time"].units,
                             only_use_cftime_datetimes=False, only_use_python_datetimes=True)
        days = [x.date() for x in t]
        want = climagg.label_days(year, month)
        if days != want:
            raise RuntimeError(f"{path}: {len(days)} days, expected all {len(want)} days of the month")
        v = ds.variables[name]
        v.set_auto_mask(True)
        a = v[:, level] if level is not None else v[:]
    return np.ma.filled(a.astype(np.float32), np.nan) if np.ma.isMaskedArray(a) else np.asarray(a, np.float32)


def compute_month(kind: str, variables: list, daily_root, year: int, month: int, write) -> None:
    """Compute every variable of one kind for one month; write(var, level, value) stores it.
    Each daily input is read once; it is dropped when no later variable needs it."""
    nlev = len(C.PRESSURE_LEVELS) if kind == "pl" else 1
    order = sorted(variables, key=lambda v: ("0606", "1818", "0000").index(v.definition))
    for k in range(nlev):
        level = k if kind == "pl" else None
        cache = {}
        for i, var in enumerate(order):
            for n in var.inputs:
                if (var.definition, n) not in cache:
                    cache[(var.definition, n)] = read_daily(daily_root, var.definition, kind, year, month,
                                                            n, level)
            val = climagg.compute(var, {n: cache[(var.definition, n)] for n in var.inputs}, block=BLOCK)
            write(var, level, val)
            need = {(w.definition, n) for w in order[i + 1:] for n in w.inputs}
            for key in [key for key in cache if key not in need]:
                del cache[key]


# --------------------------------------------------------------------------- writing
def create_output(path: Path, kind: str, year: int, months: list, ref_daily: Path, variables: list,
                  complevel: int):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    ds = netCDF4.Dataset(tmp, "w", format="NETCDF4")
    with netCDF4.Dataset(ref_daily) as ref:
        ny, nx = ref.variables["latitude"].shape
        ds.createDimension("time", len(months))
        ds.createDimension("bnds", 2)
        ds.createDimension("y", ny)
        ds.createDimension("x", nx)
        t = ds.createVariable("time", "f8", ("time",))
        t.setncatts({"units": C.TIME_UNITS, "calendar": "standard", "standard_name": "time", "axis": "T",
                     "long_name": "first day of the month 00 UTC; the window of each variable is in its "
                                  "monthly_window attribute", "bounds": "time_bnds"})
        t[:] = [hours(dt.datetime(year, m, 1)) for m in months]
        tb = ds.createVariable("time_bnds", "f8", ("time", "bnds"))
        tb.setncatts({"units": C.TIME_UNITS, "calendar": "standard",
                      "comment": "calendar month; variables from 0606 or 1818 days are shifted, see "
                                 "their monthly_window attribute"})
        tb[:] = [[hours(a) for a in climagg.month_window("0000", year, m)] for m in months]
        for name in ("x", "y"):
            v = ds.createVariable(name, "f4", (name,))
            v.setncatts({a: ref.variables[name].getncattr(a) for a in ref.variables[name].ncattrs()
                         if a != "_FillValue"})
            v[:] = ref.variables[name][:]
        for name in ("latitude", "longitude"):
            v = ds.createVariable(name, "f8", ("y", "x"), zlib=True, complevel=complevel, shuffle=True)
            v.setncatts({a: ref.variables[name].getncattr(a) for a in ref.variables[name].ncattrs()
                         if a != "_FillValue"})
            v[:] = ref.variables[name][:]
        p = ds.createVariable("projection_lambert", "i4")
        p.setncatts({a: ref.variables["projection_lambert"].getncattr(a)
                     for a in ref.variables["projection_lambert"].ncattrs()})
        domain = getattr(ref, "domain", "")
    dims = ("time", "y", "x")
    chunks = (1, ny, nx)
    if kind == "pl":
        ds.createDimension("pressure_level", len(C.PRESSURE_LEVELS))
        lev = ds.createVariable("pressure_level", "f4", ("pressure_level",))
        lev.setncatts({"units": "hPa", "standard_name": "air_pressure", "long_name": "pressure",
                       "positive": "down", "axis": "Z"})
        lev[:] = np.asarray(C.PRESSURE_LEVELS, dtype=np.float32)
        dims = ("time", "pressure_level", "y", "x")
        chunks = (1, 1, ny, nx)
    for var in variables:
        v = ds.createVariable(var.name, "f4", dims, zlib=True, complevel=complevel, shuffle=True,
                              chunksizes=chunks, fill_value=np.float32(C.FILL_VALUE))
        v.set_var_chunk_cache(**CACHE)
        kb = keepbits(var, kind)
        attrs = {"units": var.units, "long_name": var.long_name, "cell_methods": var.cell_methods,
                 "day_definition": f"{var.definition}: {D.DEFINITIONS[var.definition][2]}",
                 "monthly_window": climagg.window_text(var.definition),
                 "daily_input": " ".join(var.inputs), "grid_mapping": "projection_lambert",
                 "coordinates": "latitude longitude",
                 "precision_kept_mantissa_bits": 23 if kb is None else kb}
        if var.eca_code:
            attrs["eca_code"] = var.eca_code
        if var.is_count:
            attrs["comment"] = "whole number of days"
        v.setncatts(attrs)
    ds.setncatts({
        "Conventions": "CF-1.8",
        "title": f"NORA3 monthly {'surface fields and climate indices' if kind == 'sfc' else 'pressure-level fields'}",
        "time_label": "time = first day of the month 00 UTC. Month m = the daily values whose label day "
                      "falls in m: t2m, tp and their indices from 0606 days, mx2t, mn2t and their indices "
                      "from 1818 days, all other variables from 0000 days (calendar month); see each "
                      "variable's day_definition and monthly_window",
        "missing_days": f"a value needs at most {climagg.MAX_MISSING_DAYS} missing days (NORA3 has none)",
        "source": f"NORA3 daily datasets (HARMONIE-AROME 3 km hindcast, MET Norway), {C.DAILY_ROOT}",
        "references": "NORA3: doi:10.1175/JAMC-D-21-0029.1, doi:10.1175/JAMC-D-22-0005.1; indices: ECA&D "
                      "indices dictionary, https://surfobs.climate.copernicus.eu/userguidance/indicesdictionary.php",
        "license": "https://www.met.no/en/free-meteorological-data/Licensing-and-crediting",
        "wind_convention": "u/v are true eastward/northward components; wind direction is the direction "
                           "the wind blows FROM, clockwise from true north",
        "domain": domain,
        "climagg_version": climagg.__version__,
        "software": f"nora3_6h {__version__}, climagg {climagg.__version__}",
        "history": f"{dt.datetime.now(dt.timezone.utc):%Y-%m-%dT%H:%M:%SZ} created on "
                   f"{socket.gethostname()} by make_monthly.py",
    })
    return ds, tmp


def build_year(year: int, args) -> int:
    months = months_of_year(year, args.first, args.last)
    if not months:
        log.info("%d: no month in %s .. %s", year, args.first, args.last)
        return 0
    n = 0
    for kind in args.kinds:
        path = monthly_path(args.out, kind, year)
        if path.exists() and not args.overwrite:
            log.info("%s exists, skipped", path)
            continue
        variables = sfc_variables() if kind == "sfc" else pl_variables()
        if args.dry_run:
            log.info("%s: %d variables, months %s", path, len(variables), months)
            continue
        ref = D.daily_path(args.daily, "0000", kind, year, months[0])
        ds, tmp = create_output(path, kind, year, months, ref, variables, args.complevel)
        try:
            for i, m in enumerate(months):
                t1 = time.time()

                def write(var, level, val, i=i):
                    kb = keepbits(var, kind)
                    val = val if kb is None else bitround(val, kb)
                    if level is None:
                        ds.variables[var.name][i] = np.ma.masked_invalid(val)
                    else:
                        ds.variables[var.name][i, level] = np.ma.masked_invalid(val)

                compute_month(kind, variables, args.daily, year, m, write)
                log.info("%04d-%02d %s: %d variables in %.0fs, peak mem %.0f MB", year, m, kind, len(variables),
                         time.time() - t1, peak_mb())
        except BaseException:
            ds.close()
            tmp.unlink(missing_ok=True)
            raise
        ds.close()
        os.replace(tmp, path)
        n += 1
    return n


# --------------------------------------------------------------------------- check
def check_year(year: int, args) -> list:
    """Problems found in the monthly files of one year (empty list = OK)."""
    months = months_of_year(year, args.first, args.last)
    probs = []
    if not months:
        return probs
    rng = np.random.default_rng(year)
    for kind in args.kinds:
        path = monthly_path(args.out, kind, year)
        if not path.exists():
            probs.append(f"MISSING {path}")
            continue
        variables = sfc_variables() if kind == "sfc" else pl_variables()
        with netCDF4.Dataset(path) as ds:
            t = netCDF4.num2date(ds.variables["time"][:], ds.variables["time"].units,
                                 only_use_cftime_datetimes=False, only_use_python_datetimes=True)
            if [(x.year, x.month, x.day, x.hour) for x in t] != [(year, m, 1, 0) for m in months]:
                probs.append(f"{path.name}: time {[f'{x:%Y-%m-%d}' for x in t]} != months {months}")
                continue
            if ds.getncattr("climagg_version") != climagg.__version__:
                probs.append(f"{path.name}: climagg_version {ds.climagg_version} != installed "
                             f"{climagg.__version__}")
            # one month at a time (a whole year of 41 variables would need ~1.7 GB)
            missing = [v.name for v in variables if v.name not in ds.variables]
            for name in missing:
                probs.append(f"{path.name}: variable {name} missing")
            present = [v for v in variables if v.name in ds.variables]
            for var in present:
                ds.variables[var.name].set_var_chunk_cache(**CACHE)      # small caches (memory)
            found = set()
            for i, m in enumerate(months):
                ndays = monthrange(year, m)[1]
                vals = {}
                for var in present:
                    a = ds.variables[var.name][i]
                    a = np.ma.filled(a.astype(np.float32), np.nan) if np.ma.isMaskedArray(a) else a
                    nbad = int(np.count_nonzero(~np.isfinite(a)))
                    if nbad and (var.name, "bad") not in found:
                        found.add((var.name, "bad"))
                        probs.append(f"{path.name} {year}-{m:02d}: {var.name} has {nbad} missing/non-finite values")
                    if var.is_count and (np.any(a != np.round(a)) or np.any(a < 0) or np.any(a > ndays)):
                        if (var.name, "count") not in found:
                            found.add((var.name, "count"))
                            probs.append(f"{path.name} {year}-{m:02d}: {var.name} not a count of days in 0..{ndays}")
                    if kind == "sfc":
                        vals[var.name] = a
                if kind != "sfc" or len(vals) < len(variables):
                    continue
                eps = 1e-2
                for lo, mid, hi in (("TNn", "mn2t", "TNx"), ("TXn", "mx2t", "TXx")):
                    if (np.any(vals[lo] > vals[mid] + eps) or np.any(vals[mid] > vals[hi] + eps)) \
                            and (lo, mid) not in found:
                        found.add((lo, mid))
                        probs.append(f"{path.name} {year}-{m:02d}: not {lo} <= {mid} <= {hi}")
                for a_, b_ in (("mn2t", "mx2t"), ("PRCPTOT", "tp"), ("RX1day", "tp"), ("R20mm", "R10mm"),
                               ("R10mm", "R1mm"), ("CFD", "FD"), ("CSU", "SU"), ("CWD", "R1mm")):
                    if np.any(vals[a_] > vals[b_] + eps * np.maximum(1, np.abs(vals[b_]))) and (a_, b_) not in found:
                        found.add((a_, b_))
                        probs.append(f"{path.name} {year}-{m:02d}: not {a_} <= {b_}")
                del vals
            # stored values of one random month at a few points; the file is closed before the
            # daily files are read again (both open together exceeded 2 GB of virtual memory)
            i = int(rng.integers(len(months)))
            m = months[i]
            ny, nx = ds.variables["latitude"].shape
            pts = (rng.integers(0, ny, args.points), rng.integers(0, nx, args.points))
            nlev = len(C.PRESSURE_LEVELS) if kind == "pl" else 1
            stored = {}
            for var in present:
                for k in range(nlev):
                    level = k if kind == "pl" else None
                    a = ds.variables[var.name][i] if level is None else ds.variables[var.name][i, level]
                    stored[(var.name, level)] = np.ma.filled(a.astype(np.float32), np.nan)[pts]
        # recompute that month at the same points from the daily files
        got = {}

        def write(var, level, val):
            got[(var.name, level)] = val[pts]

        compute_month(kind, present, args.daily, year, m, write)
        for (name, level), want in got.items():
            a = stored[(name, level)]
            var = next(v for v in variables if v.name == name)
            kb = keepbits(var, kind)
            tol = 0 if kb is None else 2.0 ** -kb
            ok = np.isclose(a, want, rtol=tol, atol=1e-6, equal_nan=True)
            if not ok.all():
                probs.append(f"{path.name} {year}-{m:02d} {name}{'' if level is None else f'[{level}]'}: "
                             f"{int((~ok).sum())} of {args.points} points differ from the daily files")
    return probs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", type=int, help="first year")
    ap.add_argument("--end", type=int, help="last year (default = start)")
    ap.add_argument("--task-id", type=int, help="SGE array task id (1-based): year = first year + id - 1")
    ap.add_argument("--first", default=C.MONTHLY_FIRST, help="first month YYYY-MM (default %(default)s)")
    ap.add_argument("--last", default=C.MONTHLY_LAST, help="last month YYYY-MM (default %(default)s)")
    ap.add_argument("--kinds", default="sfc,pl")
    ap.add_argument("--daily", default=C.DAILY_ROOT, help="daily datasets root")
    ap.add_argument("--out", default=C.MONTHLY_ROOT, help="monthly output root")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--check", action="store_true", help="check the files instead of building them")
    ap.add_argument("--points", type=int, default=20, help="check: points recomputed from the daily files")
    ap.add_argument("--complevel", type=int, default=C.COMPLEVEL)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout)
    args.kinds = [k for k in args.kinds.split(",") if k]
    if args.task_id is not None:
        first = last = ym(args.first)[0] + args.task_id - 1
    elif args.start:
        first, last = args.start, args.end or args.start
    else:
        ap.error("give --start [--end] or --task-id")
    log.info("years %d..%d  months %s..%s  daily %s  out %s  climagg %s", first, last, args.first, args.last,
             args.daily, args.out, climagg.__version__)
    rc = 0
    t0 = time.time()
    n = 0
    for year in range(first, last + 1):
        if args.check:
            probs = check_year(year, args)
            if probs:
                print(f"CHECK {year}: {len(probs)} PROBLEMS")
                for p in probs:
                    print("   ", p)
                rc = 1
            else:
                print(f"CHECK {year}: OK")
        else:
            n += build_year(year, args)
    if not args.check:
        log.info("finished: %d files written in %.1f min, peak mem %.0f MB", n, (time.time() - t0) / 60, peak_mb())
    return rc


if __name__ == "__main__":
    sys.exit(main())
