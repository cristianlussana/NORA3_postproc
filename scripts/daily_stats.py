#!/usr/bin/env python3
"""Check the daily datasets and compute small statistics for the report (Figure R5).

Two modes:

1. One year (SGE: one task per year, see submit_daily_stats.sh)

     python3 scripts/daily_stats.py --year 2020

   * Check, for each definition (0606, 1818, 0000), kind (sfc, pl) and month of the year:
     the file exists, the days are exactly those whose five 6-hourly stamps lie in
     [--first-stamp, --last-stamp], time_bnds equal the day window, and the fields
     read below are finite.
   * From 0606 sfc: the annual total of tp and the sum of daily t2m (fields), and the
     daily means of t2m, mx2t, mn2t, tp, tcc, tcwv and si10 over the whole domain and
     over land (lsm >= 0.5).
   * From 1818 and 0000 sfc: the daily means of tp (whole domain and land), to compare
     the annual totals of the three definitions.
   Output: <daily>/stats/nora3_daily_stats_YYYY.nc (about 10 MB), and the check result
   in the log: a line "CHECK YYYY: OK" or "CHECK YYYY: n PROBLEMS" followed by the list.

2. Combine (on the login node, a few minutes, after all years are done)

     python3 scripts/daily_stats.py --combine

   Output: <daily>/stats/nora3_daily_stats_1961-2026.nc with the 1991-2020 climatology
   (mean annual tp, mean t2m) and the daily domain-mean series of all years
   (about 10 MB; this is the file the report figure is made from).
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys
from calendar import monthrange
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import netCDF4  # noqa: E402
import numpy as np  # noqa: E402

from nora3_6h import config as C  # noqa: E402
from nora3_6h import daily as D  # noqa: E402

SERIES_0606 = ("t2m", "mx2t", "mn2t", "tp", "tcc", "tcwv", "si10")
REGIONS = ("domain", "land")
CHUNK_CACHE = dict(size=1024 * 1024, nelems=1, preemption=0.75)


def hours(t: dt.datetime) -> float:
    return (t - C.TIME_REF).total_seconds() / 3600.0


def expected_days(defn, year, month, first, last):
    out = []
    for d in range(1, monthrange(year, month)[1] + 1):
        day = dt.date(year, month, d)
        s, e = D.window(defn, day)
        if s >= first and e <= last:
            out.append(day)
    return out


def check_and_read(path, defn, kind, days, want, problems, on_field):
    """Check one monthly file; call on_field(name, day_index, field) for each day of each variable
    in `want` (one field in memory at a time). Return False if the file cannot be used."""
    if not days:
        if path.exists():
            problems.append(f"{path}: exists but no day expected")
        return False
    if not path.exists():
        problems.append(f"{path}: MISSING ({len(days)} days expected)")
        return False
    try:
        ds = netCDF4.Dataset(path)
    except OSError as err:
        problems.append(f"{path}: cannot open ({err})")
        return False
    with ds:
        t = ds.variables["time"][:]
        exp_t = [hours(dt.datetime(d.year, d.month, d.day)) for d in days]
        if len(t) != len(days) or not np.allclose(t, exp_t):
            got = [str(x.date()) for x in netCDF4.num2date(t, ds.variables["time"].units)]
            problems.append(f"{path}: days {got[:3]}..({len(got)}) != expected {days[0]}..({len(days)})")
            return False
        tb = ds.variables["time_bnds"][:]
        exp_b = [[hours(a) for a in D.window(defn, d)] for d in days]
        if not np.allclose(tb, exp_b):
            problems.append(f"{path}: time_bnds differ from the {defn} windows")
        for name in want:
            if name not in ds.variables:
                problems.append(f"{path}: variable {name} missing")
                for i in range(len(days)):
                    on_field(name, i, None)
                continue
            v = ds.variables[name]
            v.set_auto_mask(False)
            v.set_var_chunk_cache(**CHUNK_CACHE)
            for i in range(len(days)):
                a = np.asarray(v[i], dtype=np.float64)
                if not np.all(np.isfinite(a)) or np.any(np.abs(a) > 1e20):
                    problems.append(f"{path}: {name} not finite on {days[i]}")
                    a = np.where(np.isfinite(a) & (np.abs(a) < 1e20), a, np.nan)
                on_field(name, i, a)
        if kind == "pl" and "z" in ds.variables:          # cheap sanity check of the pl file
            z = ds.variables["z"]
            z.set_auto_mask(False)
            a = np.asarray(z[len(days) - 1])
            if not np.all(np.isfinite(a)) or np.any(np.abs(a) > 1e20):
                problems.append(f"{path}: z not finite on {days[-1]}")
    return True


def region_means(a, land):
    return [np.nanmean(a), np.nanmean(a[land])]


def do_year(args):
    year = args.year
    first = dt.datetime.fromisoformat(args.first_stamp)
    last = dt.datetime.fromisoformat(args.last_stamp)
    root = Path(args.daily)
    with netCDF4.Dataset(Path(args.sixh) / C.INVARIANT_NAME) as inv:
        land = inv.variables["lsm"][:].filled(0) >= 0.5
        lat = inv.variables["latitude"][:]
    months = args.months or list(range(1, 13))
    problems = []
    tp_sum = np.zeros(lat.shape)
    t2m_sum = np.zeros(lat.shape)
    n_days = 0
    ser_days = {d: [] for d in D.DEFINITIONS}
    ser = {("0606", v): [] for v in SERIES_0606}
    ser.update({(d, "tp"): [] for d in ("1818", "0000")})
    for m in months:
        for defn in D.DEFINITIONS:
            days = expected_days(defn, year, m, first, last)
            for kind in ("sfc", "pl"):
                want = ()
                if kind == "sfc":
                    want = SERIES_0606 if defn == "0606" else ("tp",)
                vals = {n: [] for n in want}

                def on_field(name, i, a):
                    nonlocal tp_sum, t2m_sum
                    vals[name].append([np.nan, np.nan] if a is None else region_means(a, land))
                    if defn == "0606" and a is not None:
                        if name == "tp":
                            tp_sum += a
                        elif name == "t2m":
                            t2m_sum += a

                ok = check_and_read(D.daily_path(root, defn, kind, year, m), defn, kind, days, want,
                                    problems, on_field)
                if kind != "sfc" or not ok:
                    continue
                ser_days[defn] += days
                for name in want:
                    ser[(defn, name)] += vals[name]
                if defn == "0606":
                    n_days += len(days)
    print(f"CHECK {year}: " + ("OK" if not problems else f"{len(problems)} PROBLEMS"))
    for p in problems:
        print("  " + p)

    out = root / "stats" / f"nora3_daily_stats_{year:04d}.nc"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".nc.tmp")
    with netCDF4.Dataset(tmp, "w") as ds:
        ds.createDimension("y", lat.shape[0])
        ds.createDimension("x", lat.shape[1])
        ds.createDimension("region", len(REGIONS))
        ds.setncattr("regions", "0: whole archive domain, 1: land (lsm >= 0.5)")
        ds.setncattr("year", year)
        ds.setncattr("n_days_0606", n_days)
        ds.setncattr("check", "OK" if not problems else "\n".join(problems))
        for name, a, units in (("tp_sum", tp_sum, "kg m-2"), ("t2m_sum", t2m_sum, "K")):
            v = ds.createVariable(name, "f8", ("y", "x"), zlib=True, complevel=4, shuffle=True)
            v.units = units
            v.long_name = f"sum over the {n_days} days of the year of the daily 0606 values"
            v[:] = a
        for defn, days in ser_days.items():
            ds.createDimension(f"time_{defn}", len(days))
            t = ds.createVariable(f"time_{defn}", "f8", (f"time_{defn}",))
            t.units = C.TIME_UNITS
            t[:] = [hours(dt.datetime(d.year, d.month, d.day)) for d in days]
        for (defn, name), vals in ser.items():
            v = ds.createVariable(f"{name}_{defn}", "f8", (f"time_{defn}", "region"))
            v.units = C.SFC_META[name]["units"]
            v.long_name = f"daily {defn} {name}, mean over region"
            if vals:
                v[:] = np.asarray(vals)
    tmp.replace(out)
    print(f"written {out}")
    return 0 if not problems else 1


def do_combine(args):
    root = Path(args.daily) / "stats"
    files = sorted(root.glob("nora3_daily_stats_[0-9][0-9][0-9][0-9].nc"))
    if not files:
        sys.exit(f"no yearly files in {root}")
    clim_years = range(args.clim[0], args.clim[1] + 1)
    tp_c = t2m_c = None
    n_years = n_days = 0
    series = {}
    bad = []
    for f in files:
        with netCDF4.Dataset(f) as ds:
            year = int(ds.year)
            if ds.check != "OK":
                bad.append(year)
            if year in clim_years:
                if int(ds.n_days_0606) < args.min_days:
                    sys.exit(f"{f}: only {ds.n_days_0606} days, cannot be used for the climatology")
                tp = ds.variables["tp_sum"][:]
                t2 = ds.variables["t2m_sum"][:]
                tp_c = tp if tp_c is None else tp_c + tp
                t2m_c = t2 if t2m_c is None else t2m_c + t2
                n_years += 1
                n_days += int(ds.n_days_0606)
            for name, v in ds.variables.items():
                if v.dimensions[0].startswith("time_") and v.ndim <= 2:
                    series.setdefault(name, []).append(np.asarray(v[:]))
    missing = [y for y in clim_years if y not in {int(f.stem[-4:]) for f in files}]
    if missing:
        sys.exit(f"climatology years missing: {missing}")
    out = root / f"nora3_daily_stats_{files[0].stem[-4:]}-{files[-1].stem[-4:]}.nc"
    with netCDF4.Dataset(files[0]) as f0, netCDF4.Dataset(out, "w") as ds:
        ds.createDimension("y", f0.dimensions["y"].size)
        ds.createDimension("x", f0.dimensions["x"].size)
        ds.createDimension("region", len(REGIONS))
        ds.setncattr("regions", f0.regions)
        ds.setncattr("years_with_check_problems", str(bad) if bad else "none")
        ds.setncattr("climatology", f"{clim_years[0]}-{clim_years[-1]}, daily 0606 dataset")
        v = ds.createVariable("tp_annual", "f4", ("y", "x"), zlib=True, complevel=4,
                              least_significant_digit=1)
        v.units = "kg m-2"
        v.long_name = f"mean annual total precipitation {clim_years[0]}-{clim_years[-1]}"
        v[:] = tp_c / n_years
        v = ds.createVariable("t2m_mean", "f4", ("y", "x"), zlib=True, complevel=4,
                              least_significant_digit=2)
        v.units = "K"
        v.long_name = f"mean 2 metre temperature {clim_years[0]}-{clim_years[-1]}"
        v[:] = t2m_c / n_days
        for name in sorted(series):
            if name.startswith("time_"):
                ds.createDimension(name, sum(len(a) for a in series[name]))
        for name in sorted(series):
            vals = np.concatenate(series[name])
            src = f0.variables[name]
            v = ds.createVariable(name, "f8" if name.startswith("time_") else "f4", src.dimensions)
            v.setncatts({k: src.getncattr(k) for k in src.ncattrs()})
            v[:] = vals
    print(f"{len(files)} years combined; years with check problems: {bad or 'none'}")
    print(f"written {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--year", type=int)
    p.add_argument("--task-id", type=int, help="SGE task: year = 1960 + task")
    p.add_argument("--months", type=int, nargs="*", help="only these months (tests)")
    p.add_argument("--combine", action="store_true")
    p.add_argument("--clim", type=int, nargs=2, default=(1991, 2020))
    p.add_argument("--min-days", type=int, default=365, help="days needed in a climatology year")
    p.add_argument("--daily", default=C.DAILY_ROOT)
    p.add_argument("--sixh", default=C.OUT_ROOT, help="6-hourly archive (for the invariant file)")
    p.add_argument("--first-stamp", default="1961-01-01T00")
    p.add_argument("--last-stamp", default="2026-11-01T00", help="last 6-hourly stamp in the archive")
    args = p.parse_args()
    if args.combine:
        return do_combine(args)
    if args.task_id:
        args.year = 1960 + args.task_id
    if not args.year:
        p.error("--year, --task-id or --combine")
    return do_year(args)


if __name__ == "__main__":
    sys.exit(main())
