#!/usr/bin/env python3
"""Zarr (anemoi) dataset of the NORA3 monthly files, for the WeatherGenerator.

Runs in the anemoi environment, like make_zarr.py. One store for the whole period:

  ZARR_ROOT/monthly/nora3-3km-monthly-<first>-<last>-v1.zarr     Zarr v2 as built by anemoi
  ZARR_ROOT/build/monthly/...                                      while it is being built
  ZARR_ROOT/recipes/<name>.yaml

Time axis: anemoi has no calendar-month frequency (and WeatherGenerator windows have a
fixed length), so the store has a DAILY axis from the first to the last month, with
data on the 1st of each month at 00 UTC and every other day declared missing
(`dates: missing:` in the recipe). Only the month chunks exist on disk; the
statistics leave the missing days out; WeatherGenerator drops the missing days with
`drop_samples_with_missing: "all_sources"` (see claude/nora3_monthly_design.md).
The store is NOT copied to Zarr v3: `anemoi-datasets copy` counts files and fails on
the missing days (anemoi-datasets 0.5.52).

Variables: the 41 monthly sfc variables, the pl means as <field>_<hPa>, z and lsm
(constant), and the 6 forcings of the daily stores.

Subcommands
  recipe              write the recipe (and the invariant file if missing)
  paths               paths of the store (for the job script)
  loaded              are all months written into the build store? (before finalise)
  check [--path P]    dates, missing days, variables and values against the monthly NetCDF files
  list                state of the store
  wg [--dir D]        stream configuration for the WeatherGenerator
"""
from __future__ import annotations

import argparse
import calendar
import datetime as dt
import json
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from nora3_6h import config as C  # noqa: E402
import make_zarr as MZ  # noqa: E402   (invariant file, compressor, statistics format)


def ym(s: str) -> dt.date:
    y, m = str(s)[:7].split("-")
    return dt.date(int(y), int(m), 1)


@dataclass
class Store:
    first: dt.date          # 1st of the first month
    last: dt.date           # 1st of the last month
    stats_last: dt.date     # 1st of the last month in the statistics
    root: Path

    @property
    def name(self) -> str:
        return f"nora3-3km-monthly-{self.first:%Y%m}-{self.last:%Y%m}-{C.ZARR_VERSION}"

    @property
    def path(self) -> Path:
        return self.root / "monthly" / f"{self.name}.zarr"

    @property
    def build(self) -> Path:
        return self.root / "build" / "monthly" / f"{self.name}.zarr"

    @property
    def recipe(self) -> Path:
        return self.root / "recipes" / f"{self.name}.yaml"

    def days(self) -> list:
        n = (self.last - self.first).days + 1
        return [self.first + dt.timedelta(days=k) for k in range(n)]

    def months(self) -> list:
        return [d for d in self.days() if d.day == 1]

    def missing(self) -> list:
        return [d for d in self.days() if d.day != 1]


def store(args) -> Store:
    stats_last = min(ym(args.last), ym(args.stats_end))
    return Store(ym(args.first), ym(args.last), stats_last, Path(args.root))


# --------------------------------------------------------------------------- recipe
def recipe_text(s: Store, monthly_root: Path, invariant: Path) -> str:
    sfc = f"{monthly_root}/sfc/nora3_monthly_sfc_" + "{date:strftime(%Y)}.nc"
    pl = f"{monthly_root}/pl/nora3_monthly_pl_" + "{date:strftime(%Y)}.nc"
    comp = json.dumps([MZ.COMPRESSOR])
    missing = "\n".join(f"    - {d}T00:00:00" for d in s.missing())
    return f"""# Anemoi recipe written by scripts/make_monthly_zarr.py (NORA3_postproc). Do not edit: regenerate.
description: |
  NORA3 (HARMONIE-AROME 3 km hindcast, MET Norway) monthly fields and climate indices
  (scripts/make_monthly.py, package climagg), {s.first:%Y-%m} to {s.last:%Y-%m}. Daily time axis
  with data on the 1st of each month 00 UTC; all other days are missing on purpose.
  t2m, tp and their indices from 0606 days, mx2t, mn2t and their indices from 1818 days,
  everything else from calendar days (see the monthly_window attribute in the NetCDF files).
  Constant fields z and lsm; forcings computed by anemoi.

name: {s.name}

dates:
  start: {s.first}T00:00:00
  end: {s.last}T00:00:00
  frequency: 24h
  missing:
{missing}

build:
  group_by: monthly

output:
  chunking: {{dates: 1}}
  compressors: {comp}

statistics:
  start: {s.first}T00:00:00
  end: {s.stats_last}T00:00:00

input:
  join:
    - netcdf:
        path: {sfc}
    - netcdf:
        path: {pl}
    - repeated_dates:
        mode: constant
        date: {MZ.INVARIANT_DATE}
        source:
          netcdf:
            path: {invariant}
    - forcings:
        template: ${{input.join.0.netcdf}}
        param: [{", ".join(C.ZARR_FORCINGS)}]
"""


def cmd_recipe(args):
    s = store(args)
    inv = MZ.invariant_file(Path(args.root), Path(args.sixh))
    s.recipe.parent.mkdir(parents=True, exist_ok=True)
    s.recipe.write_text(recipe_text(s, Path(args.monthly), inv))
    print(s.recipe)


def cmd_paths(args):
    s = store(args)
    print(f"NAME={s.name}\nRECIPE={s.recipe}\nBUILD={s.build}\nFINAL={s.path}\nNMONTHS={len(s.months())}")


def cmd_loaded(args):
    """Are all chunks of every month written? (the missing days have none)"""
    s = store(args)
    meta = json.loads((s.build / "data" / ".zarray").read_text())
    shape, chunks = meta["shape"], meta["chunks"]
    per_date = int(np.prod([-(-a // c) for a, c in zip(shape[1:], chunks[1:])]))
    count = np.zeros(shape[0], dtype=int)
    for f in (s.build / "data").iterdir():
        parts = f.name.split(".")
        if len(parts) == len(shape) and all(p.isdigit() for p in parts):
            count[int(parts[0])] += 1
    days = s.days()
    bad = [d for i, d in enumerate(days) if d.day == 1 and count[i] < per_date]
    extra = [d for i, d in enumerate(days) if d.day != 1 and count[i] > 0]
    print(f"{s.build}: {len(s.months())} months x {per_date} grid chunks; incomplete months: {len(bad)}; "
          f"chunks on missing days: {len(extra)}")
    for d in bad[:20]:
        print(f"   incomplete {d:%Y-%m}")
    ok = not bad and not extra
    print(f"LOADED {s.name}: {'OK' if ok else 'NO'}")
    return 0 if ok else 1


# --------------------------------------------------------------------------- check
def cmd_check(args):
    import netCDF4
    from anemoi.datasets import open_dataset

    s = store(args)
    path = Path(args.path) if args.path else s.path
    ds = open_dataset(str(path))
    problems = []
    dates = list(ds.dates.astype("datetime64[D]").astype(object))
    if dates != s.days():
        problems.append(f"dates {dates[0]}..{dates[-1]} ({len(dates)}) != {s.first}..{s.last} ({len(s.days())})")
    want_missing = {i for i, d in enumerate(s.days()) if d.day != 1}
    if set(ds.missing) != want_missing:
        problems.append(f"missing days: {len(ds.missing)} != {len(want_missing)} (all days but the 1st)")
    names = ds.variables
    for want in ["z", "lsm", *C.ZARR_FORCINGS, "t2m", "tp", "FD", "RX5day", "t_850", "z_500"]:
        if want not in names:
            problems.append(f"variable {want} missing")
    tv = ds.typed_variables
    for n in ("z", "lsm"):
        if n in tv and not tv[n].is_constant_in_time:
            problems.append(f"{n} is not constant in time")
    for n in C.ZARR_FORCINGS:
        if n in tv and not tv[n].is_computed_forcing:
            problems.append(f"{n} is not a computed forcing")
    st = ds.statistics
    if not np.all(np.isfinite(st["mean"])) or not np.all(np.isfinite(st["stdev"])):
        problems.append("statistics not finite")
    print(f"{path}: {len(names)} variables, {len(dates)} days ({len(s.months())} months), grid {ds.shape[-1]} points")

    months = s.months()
    rng = np.random.default_rng(0)
    picks = sorted({0, len(months) - 1, *rng.integers(0, len(months), args.nmonths).tolist()})
    nmax = 0.0
    for k in picks:
        d = months[k]
        row = ds[dates.index(d)][:, 0, :]
        for kind in ("sfc", "pl"):
            f = Path(args.monthly) / kind / f"nora3_monthly_{kind}_{d.year}.nc"
            with netCDF4.Dataset(f) as nc:
                t = netCDF4.num2date(nc.variables["time"][:], nc.variables["time"].units)
                j = [i for i, x in enumerate(t) if (x.year, x.month) == (d.year, d.month)][0]
                for v, var in nc.variables.items():
                    if var.ndim < 3 or v == "time_bnds":
                        continue
                    if var.ndim == 3:
                        pairs = [(v, var[j])]
                    else:
                        lev = nc.variables["pressure_level"][:]
                        pairs = [(f"{v}_{int(p)}", var[j, i]) for i, p in enumerate(lev)]
                    for name, a in pairs:
                        if name not in names:
                            problems.append(f"variable {name} of {f.name} not in the store")
                            continue
                        ref = np.asarray(a, dtype=np.float32).ravel()
                        got = row[names.index(name)]
                        scale = max(float(np.max(np.abs(ref))), 1.0)
                        err = float(np.max(np.abs(got - ref)))
                        nmax = max(nmax, err / scale)
                        if err > 1e-6 * scale:
                            problems.append(f"{d:%Y-%m} {name}: max difference {err}")
    print(f"values of {len(picks)} months compared with the NetCDF files: max relative difference {nmax:.2e}")
    print(f"CHECK {s.name}: " + ("OK" if not problems else f"{len(problems)} PROBLEMS"))
    for p in problems[:50]:
        print("  " + p)
    return 0 if not problems else 1


def cmd_list(args):
    s = store(args)
    if (s.path / ".zattrs").exists() or (s.path / "zarr.json").exists():
        state, p = "done", s.path
    elif s.build.exists():
        state, p = "building", s.build
    else:
        state, p = "missing", s.path
    print(f"monthly {s.first:%Y-%m}..{s.last:%Y-%m} ({len(s.months())} months)  {state}  files {MZ.nfiles(p)}  {p}")


def cmd_wg(args):
    s = store(args)
    path = str(Path(args.dir) / s.path.name) if args.dir else str(s.path)
    print(f"""# Monthly stream: daily axis, data on the 1st of each month. In training_config use
#   time_window_len = time_window_step = forecast.time_step = 24:00:00, num_steps 0, offset 0,
#   data_loading.drop_samples_with_missing: "all_sources"   (station streams need window_has_missing)
#   start_date = 1st of the first month minus 1 day, end_date = 1st of the last month + 2 days,
#   samples_per_mini_epoch <= number of months.
NORA3_monthly :
  type : anemoi
  anemoi_config :
    dataset : {path}
  frequency : 24:00:00
  geoinfo_channels : ['z', 'lsm', 'cos_latitude', 'sin_latitude', 'cos_longitude', 'sin_longitude',
                      'cos_julian_day', 'sin_julian_day']""")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=C.ZARR_ROOT)
    p.add_argument("--monthly", default=C.MONTHLY_ROOT)
    p.add_argument("--sixh", default=C.OUT_ROOT, help="6-hourly archive (invariant file)")
    p.add_argument("--first", default=C.MONTHLY_FIRST, help="first month YYYY-MM")
    p.add_argument("--last", default=C.MONTHLY_LAST, help="last month YYYY-MM")
    p.add_argument("--stats-end", default=C.ZARR_STATS_END, help="last month of the statistics")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("recipe")
    sub.add_parser("paths")
    sub.add_parser("loaded")
    q = sub.add_parser("check")
    q.add_argument("--path", help="store to check (default: the final store)")
    q.add_argument("--nmonths", type=int, default=3, help="random months compared (plus first and last)")
    sub.add_parser("list")
    q = sub.add_parser("wg")
    q.add_argument("--dir", help="folder of the store on the machine where WG runs")
    args = p.parse_args()
    return {"recipe": cmd_recipe, "paths": cmd_paths, "loaded": cmd_loaded, "check": cmd_check,
            "list": cmd_list, "wg": cmd_wg}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main() or 0)
