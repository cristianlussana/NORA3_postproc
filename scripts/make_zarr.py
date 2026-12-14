#!/usr/bin/env python3
"""Zarr (anemoi) datasets of the NORA3 daily data, one store per day definition and decade.

Runs in the anemoi environment (Python >= 3.12, anemoi-datasets, zarr 3; see
env/setup_anemoi_venv.sh), not in the module Python of the rest of the repository.

Stores (ZARR_ROOT = /lustre/storeB/project/metkl/klinogrid/archive/nora3/zarr):

  daily/<def>/nora3-3km-daily-<def>-<Y0>-<Y0+9>-v1.zarr     Zarr v3, 10 dates per shard file
  build/<def>/...                                         temporary Zarr v2 store (anemoi create)
  recipes/<name>.yaml                                     recipe of each store
  aux/nora3_invariant_for_anemoi.nc                       z and lsm with a time axis (1961-01-01)

Decades: 1961-1970, 1971-1980, ..., 2021-2030 (the last one ends at ZARR_LAST_DAY).
Variables: the 44 daily fields, z and lsm (constant), and 6 forcings computed by anemoi.

Subcommands
  list                       the stores and their state
  recipe   <def> <period>    write the recipe (and the invariant file if missing)
  paths    <def> <period>    paths of a store (for the job scripts)
  loaded   <def> <period>    are all dates written into the temporary store? (before finalise)
  check    <def> <period>    compare the store with the daily NetCDF files
  stats    [--defs ...]      write the 1961-2025 statistics into all stores (after all are built)
  wg       <def>             stream configuration for the WeatherGenerator

<period> is the decade, given by its first year (1961, 1971, ..., 2021) or as 1961-1970.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from nora3_6h import config as C  # noqa: E402
from nora3_6h import daily as D  # noqa: E402

FIRST_STAMP = dt.datetime(1961, 1, 1)          # first 6-hourly step of the archive
INVARIANT_DATE = "1961-01-01T00:00:00"         # date given to the constant fields
COMPRESSOR = {"name": "blosc", "configuration": {"cname": "zstd", "clevel": 3, "shuffle": "bitshuffle"}}


def day(s: str | dt.date) -> dt.date:
    return s if isinstance(s, dt.date) else dt.date.fromisoformat(str(s)[:10])


def first_day(defn: str) -> dt.date:
    """First day whose window starts at or after the first 6-hourly step."""
    d = FIRST_STAMP.date()
    while D.window(defn, d)[0] < FIRST_STAMP:
        d += dt.timedelta(days=1)
    return d


@dataclass
class Store:
    defn: str
    label: str            # "1961-1970" (decades) or "20200101-20200103" (--periods)
    start: dt.date
    end: dt.date
    stats_start: dt.date | None
    stats_end: dt.date | None
    root: Path

    @property
    def name(self) -> str:
        return f"nora3-3km-daily-{self.defn}-{self.label}-{C.ZARR_VERSION}"

    @property
    def path(self) -> Path:
        return self.root / "daily" / self.defn / f"{self.name}.zarr"

    @property
    def build(self) -> Path:
        return self.root / "build" / self.defn / f"{self.name}.zarr"

    @property
    def recipe(self) -> Path:
        return self.root / "recipes" / f"{self.name}.yaml"

    @property
    def ndays(self) -> int:
        return (self.end - self.start).days + 1


def stores(defn: str, root: Path, last_day=C.ZARR_LAST_DAY, stats_end=C.ZARR_STATS_END,
           periods: str | None = None) -> list[Store]:
    """Decades 1961-1970, ..., or the periods starting at the comma-separated dates `periods`."""
    last, s_end = day(last_day), day(stats_end)
    if periods:
        starts = [day(x) for x in periods.split(",")]
        bounds = [(a, b - dt.timedelta(days=1), None) for a, b in zip(starts[:-1], starts[1:])]
        bounds.append((starts[-1], last, None))
    else:
        bounds = [(dt.date(y0, 1, 1), dt.date(y0 + 9, 12, 31), f"{y0}-{y0 + 9}")
                  for y0 in range(C.ZARR_FIRST_YEAR, last.year + 1, 10)]
    out = []
    for a, b, label in bounds:
        start, end = max(a, first_day(defn)), min(b, last)
        if start > end:
            continue
        ss, se = start, min(end, s_end)
        label = label or f"{a:%Y%m%d}-{b:%Y%m%d}"
        out.append(Store(defn, label, start, end, ss if ss <= se else None, se if ss <= se else None, root))
    return out


def all_stores(defn: str, args) -> list[Store]:
    return stores(defn, Path(args.root), args.last_day, args.stats_end, args.periods)


def find(defn: str, key: str, args) -> Store:
    for s in all_stores(defn, args):
        if key in (s.label, s.label.split("-")[0]):
            return s
    sys.exit(f"no store for definition {defn} and period {key}")


# --------------------------------------------------------------------------- recipe
def invariant_file(root: Path, sixh: Path) -> Path:
    """z and lsm of the invariant file with a time axis of one date (anemoi ignores fields without time)."""
    out = root / "aux" / "nora3_invariant_for_anemoi.nc"
    if out.exists():
        return out
    import xarray as xr
    out.parent.mkdir(parents=True, exist_ok=True)
    with xr.open_dataset(sixh / C.INVARIANT_NAME) as inv:
        ds = inv[["z", "lsm"]].astype("float32").expand_dims(time=[np.datetime64(INVARIANT_DATE, "s")])
        ds.attrs["comment"] = (f"z and lsm of {C.INVARIANT_NAME} with a time axis of one date "
                               f"({INVARIANT_DATE}), for anemoi-datasets (repeated_dates, mode constant)")
        tmp = out.with_suffix(".nc.tmp")
        ds.to_netcdf(tmp)
    tmp.replace(out)
    return out


def recipe_text(s: Store, daily_root: Path, invariant: Path, group_by: int) -> str:
    desc = D.DEFINITIONS[s.defn][2]
    nc = "{date:strftime(%Y)}/nora3_daily_" + s.defn + "_{kind}_{date:strftime(%Y%m)}.nc"
    sfc = f"{daily_root}/{s.defn}/sfc/" + nc.replace("{kind}", "sfc")
    pl = f"{daily_root}/{s.defn}/pl/" + nc.replace("{kind}", "pl")
    comp = json.dumps([COMPRESSOR])
    return f"""# Anemoi recipe written by scripts/make_zarr.py (NORA3_postproc). Do not edit: regenerate.
description: |
  NORA3 (HARMONIE-AROME 3 km hindcast, MET Norway) daily aggregates, definition {s.defn}:
  {desc}. {s.start} to {s.end}. Cropped to MET Nordic + 200 km (domain.json in NORA3_postproc).
  Constant fields z (surface geopotential) and lsm; forcings computed by anemoi.

name: {s.name}

dates:
  start: {s.start}T00:00:00
  end: {s.end}T00:00:00
  frequency: 24h

build:
  group_by: {group_by}

output:
  chunking: {{dates: 1}}
  compressors: {comp}

statistics:
  start: {s.stats_start}T00:00:00
  end: {s.stats_end}T00:00:00

input:
  join:
    - netcdf:
        path: {sfc}
    - netcdf:
        path: {pl}
    - repeated_dates:
        mode: constant
        date: {INVARIANT_DATE}
        source:
          netcdf:
            path: {invariant}
    - forcings:
        template: ${{input.join.0.netcdf}}
        param: [{", ".join(C.ZARR_FORCINGS)}]
"""


def cmd_recipe(args):
    s = find(args.defn, args.period, args)
    if s.stats_start is None:
        sys.exit(f"{s.name}: no day before {args.stats_end}; statistics period would be empty")
    inv = invariant_file(Path(args.root), Path(args.sixh))
    s.recipe.parent.mkdir(parents=True, exist_ok=True)
    s.recipe.write_text(recipe_text(s, Path(args.daily), inv, args.group_by))
    print(s.recipe)


def cmd_paths(args):
    """Shell assignments for the job scripts: eval "$(make_zarr.py paths 0606 2011)"."""
    s = find(args.defn, args.period, args)
    print(f"NAME={s.name}\nRECIPE={s.recipe}\nBUILD={s.build}\nFINAL={s.path}\n"
          f"TMPFINAL={s.path.parent / '.tmp' / s.path.name}\nNDAYS={s.ndays}")


def cmd_loaded(args):
    """Are all chunks of the temporary Zarr v2 store written? (before finalise)"""
    s = find(args.defn, args.period, args)
    meta = json.loads((s.build / "data" / ".zarray").read_text())
    shape, chunks = meta["shape"], meta["chunks"]
    per_date = int(np.prod([-(-a // c) for a, c in zip(shape[1:], chunks[1:])]))
    count = np.zeros(-(-shape[0] // chunks[0]), dtype=int)
    for f in (s.build / "data").iterdir():
        parts = f.name.split(".")
        if len(parts) == len(shape) and all(p.isdigit() for p in parts):
            count[int(parts[0])] += 1
    bad = np.flatnonzero(count < per_date)
    print(f"{s.build}: {len(count)} date chunks x {per_date} grid chunks; incomplete: {len(bad)}")
    if len(bad):
        runs, start = [], bad[0]
        for a, b in zip(bad[:-1], bad[1:]):
            if b != a + 1:
                runs.append((start, a)); start = b
        runs.append((start, bad[-1]))
        first = s.start
        for a, b in runs[:20]:
            print(f"   missing dates {first + dt.timedelta(days=int(a))} .. {first + dt.timedelta(days=int(b))}"
                  f" (index {a}-{b})")
        print(f"LOADED {s.name}: NO")
        return 1
    print(f"LOADED {s.name}: OK")
    return 0


# --------------------------------------------------------------------------- list
def nfiles(p: Path) -> int:
    return sum(1 for _ in p.rglob("*")) if p.exists() else 0


def cmd_list(args):
    for defn in args.defs:
        for s in all_stores(defn, args):
            state = "done" if (s.path / "zarr.json").exists() else (
                "building" if s.build.exists() else "missing")
            stats = ""
            if state == "done":
                import zarr
                a = zarr.open_group(str(s.path), mode="r").attrs
                stats = f"stats {a.get('statistics_start_date', '?')[:10]}..{a.get('statistics_end_date', '?')[:10]}"
            print(f"{s.defn} {s.label}  {s.start}..{s.end} ({s.ndays:4d} days)  {state:8s}  "
                  f"files {nfiles(s.path) if state == 'done' else nfiles(s.build):6d}  {stats}  {s.path}")


# --------------------------------------------------------------------------- check
def cmd_check(args):
    """Dates, variables and values of a store against the daily NetCDF files."""
    import netCDF4
    from anemoi.datasets import open_dataset

    s = find(args.defn, args.period, args)
    path = Path(args.path) if args.path else s.path
    ds = open_dataset(str(path))
    problems = []
    dates = ds.dates.astype("datetime64[D]").astype(object)
    if dates[0] != s.start or dates[-1] != s.end or len(dates) != s.ndays:
        problems.append(f"dates {dates[0]}..{dates[-1]} ({len(dates)}) != {s.start}..{s.end} ({s.ndays})")
    if len(getattr(ds, "missing", [])):
        problems.append(f"missing dates: {sorted(ds.missing)[:5]}")
    names = ds.variables
    for want in ["z", "lsm", *C.ZARR_FORCINGS, "t2m", "tp", "t_850"]:
        if want not in names:
            problems.append(f"variable {want} missing")
    tv = ds.typed_variables
    for n in ("z", "lsm"):
        if n in tv and not tv[n].is_constant_in_time:
            problems.append(f"{n} is not constant in time")
    for n in C.ZARR_FORCINGS:
        if n in tv and not tv[n].is_computed_forcing:
            problems.append(f"{n} is not a computed forcing")
    print(f"{path}: {len(names)} variables, {len(dates)} dates, grid {ds.shape[-1]} points")

    rng = np.random.default_rng(0)
    picks = sorted({0, len(dates) - 1, *rng.integers(0, len(dates), args.ndates).tolist()})
    daily = Path(args.daily)
    nmax = 0.0
    for i in picks:
        d = dates[i]
        row = ds[i][:, 0, :]
        for kind in ("sfc", "pl"):
            f = daily / s.defn / kind / f"{d.year}" / f"nora3_daily_{s.defn}_{kind}_{d:%Y%m}.nc"
            with netCDF4.Dataset(f) as nc:
                t = netCDF4.num2date(nc.variables["time"][:], nc.variables["time"].units)
                k = [j for j, x in enumerate(t) if (x.year, x.month, x.day) == (d.year, d.month, d.day)][0]
                for v, var in nc.variables.items():
                    if var.ndim < 3 or v in ("time_bnds",):
                        continue
                    if var.ndim == 3:
                        pairs = [(v, var[k])]
                    else:
                        lev = nc.variables["pressure_level"][:]
                        pairs = [(f"{v}_{int(p)}", var[k, j]) for j, p in enumerate(lev)]
                    for name, a in pairs:
                        ref = np.asarray(a, dtype=np.float32).ravel()
                        got = row[names.index(name)]
                        err = float(np.max(np.abs(got - ref)))
                        nmax = max(nmax, err / max(float(np.max(np.abs(ref))), 1e-30))
                        if err > 1e-6 * max(float(np.max(np.abs(ref))), 1.0):
                            problems.append(f"{d} {name}: max difference {err}")
    print(f"values of {len(picks)} dates compared with the NetCDF files: max relative difference {nmax:.2e}")
    print(f"CHECK {s.name}: " + ("OK" if not problems else f"{len(problems)} PROBLEMS"))
    for p in problems[:50]:
        print("  " + p)
    return 0 if not problems else 1


# --------------------------------------------------------------------------- statistics
STATS = ("mean", "stdev", "minimum", "maximum")


def own_statistics(path: Path):
    """The statistics of the store's own period (kept in decade_* once the combined ones are written)."""
    import zarr
    g = zarr.open_group(str(path), mode="r")
    a = g.attrs
    if "decade_mean" in g:
        st = {k: np.asarray(g[f"decade_{k}"][:], dtype=np.float64) for k in STATS}
        s0, s1 = a["decade_statistics_start_date"], a["decade_statistics_end_date"]
    else:
        st = {k: np.asarray(g[k][:], dtype=np.float64) for k in STATS}
        s0, s1 = a["statistics_start_date"], a["statistics_end_date"]
    if a.get("missing_dates"):
        raise ValueError(f"{path}: missing dates {a['missing_dates'][:5]}; counts would be wrong")
    ncell = g["data"].shape[-1] * g["data"].shape[2]
    n = ((day(s1) - day(s0)).days + 1) * ncell          # no NaN in the data (allow_nans false)
    return st, day(s0), day(s1), n, list(a["variables"])


def combine(parts):
    """Exact combination of (mean, stdev (population), min, max, count) of disjoint periods."""
    n = np.array([p[3] for p in parts], dtype=np.float64)[:, None]
    mean = np.array([p[0]["mean"] for p in parts])
    var = np.array([p[0]["stdev"] for p in parts]) ** 2
    N = n.sum()
    M = (n * mean).sum(axis=0) / N
    m2 = (n * var).sum(axis=0) + (n * (mean - M) ** 2).sum(axis=0)
    return {"mean": M, "stdev": np.sqrt(m2 / N),
            "minimum": np.min([p[0]["minimum"] for p in parts], axis=0),
            "maximum": np.max([p[0]["maximum"] for p in parts], axis=0)}


def cmd_stats(args):
    import zarr
    for defn in args.defs:
        ss = [s for s in all_stores(defn, args) if s.stats_start]
        missing = [s.name for s in ss if not (s.path / "zarr.json").exists()]
        if missing:
            sys.exit(f"{defn}: stores not built yet: {missing}")
        parts = [own_statistics(s.path) for s in ss]
        for s, p in zip(ss, parts):
            if (p[1], p[2]) != (s.stats_start, s.stats_end):
                sys.exit(f"{s.path}: own statistics {p[1]}..{p[2]} != expected {s.stats_start}..{s.stats_end}")
            if p[4] != parts[0][4]:
                sys.exit(f"{s.path}: variables differ from {ss[0].path}")
        days = sorted((p[1], p[2]) for p in parts)
        for a, b in zip(days[:-1], days[1:]):
            if a[1] + dt.timedelta(days=1) != b[0]:
                sys.exit(f"{defn}: gap or overlap in the statistics periods: {a} {b}")
        tot = combine(parts)
        s0, s1 = days[0][0], days[-1][1]
        print(f"{defn}: statistics {s0}..{s1} from {len(parts)} stores")
        for name, m, sd in list(zip(parts[0][4], tot["mean"], tot["stdev"]))[:: max(1, len(tot["mean"]) // 8)]:
            print(f"   {name:16s} mean {m: .4g}  stdev {sd:.4g}")
        if args.dry_run:
            continue
        for s, p in zip(ss, parts):
            g = zarr.open_group(str(s.path), mode="r+")
            if "decade_mean" not in g:
                for k in STATS:
                    g.create_array(f"decade_{k}", data=p[0][k])
                g.attrs.update(decade_statistics_start_date=f"{p[1]}T00:00:00",
                               decade_statistics_end_date=f"{p[2]}T00:00:00")
            for k in STATS:
                g[k][:] = tot[k]
            g.attrs.update(statistics_start_date=f"{s0}T00:00:00", statistics_end_date=f"{s1}T00:00:00",
                           statistics_comment=(f"combined from the {len(ss)} {defn} stores "
                                               f"{ss[0].label} to {ss[-1].label} (scripts/make_zarr.py "
                                               f"stats); the store's own statistics are in decade_*"))
            print(f"   written into {s.path}")


# --------------------------------------------------------------------------- WeatherGenerator
def cmd_wg(args):
    ss = all_stores(args.defn, args)
    done = [s for s in ss if (s.path / "zarr.json").exists() or args.all]
    if not done:
        sys.exit(f"no {args.defn} store built yet (--all to list them anyway)")
    paths = [str(Path(args.dir) / s.path.name) if args.dir else str(s.path) for s in done]
    if len(paths) == 1:                     # anemoi's concat needs at least two datasets
        dataset = f"    dataset : {paths[0]}"
    else:
        dataset = "    dataset :\n      concat :\n" + "\n".join(f"        - {x}" for x in paths)
    print(f"""NORA3_daily_{args.defn} :
  type : anemoi
  anemoi_config :
{dataset}
  frequency : 24:00:00
  geoinfo_channels : ['z', 'lsm', 'cos_latitude', 'sin_latitude', 'cos_longitude', 'sin_longitude',
                      'cos_julian_day', 'sin_julian_day']""")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=C.ZARR_ROOT)
    p.add_argument("--daily", default=C.DAILY_ROOT)
    p.add_argument("--sixh", default=C.OUT_ROOT, help="6-hourly archive (invariant file)")
    p.add_argument("--last-day", default=C.ZARR_LAST_DAY)
    p.add_argument("--stats-end", default=C.ZARR_STATS_END)
    p.add_argument("--periods", help="start dates of the stores, comma-separated (tests; default: decades)")
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("list"); q.add_argument("--defs", nargs="+", default=list(D.DEFINITIONS))
    q = sub.add_parser("recipe"); q.add_argument("defn"); q.add_argument("period", help="e.g. 2011 or 2011-2020")
    q.add_argument("--group-by", type=int, default=4, help="dates read and written together")
    q = sub.add_parser("paths"); q.add_argument("defn"); q.add_argument("period")
    q = sub.add_parser("loaded"); q.add_argument("defn"); q.add_argument("period")
    q = sub.add_parser("check"); q.add_argument("defn"); q.add_argument("period")
    q.add_argument("--path", help="store to check (default: the final store)")
    q.add_argument("--ndates", type=int, default=3, help="random dates compared (plus first and last)")
    q = sub.add_parser("stats"); q.add_argument("--defs", nargs="+", default=list(D.DEFINITIONS))
    q.add_argument("--dry-run", action="store_true")
    q = sub.add_parser("wg"); q.add_argument("defn")
    q.add_argument("--all", action="store_true", help="all stores, also those not built yet")
    q.add_argument("--dir", help="folder of the stores on the machine where WG runs (default: ZARR_ROOT/daily/<def>)")
    args = p.parse_args()
    return {"list": cmd_list, "recipe": cmd_recipe, "paths": cmd_paths, "loaded": cmd_loaded, "check": cmd_check, "stats": cmd_stats,
            "wg": cmd_wg}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main() or 0)
