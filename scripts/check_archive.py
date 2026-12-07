#!/usr/bin/env python3
"""Check that the 6-hourly NORA3 archive is complete and sane.

Three levels, each including the previous one:

  exist   (default) every expected sfc/pl file is there, no leftover *.tmp
          files, no suspiciously small files; gaps are explained from the
          job logs (source data missing vs. job failed / not run).
          Fast: only lists directories.
  open    also opens every file: variables, grid size (domain), pressure
          levels and time value against the file name.
  values  also reads all fields: no NaN, values within plausible ranges,
          mx2t >= mn2t. Values that are possible but suspicious (e.g. gusts
          > 100 m/s, > 300 mm in 6 h) are WARNINGS with their position, not
          problems. Slow (reads the whole archive): run per year in the
          queue with scripts/submit_check.sh.

Examples
  python3 scripts/check_archive.py                               # whole period, exist
  python3 scripts/check_archive.py --start 2020-01 --end 2020-12 --level open
  python3 scripts/check_archive.py --year 2020 --level values --workers 4

A report is written to <out>/checks/. Exit code 0 = no problems, 1 = problems.
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import re
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from nora3_6h import config as C  # noqa: E402
from nora3_6h import domain  # noqa: E402

KINDS = ("sfc", "pl")
FIRST, LAST = "1961-01", "2026-12"

# Values outside RANGES are PROBLEMS (impossible / processing error).
# Values inside RANGES but outside WARN_RANGES are WARNINGS: physically
# suspicious model extremes (e.g. gust spikes over steep terrain) that are kept
# in the archive as NORA3 produced them; they are listed with their position.
RANGES = {
    "sfc": {
        "t2m": (170, 350), "mx2t": (170, 355), "mn2t": (165, 350), "fg10": (0, 200),
        "tp": (0, 1500), "sf": (0, 1000), "ssrd": (0, 3.0e7), "strd": (0, 1.5e7),
        "e": (-100, 100), "es": (-100, 100), "msl": (85000, 110000), "sp": (40000, 110000),
        "q2m": (0, 0.05), "tcc": (0, 1.001), "tcwv": (0, 100), "sd": (0, 1.0e6),
        "u10": (-100, 100), "v10": (-100, 100), "si10": (0, 100), "wdir10": (0, 360),
    },
    "pl": {
        "z": (-20000, 80000), "t": (170, 330), "r": (-0.01, 1.6),
        "u": (-150, 150), "v": (-150, 150), "w": (-50, 50),
    },
}
WARN_RANGES = {
    "sfc": {"fg10": (0, 100), "tp": (0, 300), "sf": (0, 200), "si10": (0, 60),
            "u10": (-60, 60), "v10": (-60, 60), "tcwv": (0, 70)},
    "pl": {},
}
EXPECTED_VARS = {"sfc": list(C.SFC_META), "pl": list(C.PL_META)}
EXPECTED_UNITS = {"sfc": {"tcwv": "kg m-2"}, "pl": {}}

_LATLON = {}


def _latlon(inv_path):
    """2-D lat/lon of the archive grid (cached per process), or None."""
    if inv_path not in _LATLON:
        _LATLON[inv_path] = None
        if inv_path and Path(inv_path).exists():
            import netCDF4
            with netCDF4.Dataset(inv_path) as ds:
                _LATLON[inv_path] = (ds.variables["latitude"][:], ds.variables["longitude"][:])
    return _LATLON[inv_path]


# --------------------------------------------------------------------------- helpers
def parse_month(s):
    y, m = s.split("-")
    return int(y), int(m)


def months(first, last):
    y, m = first
    while (y, m) <= last:
        yield y, m
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def steps(y, m):
    t = dt.datetime(y, m, 1)
    while t.month == m:
        yield t
        t += dt.timedelta(hours=6)


def task_id(y, m):
    return (y - 1961) * 12 + m


def ranges_of(ids):
    """[1,2,3,7,8] -> ['1-3', '7-8']"""
    ids = sorted(set(ids))
    out, start, prev = [], None, None
    for i in ids:
        if start is None:
            start = prev = i
        elif i == prev + 1:
            prev = i
        else:
            out.append(f"{start}-{prev}" if prev > start else f"{start}")
            start = prev = i
    if start is not None:
        out.append(f"{start}-{prev}" if prev > start else f"{start}")
    return out


def log_status(out, y, m):
    """'ok', 'no log', 'running/killed' or 'exit N' for the month's job log."""
    p = Path(out) / "logs" / f"{y:04d}" / f"nora3_6h_{y:04d}{m:02d}.log"
    if not p.exists():
        return "no log"
    codes = re.findall(r"===== exit code (\d+)", p.read_text(errors="replace"))
    if not codes:
        return "running/killed"
    return "ok" if codes[-1] == "0" else f"exit {codes[-1]}"


def source_missing(out, y, m):
    """Valid times listed by make_6h as having missing source files."""
    p = Path(out) / "logs" / f"{y:04d}" / f"missing_{y:04d}{m:02d}.txt"
    if not p.exists():
        return set()
    return {line.split()[0] for line in p.read_text().splitlines() if line.strip()}


# --------------------------------------------------------------------------- per-file checks
def check_file(args):
    """Open (and optionally read) one file. Returns (path, problems, warnings)."""
    path, kind, valid, level, shape, crop, inv_path = args
    import netCDF4
    problems, warnings = [], []
    try:
        with netCDF4.Dataset(path) as ds:
            names = set(ds.variables)
            missing = [v for v in EXPECTED_VARS[kind] if v not in names]
            if missing:
                problems.append(f"missing variables {missing}")
            ny, nx = len(ds.dimensions["y"]), len(ds.dimensions["x"])
            if shape and (ny, nx) != tuple(shape):
                problems.append(f"grid {ny}x{nx}, expected {shape[0]}x{shape[1]}")
            if crop is not None and getattr(ds, "domain", "").split(" from ")[0] != crop:
                problems.append(f"domain attribute '{getattr(ds, 'domain', '')}'")
            t = float(ds.variables["time"][0])
            want = (valid - C.TIME_REF).total_seconds() / 3600.0
            if abs(t - want) > 1e-6:
                problems.append(f"time {t} h, expected {want} h")
            for v, unit in EXPECTED_UNITS[kind].items():
                if v in names and getattr(ds.variables[v], "units", "") != unit:
                    problems.append(f"{v}: units '{getattr(ds.variables[v], 'units', '')}', expected "
                                    f"'{unit}' (run scripts/fix_tcwv_units.py)")
            if kind == "pl":
                lev = [float(v) for v in ds.variables["pressure_level"][:]]
                if lev != [float(p) for p in C.PRESSURE_LEVELS]:
                    problems.append(f"pressure levels {lev}")
            if level == "values":
                fields = {}
                for v in EXPECTED_VARS[kind]:
                    if v not in names:
                        continue
                    a = ds.variables[v][0]
                    a = a.filled(np.nan) if np.ma.isMaskedArray(a) else np.asarray(a)
                    n_nan = int(np.isnan(a).sum())
                    if n_nan:
                        problems.append(f"{v}: {n_nan} NaN/missing values")
                    if n_nan < a.size:
                        lo, hi = float(np.nanmin(a)), float(np.nanmax(a))
                        rlo, rhi = RANGES[kind][v]
                        wlo, whi = WARN_RANGES[kind].get(v, (rlo, rhi))
                        if lo < rlo or hi > rhi:
                            problems.append(f"{v}: range {lo:.4g}..{hi:.4g} outside {rlo:g}..{rhi:g}")
                        elif lo < wlo or hi > whi:
                            ext = np.nanargmax(np.abs(a - (wlo + whi) / 2.0))
                            idx = np.unravel_index(ext, a.shape)[-2:]
                            where = f"at y={idx[0]} x={idx[1]}"
                            ll = _latlon(inv_path)
                            if ll is not None:
                                where += f" ({float(ll[0][idx]):.2f}N {float(ll[1][idx]):.2f}E)"
                            warnings.append(f"{v}: range {lo:.4g}..{hi:.4g} outside {wlo:g}..{whi:g}, "
                                            f"extreme {float(a[(0,) * (a.ndim - 2) + idx]):.4g} {where}")
                    if v in ("mx2t", "mn2t"):
                        fields[v] = a
                if "mx2t" in fields and "mn2t" in fields:
                    bad = int(np.count_nonzero(fields["mx2t"] < fields["mn2t"] - 0.01))
                    if bad:
                        problems.append(f"mx2t < mn2t at {bad} points")
    except Exception as exc:  # unreadable / truncated file
        problems.append(f"cannot read: {exc}")
    return path, problems, warnings


# --------------------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default=FIRST, help=f"first month YYYY-MM (default {FIRST})")
    ap.add_argument("--end", default=LAST, help=f"last month YYYY-MM (default {LAST})")
    ap.add_argument("--year", type=int, help="shortcut for --start YYYY-01 --end YYYY-12")
    ap.add_argument("--task-id", type=int, help="SGE array task: year = 1960 + task id")
    ap.add_argument("--level", choices=("exist", "open", "values"), default="exist")
    ap.add_argument("--kinds", default="sfc,pl", help="comma list: sfc,pl")
    ap.add_argument("--workers", type=int, default=1, help="processes for --level open/values")
    ap.add_argument("--out", default=C.OUT_ROOT, help="archive root")
    ap.add_argument("--min-size-frac", type=float, default=0.3,
                    help="flag files smaller than this fraction of the median size")
    ap.add_argument("--max-list", type=int, default=50, help="max. problems printed per category")
    args = ap.parse_args(argv)

    if args.task_id is not None:
        args.year = 1960 + args.task_id
    if args.year:
        args.start, args.end = f"{args.year}-01", f"{args.year}-12"
    first, last = parse_month(args.start), parse_month(args.end)
    kinds = [k for k in args.kinds.split(",") if k]
    out = Path(args.out)
    d = domain.load()
    shape = d["shape"] if d else None
    crop = domain.describe().split(" from ")[0] if d else None

    lines = []

    def say(s=""):
        print(s)
        lines.append(s)

    say(f"archive {out}   months {args.start} .. {args.end}   level {args.level}   kinds {','.join(kinds)}")
    say(f"domain  {domain.describe()}")

    # ---- invariant file
    inv = out / C.INVARIANT_NAME
    if inv.exists():
        import netCDF4
        with netCDF4.Dataset(inv) as ds:
            ishape = (len(ds.dimensions["y"]), len(ds.dimensions["x"]))
        ok = shape is None or ishape == tuple(shape)
        say(f"invariant file: {'OK' if ok else 'WRONG GRID'} {ishape}")
    else:
        ok = False
        say("invariant file: MISSING")
    problems_found = not ok

    # ---- existence
    expected = 0
    present = defaultdict(int)
    sizes = defaultdict(list)
    gaps = defaultdict(list)          # (kind, reason) -> [valid]
    tmp_files = []
    month_gap = defaultdict(set)      # (y, m) -> reasons
    file_jobs = []

    for y, m in months(first, last):
        listing = {}
        for kind in kinds:
            mdir = out / kind / f"{y:04d}" / f"{m:02d}"
            listing[kind] = {}
            if mdir.is_dir():
                with os.scandir(mdir) as it:
                    for e in it:
                        if ".nc.tmp" in e.name:
                            tmp_files.append(e.path)
                        elif e.name.endswith(".nc"):
                            listing[kind][e.name] = e.stat().st_size
        src_missing = None
        for valid in steps(y, m):
            expected += 1
            for kind in kinds:
                p = C.out_path(out, kind, valid)
                size = listing[kind].get(p.name)
                if size is None:
                    if src_missing is None:
                        src_missing = source_missing(out, y, m)
                    if f"{valid:%Y-%m-%dT%H}" in src_missing:
                        reason = "source data missing"
                    else:
                        st = log_status(out, y, m)
                        reason = "job not run" if st == "no log" else f"job problem ({st})"
                    gaps[(kind, reason)].append(valid)
                    month_gap[(y, m)].add(reason)
                else:
                    present[kind] += 1
                    sizes[kind].append((size, p))
                    if args.level != "exist":
                        file_jobs.append((str(p), kind, valid, args.level, shape, crop, str(inv)))

    say()
    say(f"expected steps: {expected}")
    for kind in kinds:
        say(f"  {kind:3s}: {present[kind]} present, {expected - present[kind]} missing")

    if gaps:
        problems_found = True
        say("\nMISSING FILES")
        for (kind, reason), vs in sorted(gaps.items()):
            say(f"  {kind}  {reason}: {len(vs)} steps")
            for v in vs[: args.max_list]:
                say(f"      {v:%Y-%m-%d %H}")
            if len(vs) > args.max_list:
                say(f"      ... and {len(vs) - args.max_list} more (see report file)")
        rerun = [task_id(y, m) for (y, m), r in month_gap.items()
                 if any(not x.startswith("source") for x in r)]
        if rerun:
            say("\n  months to resubmit (existing files are skipped):")
            for r in ranges_of(rerun):
                say(f"      qsub -t {r} scripts/submit_6h.sh")

    if tmp_files:
        problems_found = True
        say(f"\nLEFTOVER TEMPORARY FILES: {len(tmp_files)} (from killed jobs; delete them)")
        for p in tmp_files[: args.max_list]:
            say(f"      {p}")

    for kind in kinds:
        if not sizes[kind]:
            continue
        s = np.array([x[0] for x in sizes[kind]], dtype=float)
        med = float(np.median(s))
        small = [(sz, p) for sz, p in sizes[kind] if sz < args.min_size_frac * med]
        say(f"\n{kind} file size: median {med / 1e6:.1f} MB, min {s.min() / 1e6:.1f} MB, "
            f"max {s.max() / 1e6:.1f} MB, total {s.sum() / 1e12:.3f} TB")
        if small:
            problems_found = True
            say(f"  SUSPICIOUSLY SMALL (< {args.min_size_frac:.0%} of median): {len(small)}")
            for sz, p in small[: args.max_list]:
                say(f"      {sz / 1e6:.1f} MB  {p}")

    # ---- open / values
    if file_jobs:
        say(f"\nchecking {len(file_jobs)} files (level {args.level}, {args.workers} worker(s)) ...")
        bad, warn = [], []
        if args.workers > 1:
            with Pool(args.workers) as pool:
                results = list(pool.imap_unordered(check_file, file_jobs, chunksize=8))
        else:
            results = [check_file(job) for job in file_jobs]
        for path, probs, warns in results:
            if probs:
                bad.append((path, probs))
            if warns:
                warn.append((path, warns))
        if bad:
            problems_found = True
            say(f"FILES WITH PROBLEMS: {len(bad)}")
            for path, probs in sorted(bad)[: args.max_list]:
                say(f"  {path}")
                for pr in probs:
                    say(f"      {pr}")
            if len(bad) > args.max_list:
                say(f"  ... and {len(bad) - args.max_list} more (see report file)")
        else:
            say("all files OK")
        if warn:
            say(f"\nWARNINGS (suspicious model extremes, kept as in NORA3): {len(warn)} files")
            for path, warns in sorted(warn)[: args.max_list]:
                say(f"  {path}")
                for w in warns:
                    say(f"      {w}")
            if len(warn) > args.max_list:
                say(f"  ... and {len(warn) - args.max_list} more (see report file)")
    else:
        bad, warn = [], []

    if problems_found:
        say("\nRESULT: PROBLEMS FOUND")
    else:
        say("\nRESULT: OK" + (f" ({sum(len(w) for _, w in warn)} warnings)" if warn else ""))

    # ---- full report (unabridged lists) to file
    rep_dir = out / "checks"
    tag = f"{first[0]:04d}{first[1]:02d}-{last[0]:04d}{last[1]:02d}_{args.level}"
    try:
        rep_dir.mkdir(parents=True, exist_ok=True)
        rep = rep_dir / f"check_{tag}.txt"
        full = list(lines)
        if gaps:
            full.append("\nFULL LIST OF MISSING FILES")
            for (kind, reason), vs in sorted(gaps.items()):
                full += [f"{kind} {v:%Y-%m-%dT%H} {reason}" for v in vs]
        if bad:
            full.append("\nFULL LIST OF FILES WITH PROBLEMS")
            for path, probs in sorted(bad):
                full += [f"{path}: {pr}" for pr in probs]
        if warn:
            full.append("\nFULL LIST OF WARNINGS")
            for path, warns in sorted(warn):
                full += [f"{path}: WARNING {w}" for w in warns]
        rep.write_text("\n".join(full) + "\n")
        print(f"report: {rep}")
    except OSError as exc:
        print(f"could not write report: {exc}", file=sys.stderr)
    return 1 if problems_found else 0


if __name__ == "__main__":
    sys.exit(main())
