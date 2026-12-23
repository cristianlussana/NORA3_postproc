"""Monthly Zarr store (scripts/make_monthly_zarr.py + anemoi-datasets) from synthetic data.

A few days of fake NORA3 go through the real chain (6-hourly, invariant, daily) to get
daily files with the real grid metadata; those are cloned into full months of random
daily values (2020-02 .. 2020-04, three definitions), make_monthly.py builds the
monthly files, and the store is built with the steps of monthly_zarr_job.sh. The
store must have a daily axis with only the 1st of each month present, statistics
over the months only, and values equal to the monthly NetCDF files.

Needs the anemoi environment and climagg; skipped otherwise.
"""
from __future__ import annotations

import datetime as dt
import os
import subprocess
import sys
import tempfile
from calendar import monthrange
from pathlib import Path

import numpy as np
import pytest

anemoi_datasets = pytest.importorskip("anemoi.datasets")
pytest.importorskip("climagg")
import netCDF4  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT))
os.environ["NORA3_6H_DOMAIN"] = "none"
import make_fake_nora3 as F  # noqa: E402
from nora3_6h import config as C  # noqa: E402
from nora3_6h import daily as D  # noqa: E402

ANEMOI = [sys.executable, "-m", "anemoi.datasets"]
ANEMOI_CLI = [sys.executable, str(ROOT / "scripts" / "anemoi_cli.py")]


def _run(*args):
    r = subprocess.run([*map(str, args)], capture_output=True, text=True)
    print(r.stdout[-3000:], r.stderr[-3000:])
    assert r.returncode == 0, args
    return r.stdout


def clone_month(template: Path, out: Path, year: int, month: int, rng):
    """A daily file like `template` with every day of the month and random values."""
    days = [dt.datetime(year, month, d) for d in range(1, monthrange(year, month)[1] + 1)]
    out.parent.mkdir(parents=True, exist_ok=True)
    with netCDF4.Dataset(template) as t, netCDF4.Dataset(out, "w") as o:
        for name, dim in t.dimensions.items():
            o.createDimension(name, len(days) if name == "time" else len(dim))
        o.setncatts({a: t.getncattr(a) for a in t.ncattrs()})
        for name, v in t.variables.items():
            fill = v.getncattr("_FillValue") if "_FillValue" in v.ncattrs() else None
            w = o.createVariable(name, v.dtype, v.dimensions, fill_value=fill)
            w.setncatts({a: v.getncattr(a) for a in v.ncattrs() if a != "_FillValue"})
            if name == "time":
                w[:] = [(d - C.TIME_REF).total_seconds() / 3600 for d in days]
            elif name == "time_bnds":
                w[:] = [[(d - C.TIME_REF).total_seconds() / 3600] * 2 for d in days]
            elif "time" not in v.dimensions:
                w[:] = v[:]
            else:
                shape = (len(days),) + v.shape[1:]
                base = np.asarray(v[0], dtype=np.float64)
                if name in ("tp", "sf"):
                    a = np.where(rng.random(shape) < 0.5, rng.gamma(0.8, 8, shape), 0.0)
                else:
                    a = base[None] + rng.normal(0, 0.05 * (np.std(base) + 1), shape)
                w[:] = a


def test_monthly_zarr():
    rng = np.random.default_rng(11)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        src, six, day, mon, root = (tmp / x for x in ("src", "6h", "daily", "monthly", "zarr"))
        F.make(src, [dt.datetime(2019, 12, 31, 12) + dt.timedelta(hours=6 * k) for k in range(14)])
        py = sys.executable
        _run(py, ROOT / "scripts" / "make_6h.py", "--start", "2020-01", "--src", src, "--out", six)
        _run(py, ROOT / "scripts" / "make_invariant.py", "--date", "2020-01-01T00", "--src", src, "--out", six)
        tday = tmp / "tday"
        _run(py, ROOT / "scripts" / "make_daily.py", "--start", "2020-01", "--src", six, "--out", tday)
        for defn in ("0606", "1818", "0000"):
            for kind in ("sfc", "pl"):
                template = D.daily_path(tday, defn if defn != "1818" else "0000", kind, 2020, 1)
                for m in (2, 3, 4):
                    clone_month(template, D.daily_path(day, defn, kind, 2020, m), 2020, m, rng)
        _run(py, ROOT / "scripts" / "make_monthly.py", "--start", "2020", "--first", "2020-02", "--last", "2020-04",
             "--daily", day, "--out", mon)

        mz = [py, ROOT / "scripts" / "make_monthly_zarr.py", "--root", root, "--monthly", mon, "--sixh", six,
              "--first", "2020-02", "--last", "2020-04", "--stats-end", "2020-03"]
        env = dict(line.split("=", 1) for line in _run(*mz, "paths").split())
        assert env["NMONTHS"] == "3"
        recipe = _run(*mz, "recipe").strip()
        assert recipe == env["RECIPE"] and "missing:" in Path(recipe).read_text()
        # the steps of monthly_zarr_job.sh, run as SGE would
        job = ROOT / "scripts" / "monthly_zarr_job.sh"
        jenv = dict(os.environ, NORA3_6H_REPO=str(ROOT), NORA3_ZARR_PROFILE="/dev/null", NORA3_ZARR_ROOT=str(root),
                    NORA3_ZARR_ARGS=f"--monthly {mon} --sixh {six} --first 2020-02 --last 2020-04 --stats-end 2020-03",
                    PATH=f"{Path(sys.executable).parent}:{os.environ['PATH']}")

        def step(*a, task=""):
            r = subprocess.run(["bash", str(job), *a], env=dict(jenv, SGE_TASK_ID=str(task)),
                               capture_output=True, text=True)
            name = env["NAME"] + "_" + a[0] + (f"_{task}" if a[0] == "load" else "")
            print((root / "logs" / "monthly" / f"{name}.log").read_text()[-3000:])
            assert r.returncode == 0, a

        step("init")
        r = subprocess.run([*map(str, mz), "loaded"], capture_output=True, text=True)
        assert r.returncode == 1 and "LOADED" in r.stdout           # nothing loaded yet
        for k in (1, 2):
            step("load", "2", task=k)
        step("final")
        final_log = (root / "logs" / "monthly" / f"{env['NAME']}_final.log").read_text()
        assert "LOADED" in final_log and "CHECK" in final_log and "exit code 0" in final_log
        assert not Path(env["BUILD"]).exists() and Path(env["FINAL"]).exists()
        assert "OK" in _run(*mz, "check").splitlines()[-1]
        env["BUILD"] = env["FINAL"]

        ds = anemoi_datasets.open_dataset(env["BUILD"])
        days = (dt.date(2020, 4, 1) - dt.date(2020, 2, 1)).days + 1
        assert len(ds) == days and len(ds.missing) == days - 3
        present = [i for i in range(len(ds)) if i not in ds.missing]
        assert [str(ds.dates[i])[:10] for i in present] == ["2020-02-01", "2020-03-01", "2020-04-01"]
        # only month chunks on disk
        data_files = [f for f in (Path(env["BUILD"]) / "data").iterdir() if f.name[0].isdigit()]
        assert {int(f.name.split(".")[0]) for f in data_files} == set(present)
        # statistics: the months up to --stats-end (Feb, Mar), not the missing days
        names = ds.variables
        assert {"FD", "RX5day", "t_850", "z_500", "z", "lsm", "cos_julian_day"} <= set(names)
        with netCDF4.Dataset(mon / "sfc" / "nora3_monthly_sfc_2020.nc") as nc:
            tp = nc.variables["tp"][:2].filled(np.nan)
        k = names.index("tp")
        np.testing.assert_allclose(ds.statistics["mean"][k], tp.mean(), rtol=1e-5)
        np.testing.assert_allclose(ds.statistics["stdev"][k], tp.std(), rtol=1e-4)
        # as WeatherGenerator opens it (start/end), the missing days stay missing
        sub = anemoi_datasets.open_dataset(env["BUILD"], frequency="24h", start="2020-02-29", end="2020-04-01")
        assert len(sub) == 33 and len(sub.missing) == 31
        tv = ds.typed_variables
        assert tv["z"].is_constant_in_time and tv["cos_julian_day"].is_computed_forcing

        wg = _run(*mz, "wg", "--dir", "/somewhere")
        assert "/somewhere/nora3-3km-monthly-202002-202004-v1.zarr" in wg and "all_sources" in wg
        assert "done" in _run(*mz, "list")
