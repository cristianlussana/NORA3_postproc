"""Monthly files (scripts/make_monthly.py + package climagg) from synthetic daily files.

The daily files are written directly (same layout and names as make_daily.py), with
random values on a small grid; the monthly values are compared with a plain numpy
calculation from the right day definition. Skipped without climagg.
"""
from __future__ import annotations

import datetime as dt
import subprocess
import sys
import tempfile
from calendar import monthrange
from pathlib import Path

import numpy as np
import pytest

climagg = pytest.importorskip("climagg")
import netCDF4  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nora3_6h import config as C  # noqa: E402
from nora3_6h import daily as D  # noqa: E402

NY, NX = 4, 5
T0 = 273.15


def _run(*args, check=True):
    r = subprocess.run([sys.executable, *map(str, args)], capture_output=True, text=True)
    print(r.stdout[-4000:], r.stderr[-4000:])
    if check:
        assert r.returncode == 0, args
    return r


def write_daily(root: Path, defn: str, kind: str, year: int, month: int, rng, first_day: int = 1):
    days = [dt.date(year, month, d) for d in range(first_day, monthrange(year, month)[1] + 1)]
    path = D.daily_path(root, defn, kind, year, month)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {}
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("time", len(days))
        ds.createDimension("y", NY)
        ds.createDimension("x", NX)
        t = ds.createVariable("time", "f8", ("time",))
        t.units = C.TIME_UNITS
        t[:] = [(dt.datetime(d.year, d.month, d.day) - C.TIME_REF).total_seconds() / 3600 for d in days]
        for n, vals in (("x", np.arange(NX) * 3000.0), ("y", np.arange(NY) * 3000.0)):
            v = ds.createVariable(n, "f4", (n,))
            v.units = "m"
            v[:] = vals
        for n, base in (("latitude", 60.0), ("longitude", 10.0)):
            v = ds.createVariable(n, "f8", ("y", "x"))
            v.units = "degree_north" if n == "latitude" else "degree_east"
            v[:] = base + rng.random((NY, NX))
        p = ds.createVariable("projection_lambert", "i4")
        p.grid_mapping_name = "lambert_conformal_conic"
        nd = len(days)
        if kind == "sfc":
            for n in D.SFC_RULES:
                if n in ("t2m", "mx2t", "mn2t"):
                    a = T0 + rng.normal(0, 6, (nd, NY, NX))
                    if n == "mx2t":
                        a += 8
                    if n == "mn2t":
                        a -= 8
                elif n in ("tp", "sf"):
                    a = np.where(rng.random((nd, NY, NX)) < 0.5, rng.gamma(0.8, 8, (nd, NY, NX)), 0.0)
                else:
                    a = rng.normal(5, 2, (nd, NY, NX))
                v = ds.createVariable(n, "f4", ("time", "y", "x"), fill_value=np.float32(C.FILL_VALUE))
                v[:] = a
                data[n] = v[:].filled(np.nan)
        else:
            ds.createDimension("pressure_level", len(C.PRESSURE_LEVELS))
            lev = ds.createVariable("pressure_level", "f4", ("pressure_level",))
            lev[:] = C.PRESSURE_LEVELS
            for n in C.PL_META:
                v = ds.createVariable(n, "f4", ("time", "pressure_level", "y", "x"),
                                      fill_value=np.float32(C.FILL_VALUE))
                v[:] = rng.normal(100, 10, (nd, len(C.PRESSURE_LEVELS), NY, NX))
                data[n] = v[:].filled(np.nan)
    return data


def test_monthly():
    rng = np.random.default_rng(7)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        day, out = tmp / "daily", tmp / "monthly"
        daily = {}
        for m in (1, 2, 3):
            for defn in ("0606", "1818", "0000"):
                for kind in ("sfc", "pl"):
                    first = 2 if (m == 1 and defn != "0000") else 1     # 0606/1818 start 1961-01-02
                    daily[(defn, kind, m)] = write_daily(day, defn, kind, 1961, m, rng, first)
        common = ["--daily", day, "--out", out, "--last", "1961-03"]
        stdout = _run(ROOT / "scripts" / "make_monthly.py", "--start", "1961", *common).stdout
        assert "2 files written" in stdout

        with netCDF4.Dataset(out / "sfc" / "nora3_monthly_sfc_1961.nc") as s, \
                netCDF4.Dataset(out / "pl" / "nora3_monthly_pl_1961.nc") as p:
            t = netCDF4.num2date(s.variables["time"][:], s.variables["time"].units)
            assert [(x.month, x.day, x.hour) for x in t] == [(2, 1, 0), (3, 1, 0)]   # January left out
            assert s.climagg_version == climagg.__version__
            assert s.variables["FD"].day_definition.startswith("1818")
            assert "06 UTC" in s.variables["tp"].monthly_window
            for i, m in enumerate((2, 3)):
                d6, d18, d0 = (daily[(d, "sfc", m)] for d in ("0606", "1818", "0000"))
                g = lambda n: s.variables[n][i].filled(np.nan)  # noqa: E731
                np.testing.assert_allclose(g("tp"), d6["tp"].sum(axis=0), rtol=1e-3)
                np.testing.assert_allclose(g("t2m"), d6["t2m"].mean(axis=0), rtol=1e-4)
                np.testing.assert_array_equal(g("FD"), (d18["mn2t"] < T0).sum(axis=0))
                np.testing.assert_array_equal(g("R10mm"), (d6["tp"] >= 10).sum(axis=0))
                np.testing.assert_allclose(g("TXx"), d18["mx2t"].max(axis=0), rtol=1e-4)
                np.testing.assert_allclose(g("DTR"), (d18["mx2t"] - d18["mn2t"]).mean(axis=0), rtol=1e-3)
                np.testing.assert_allclose(g("msl"), d0["msl"].mean(axis=0), rtol=1e-3)
                np.testing.assert_allclose(g("ssrd"), d0["ssrd"].sum(axis=0), rtol=1e-3)
                np.testing.assert_allclose(g("fg10x"), d0["fg10"].max(axis=0), rtol=1e-3)
                u, v = d0["u10"].mean(axis=0), d0["v10"].mean(axis=0)
                dd = (g("wdir10") - np.degrees(np.arctan2(-u, -v)) % 360 + 180) % 360 - 180
                assert np.max(np.abs(dd)) < 0.2
                rx5 = max(d6["tp"][k:k + 5].sum(axis=0).max() for k in range(len(d6["tp"]) - 4))
                assert abs(np.nanmax(g("RX5day")) - rx5) < 1e-2 * rx5
                np.testing.assert_allclose(p.variables["z"][i].filled(np.nan),
                                           daily[("0000", "pl", m)]["z"].mean(axis=0), rtol=1e-4)
            assert p.variables["t"].shape == (2, len(C.PRESSURE_LEVELS), NY, NX)

        # rerun: nothing to do; check OK
        assert "0 files written" in _run(ROOT / "scripts" / "make_monthly.py", "--start", "1961", *common).stdout
        assert "CHECK 1961: OK" in _run(ROOT / "scripts" / "make_monthly.py", "--start", "1961", "--check",
                                        *common).stdout
        # a changed value is found by the check
        with netCDF4.Dataset(out / "sfc" / "nora3_monthly_sfc_1961.nc", "a") as s:
            s.variables["tp"][:] = s.variables["tp"][:] + 50.0
        r = _run(ROOT / "scripts" / "make_monthly.py", "--start", "1961", "--check", "--points", "50", *common,
                 check=False)
        assert r.returncode == 1 and "PROBLEMS" in r.stdout and " tp" in r.stdout
        # January 1961 cannot be made: the 0606/1818 daily files lack 1961-01-01
        r = _run(ROOT / "scripts" / "make_monthly.py", "--start", "1961", "--first", "1961-01", "--overwrite",
                 *common, check=False)
        assert r.returncode != 0 and "expected all 31 days" in (r.stdout + r.stderr)
