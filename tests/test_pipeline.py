"""End-to-end test on synthetic NORA3 files.  Run:  python -m pytest tests  (or python tests/test_pipeline.py)"""
from __future__ import annotations

import datetime as dt
import subprocess
import sys
import tempfile
from pathlib import Path

import netCDF4
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import make_fake_nora3 as F  # noqa: E402
from nora3_6h.compress import bitround  # noqa: E402
from nora3_6h.winds import bearing_from_latlon, bearing_lcc  # noqa: E402

T1 = dt.datetime(2020, 1, 1, 6)
T2 = dt.datetime(2020, 1, 1, 12)
RUNS = [dt.datetime(2019, 12, 31, 18), dt.datetime(2020, 1, 1, 0), dt.datetime(2020, 1, 1, 6)]


def _run(*args):
    r = subprocess.run([sys.executable, *map(str, args)], capture_output=True, text=True)
    print(r.stdout[-3000:], r.stderr[-3000:])
    assert r.returncode == 0
    return r.stdout


def _close(a, b, rel=2e-3, abs_=1e-3):
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert np.all(np.abs(a - b) <= abs_ + rel * np.abs(b)), f"max diff {np.max(np.abs(a - b))}"


def test_bearing_methods_agree_with_independent_pyproj():
    b_geo = bearing_from_latlon(F.LAT, F.LON)
    b_lcc = bearing_lcc(F.LON, -42.0, 66.3, 66.3)
    _close(b_lcc, F.BETA, rel=0, abs_=0.05)
    _close(b_geo[1:-1], F.BETA[1:-1], rel=0, abs_=0.1)  # interior rows (central differences)
    assert F.BETA.max() > 45                  # large rotation angles are covered


def test_bitround():
    a = np.array([0.0, 1.0, 280.123456, -3.3e-7, np.nan, 1e5], dtype=np.float32)
    r = bitround(a, 12)
    assert r[0] == 0 and np.isnan(r[4])
    fin = ~np.isnan(a)
    assert np.all(np.abs(r[fin] - a[fin]) <= np.abs(a[fin]) * 2.0 ** -12)


def test_end_to_end():
    with tempfile.TemporaryDirectory() as tmp:
        src, out = Path(tmp) / "src", Path(tmp) / "out"
        F.make(src, RUNS)
        stdout = _run(ROOT / "scripts" / "make_6h.py", "--start", "2020-01", "--src", src, "--out", out)
        assert "MISSING" in stdout                       # all other steps lack input -> skipped
        files = sorted(p.name for p in (out / "sfc").rglob("*.nc"))
        assert files == ["nora3_sfc_2020010106.nc", "nora3_sfc_2020010112.nc"], files
        assert sorted(p.name for p in (out / "pl").rglob("*.nc")) == [
            "nora3_pl_2020010106.nc", "nora3_pl_2020010112.nc"]
        assert (out / "logs" / "missing" / "missing_202001.txt").exists()

        for T in (T1, T2):
            run_a, run_b = T - dt.timedelta(hours=12), T - dt.timedelta(hours=6)
            vh_hours = [F.hours(T) - k for k in range(5, -1, -1)]  # T-5 .. T
            with netCDF4.Dataset(out / "sfc" / f"{T:%Y/%m}" / f"nora3_sfc_{T:%Y%m%d%H}.nc") as ds:
                g = lambda n: ds.variables[n][0].filled(np.nan)  # noqa: E731
                _close(g("t2m"), np.mean([F.t2m(h) for h in vh_hours], axis=0))
                _close(g("mx2t"), F.t2m(F.hours(T)) + 1)
                _close(g("mn2t"), F.t2m(vh_hours[0]) - 1)
                _close(g("tp"), 3 * F.rate(run_a) + 3 * F.rate(run_b))
                _close(g("e"), -(3 * F.rate(run_a, 0.05) + 3 * F.rate(run_b, 0.05)))
                _close(g("ssrd"), 3 * F.rate(run_a, 3.6e5) + 3 * F.rate(run_b, 3.6e5))
                u, v = F.true_wind(F.hours(T))
                _close(g("u10"), u)
                _close(g("v10"), v)
                _close(g("si10"), np.hypot(u, v))
                wd = np.degrees(np.arctan2(-u, -v)) % 360
                dd = (g("wdir10") - wd + 180) % 360 - 180
                assert np.max(np.abs(dd)) < 0.2
                gmax = max(np.max(np.hypot(*F.true_wind(h, 2.0))) for h in vh_hours)
                assert abs(np.max(g("fg10")) - gmax) < 0.05
                _close(g("tcc"), 0.7)
                _close(g("msl"), 101000.0 + F.hours(T) + 10.0 * F.JJ, rel=0, abs_=2.0)
                assert ds.variables["u10"].standard_name == "eastward_wind"
            with netCDF4.Dataset(out / "pl" / f"{T:%Y/%m}" / f"nora3_pl_{T:%Y%m%d%H}.nc") as ds:
                assert list(ds.variables["pressure_level"][:]) == [500, 700, 850, 925]
                lv_idx = [F.PLEV.index(p) for p in (500, 700, 850, 925)]
                for i, k in enumerate(lv_idx):
                    u, v = F.true_wind(F.hours(T), 1.0 + k / 10.0)
                    _close(ds.variables["u"][0, i].filled(np.nan), u, abs_=5e-3)
                    _close(ds.variables["v"][0, i].filled(np.nan), v, abs_=5e-3)
                _close(ds.variables["t"][0, :, 0, 0], 200 + 0.08 * np.array([500, 700, 850, 925]))

        # second run: everything exists -> nothing re-done
        stdout = _run(ROOT / "scripts" / "make_6h.py", "--start", "2020-01", "--src", src, "--out", out)
        assert "0 written, 2 already existed" in stdout

        _run(ROOT / "scripts" / "make_invariant.py", "--date", "2020-01-01T00", "--src", src, "--out", out)
        with netCDF4.Dataset(out / "nora3_invariant.nc") as ds:
            lsm = ds.variables["lsm"][:]
            assert 0 < lsm.mean() < 1
            _close(ds.variables["grid_bearing"][:], F.BETA, rel=0, abs_=0.05)

        _run(ROOT / "scripts" / "check_source.py", "--run", "2020-01-01T00", "--src", src)


if __name__ == "__main__":
    test_bearing_methods_agree_with_independent_pyproj()
    test_bitround()
    test_end_to_end()
    print("all tests passed")
