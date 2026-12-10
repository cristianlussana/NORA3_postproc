"""End-to-end test on synthetic NORA3 files.  Run:  python -m pytest tests  (or python tests/test_pipeline.py)"""
from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import netCDF4
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
os.environ["NORA3_6H_DOMAIN"] = "none"   # tests use the full synthetic grid unless stated
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import make_fake_nora3 as F  # noqa: E402
from nora3_6h.compress import bitround  # noqa: E402
from nora3_6h.winds import bearing_from_latlon, bearing_lcc  # noqa: E402

T1 = dt.datetime(2020, 1, 1, 6)
T2 = dt.datetime(2020, 1, 1, 12)
RUNS = [dt.datetime(2019, 12, 31, 18), dt.datetime(2020, 1, 1, 0), dt.datetime(2020, 1, 1, 6)]


def _run(*args, env=None):
    r = subprocess.run([sys.executable, *map(str, args)], capture_output=True, text=True,
                       env={**os.environ, **(env or {})})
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
        assert (out / "logs" / "2020" / "missing_202001.txt").exists()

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


def test_crop_domain():
    """Crop to a target box + buffer: same values as the full run, cut out."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        src = tmp / "src"
        F.make(src, RUNS)
        # target domain: a lat/lon box inside the synthetic NORA3 grid
        lat, lon = np.meshgrid(np.linspace(53, 56, 30), np.linspace(-10, -4, 40), indexing="ij")
        with netCDF4.Dataset(tmp / "target.nc", "w") as ds:
            ds.createDimension("y", 30)
            ds.createDimension("x", 40)
            ds.createVariable("latitude", "f8", ("y", "x"))[:] = lat
            ds.createVariable("longitude", "f8", ("y", "x"))[:] = lon
        dom = tmp / "domain.json"
        ref = src / "2020/01/01/00/fc2020010100_006_fp.nc"
        _run(ROOT / "scripts" / "make_domain.py", "--target", tmp / "target.nc", "--buffer-km", 100,
             "--nora3", ref, "--out", dom)
        d = json.loads(dom.read_text())
        assert d["target_coverage_by_nora3"] == 1.0
        assert d["shape"][0] < F.NY and d["shape"][1] < F.NX
        assert min(d["buffer_km_actual"].values()) >= 100

        _run(ROOT / "scripts" / "make_6h.py", "--start", "2020-01", "--src", src, "--out", tmp / "full")
        _run(ROOT / "scripts" / "make_6h.py", "--start", "2020-01", "--src", src, "--out", tmp / "crop",
             env={"NORA3_6H_DOMAIN": str(dom)})
        _run(ROOT / "scripts" / "make_invariant.py", "--date", "2020-01-01T00", "--src", src,
             "--out", tmp / "crop", env={"NORA3_6H_DOMAIN": str(dom)})
        ys, xs = slice(d["y_start"], d["y_stop"]), slice(d["x_start"], d["x_stop"])
        for kind, names in (("sfc", ("t2m", "tp", "u10", "v10", "wdir10")), ("pl", ("u", "v", "t"))):
            name = f"{kind}/2020/01/nora3_{kind}_2020010112.nc"
            with netCDF4.Dataset(tmp / "full" / name) as full, netCDF4.Dataset(tmp / "crop" / name) as crop:
                assert crop.variables["x"].shape[0] == d["shape"][1]
                assert crop.variables["y"].shape[0] == d["shape"][0]
                np.testing.assert_array_equal(crop.variables["x"][:], full.variables["x"][xs])
                for n in names:
                    a = full.variables[n][0][..., ys, xs]
                    np.testing.assert_array_equal(crop.variables[n][0], a)
        with netCDF4.Dataset(tmp / "crop" / "nora3_invariant.nc") as inv:
            la = inv.variables["latitude"][:]
            assert la.shape == tuple(d["shape"])
            assert la.min() < 53 and la.max() > 56


def test_tcc_fallback():
    """Without cloud_area_fraction, tcc is derived from low/medium/high and flagged."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        src, out = tmp / "src", tmp / "out"
        F.make(src, RUNS, no_tcc_runs=(dt.datetime(2020, 1, 1, 6),))   # run B of T2
        _run(ROOT / "scripts" / "make_6h.py", "--start", "2020-01", "--src", src, "--out", out)
        with netCDF4.Dataset(out / "sfc/2020/01/nora3_sfc_2020010106.nc") as ds:
            _close(ds.variables["tcc"][0], 0.7)
            assert not ds.variables["tcc"].source.startswith("DERIVED")
            assert "warning" not in ds.ncattrs()
        with netCDF4.Dataset(out / "sfc/2020/01/nora3_sfc_2020010112.nc") as ds:
            _close(ds.variables["tcc"][0], 1 - 0.7 * 0.8 * 0.6)
            assert ds.variables["tcc"].source.startswith("DERIVED")
            assert "tcc is derived" in ds.warning
        stdout = _run(ROOT / "scripts" / "compare_tcc.py", "--src", src, "--runs",
                      "2020-01-01T00", "2020-01-01T06")
        assert "no cloud_area_fraction" in stdout and "lowest RMSE" in stdout
        stdout = _run(ROOT / "scripts" / "check_source.py", "--run", "2020-01-01T06", "--src", src)
        assert "tcc will be derived" in stdout


if __name__ == "__main__":
    test_bearing_methods_agree_with_independent_pyproj()
    test_bitround()
    test_end_to_end()
    test_crop_domain()
    test_check_archive()
    test_tcc_fallback()
    test_daily()
    print("all tests passed")


def test_check_archive():
    """check_archive.py finds missing files, explains them, and checks values."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        src, out = tmp / "src", tmp / "out"
        F.make(src, RUNS)
        _run(ROOT / "scripts" / "make_6h.py", "--start", "2020-01", "--src", src, "--out", out)
        _run(ROOT / "scripts" / "make_invariant.py", "--date", "2020-01-01T00", "--src", src, "--out", out)
        chk = [sys.executable, str(ROOT / "scripts" / "check_archive.py"), "--start", "2020-01",
               "--end", "2020-01", "--out", str(out)]

        r = subprocess.run(chk + ["--level", "values"], capture_output=True, text=True)
        print(r.stdout)
        assert r.returncode == 1                       # most steps have no source data
        assert "source data missing: 122 steps" in r.stdout
        assert "all files OK" in r.stdout
        assert "job problem" not in r.stdout and "qsub -t" not in r.stdout

        # a lost file that is not explained by missing source data -> resubmit hint
        (out / "sfc/2020/01/nora3_sfc_2020010112.nc").unlink()
        (out / "pl/2020/01/nora3_pl_2020010106.nc.tmp123").write_text("x")
        r = subprocess.run(chk, capture_output=True, text=True)
        print(r.stdout)
        assert "job problem" in r.stdout or "job not run" in r.stdout
        assert "qsub -t 709 scripts/submit_6h.sh" in r.stdout
        assert "LEFTOVER TEMPORARY FILES: 1" in r.stdout

        # an impossible value is a problem, a suspicious one only a warning
        f6 = out / "sfc/2020/01/nora3_sfc_2020010106.nc"
        with netCDF4.Dataset(f6, "a") as ds:
            ds.variables["t2m"][0, 0, 0] = 400.0
            ds.variables["fg10"][0, 3, 4] = 120.0
        r = subprocess.run(chk + ["--level", "values"], capture_output=True, text=True)
        print(r.stdout)
        assert "t2m: range" in r.stdout
        assert "WARNINGS" in r.stdout and "fg10: range" in r.stdout and "at y=3 x=4" in r.stdout
        assert "FILES WITH PROBLEMS: 1" in r.stdout          # fg10 is not a problem
        assert list((out / "checks").glob("check_*.txt"))

        # old tcwv units are reported, fixed by fix_tcwv_units.py, fix is idempotent
        with netCDF4.Dataset(f6, "a") as ds:
            ds.variables["t2m"][0, 0, 0] = 260.0
            ds.variables["tcwv"].units = "m"
        r = subprocess.run(chk + ["--level", "open"], capture_output=True, text=True)
        assert "tcwv: units 'm'" in r.stdout
        fix = [sys.executable, str(ROOT / "scripts" / "fix_tcwv_units.py"), "--year", "2020", "--out", str(out)]
        assert "would correct 1" in subprocess.run(fix + ["--dry-run"], capture_output=True, text=True).stdout
        assert "corrected 1" in subprocess.run(fix, capture_output=True, text=True).stdout
        assert "corrected 0, already OK 1" in subprocess.run(fix, capture_output=True, text=True).stdout
        with netCDF4.Dataset(f6) as ds:
            assert ds.variables["tcwv"].units == "kg m-2"
            assert "tcwv metadata corrected" in ds.history
        r = subprocess.run(chk + ["--level", "values"], capture_output=True, text=True)
        assert "FILES WITH PROBLEMS" not in r.stdout and "all files OK" in r.stdout


def test_daily():
    """Daily files for 0606/1818/0000 equal an independent calculation from the 6-hourly files."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        src, six, day = tmp / "src", tmp / "6h", tmp / "daily"
        runs = [dt.datetime(2019, 12, 31, 12) + dt.timedelta(hours=6 * k) for k in range(12)]
        F.make(src, runs)                                   # 6-hourly steps 2020-01-01 00 .. 2020-01-03 18
        _run(ROOT / "scripts" / "make_6h.py", "--start", "2020-01", "--src", src, "--out", six)
        _run(ROOT / "scripts" / "make_invariant.py", "--date", "2020-01-01T00", "--src", src, "--out", six)
        stdout = _run(ROOT / "scripts" / "make_daily.py", "--start", "2020-01", "--src", six, "--out", day)
        assert "6 files written" in stdout

        def six_h(kind, t):
            return netCDF4.Dataset(six / kind / f"{t:%Y/%m}" / f"nora3_{kind}_{t:%Y%m%d%H}.nc")

        H = dt.timedelta(hours=6)
        expect_days = {"0606": [2, 3], "1818": [2], "0000": [1, 2]}   # 6-hourly steps end 2020-01-03 12
        for defn, end_h in (("0606", 6), ("1818", 18), ("0000", 24)):
            f = day / defn / "sfc" / "2020" / f"nora3_daily_{defn}_sfc_202001.nc"
            g = day / defn / "pl" / "2020" / f"nora3_daily_{defn}_pl_202001.nc"
            with netCDF4.Dataset(f) as ds, netCDF4.Dataset(g) as dp:
                times = netCDF4.num2date(ds.variables["time"][:], ds.variables["time"].units)
                assert [t.day for t in times] == expect_days[defn], (defn, times)
                assert "latitude" in ds.variables and ds.variables["time"].bounds == "time_bnds"
                for i, t in enumerate(times):
                    D0 = dt.datetime(t.year, t.month, t.day)
                    end = D0 + dt.timedelta(hours=end_h)
                    st = [end - 4 * H + k * H for k in range(5)]
                    assert list(ds.variables["time_bnds"][i]) == [
                        (st[0] - dt.datetime(1961, 1, 1)).total_seconds() / 3600,
                        (st[4] - dt.datetime(1961, 1, 1)).total_seconds() / 3600]
                    sf = [six_h("sfc", s) for s in st]
                    pl = [six_h("pl", s) for s in st]
                    g6 = lambda files, n: [x.variables[n][0].filled(np.nan) for x in files]  # noqa: E731
                    v = g6(sf, "tp")
                    _close(ds.variables["tp"][i], v[1] + v[2] + v[3] + v[4])
                    v = g6(sf, "t2m")
                    _close(ds.variables["t2m"][i], (v[1] + v[2] + v[3] + v[4]) / 4)
                    v = g6(sf, "mx2t")
                    _close(ds.variables["mx2t"][i], np.max(v[1:], axis=0))
                    v = g6(sf, "mn2t")
                    _close(ds.variables["mn2t"][i], np.min(v[1:], axis=0))
                    trap = lambda v: (v[0] / 2 + v[1] + v[2] + v[3] + v[4] / 2) / 4  # noqa: E731
                    u, w = trap(g6(sf, "u10")), trap(g6(sf, "v10"))
                    _close(ds.variables["u10"][i], u)
                    _close(ds.variables["msl"][i], trap(g6(sf, "msl")), rel=0, abs_=2)
                    dd = (ds.variables["wdir10"][i] - np.degrees(np.arctan2(-u, -w)) % 360 + 180) % 360 - 180
                    assert np.max(np.abs(dd)) < 0.2
                    _close(dp.variables["t"][i], trap(g6(pl, "t")))
                    _close(dp.variables["u"][i], trap(g6(pl, "u")), abs_=5e-3)
                    for x in sf + pl:
                        x.close()
        # rerun: nothing to do
        assert "0 files written" in _run(ROOT / "scripts" / "make_daily.py", "--start", "2020-01",
                                         "--src", six, "--out", day)

        # check + statistics of the daily datasets, and the case extraction (report figures)
        st = [ROOT / "scripts" / "daily_stats.py", "--year", "2020", "--months", "1", "--daily", day,
              "--sixh", six, "--first-stamp", "2020-01-01T00", "--last-stamp", "2020-01-03T12"]
        assert "CHECK 2020: OK" in _run(*st)
        with netCDF4.Dataset(day / "stats" / "nora3_daily_stats_2020.nc") as s, \
                netCDF4.Dataset(day / "0606" / "sfc" / "2020" / "nora3_daily_0606_sfc_202001.nc") as d6, \
                netCDF4.Dataset(six / "nora3_invariant.nc") as inv:
            tp = d6.variables["tp"][:].filled(np.nan)
            land = inv.variables["lsm"][:] >= 0.5
            assert int(s.n_days_0606) == 2
            _close(s.variables["tp_sum"][:], tp.sum(axis=0))
            _close(s.variables["tp_0606"][:, 0], tp.mean(axis=(1, 2)))
            _close(s.variables["tp_0606"][:, 1], [a[land].mean() for a in tp])
            assert s.variables["tp_1818"].shape == (1, 2) and s.variables["tp_0000"].shape == (2, 2)
        _run(ROOT / "scripts" / "daily_stats.py", "--combine", "--daily", day, "--clim", "2020", "2020",
             "--min-days", "2")
        with netCDF4.Dataset(day / "stats" / "nora3_daily_stats_2020-2020.nc") as c:
            _close(c.variables["tp_annual"][:], tp.sum(axis=0), abs_=0.06)
            assert c.variables["t2m_0606"].shape == (2, 2)
        _run(ROOT / "scripts" / "daily_case.py", "--start", "2020-01-02", "--end", "2020-01-02",
             "--daily", day, "--out", tmp / "case.nc")
        with netCDF4.Dataset(tmp / "case.nc") as c:
            _close(c.variables["tp_0606"][0], tp[0], abs_=0.06)
            assert c.variables["mn2t_0000"].shape[0] == 1
        (day / "1818" / "pl" / "2020" / "nora3_daily_1818_pl_202001.nc").unlink()
        r = subprocess.run([sys.executable, *map(str, st)], capture_output=True, text=True)
        assert r.returncode == 1 and "CHECK 2020: 1 PROBLEMS" in r.stdout and "MISSING" in r.stdout
