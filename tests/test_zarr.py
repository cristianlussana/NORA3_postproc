"""Zarr stores of the daily data (scripts/make_zarr.py + anemoi-datasets).

Needs the anemoi environment (env/requirements-anemoi.txt); skipped otherwise.
Two stores of one definition are built with the anemoi steps used by zarr_job.sh
(init, load in parts, finalise, copy to Zarr v3 with shards), checked against the
NetCDF files, given combined statistics, and opened as WeatherGenerator does
(anemoi open_dataset of a concat, then frequency/start/end).
"""
from __future__ import annotations

import datetime as dt
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

anemoi_datasets = pytest.importorskip("anemoi.datasets")
zarr = pytest.importorskip("zarr")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
os.environ["NORA3_6H_DOMAIN"] = "none"
import make_fake_nora3 as F  # noqa: E402

ANEMOI = [sys.executable, "-m", "anemoi.datasets"]
ANEMOI_CLI = [sys.executable, str(ROOT / "scripts" / "anemoi_cli.py")]   # as zarr_job.sh (init, load)


def _run(*args):
    r = subprocess.run([*map(str, args)], capture_output=True, text=True)
    print(r.stdout[-3000:], r.stderr[-3000:])
    assert r.returncode == 0, args
    return r.stdout


def test_zarr_stores():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        src, six, day, root = tmp / "src", tmp / "6h", tmp / "daily", tmp / "zarr"
        F.make(src, [dt.datetime(2019, 12, 31, 12) + dt.timedelta(hours=6 * k) for k in range(26)])
        py = sys.executable
        _run(py, ROOT / "scripts" / "make_6h.py", "--start", "2020-01", "--src", src, "--out", six)
        _run(py, ROOT / "scripts" / "make_invariant.py", "--date", "2020-01-01T00", "--src", src, "--out", six)
        _run(py, ROOT / "scripts" / "make_daily.py", "--start", "2020-01", "--src", six, "--out", day)
        # 0606 days 2020-01-02 .. 2020-01-06 in two stores; statistics up to 2020-01-05
        mz = [py, ROOT / "scripts" / "make_zarr.py", "--root", root, "--daily", day, "--sixh", six,
              "--last-day", "2020-01-06", "--stats-end", "2020-01-05", "--periods", "2020-01-02,2020-01-04"]
        finals = []
        for period in ("20200102", "20200104"):
            env = dict(line.split("=", 1) for line in _run(*mz, "paths", "0606", period).split())
            recipe = _run(*mz, "recipe", "0606", period).strip()
            assert recipe == env["RECIPE"]
            _run(*ANEMOI_CLI, "init", recipe, env["BUILD"], "--overwrite")
            r = subprocess.run([*map(str, mz), "loaded", "0606", period], capture_output=True, text=True)
            assert r.returncode == 1 and "LOADED" in r.stdout and "NO" in r.stdout   # nothing loaded yet
            for k in (1, 2):
                _run(*ANEMOI_CLI, "load", env["BUILD"], "--parts", f"{k}/2")
            assert "OK" in _run(*mz, "loaded", "0606", period).splitlines()[-1]
            _run(*ANEMOI, "finalise", env["BUILD"])
            _run(*ANEMOI, "copy", env["BUILD"], env["FINAL"], "--format", "zarr3", "--reshard", "10",
                 "--block-size", "10")
            out = _run(*mz, "check", "0606", period)
            assert "OK" in out.splitlines()[-1]
            finals.append(env["FINAL"])
        assert "1961" not in _run(*mz, "list", "--defs", "0606")

        # Zarr v3 with shards: one shard file holds all dates of the (short) store
        g = zarr.open_group(finals[1], mode="r")
        assert g["data"].metadata.zarr_format == 3 and g["data"].shards[0] == 3

        # reference: one store over the whole period, statistics 2020-01-02 .. 2020-01-05
        recipe = _run(*[x if x != "2020-01-02,2020-01-04" else "2020-01-02" for x in mz],
                      "recipe", "0606", "20200102").strip()
        ref_path = tmp / "ref.zarr"
        _run(*ANEMOI, "create", recipe, ref_path, "--overwrite")
        ref = anemoi_datasets.open_dataset(str(ref_path))

        _run(*mz, "stats", "--defs", "0606")
        _run(*mz, "stats", "--defs", "0606")          # idempotent: own statistics kept in decade_*
        cfg = {"dataset": {"concat": finals}}
        cat = anemoi_datasets.open_dataset(cfg)
        assert list(cat.dates) == list(ref.dates)
        assert np.array_equal(cat[:], ref[:])
        for k in ("mean", "stdev", "minimum", "maximum"):
            np.testing.assert_allclose(cat.statistics[k], ref.statistics[k], rtol=1e-10, atol=1e-12)
        second = anemoi_datasets.open_dataset(finals[1])     # same statistics in every store
        np.testing.assert_allclose(second.statistics["stdev"], ref.statistics["stdev"], rtol=1e-10)
        assert zarr.open_group(finals[1], mode="r").attrs["statistics_start_date"].startswith("2020-01-02")

        # as in WeatherGenerator's DataReaderAnemoi
        ds = anemoi_datasets.open_dataset(cat, frequency="24h", start="2020-01-03", end="2020-01-05")
        assert len(ds) == 3 and ds[0:2][:, :, 0].shape == (2, len(ds.variables), ds.shape[-1])
        tv = ds.typed_variables
        assert tv["z"].is_constant_in_time and tv["lsm"].is_constant_in_time
        assert tv["cos_julian_day"].is_computed_forcing and not tv["t2m"].is_constant_in_time
        assert len(ds.variables) == 52

        wg = _run(*mz, "wg", "0606", "--dir", "/somewhere")
        assert "concat" in wg and "/somewhere/nora3-3km-daily-0606-20200104-20200106-v1.zarr" in wg
        shutil.rmtree(root / "build", ignore_errors=True)
