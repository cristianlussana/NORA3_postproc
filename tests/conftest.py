"""Temporary files of the tests on Lustre when it exists (PPI), not in /tmp.

On the PPI login nodes /tmp is part of a small system disk shared by all users; when
it is full, tests fail with "NetCDF: HDF error". NORA3_TEST_TMP overrides the folder.
"""
import os
import tempfile
from pathlib import Path

_LUSTRE = "/lustre/storeB/project/metkl/klinogrid/tmp/pytest_NORA3_postproc"
_dir = os.environ.get("NORA3_TEST_TMP") or (_LUSTRE if Path(_LUSTRE).parent.is_dir() else "")
if _dir:
    Path(_dir).mkdir(parents=True, exist_ok=True)
    tempfile.tempdir = _dir                  # tempfile.TemporaryDirectory() of the tests
    os.environ["TMPDIR"] = _dir              # subprocesses
