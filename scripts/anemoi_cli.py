#!/usr/bin/env python3
"""anemoi-datasets command line with small NetCDF caches (used by zarr_job.sh).

anemoi-datasets opens the monthly NetCDF files again for every group of dates and
keeps them open (xarray keeps up to 128 files), and netCDF-C gives each variable a
chunk cache of up to 64 MiB. With 44 variables per sfc/pl pair the memory of a load
task then grows by hundreds of MB with every new month, until the job's limit.
Here: xarray keeps at most NORA3_XR_FILE_CACHE files (default 4), and each variable
caches at most NORA3_NC_CHUNK_CACHE bytes (default 4 MiB, one chunk of a daily field).

  python3 scripts/anemoi_cli.py load <store> --parts 1/10      (same arguments as anemoi-datasets)
"""
import os
import sys

import netCDF4
import xarray

xarray.set_options(file_cache_maxsize=int(os.environ.get("NORA3_XR_FILE_CACHE", "4")))
netCDF4.set_chunk_cache(size=int(os.environ.get("NORA3_NC_CHUNK_CACHE", str(4 * 1024 * 1024))),
                        nelems=101, preemption=0.75)

from anemoi.datasets.__main__ import main  # noqa: E402

sys.argv[0] = "anemoi-datasets"
sys.exit(main())
