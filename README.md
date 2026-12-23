# NORA3_postproc

Builds a 6-hourly archive from the NORA3 hindcast (HARMONIE-AROME, 3 km), as
close as practical to an ERA5 6-hourly extraction:

* one surface file and one pressure-level file every 6 hours (00/06/12/18 UTC),
  1961–2026,
* on the native NORA3 Lambert grid (889 × 1489),
* native NORA3 units, except the winds: **all winds are true eastward/northward
  components (ERA5 convention)**.

The next step (not here yet) aggregates these files into daily values in a Zarr
store for ML training.

## Layout

```
nora3_6h/config.py     paths, variables, levels, metadata, precision  <- edit here
nora3_6h/process.py    reads NORA3 hours, de-accumulates, builds one step
nora3_6h/winds.py      grid -> east/north wind rotation (+ checks)
nora3_6h/compress.py   BitRound precision reduction
nora3_6h/writer.py     netCDF output (compressed, atomic write)
scripts/make_6h.py     main program (months or SGE array task)
scripts/make_invariant.py  lat/lon, z, lsm, grid bearing (run once)
scripts/make_domain.py     crop of the NORA3 grid -> domain.json
nora3_6h/domain.py         reads domain.json, crop used everywhere
scripts/check_source.py    sanity check of the source files (run first)
scripts/check_archive.py   completeness / sanity check of the finished archive
scripts/compare_tcc.py     chooses how to derive tcc where NORA3 lacks it
scripts/make_daily.py      daily aggregates for 0606/1818/0000 (+ submit_daily.sh)
nora3_6h/daily.py          day definitions and aggregation rules
scripts/daily_stats.py     check of the daily files + statistics for the report (+ submit_daily_stats.sh)
scripts/daily_case.py      a few days in the three definitions, for the report
scripts/make_monthly.py    monthly fields and climate indices from the daily files, with climagg (+ submit_monthly.sh)
scripts/make_monthly_zarr.py  monthly Zarr store for anemoi/WG (+ monthly_zarr_job.sh, submit_monthly_zarr.sh)
report/                    scripts of the figures of the MET report (see report/README.md)
scripts/make_zarr.py       Zarr stores per definition and decade for anemoi/WG (anemoi environment)
scripts/submit_zarr.sh     builds one store with three chained SGE jobs (zarr_job.sh)
scripts/submit_zarr_all.sh all stores not built yet, in chains (default 2 at a time)
env/setup_anemoi_venv.sh   Python >= 3.12 environment for the Zarr steps (+ profile_anemoi.sh)
scripts/fix_tcwv_units.py  corrects tcwv units in existing files (+ submit_fix_tcwv.sh)
scripts/submit_check.sh    SGE array job: full value check, one year per task
scripts/submit_6h.sh   SGE array job
env/profile_rhel8_python.sh  Python environment (copy to ~/etc/)
tests/                 end-to-end test on synthetic NORA3 files
```

## Domain (crop)

The archive can be restricted to a rectangle of the NORA3 grid that covers a
target domain plus a buffer. `scripts/make_domain.py` computes it from any
netCDF file with 2-D latitude/longitude (e.g. a MET Nordic analysis, also via
OPeNDAP) and writes `domain.json` in the repository root:

```bash
python3 scripts/make_domain.py --buffer-km 200 \
    --target https://thredds.met.no/thredds/dodsC/metpplatest/met_analysis_1_0km_nordic_20261201T10Z.nc
git add domain.json && git commit -m "Domain: MET Nordic + 200 km"
```

It prints how much of the target NORA3 covers, the crop size, the buffer
actually available on each side (negative = the target extends beyond NORA3)
and the crop corners. Use `--dry-run` to only look.

* If `domain.json` exists, every script uses it: fields, winds, invariant file.
  The domain is logged and written to each file's `domain` attribute.
* Each job checks that the NORA3 grid matches the one the crop was made for.
* `NORA3_6H_DOMAIN=none` (environment) = full grid; `NORA3_6H_DOMAIN=/path/x.json`
  = another domain file.
* Changing the domain after files were written gives a mixed archive: delete
  the output (and the invariant file) and start again.

## Output

```
/lustre/storeB/project/metkl/klinogrid/archive/nora3/6hourly/
├── nora3_invariant.nc
├── sfc/
│   └── YYYY/                         66 year folders
│       └── MM/                       12 month folders per year
│           └── nora3_sfc_YYYYMMDDHH.nc   112-124 files per folder
├── pl/
│   └── YYYY/MM/nora3_pl_YYYYMMDDHH.nc    same layout
└── logs/
    └── YYYY/                         one folder per year
        ├── nora3_6h_YYYYMM.log       one log per month (SGE task)
        └── missing_YYYYMM.txt        only if inputs were missing
```

No folder holds more than 124 files. SGE's own `.o` files are not written
(`-o /dev/null`); each task logs to `logs/YYYY/nora3_6h_YYYYMM.log`.

### Time convention

The file valid at **T** covers the window **(T−6h, T]**.

| Hours | Taken from |
|---|---|
| T−5, T−4, T−3 | run T−12h, leads +7, +8, +9 |
| T−2, T−1, T   | run T−6h,  leads +4, +5, +6 |
| instantaneous at T | run T−6h, lead +6 |
| accumulated | [acc(+9) − acc(+6)] of run T−12h + [acc(+6) − acc(+3)] of run T−6h |

Lead +3 is used only as the start value for de-accumulation. Negative values of
`tp`, `sf`, `ssrd`, `strd` after de-accumulation (round-off) are set to 0.

### Surface file (20 variables)

| Name | NORA3 source | Units | 6-hourly value |
|---|---|---|---|
| t2m | air_temperature_2m | K | mean of the 6 hourly values T−5h..T |
| mx2t | air_temperature_max (last hour) | K | max over (T−6h, T] |
| mn2t | air_temperature_min (last hour) | K | min over (T−6h, T] |
| fg10 | √(x_wind_gust_10m² + y_wind_gust_10m²) | m s-1 | max over the 6 hours |
| tp | precipitation_amount_acc | kg m-2 | 6 h sum |
| sf | snowfall_amount_acc (snow+graupel+hail) | kg m-2 | 6 h sum |
| ssrd | integral_of_surface_downwelling_shortwave_flux_in_air_wrt_time | J m-2 | 6 h sum |
| strd | integral_of_surface_downwelling_longwave_flux_in_air_wrt_time | J m-2 | 6 h sum |
| e | water_evaporation_amount (NORA3 sign) | kg m-2 | 6 h sum |
| es | surface_snow_sublimation_amount_acc (NORA3 sign) | kg m-2 | 6 h sum |
| msl | air_pressure_at_sea_level | Pa | at T |
| sp | surface_air_pressure | Pa | at T |
| q2m | specific_humidity_2m | kg kg-1 | at T |
| tcc | cloud_area_fraction at height 0 | 1 | at T |
| tcwv | lwe_thickness_of_atmosphere_mass_content_of_water_vapor | kg m-2 (NORA3 says m: wrong) | at T |
| sd | liquid_water_content_of_surface_snow (SWE) | kg m-2 | at T |
| u10, v10 | x_wind_10m, y_wind_10m, **rotated** | m s-1 | at T |
| si10 | from u10, v10 | m s-1 | at T |
| wdir10 | from u10, v10 | degree | at T |

**Total cloud cover:** in 2010-08 .. 2012-01 the NORA3 fp files have no
`cloud_area_fraction`. There `tcc` is derived from low/medium/high cloud cover
(`TCC_FALLBACK_METHOD` in config.py: random overlap 1-(1-L)(1-M)(1-H), or
maximum overlap). Those files have `tcc:source = "DERIVED: ..."` and a global
`warning` attribute; elsewhere `tcc:source` names the NORA3 variable.
`scripts/compare_tcc.py` compares both methods with the real total cloud cover
on periods where all fields exist.

`e` and `es` are kept separate because it is not documented whether
`water_evaporation_amount` already includes snow sublimation. Check the sign
with `scripts/check_source.py` (ERA5 uses negative = evaporation).

### Pressure-level file

500, 700, 850, 925 hPa; instantaneous at T.

| Name | NORA3 source | Units |
|---|---|---|
| z | geopotential_pl | m2 s-2 |
| t | air_temperature_pl | K |
| r | relative_humidity_pl | 1 (fraction) |
| u, v | x_wind_pl, y_wind_pl, **rotated** | m s-1 |
| w | upward_air_velocity_pl (positive upward) | m s-1 |

### Winds

NORA3 stores `x_wind`/`y_wind` along the Lambert grid axes, which are rotated
relative to east/north by up to ~117° at the eastern edge of the domain (~48°
at Oslo). All winds in the archive are rotated to the standard meteorological
(ERA5) convention:

* `u` > 0: wind blowing **towards the east**; `v` > 0: **towards the north**
* `wdir10`: direction the wind blows **from**, clockwise from true north
  (0 = from north, 90 = from east)

The rotation angle comes from the Lambert projection parameters and is checked
against an independent estimate from the lat/lon fields. In addition, every
step compares the rotated `u10`/`v10` with NORA3's own `wind_speed`/`wind_direction`;
if the RMS difference exceeds 0.25 m/s the job **stops** instead of writing
wrong winds. The angle is stored as `grid_bearing` in `nora3_invariant.nc`.

### Precision and compression

Values are rounded to a fixed number of significant mantissa bits (BitRound,
relative precision 2^-keepbits) and then compressed with zlib. Zeros stay zero.

| keepbits | relative precision | variables |
|---|---|---|
| 16 | 1.5e-5 (≈1 Pa for pressure) | msl, sp |
| 14 | 6e-5 (≈0.02 K for temperature) | t2m, mx2t, mn2t, t, z |
| 12 | 2.4e-4 | all others |

Change per variable in `config.py` (`keepbits=23` = lossless).

### Estimated size (1961–2026, 96 424 steps)

| | per file (uncompressed) | total uncompressed | expected compressed |
|---|---|---|---|
| sfc (20 fields) | 106 MB | ~10 TB | ~2.5–3.5 TB |
| pl (24 fields) | 127 MB | ~12 TB | ~3–4.5 TB |

Check the real numbers after the first test month (`du -sh sfc/2020/01 pl/2020/01`).

## Setup on PPI

```bash
cd ~/projects && git clone https://github.com/cristianlussana/NORA3_postproc.git
cp NORA3_postproc/env/profile_rhel8_python.sh ~/etc/   # if not already there
source ~/etc/profile_rhel8_python.sh
python3 -c "import numpy, netCDF4; print(numpy.__version__, netCDF4.__version__)"
```

If `netCDF4` is missing in the module Python:

```bash
python3 -m venv --system-site-packages ~/venvs/nora3
source ~/venvs/nora3/bin/activate && pip install netCDF4
# then submit with:  qsub -v NORA3_6H_VENV=nora3 ...
```

## Running

1. **Check the source files** (interactive, a few seconds):

   ```bash
   python3 scripts/check_source.py --run 2020-07-01T00
   ```

   Confirm that the accumulated columns grow with lead time, look at the
   sign of `e`/`es`, and that the wind check reports a small RMS for the
   rotated wind and a large one for the unrotated wind.

2. **Invariant file** (once):

   ```bash
   python3 scripts/make_invariant.py --date 2020-01-01T00
   ```

3. **Test one month in the queue** and check time, memory and file sizes:

   ```bash
   qsub -t 709 scripts/submit_6h.sh       # 2020-01
   tail -f /lustre/storeB/project/metkl/klinogrid/archive/nora3/6hourly/logs/2020/nora3_6h_202001.log
   ```

   The log shows the time per step, the wind-check RMS and the peak memory.
   Adjust `h_rt` / `h_rss` in `submit_6h.sh` if needed.

4. **Everything** (792 tasks, max. 25 at a time):

   ```bash
   qsub scripts/submit_6h.sh
   ```

Task number for a month: `(year − 1961) * 12 + month`.

### Restarts and gaps

* Existing output files are skipped; files are written as `*.tmp<pid>` and
  renamed when complete. Rerunning a task only fills what is missing. Use
  `--overwrite` to recreate.
* Leftover `*.tmp*` files from killed jobs can be deleted:
  `find $OUT -name '*.nc.tmp*' -delete`.
* If a source file is missing, the step is skipped (no file with NaNs is
  written) and listed in `logs/YYYY/missing_YYYYMM.txt`.

### Interactive use

```bash
python3 scripts/make_6h.py --start 2020-01 --end 2020-03          # three months
python3 scripts/make_6h.py --start 2020-01 --dry-run              # list missing inputs
python3 scripts/make_6h.py --start 2020-01 --what pl              # only pressure levels
```

## Daily datasets (three day definitions)

`scripts/make_daily.py` aggregates the 6-hourly archive to daily fields for
three day definitions. Each 6-hourly file valid at T covers (T-6h, T]; a day
window (start, end] contains the five 6-hourly stamps s0 = start ... s4 = end.

| Definition | Window for day D | Label |
|---|---|---|
| `0606` | (D-1 06 UTC, D 06 UTC] | end date (MET Norway / Frost) |
| `1818` | (D-1 18 UTC, D 18 UTC] | end date (MET Norway / Frost) |
| `0000` | (D 00 UTC, D+1 00 UTC] | calendar day D (start date) |

| Rule | Variables | Daily value |
|---|---|---|
| sum | tp, sf, ssrd, strd, e, es | s1+s2+s3+s4 (s0 covers the 6 h before the window) |
| mean | t2m | (s1+s2+s3+s4)/4 = mean of the 24 hourly values |
| max / min | mx2t, fg10 / mn2t | max / min of s1..s4 |
| trapezoidal mean | msl, sp, q2m, tcc, tcwv, sd, u10, v10, si10, all pressure-level fields | (s0/2+s1+s2+s3+s4/2)/4 |
| direction | wdir10 | direction of the daily mean u10, v10 |

Output, one NetCDF file per definition, kind and month (2 x 3 x 790 = 4740 files):

```
/lustre/storeB/project/metkl/klinogrid/archive/nora3/daily/<def>/<sfc|pl>/YYYY/nora3_daily_<def>_<kind>_YYYYMM.nc
```

`time` = D 00 UTC (the label), `time_bnds` = exact window, 2-D `latitude`/`longitude`
included (needed by Anemoi). Days with an incomplete window are not written and
listed in `daily/logs/YYYY/daily_missing_YYYYMM.txt` (e.g. 1961-01-01 for 0606
and 1818). For days where NORA3 has no total cloud cover (2010-08 .. 2012-01)
the global attribute `tcc_derived_days` lists the days with derived tcc.

```bash
python3 scripts/make_daily.py --start 2020-01                  # one month, interactively
qsub -t 709 scripts/submit_daily.sh                            # test month in the queue
qsub scripts/submit_daily.sh                                   # 1961-01 .. 2026-10
```

Check of the daily files (every file present, right days, `time_bnds` equal to the
day windows, finite values) and small statistics for the report: the 1991-2020
climatology of annual tp and mean t2m (0606), and daily domain/land means of
t2m, mx2t, mn2t, tp, tcc, tcwv, si10 (0606) and tp (1818, 0000), 1961-2026.

```bash
qsub scripts/submit_daily_stats.sh                             # one year per task, 66 tasks
grep -h "^CHECK" $DAILY/logs/*/nora3_daily_stats_*.log         # "CHECK YYYY: OK" for every year
python3 scripts/daily_stats.py --combine                       # -> $DAILY/stats/nora3_daily_stats_1961-2026.nc
TMPL=/lustre/storeB/project/metkl/klinogrid/tmp            # scratch on Lustre, never /tmp
python3 scripts/daily_case.py --start 2023-08-06 --end 2023-08-09 --out $TMPL/daily_case.nc
```

## Monthly files (fields and climate indices)

`scripts/make_monthly.py` builds monthly files from the daily datasets, using the
package [climagg](https://github.com/cristianlussana/climagg). The same package is used
for ERA5 and 20CRv3 (gradpop) and for the station files (stone), so model sources and
observation targets have identical definitions. Each monthly variable takes its daily
input from the day definition of the station observations:

* `t2m`, `tp` and their indices come from **0606**;
* `mx2t`, `mn2t` and their indices come from **1818**;
* every other variable, including the pressure levels, comes from **0000** (calendar
  month).

Month m = the daily values whose label day falls in m. Each variable gives its window
in `monthly_window` and its definition in `day_definition`; `time` = 1st of the month
00 UTC; `time_bnds` = calendar month.

```
/lustre/storeB/project/metkl/klinogrid/archive/nora3/monthly/<sfc|pl>/nora3_monthly_<kind>_YYYY.nc
```

* **sfc**, 41 variables:
  * monthly means: `t2m`, `mx2t`, `mn2t`, `msl`, `sp`, `q2m`, `tcc`, `tcwv`, `sd`,
    `u10`, `v10`, `si10`, `fg10`;
  * monthly sums: `tp`, `sf`, `ssrd`, `strd`, `e`, `es`;
  * `wdir10` = direction of the monthly mean wind;
  * extremes: `TXx`, `TXn`, `TNx`, `TNn`, `RX1day`, `RX5day`, `fg10x`;
  * ECA&D indices: `FD`, `ID`, `SU`, `CFD`, `CSU`, `DTR`, `HD17`, `R1mm`, `R10mm`,
    `R20mm`, `SDII`, `PRCPTOT`, `CDD`, `CWD`.

  The definitions, thresholds and units are in the climagg README.
* **pl**: monthly means of `z`, `t`, `r`, `u`, `v`, `w` at 500, 700, 850 and 925 hPa.
* **Period**: 1961-02 to 2026-10 (`MONTHLY_FIRST`, `MONTHLY_LAST` in `nora3_6h/config.py`).
  January 1961 is left out because the 0606 and 1818 daily datasets start on
  1961-01-02, and a month with NaN variables must not reach training.
* **Format**: as the daily files. float32, zlib + shuffle, the same mantissa bits as the
  daily input; counts of days are stored exactly. The global attribute
  `climagg_version` records the version used.

climagg is installed in the anemoi venv. It is pinned in `env/requirements-anemoi.txt`,
so a new `env/setup_anemoi_venv.sh` installs it too. In an existing venv:

```bash
source ~/etc/profile_anemoi.sh
uv pip install "climagg @ git+ssh://git@github.com/cristianlussana/climagg@v0.1.0"
```

Build and check, one year per task (66 tasks):

```bash
python3 scripts/make_monthly.py --start 2020                  # one year, interactively
qsub -t 60 scripts/submit_monthly.sh                          # test year 2020 in the queue
qsub scripts/submit_monthly.sh                                # 1961 .. 2026 (existing files skipped)
qsub -v MODE=check -N nora3_monthly_check scripts/submit_monthly.sh   # check every year (-v: qsub does not pass shell variables)
grep -h "^CHECK" $MONTHLY/logs/nora3_monthly_check_*.log      # "CHECK YYYY: OK" for every year
```

The check verifies:

* the months on the time axis;
* that all values are finite;
* that counts are whole numbers between 0 and the number of days in the month;
* the orderings TNn ≤ `mn2t` ≤ TNx, TXn ≤ `mx2t` ≤ TXx, PRCPTOT ≤ `tp`, R20mm ≤ R10mm ≤ R1mm,
  CFD ≤ FD, and so on;
* every variable of one random month, recomputed at 20 random points from the daily files.

### Monthly Zarr store for the WeatherGenerator

`scripts/make_monthly_zarr.py` builds one anemoi store from the monthly files, for the
whole period (anemoi environment):

```
$ZARR/monthly/nora3-3km-monthly-196102-202610-v1.zarr
```

* **Variables**: the 41 sfc variables, the pl means as `<field>_<hPa>`, `z` and `lsm`
  (constant), and the 6 forcings of the daily stores.
* **Statistics**: 1961-02 to 2025-12.
* **Time axis**: anemoi has no calendar-month frequency, and the WeatherGenerator
  windows have a fixed length. So the store has a **daily** axis from 1961-02-01 to
  2026-10-01, with data on the 1st of each month at 00 UTC. Every other day is declared
  missing (`dates: missing:` in the recipe).
  * Only the month chunks exist on disk.
  * The statistics leave the missing days out.
  * The WeatherGenerator drops the missing days with
    `drop_samples_with_missing: "all_sources"`. Station streams also need
    `window_has_missing` in `DataReaderSynop`.
* **Zarr v2, as built**: the store is not copied to Zarr v3, because
  `anemoi-datasets copy` counts files and fails on the missing days
  (anemoi-datasets 0.5.52).

```bash
scripts/submit_monthly_zarr.sh                    # init -> 10 load tasks -> final (finalise, check, move)
python3 scripts/make_monthly_zarr.py list         # state of the store
python3 scripts/make_monthly_zarr.py check        # dates, missing days, variables, values vs NetCDF
python3 scripts/make_monthly_zarr.py wg --dir /path/on/the/hpc   # WeatherGenerator stream + settings
```

The `wg` output lists the WeatherGenerator settings for monthly streams:
* `time_window_len` = `time_window_step` = `forecast.time_step` = 24 h;
* `start_date` = 1st of the first month minus 1 day;
* `end_date` = 1st of the last month + 2 days;
* `samples_per_mini_epoch` ≤ the number of months.

## Zarr datasets for anemoi and the WeatherGenerator

One Zarr store per day definition and decade, built with anemoi-datasets from the
daily NetCDF files, read by the WeatherGenerator (WG) through anemoi, which joins the
decades on the fly (`concat`).

```
$ZARR = /lustre/storeB/project/metkl/klinogrid/archive/nora3/zarr
$ZARR/daily/<def>/nora3-3km-daily-<def>-<Y0>-<Y0+9>-v1.zarr   decades 1961-1970 ... 2021-2030
$ZARR/recipes/<name>.yaml        recipe of each store (written by make_zarr.py recipe)
$ZARR/aux/nora3_invariant_for_anemoi.nc   z, lsm with a time axis (anemoi ignores fields without time)
$ZARR/logs/<def>/                logs of the jobs
$ZARR/build/<def>/               temporary Zarr v2 stores while building
```

* **Content**: the 44 daily fields (pressure-level variables as `t_850`, `z_500`, ...),
  `z` (surface geopotential) and `lsm` (constant in time, for WG `geoinfo_channels`),
  and the forcings `cos_julian_day`, `sin_julian_day`, `cos_latitude`, `sin_latitude`,
  `cos_longitude`, `sin_longitude` computed by anemoi: 52 variables. Dates are the day
  labels at 00 UTC, frequency 24 h. 0606 and 1818 start on 1961-01-02, 0000 on
  1961-01-01; the last decade ends at `ZARR_LAST_DAY` (config.py, now 2026-10-31).
* **Format**: Zarr v3 with sharding; one chunk = one date, all variables and a quarter
  of the grid; one shard file = 10 dates. About 400 files per store instead of
  about 15 000 with one file per chunk. Compression Blosc zstd level 3 with bit
  shuffle. Reading needs zarr-python >= 3 (WG has it).
* **Statistics** (used by WG for normalisation, taken from the first store of a
  `concat`): every store holds the same statistics, over 1961-01-01 (0606, 1818:
  1961-01-02) to `ZARR_STATS_END` (2025-12-31), so the normalisation does not depend on
  which decades are opened. Each store is first built with the statistics of its own
  days up to 2025-12-31; `make_zarr.py stats` combines them exactly (mean, population
  standard deviation, min, max) and writes the result into all stores. The store's own
  statistics are kept in `decade_mean`, `decade_stdev`, ... so the combination can be
  repeated, e.g. after rebuilding the last decade.

### Environment

zarr 3 needs Python >= 3.12, so the Zarr steps run in a separate virtual environment
(tested versions in `env/requirements-anemoi.txt`), created once with
[uv](https://docs.astral.sh/uv/), which also downloads the Python interpreter:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh        # if uv is missing (-> ~/.local/bin)
env/setup_anemoi_venv.sh                                # -> ~/venvs/anemoi
cp env/profile_anemoi.sh ~/etc/profile_anemoi.sh
source ~/etc/profile_anemoi.sh                          # in a new shell, for make_zarr.py
```

### Building

Each store is built by three chained SGE jobs (`scripts/zarr_job.sh`):
`init` (recipe, `anemoi-datasets init`), `load` (array of 10 tasks, about one year
each), `final` (`anemoi-datasets finalise` = statistics, `anemoi-datasets copy` to
Zarr v3 with shards, `make_zarr.py check` against the NetCDF files on the first, the
last and three random dates, then the store is moved into place and the temporary
Zarr v2 store is deleted).

```bash
source ~/etc/profile_anemoi.sh
python3 scripts/make_zarr.py list                  # the 21 stores and their state
scripts/submit_zarr.sh 0606 2011                   # 0606, 2011-2020
scripts/submit_zarr.sh 0606 2021                   # 0606, 2021-2026
grep -h "CHECK" $ZARR/logs/*/*_final.log           # "CHECK <name>: OK"
# ... all stores, at most two at a time (10 load tasks each):
for d in 0606 1818 0000; do for y in 1961 1971 1981 1991 2001 2011 2021; do echo $d $y; done; done
python3 scripts/make_zarr.py stats                 # when all 21 stores are built
python3 scripts/make_zarr.py wg 0606 --dir <folder of the stores on the WG machine>
```

`init` and `load` run through `scripts/anemoi_cli.py`, which limits the NetCDF
caches: anemoi-datasets reopens the monthly files for every group of dates and keeps
them open (xarray keeps up to 128 files), and netCDF-C gives each variable a 64 MiB
chunk cache, so without limits a load task grows by hundreds of MB with every month
(all tasks of the first test failed after 16-48 dates). Measured on synthetic
full-size files: `load` about 2 s per date and 1.3 GB (2.2 GB without the limits), `finalise` 1.5 GB, `copy` 3.3 GB with one block of 10 dates at a
time (`--transfers 1`; anemoi's default of 8 parallel blocks needs more than 8 GB);
the jobs request 4 GB (init, load) and 8 GB (final). The job script limits the
thread pools of zarr, anemoi and glibc (`MALLOC_ARENA_MAX=2`, ...): the PPI nodes
have 64 cores, and without limits the virtual memory counted by `h_data` runs out.
A failed step exits with 100, so SGE keeps the following steps on hold (`hqw`, to be
removed with `qdel`), and the final step first checks with `make_zarr.py loaded`
that every date was written. If the final step fails, the
loaded temporary store is kept and only that step is resubmitted:
`scripts/submit_zarr.sh <def> <decade> 10 final`.

All stores not built yet, as two chains of one store after the other (about 1.5 h per
decade store, so about 14 h for the 18 decade stores), starting with 2011-2020:

```bash
source ~/etc/profile_anemoi.sh
DRY=1 scripts/submit_zarr_all.sh       # list
scripts/submit_zarr_all.sh             # submit (finished stores are skipped)
```

If the temporary store misses dates after the load tasks (parallel tasks can overwrite
each other's "done" flags), the final step loads the missing groups once more
(`load --parts 1/1`) before giving up.

Reading speed (PPI login node, 0606 2021-2030): 0.6 GB/s from Lustre, but 0.8-1.5 s per
date through zarr, mostly decompression and copying 200 MB per date. lz4 instead of
zstd would be only about 30 % faster (synthetic test) for about 50 % more disk, so zstd
with bit shuffle is kept; WG hides the time with parallel data-loader workers.

When NORA3 grows: move `ZARR_LAST_DAY` in `nora3_6h/config.py`, rebuild the last
decade (`scripts/submit_zarr.sh <def> 2021`), and run `make_zarr.py stats` again.

### WeatherGenerator

`make_zarr.py wg <def>` prints the stream configuration, e.g.

```yaml
NORA3_daily_0606 :
  type : anemoi
  anemoi_config :
    dataset :
      concat :
        - /path/nora3-3km-daily-0606-2011-2020-v1.zarr
        - /path/nora3-3km-daily-0606-2021-2030-v1.zarr
  frequency : 24:00:00
  geoinfo_channels : ['z', 'lsm', 'cos_latitude', 'sin_latitude', 'cos_longitude', 'sin_longitude',
                      'cos_julian_day', 'sin_julian_day']
```

to be completed with the usual stream settings (channels, embedding, ...). WG opens
each entry of `filenames` as a separate stream, so the decades must be joined with
`anemoi_config` as above. WG's start and end dates select the period, e.g. the last
10 years from the two most recent stores. Constant fields and forcings are never
used as source or target channels by WG, only as geoinfo.

## Checking the archive

```bash
python3 scripts/check_archive.py                    # all of 1961-2026: files present? (minutes)
python3 scripts/check_archive.py --year 2020 --level open     # + open every file
qsub scripts/submit_check.sh                        # + read every field, one year per task
```

* **exist** (default): every sfc/pl file of every 6-hourly step is there, no
  leftover `*.nc.tmp*`, no file much smaller than the median. Each gap is
  explained from the logs: `source data missing` (listed by make_6h),
  `job not run` (no log for the month) or `job problem (...)` (killed or
  failed). For the last two it prints the `qsub -t ...` lines to resubmit.
* **open**: also checks variables, grid size (domain), pressure levels and the
  time value of every file.
* **values**: also reads every field: no NaN, values in plausible ranges
  (table `RANGES` in the script), `mx2t >= mn2t`. Values that are possible but
  suspicious (`WARN_RANGES`, e.g. gusts > 100 m/s or > 300 mm in 6 h) are
  listed as WARNINGS with grid index and lat/lon; they are model extremes kept
  as NORA3 produced them and do not make the result fail.

**tcwv units:** NORA3 labels precipitable water with units `m`, but the values
are kg m-2 (= mm). Files written before this was found carry `units = "m"`;
`scripts/fix_tcwv_units.py` (or `qsub scripts/submit_fix_tcwv.sh`, one year
per task) corrects the attribute in place without touching the data. The
`open` level of the check reports files that still have the old units.

The full report goes to `checks/check_<period>_<level>.txt`; exit code 0 = OK.
The queue job writes `checks/check_YYYY01-YYYY12_values.txt` per year and logs
to `logs/checks/`. Summary of all years:

```bash
grep -H "RESULT" /lustre/storeB/project/metkl/klinogrid/archive/nora3/6hourly/checks/*_values.txt
```

## Tests

```bash
pip install pyproj pytest     # test-only dependencies
python3 -m pytest tests       # or: python3 tests/test_pipeline.py
```

The test writes small synthetic NORA3 files whose fields are known functions of
run and lead time (winds built from known true u/v and converted to grid
components with pyproj), runs the whole chain, and checks every aggregation,
the de-accumulation, the wind rotation, restart behaviour and the invariant
file.

`tests/test_zarr.py` needs the anemoi venv. `tests/test_monthly.py` needs climagg and
is skipped without it. It writes synthetic daily files for 1961-01 to 1961-03, builds
the monthly files, and checks the following:
* the values against a plain numpy calculation from the right day definition;
* that January 1961 is left out and cannot be built;
* that the check finds a changed value.

`tests/test_monthly_zarr.py` (anemoi venv + climagg) builds a 3-month store with the steps of
`monthly_zarr_job.sh` and checks the daily axis with only the 1st of each month present, the
chunks on disk, the statistics over the months only, and the values against the NetCDF files.
