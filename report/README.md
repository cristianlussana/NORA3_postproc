# Figures of the MET report

Scripts for the cover and Figures 1-6 of the MET report on the NORA3 6-hourly archive
and daily datasets. Each figure script writes `<name>.pdf` (the file used in LaTeX) and
`<name>_preview.png` into `--out` (default: current folder); the cover is a PNG.

The data are extracted on PPI (small files, a few MB to 30 MB); the figures can then
be made on PPI or on any computer with the packages below. Maps use `--grid`, a file
with `latitude`, `longitude` and `lsm` on the archive grid: by default the invariant
file of the archive; `hans_fig2.nc` (Figure 2) can be used instead off PPI.

| Figure | Data (on PPI) | Plot |
|---|---|---|
| cover | none (grid definitions, `domain.json`) | `fig_cover.py` |
| 1 processing chain | none | `fig_chain.py` |
| 2 storm Hans, grid bearing | `extract_hans.py --out $TMPL/hans_fig2.nc` | `fig_hans.py hans_fig2.nc` |
| 3 total cloud cover fallback | `extract_tcc.py --out $TMPL/fig3_tcc.nc` | `fig_tcc.py fig3_tcc.nc` |
| 4 warnings of the value check | `grep -h WARNING $OUT/checks/*_values.txt > $TMPL/fig4_warnings.txt` | `fig_warnings.py fig4_warnings.txt` |
| 5 one day in three definitions | `scripts/daily_case.py --start 2023-08-06 --end 2023-08-09 --out $TMPL/daily_case.nc` | `fig_daily.py daily_case.nc` |
| 6 climatology and series | `scripts/daily_stats.py` (array job) and `--combine` | `fig_clim.py nora3_daily_stats_1961-2026.nc` |

`$TMPL` is the Lustre scratch folder `/lustre/storeB/project/metkl/klinogrid/tmp` (not
`/tmp`: on the login nodes it is part of a small system disk shared by all users).
`$OUT` is the 6-hourly archive, `/lustre/storeB/project/metkl/klinogrid/archive/nora3/6hourly`.
The daily statistics file is in `/lustre/storeB/project/metkl/klinogrid/archive/nora3/daily/stats/`.

Example (all figures into `figs/`, with the Hans extract as grid):

```bash
G=hans_fig2.nc
python3 report/fig_cover.py --out figs
python3 report/fig_chain.py --out figs
python3 report/fig_hans.py hans_fig2.nc --out figs
python3 report/fig_tcc.py fig3_tcc.nc --grid $G --out figs
python3 report/fig_warnings.py fig4_warnings.txt --grid $G --out figs
python3 report/fig_daily.py daily_case.nc --grid $G --out figs
python3 report/fig_clim.py nora3_daily_stats_1961-2026.nc --grid $G --out figs
```

Packages: numpy, netCDF4, matplotlib, pyproj (all figures); xarray (extract_hans.py);
cairocffi (cover, Figure 1); opencv-python and global-land-mask (cover). The figures of
the report were made with matplotlib 3.11 and pyproj 3.8 and DejaVu Sans fonts; all are
drawn at the text width of the report (15 cm), so the font sizes are final.
