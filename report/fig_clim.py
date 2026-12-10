"""Figure 6: climatology 1991-2020 and annual series 1961-2025 from the daily datasets.
(a) mean annual total precipitation, (b) mean 2 m temperature (0606 dataset);
(c) annual mean t2m, (d) annual total tp in the three definitions, (e) annual mean tcc
(land means). Input: daily_stats.py --combine (nora3_daily_stats_1961-2026.nc)."""
import numpy as np, netCDF4, matplotlib
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import parse, save  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
from pyproj import Transformer

A = parse(__doc__, inputs=("daily_stats",), grid=True)
ST, GRID = A.daily_stats, A.grid
s = netCDF4.Dataset(ST)
g = netCDF4.Dataset(GRID)
lat = g.variables["latitude"][:].astype(float); lon = g.variables["longitude"][:].astype(float)
lsm = g.variables["lsm"][:]
PD = "+proj=lcc +lat_0=63 +lon_0=15 +lat_1=63 +lat_2=63 +no_defs +R=6371000"
fwd = Transformer.from_crs("EPSG:4326", PD, always_xy=True)
X, Y = fwd.transform(lon, lat); X = np.asarray(X) / 1e3; Y = np.asarray(Y) / 1e3
ny, nx = lat.shape


def annual(name, d, how, region=1):
    t = netCDF4.num2date(s.variables["time_" + d][:], s.variables["time_" + d].units)
    yr = np.array([a.year for a in t]); v = np.asarray(s.variables[f"{name}_{d}"][:, region], float)
    years = np.arange(1961, 2026)
    out = []
    for y in years:
        a = v[yr == y]
        out.append(a.sum() if how == "sum" else a.mean())
    return years, np.array(out)


plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.linewidth": 0.6})
fig = plt.figure(figsize=(5.9, 6.9))
outer = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.02], hspace=0.13, left=0.095, right=0.985,
                         top=0.975, bottom=0.05)
top = outer[0].subgridspec(2, 2, height_ratios=[1, 0.05], wspace=0.04, hspace=0.05)
bot = outer[1].subgridspec(3, 1, hspace=0.12)

edge = np.r_[[(0, i) for i in range(nx)], [(j, nx - 1) for j in range(ny)],
             [(ny - 1, i) for i in range(nx - 1, -1, -1)], [(j, 0) for j in range(ny - 1, -1, -1)]]
x0, y0 = -897.453, -1104.316; x1, y1 = x0 + 1795, y0 + 2320
sub = (slice(None, None, 2), slice(None, None, 2))


def mapax(k, field, levels, cmap, label, title, ticks, fmt="%g"):
    ax = fig.add_subplot(top[0, k])
    cm = plt.get_cmap(cmap, len(levels) + 1)
    nm = BoundaryNorm(levels, cm.N, extend="both")
    pm = ax.pcolormesh(X[sub], Y[sub], field[sub], cmap=cm, norm=nm, shading="nearest", rasterized=True)
    ax.contour(X[sub], Y[sub], lsm[sub], levels=[0.5], colors="#3d3a35", linewidths=0.3)
    ax.plot(X[edge[:, 0], edge[:, 1]], Y[edge[:, 0], edge[:, 1]], color="#1f9ab0", lw=0.8)
    ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], color="k", lw=0.7, ls="--")
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.set_title(title, fontsize=8, loc="left")
    cax = fig.add_subplot(top[1, k])
    cb = fig.colorbar(pm, cax=cax, orientation="horizontal", ticks=ticks, format=fmt)
    cb.set_label(label, fontsize=7); cb.ax.tick_params(labelsize=6.3, length=2)
    return ax


tp = s.variables["tp_annual"][:].astype(float)
t2 = s.variables["t2m_mean"][:].astype(float) - 273.15
lev_tp = [200, 300, 400, 500, 600, 800, 1000, 1500, 2000, 3000, 5000]
mapax(0, tp, lev_tp, "YlGnBu", "mean annual precipitation (mm)", "(a) tp, 1991–2020",
      [200, 400, 600, 1000, 2000, 5000])
mapax(1, t2, np.arange(-12, 13, 2), "RdYlBu_r", "mean 2 m temperature (°C)", "(b) t2m, 1991–2020",
      np.arange(-12, 13, 4))

# (c) t2m
ax = fig.add_subplot(bot[0])
yrs, t = annual("t2m", "0606", "mean"); t -= 273.15
ax.plot(yrs, t, color="#c0392b", lw=1.0, marker="o", ms=2)
c1 = np.polyfit(yrs, t, 1)
ax.plot(yrs, np.polyval(c1, yrs), color="#c0392b", lw=0.6, ls="--")
ax.text(0.01, 0.92, f"(c) annual mean t2m over land; trend {10 * c1[0]:+.2f} °C per decade",
        transform=ax.transAxes, va="top", fontsize=7.3)
ax.set_ylabel("°C", fontsize=7)
# (d) tp in three definitions
ax2 = fig.add_subplot(bot[1], sharex=ax)
cols = {"0606": "#1f63b5", "1818": "#2e8b57", "0000": "#e08a1e"}
ann = {}
for d in ("0606", "1818", "0000"):
    yrs, ann[d] = annual("tp", d, "sum")
for d, lw, ls in (("0606", 2.2, "-"), ("1818", 0.9, "-"), ("0000", 0.9, (0, (2, 1.5)))):
    ax2.plot(yrs, ann[d], color=cols[d], lw=lw, ls=ls, label=d)
dmax = max(np.max(np.abs(ann["1818"][1:] - ann["0606"][1:])), np.max(np.abs(ann["0000"][1:] - ann["0606"][1:])))
ax2.text(0.01, 0.92, f"(d) annual total tp over land, three definitions (largest difference "
         f"{dmax:.1f} mm, 1962–2025)", transform=ax2.transAxes, va="top", fontsize=7.3)
ax2.legend(loc="lower right", fontsize=6.3, ncol=3, frameon=False, handlelength=1.5)
ax2.set_ylabel("mm", fontsize=7)
# (e) tcc
ax3 = fig.add_subplot(bot[2], sharex=ax)
yrs, c = annual("tcc", "0606", "mean")
ax3.axvspan(2010 + 7 / 12, 2012 + 1 / 12, color="#bbbbbb", alpha=0.5, lw=0)
ax3.plot(yrs + 0.5, c, color="#555555", lw=1.0, marker="o", ms=2)
ax3.text(0.01, 0.92, "(e) annual mean tcc over land; shaded: tcc derived from low/medium/high cloud",
         transform=ax3.transAxes, va="top", fontsize=7.3)
ax3.set_ylabel("tcc (1)", fontsize=7)
for a in (ax, ax2, ax3):
    a.tick_params(labelsize=6.5, length=2)
    a.grid(lw=0.3, color="#e0e0e0")
    a.set_xlim(1960, 2026.5)
    a.margins(y=0.25)
plt.setp(ax.get_xticklabels(), visible=False); plt.setp(ax2.get_xticklabels(), visible=False)
ax3.set_xticks(range(1960, 2030, 10))
# (c),(d) plotted at integer years: shift to mid-year for consistency with (e)
for line in ax.lines + ax2.lines:
    line.set_xdata(np.asarray(line.get_xdata()) + 0.5)

save(fig, A.out, "fig_clim")
print("t2m trend", c1[0] * 10, "dmax", dmax)
for d in ann: print(d, ann[d][:3].round(1), ann[d][-3:].round(1))
print("tcc", dict(zip(yrs[45:55], c[45:55].round(3))))
