"""Figure 4: where and when the value check of the 6-hourly archive raised warnings.
(a) locations over the archive domain; (b) zoom on Oraefajokull (fg10 spikes);
(c) size of each extreme relative to the check limit, by year.
Input: grep -h WARNING $OUT/checks/*_values.txt  (one line per warning)."""
import re, collections
import numpy as np, netCDF4, matplotlib
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import parse, save  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from pyproj import Transformer

A = parse(__doc__, inputs=("warnings_txt",), grid=True)
WARN, GRID = A.warnings_txt, A.grid

pat = re.compile(r"nora3_sfc_(\d{10})\.nc: WARNING (\w+): range \S+ outside 0\.\.(\S+), "
                 r"extreme (\S+) at y=(\d+) x=(\d+)")
W = []
for line in open(WARN):
    m = pat.search(line)
    if m:
        t, var, lim, val, y, x = m.groups()
        W.append(dict(year=int(t[:4]) + (int(t[4:6]) - 0.5) / 12, var=var, lim=float(lim),
                      val=float(val), y=int(y), x=int(x)))
print(len(W), collections.Counter(w["var"] for w in W))

ds = netCDF4.Dataset(GRID)
lat = ds.variables["latitude"][:].astype(float); lon = ds.variables["longitude"][:].astype(float)
lsm = ds.variables["lsm"][:]
PD = "+proj=lcc +lat_0=63 +lon_0=15 +lat_1=63 +lat_2=63 +no_defs +R=6371000"
fwd = Transformer.from_crs("EPSG:4326", PD, always_xy=True)
X, Y = fwd.transform(lon, lat); X = np.asarray(X) / 1e3; Y = np.asarray(Y) / 1e3
ny, nx = lat.shape

STY = {"fg10": dict(marker="^", color="#c0392b", label="fg10 (limit 100 m s$^{-1}$)"),
       "tp":   dict(marker="o", color="#1f63b5", label="tp (limit 300 mm per 6 h)"),
       "tcwv": dict(marker="D", color="#2e8b57", label="tcwv (limit 70 kg m$^{-2}$)")}
cnt = collections.Counter(w["var"] for w in W)

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.linewidth": 0.6})
fig = plt.figure(figsize=(5.9, 3.55))
gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 0.92], height_ratios=[1, 1], wspace=0.08, hspace=0.42,
                      left=0.005, right=0.93, top=0.90, bottom=0.08)

# ---- (a) archive domain -------------------------------------------------------------
ax = fig.add_subplot(gs[:, 0]); ax.set_facecolor("white")
sub = (slice(None, None, 2), slice(None, None, 2))
ax.contourf(X[sub], Y[sub], lsm[sub], levels=[-0.5, 0.5, 2], colors=["#eef4f8", "#e7e3d8"])
ax.contour(X[sub], Y[sub], lsm[sub], levels=[0.5], colors="#6b665c", linewidths=0.3)
edge = np.r_[[(0, i) for i in range(nx)], [(j, nx - 1) for j in range(ny)],
             [(ny - 1, i) for i in range(nx - 1, -1, -1)], [(j, 0) for j in range(ny - 1, -1, -1)]]
ax.plot(X[edge[:, 0], edge[:, 1]], Y[edge[:, 0], edge[:, 1]], color="#1f9ab0", lw=1.0)
# eastern NORA3 lateral boundary (last crop column = last NORA3 column): mark the outer 12 columns
strip = np.r_[[(j, nx - 12) for j in range(ny)], [(j, nx - 1) for j in range(ny - 1, -1, -1)]]
ax.fill(X[strip[:, 0], strip[:, 1]], Y[strip[:, 0], strip[:, 1]], color="#1f9ab0", alpha=0.25, lw=0)
# MET Nordic 1 km grid (same display projection)
x0, y0 = -897.453, -1104.316; x1, y1 = x0 + 1795, y0 + 2320
ax.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], color="#555555", lw=0.8, ls="--")
for v in ("tcwv", "tp", "fg10"):
    pts = [w for w in W if w["var"] == v]
    ax.scatter([X[w["y"], w["x"]] for w in pts], [Y[w["y"], w["x"]] for w in pts], s=16, lw=0.5,
               edgecolor="white", zorder=5, marker=STY[v]["marker"], color=STY[v]["color"],
               label=f'{STY[v]["label"]}: {cnt[v]}')
# zoom box of panel b
jz, iz = 245, 138; hz = 5
zx = X[jz - hz:jz + hz + 1, iz - hz:iz + hz + 1]; zy = Y[jz - hz:jz + hz + 1, iz - hz:iz + hz + 1]
ax.add_patch(Rectangle((zx.min(), zy.min()), np.ptp(zx), np.ptp(zy), fill=False, ec="k", lw=0.8, zorder=6))
ax.annotate("(b)", (zx.max(), zy.max()), xytext=(4, 2), textcoords="offset points", fontsize=7)
ax.annotate("NORA3 lateral boundary\n(last 12 columns shaded)", (X[200, nx - 1], Y[200, nx - 1]), xytext=(14, -14),
            textcoords="offset points", fontsize=6.3, color="#16707f", ha="left", va="top",
            arrowprops=dict(arrowstyle="-", lw=0.5, color="#16707f"))
ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
for s in ax.spines.values(): s.set_visible(False)
ax.set_title(f"(a) {len(W)} warnings, 1961-01 to 2026-10", fontsize=8, loc="left")
from matplotlib.lines import Line2D
h, l = ax.get_legend_handles_labels()
h = h[::-1] + [Line2D([], [], color="#1f9ab0", lw=1.0), Line2D([], [], color="#555555", lw=0.8, ls="--")]
l = l[::-1] + ["archive domain", "MET Nordic 1 km grid"]
ax.legend(h, l, loc="upper left", bbox_to_anchor=(0.0, 0.95), fontsize=6.2, frameon=False,
          handletextpad=0.3, borderaxespad=0, ncol=1)

# ---- (b) zoom on Oraefajokull: count per grid cell -------------------------------------
ax = fig.add_subplot(gs[0, 1])
S = (slice(jz - hz, jz + hz + 1), slice(iz - hz, iz + hz + 1))
jj, ii = np.mgrid[S]
ax.pcolormesh(ii, jj, lsm[S], cmap=matplotlib.colors.ListedColormap(["#eef4f8", "#e7e3d8"]),
              vmin=0, vmax=1, shading="nearest", edgecolors="#ffffff", linewidth=0.3)
cc = collections.Counter((w["y"], w["x"]) for w in W if w["var"] == "fg10")
for (y, x), n in cc.items():
    ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, color="#c0392b", alpha=min(1, 0.35 + 0.04 * n), lw=0))
    ax.text(x, y, str(n), ha="center", va="center", fontsize=7, color="white", weight="bold")
ax.set_xlim(iz - hz - 0.5, iz + hz + 0.5); ax.set_ylim(jz - hz - 0.5, jz + hz + 0.5)
ax.set_aspect("equal"); ax.tick_params(labelsize=6, length=2, pad=1)
ax.set_xticks(range(iz - 4, iz + 5, 2)); ax.set_yticks(range(jz - 4, jz + 5, 2))
ax.set_xlabel("x (crop grid)", fontsize=6.5, labelpad=1); ax.set_ylabel("y (crop grid)", fontsize=6.5, labelpad=1)
ax.yaxis.set_label_position("right"); ax.yaxis.tick_right()
ax.set_title(f"(b) fg10 warnings per grid cell,\nÖræfajökull, {lat[jz, iz]:.1f}°N {-lon[jz, iz]:.1f}°W", fontsize=7.5, loc="left")

# ---- (c) size relative to the limit, by year ------------------------------------------
ax = fig.add_subplot(gs[1, 1])
for v in ("tcwv", "tp", "fg10"):
    pts = [w for w in W if w["var"] == v]
    ax.scatter([w["year"] for w in pts], [w["val"] / w["lim"] for w in pts], s=14, lw=0.5,
               edgecolor="white", marker=STY[v]["marker"], color=STY[v]["color"], zorder=3)
ax.axhline(1, color="#888888", lw=0.6, ls=":")
ax.set_xlim(1960, 2027); ax.set_ylim(0.95, 1.95)
ax.set_xticks(range(1960, 2030, 10)); ax.tick_params(labelsize=6.3, length=2, pad=1)
ax.yaxis.tick_right(); ax.yaxis.set_label_position("right")
ax.set_ylabel("extreme / check limit", fontsize=6.5, labelpad=2)
ax.grid(axis="y", lw=0.3, color="#dddddd")
ax.set_title("(c) size of each warning, by year", fontsize=7.5, loc="left")

save(fig, A.out, "fig_warnings", preview_dpi=140)
