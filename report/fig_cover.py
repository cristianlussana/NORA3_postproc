"""Cover figure: NORA3 grid, the archive domain (crop) and the MET Nordic domain (PNG, 2000 x 1643 px).
No input data: coastlines from global-land-mask, grids from their definitions.
Extra packages: cairocffi, opencv-python, global-land-mask."""
import numpy as np, cairocffi as cairo, cv2, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import parse  # noqa: E402
from pyproj import Transformer
from global_land_mask import globe
from nora3_6h.domain import lcc_forward

A = parse(__doc__)
P4 = "+proj=lcc +lat_0=66.3 +lon_0=-42 +lat_1=66.3 +lat_2=66.3 +no_defs +R=6371000"
PD = dict(standard_parallel=[66.3, 66.3], latitude_of_projection_origin=66.3,
          longitude_of_central_meridian=-42.0, earth_radius=6371000.0)
inv = Transformer.from_crs(P4, "EPSG:4326", always_xy=True)
X = 778360.9 + 3000.0 * np.arange(889); Y = -1270477.0 + 3000.0 * np.arange(1489)
import json  # noqa: E402
_d = json.load(open(Path(__file__).resolve().parents[1] / "domain.json"))
CROP = (_d["y_start"], _d["y_stop"], _d["x_start"], _d["x_stop"])   # (175, 1261, 3, 889)

W, H = 2000, 1643                                 # 14 x 11.5 cm at ~360 dpi
# view: centred on the archive crop, wide enough for the whole NORA3 grid height
cy = 0.5 * (Y[CROP[0]] + Y[CROP[1] - 1]); cx = 0.5 * (X[CROP[2]] + X[CROP[3] - 1]) - 250e3
vh = (Y[-1] - Y[0]) * 1.06; vw = vh * W / H
x0, y1 = cx - vw / 2, cy + vh / 2 + 0.0 * vh      # top-left corner in metres
x0 = cx - vw / 2; ytop = 0.5 * (Y[0] + Y[-1]) + vh / 2
s = W / vw                                        # pixels per metre
def px(x, y): return (np.asarray(x) - x0) * s, (ytop - np.asarray(y)) * s

# ---------------------------------------------------------------- land/sea raster
ss = 2                                            # supersampling for smoother coasts
jj, ii = np.mgrid[0:H * ss, 0:W * ss]
xs = x0 + (ii + 0.5) / (s * ss); ys = ytop - (jj + 0.5) / (s * ss)
lon, lat = inv.transform(xs, ys)
lon = (lon + 180) % 360 - 180
land = globe.is_land(np.clip(lat, -89.99, 89.99), lon).astype(np.uint8) * 255
land = cv2.resize(cv2.GaussianBlur(land, (0, 0), 1.0), (W, H), interpolation=cv2.INTER_AREA)
a = (land.astype(np.float32) / 255.0)[..., None]
sea_c = np.array([236, 243, 247], np.float32); land_c = np.array([214, 209, 197], np.float32)
img = sea_c * (1 - a) + land_c * a
inside = np.zeros((H, W), np.uint8)               # NORA3 grid area
corners = np.array([px(*xy) for xy in ((X[0], Y[0]), (X[-1], Y[0]), (X[-1], Y[-1]), (X[0], Y[-1]))])
cv2.fillPoly(inside, [np.round(corners * 8).astype(np.int32)], 1, lineType=cv2.LINE_AA, shift=3)
fade = np.array([250, 250, 250], np.float32)      # outside NORA3: washed out
img = np.where(inside[..., None] > 0, img, img * 0.35 + fade * 0.65)
rgb = np.clip(img, 0, 255).astype(np.uint8)
coast = cv2.Canny(land, 60, 140)                  # for the coastline overlay

surf = cairo.ImageSurface(cairo.FORMAT_RGB24, W, H)
buf = np.ndarray((H, W, 4), np.uint8, buffer=surf.get_data())
buf[..., 0], buf[..., 1], buf[..., 2], buf[..., 3] = rgb[..., 2], rgb[..., 1], rgb[..., 0], 255
surf.mark_dirty()
ctx = cairo.Context(surf); ctx.set_antialias(cairo.ANTIALIAS_BEST)

def path_xy(xv, yv):
    u, v = px(xv, yv); ctx.move_to(u[0], v[0])
    for a_, b_ in zip(u[1:], v[1:]): ctx.line_to(a_, b_)

# coastlines (thin, from the raster edges)
cnts, _ = cv2.findContours((land > 127).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
ctx.set_line_width(1.3); ctx.set_line_join(cairo.LINE_JOIN_ROUND)
for c in cnts:
    if len(c) < 12: continue
    c = c[:, 0, :].astype(float)
    ctx.move_to(*c[0])
    for p in c[1:]: ctx.line_to(*p)
    ctx.close_path()
ctx.set_source_rgba(0.42, 0.40, 0.36, 0.9); ctx.stroke()

# graticule
ctx.set_line_width(1.2); ctx.set_source_rgba(0.45, 0.5, 0.55, 0.35); ctx.set_dash([6, 6])
for la_ in (40, 50, 60, 70, 80):
    lo_ = np.linspace(-80, 120, 600); gx, gy = lcc_forward(np.full_like(lo_, la_), lo_, PD); path_xy(gx, gy); ctx.stroke()
for lo_ in range(-60, 121, 20):
    la_ = np.linspace(35, 89.5, 300); gx, gy = lcc_forward(la_, np.full_like(la_, lo_), PD); path_xy(gx, gy); ctx.stroke()
ctx.set_dash([])

# NORA3 grid outline
path_xy([X[0], X[-1], X[-1], X[0], X[0]], [Y[0], Y[0], Y[-1], Y[-1], Y[0]])
ctx.set_source_rgba(0.15, 0.15, 0.15, 0.9); ctx.set_line_width(3.0); ctx.stroke()

# archive domain (crop): MET blue tint + outline
METblue = (0.0, 0.64, 0.8 * 0.8 + 0.2 * 0.0)      # cmyk(0.85,0,0.2,0.2) -> approx rgb
METblue = (0.12, 0.80 * 0.8, 0.80 * 0.8)
cx0, cx1, cy0, cy1 = X[CROP[2]] - 1500, X[CROP[3] - 1] + 1500, Y[CROP[0]] - 1500, Y[CROP[1] - 1] + 1500
path_xy([cx0, cx1, cx1, cx0, cx0], [cy0, cy0, cy1, cy1, cy0])
ctx.set_source_rgba(*METblue, 0.11); ctx.fill_preserve()
ctx.set_source_rgba(*METblue, 1.0); ctx.set_line_width(5.0); ctx.stroke()

# MET Nordic outline (reconstructed grid, see report)
Pm = "+proj=lcc +lat_0=63 +lon_0=15 +lat_1=63 +lat_2=63 +no_defs +R=6371000"
invm = Transformer.from_crs(Pm, "EPSG:4326", always_xy=True)
xm = -897453 + 1000.0 * np.arange(1796); ym = -1104316 + 1000.0 * np.arange(2321)
bx = np.concatenate([xm, np.full(ym.size, xm[-1]), xm[::-1], np.full(ym.size, xm[0])])
by = np.concatenate([np.full(xm.size, ym[0]), ym, np.full(xm.size, ym[-1]), ym[::-1]])
lo_, la_ = invm.transform(bx, by); gx, gy = lcc_forward(la_, lo_, PD)
path_xy(gx, gy); ctx.close_path()
ctx.set_source_rgba(0.80, 0.30, 0.10, 1.0); ctx.set_line_width(4.0); ctx.set_dash([18, 9]); ctx.stroke(); ctx.set_dash([])

# labels
def label(text, x, y, size, rgb, bold=True, anchor="left"):
    ctx.select_font_face("DejaVu Sans", cairo.FONT_SLANT_NORMAL,
                         cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL)
    ctx.set_font_size(size); ext = ctx.text_extents(text)
    u, v = px(x, y); u = u - (ext.width if anchor == "right" else 0)
    ctx.move_to(u + 2, v + 2); ctx.set_source_rgba(1, 1, 1, 0.85); ctx.show_text(text)
    ctx.move_to(u, v); ctx.set_source_rgb(*rgb); ctx.show_text(text)
label("NORA3, 3 km", X[0] + 60e3, Y[-1] - 160e3, 46, (0.15, 0.15, 0.15))
label("archive: MET Nordic + 200 km", cx0 + 60e3, cy1 - 150e3, 40, (METblue[0] * 0.8, METblue[1] * 0.8, METblue[2] * 0.8))
gxn, gyn = lcc_forward(np.array([70.8]), np.array([3.0]), PD)
label("MET Nordic", gxn[0], gyn[0], 42, (0.80, 0.30, 0.10))
surf.write_to_png(str(Path(A.out) / "cover_nora3.png"))
print("written", Path(A.out) / "cover_nora3.png", W, H)
