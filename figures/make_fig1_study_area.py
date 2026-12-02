"""
Figure 1 (study areas). Usage:

    python figures/make_fig1_study_area.py <vector_dir> <output_stem> <sentinel2_crop.png>

<vector_dir> holds these GeoJSON layers:
  Natural Earth 1:10m (github.com/nvkelso/natural-earth-vector/tree/master/geojson):
    ne_10m_admin_0_countries, ne_10m_urban_areas, ne_10m_rivers_lake_centerlines
  geoBoundaries gbOpen PAK (github.com/wmgeolab/geoBoundaries): pak_ADM1.geojson, pak_ADM3.geojson
<sentinel2_crop.png> is the map area of study_area.png from
notebooks/kaggle/figures_variogram_study_area.ipynb; it spans the 10 m grid in records/meta/grid.json.
"""
import sys, numpy as np, geopandas as gpd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
HALO=[pe.withStroke(linewidth=2.2, foreground="white")]
DHALO=[pe.withStroke(linewidth=2.0, foreground=(0, 0, 0, 0.75))]
from PIL import Image
S2 = np.asarray(Image.open(sys.argv[3]))
GRID = (300200, 3708000, 338100, 3742100)      # EPSG:32643 bounds of the 10 m grid
from matplotlib.patches import Rectangle, FancyArrow
from shapely.geometry import box

D = sys.argv[1]
OUT = sys.argv[2]
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 8, "axes.linewidth": 0.6,
                     "pdf.fonttype": 42, "savefig.dpi": 600})

ISB = (72.85, 33.50, 73.25, 33.80)
LHR = (74.18, 31.40, 74.48, 31.65)

countries = gpd.read_file(D + "/ne_10m_admin_0_countries.geojson")
urban = gpd.read_file(D + "/ne_10m_urban_areas.geojson")
rivers = gpd.read_file(D + "/ne_10m_rivers_lake_centerlines.geojson")
prov = gpd.read_file(D + "/pak_ADM1.geojson")
tehsil = gpd.read_file(D + "/pak_ADM3.geojson")

LAND, PAK, URB, WATER, LINE, AOI = "#eceae4", "#fbfaf7", "#c9a27e", "#5b8fc9", "#8a8a8a", "#c0392b"

def deg_aspect(ax, lat):
    ax.set_aspect(1.0 / np.cos(np.radians(lat)))

def scalebar(ax, x0, y0, km, lat, label_dy):
    dlon = km / (111.32 * np.cos(np.radians(lat)))
    ax.plot([x0, x0 + dlon], [y0, y0], color="k", lw=2.2, solid_capstyle="butt", zorder=10)
    ax.plot([x0, x0 + dlon / 2], [y0, y0], color="w", lw=1.0, solid_capstyle="butt", zorder=11)
    ax.text(x0 + dlon / 2, y0 + label_dy, "%d km" % km, ha="center", va="bottom", fontsize=7, zorder=11)

def north(ax, x, y, h):
    ax.annotate("N", xy=(x, y), xytext=(x, y - h), ha="center", va="top", fontsize=8, fontweight="bold",
                arrowprops=dict(arrowstyle="-|>", color="k", lw=0.9), zorder=12)

def deg_ticks(ax, xs, ys):
    ax.set_xticks(xs); ax.set_yticks(ys)
    ax.set_xticklabels(["%.2f°E" % v if abs(v * 10 - round(v * 10)) > 1e-6 else "%.1f°E" % v for v in xs])
    ax.set_yticklabels(["%.2f°N" % v if abs(v * 10 - round(v * 10)) > 1e-6 else "%.1f°N" % v for v in ys])
    ax.tick_params(labelsize=6.5, length=2.5, width=0.5)

fig = plt.figure(figsize=(7.48, 3.55))
axA = fig.add_axes([0.03, 0.12, 0.28, 0.80])
axB = fig.add_axes([0.405, 0.12, 0.31, 0.80])
axC = fig.add_axes([0.785, 0.12, 0.215, 0.80])

# ------------------------------------------------------------------ (a) locator
ext = (60.5, 23.3, 78.5, 37.4)
axA.set_facecolor("#dfe9f3")
countries.plot(ax=axA, color=LAND, edgecolor="#b5b2aa", lw=0.4)
countries[countries.ADM0_A3 == "PAK"].plot(ax=axA, color=PAK, edgecolor="#555555", lw=0.7)
prov.boundary.plot(ax=axA, color="#b9b5ac", lw=0.35)
big = rivers[rivers.name.isin(["Indus", "Jhelum", "Chenab", "Ravi", "Sutlej"])]
big.clip(box(*ext)).plot(ax=axA, color=WATER, lw=0.6)
for b, name, tx, ty in [(ISB, "Islamabad and\nRawalpindi (b)", 75.2, 35.4), (LHR, "Lahore (c)", 75.6, 30.9)]:
    axA.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=True, fc=AOI, ec=AOI, lw=0.8, zorder=6))
    axA.annotate(name, xy=(b[2], (b[1] + b[3]) / 2), xytext=(tx, ty), fontsize=6.6, ha="left", va="center",
                 color=AOI, zorder=7, linespacing=1.0, path_effects=HALO,
                 arrowprops=dict(arrowstyle="-", color=AOI, lw=0.6, shrinkA=1, shrinkB=1))
for nm, x, y in [("PAKISTAN", 68.2, 28.6), ("INDIA", 76.3, 27.0), ("AFGHANISTAN", 64.6, 33.6), ("IRAN", 61.3, 27.6)]:
    axA.text(x, y, nm, fontsize=6, color="#6b6b6b", ha="center", style="italic" if nm != "PAKISTAN" else "normal",
             fontweight="bold" if nm == "PAKISTAN" else "normal")
axA.text(69.6, 26.2, "Indus", fontsize=6, color=WATER, style="italic", rotation=62, path_effects=HALO)
axA.set_xlim(ext[0], ext[2]); axA.set_ylim(ext[1], ext[3]); deg_aspect(axA, 30)
deg_ticks(axA, [62, 66, 70, 74, 78], [24, 28, 32, 36])
scalebar(axA, 61.4, 24.0, 400, 24, 0.25)
north(axA, 61.5, 37.0, 1.6)
axA.set_title("(a)", loc="left", fontsize=8.5, fontweight="bold")

# ------------------------------------------------------------------ city panels
def city(ax, b, pad, label_pos, title, river_names, ticks, sb):
    ext = (b[0] - pad, b[1] - pad, b[2] + pad, b[3] + pad)
    win = box(*ext)
    ax.set_facecolor(LAND)
    countries.clip(win).plot(ax=ax, color=PAK, edgecolor="#555555", lw=0.8)
    urban.clip(win).plot(ax=ax, color=URB, edgecolor="none", alpha=0.85, zorder=2)
    if river_names:
        rv = rivers[rivers.name.isin(river_names)].clip(win)
        rv.plot(ax=ax, color=WATER, lw=1.2, zorder=3)
    t = tehsil.clip(win)
    t.boundary.plot(ax=ax, color=LINE, lw=0.5, linestyle="dashed", zorder=4)
    for name, (x, y) in label_pos.items():
        ax.text(x, y, name, fontsize=6.3, color="#4a4a4a", ha="center", va="center", zorder=8,
                path_effects=HALO)
    ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec=AOI, lw=1.5, zorder=9))
    ax.set_xlim(ext[0], ext[2]); ax.set_ylim(ext[1], ext[3]); deg_aspect(ax, (b[1] + b[3]) / 2)
    deg_ticks(ax, *ticks)
    scalebar(ax, *sb)
    north(ax, ext[2] - pad * 0.45, ext[3] - pad * 0.25, pad * 0.9)
    ax.set_title(title, loc="left", fontsize=8.5, fontweight="bold")
    return t

# ---------------------------------------------------------------- (b) Sentinel-2 over the grid, UTM km
x0, y0, x1, y1 = [v / 1000 for v in GRID]
axB.imshow(S2, extent=(x0, x1, y0, y1), origin="upper", interpolation="lanczos", zorder=1)
tu = tehsil.to_crs(32643)
tu["geometry"] = tu.geometry.scale(0.001, 0.001, origin=(0, 0))
tu.clip(box(x0, y0, x1, y1)).boundary.plot(ax=axB, color="white", lw=0.7, linestyle="dashed", zorder=4, alpha=0.9)
for name, (lon, lat) in {"ISLAMABAD": (73.07, 33.715), "RAWALPINDI": (73.04, 33.585), "TAXILA": (72.86, 33.765),
                         "FATEH JANG": (72.895, 33.553), "MURREE": (73.175, 33.787)}.items():
    from pyproj import Transformer
    X, Y = Transformer.from_crs(4326, 32643, always_xy=True).transform(lon, lat)
    axB.text(X / 1000, Y / 1000, name.title(), fontsize=6.4, color="white", ha="center", va="center", zorder=8, path_effects=DHALO)
axB.add_patch(Rectangle((x0 + 0.6, y0 + 0.6), 8.6, 3.0, fc="white", ec="none", alpha=0.92, zorder=9))
axB.plot([x0 + 1.4, x0 + 6.4], [y0 + 1.5, y0 + 1.5], color="k", lw=2.2, solid_capstyle="butt", zorder=10)
axB.plot([x0 + 1.4, x0 + 3.9], [y0 + 1.5, y0 + 1.5], color="w", lw=1.0, solid_capstyle="butt", zorder=11)
axB.text(x0 + 3.9, y0 + 2.05, "5 km", ha="center", va="bottom", fontsize=7, zorder=11)
axB.annotate("N", xy=(x1 - 1.8, y1 - 1.2), xytext=(x1 - 1.8, y1 - 4.2), ha="center", va="top", fontsize=8, fontweight="bold",
             color="white", path_effects=DHALO, arrowprops=dict(arrowstyle="-|>", color="white", lw=1.0), zorder=12)
for sp in axB.spines.values():
    sp.set_edgecolor(AOI); sp.set_linewidth(1.8)
axB.set_xlim(x0, x1); axB.set_ylim(y0, y1); axB.set_aspect("equal")
axB.set_xticks([305, 315, 325, 335]); axB.set_yticks([3710, 3720, 3730, 3740])
axB.tick_params(labelsize=6.5, length=2.5, width=0.5)
axB.set_title("(b)", loc="left", fontsize=8.5, fontweight="bold")
city(axC, LHR, 0.04,
     {"Lahore City": (74.33, 31.565), "Lahore Cantt": (74.40, 31.47), "Ferozewala": (74.26, 31.66),
      "Sharak Pur": (74.20, 31.47)},
     "(c)", ["Ravi"], ([74.2, 74.3, 74.4], [31.4, 31.5, 31.6]), (74.15, 31.375, 10, 31.5, 0.005))
axC.text(74.505, 31.56, "INDIA", fontsize=6, color="#6b6b6b", style="italic", ha="left", rotation=90)

# legend in panel (b)
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
h = [Patch(fc="none", ec=AOI, lw=1.5, label="Study area"), Patch(fc=URB, ec="none", label="Urban area"),
     Line2D([], [], color=LINE, lw=0.6, ls=(0, (3, 1.5)), label="Tehsil boundary"),
     Line2D([], [], color="#555555", lw=0.8, label="International border"), Line2D([], [], color=WATER, lw=1.2, label="River")]
for ax in (axA, axB, axC):
    ax.set_xlabel(""); ax.set_ylabel("")
axB.set_xlabel("Easting (km, UTM 43N)", fontsize=6.8); axB.set_ylabel("Northing (km)", fontsize=6.8, labelpad=1)
fig.legend(handles=h, loc="lower center", ncol=5, frameon=False, fontsize=6.8, bbox_to_anchor=(0.5, 0.0),
           handlelength=1.6, columnspacing=1.4)

fig.savefig(OUT + ".tif", dpi=600, bbox_inches="tight", pil_kwargs={"compression": "tiff_lzw"})
fig.savefig(OUT + ".pdf", bbox_inches="tight")
fig.savefig(OUT + "_preview.png", dpi=170, bbox_inches="tight")
print("ok")
