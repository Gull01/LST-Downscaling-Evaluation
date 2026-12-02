"""
Redraw Figures 2b to 8 of the paper from the evaluation records in this repository.

    python 11_analysis.py ...            # first, see README: writes analysis/<run>/
    python figures/make_figures.py       # writes figures/out/Fig*.pdf and .tif

Needs only numpy and matplotlib. No imagery, no GPU, no model weights.
Figure 1 (study area) and Figure 2a (variogram) need the gridded data; see README.
"""
import csv
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REC = os.path.join(ROOT, "records")
AN = os.path.join(ROOT, "analysis")
OUT = os.path.join(ROOT, "figures", "out")
os.makedirs(OUT, exist_ok=True)

rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
                 "font.size": 8.5, "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
                 "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.titlesize": 9, "axes.labelsize": 8.5,
                 "savefig.dpi": 600, "pdf.fonttype": 42})
BLUE, ORANGE, GREY, DARK, LIGHT = "#2a6fdb", "#d9822b", "#9aa0a6", "#333333", "#e6e8eb"
SINGLE, DOUBLE = 3.54, 7.48   # journal single / double column width, inches
NAMES = {"modis_nearest": "MODIS nearest", "modis_smooth": "MODIS smooth", "tsharp": "TsHARP", "rf": "RF (MODIS)",
         "rf_landsat": "RF (Landsat)", "phyco_teacher:full": "Teacher", "phyco_student:full": "Student"}


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT, name + ".tif"), bbox_inches="tight", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    print("wrote", name)


def ci(path):
    return {r["method"]: r for r in csv.DictReader(open(path))}


def pw(path):
    return {(r["method"], r["metric"]): (float(r["diff"]), float(r["lo"]), float(r["hi"])) for r in csv.DictReader(open(path))}


# ------------------------------------------------------------------ Fig 2b: spatial folds, from the tile records
cells = {}
for r in csv.DictReader(open(os.path.join(REC, "runA_spatial", "cv_tiles.csv"))):
    if r["mode"] == "spatial":
        cells[(int(r["row"]) // 200, int(r["col"]) // 200)] = int(r["fold"])
nr, nc = max(k[0] for k in cells) + 1, max(k[1] for k in cells) + 1
grid = np.zeros((nr, nc), int)
for (i, j), f in cells.items():
    grid[i, j] = f
fig, ax = plt.subplots(figsize=(SINGLE, SINGLE * 0.98))
cols = np.array([[0.165, 0.435, 0.859], [0.55, 0.70, 0.93], [0.86, 0.90, 0.97]])
ax.imshow(cols[grid], interpolation="nearest", extent=(0, nc * 2, nr * 2, 0))
for k in range(3):
    ax.add_patch(plt.Rectangle((0, 0), 0, 0, color=cols[k], label="Fold %d (%d tiles)" % (k, (grid == k).sum())))
ax.set_xlabel("Easting of tile origin (km)"); ax.set_ylabel("Distance south of northern edge (km)")
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=7, handlelength=1)
ax.set_title("8 km blocks, 2 km buffer", loc="left")
save(fig, "Fig2b_spatial_folds")

# ------------------------------------------------------------------ Fig 3: accuracy vs consistency (Run A)
A = ci(os.path.join(AN, "runA_spatial_pooled", "bootstrap_ci.csv"))
fig, ax = plt.subplots(figsize=(SINGLE, SINGLE * 0.86))
off = {"modis_nearest": (-6, -3, "right"), "modis_smooth": (-6, 1, "right"), "tsharp": (5, 3, "left"),
       "rf": (5, 2, "left"), "rf_landsat": (6, -3, "left"), "phyco_teacher:full": (-6, 5, "right"),
       "phyco_student:full": (-7, -4, "right")}
for m, r in A.items():
    if m not in NAMES:
        continue
    x, y = float(r["ls_rmse"]), float(r["modis_rmse"])
    c = BLUE if m == "phyco_student:full" else ORANGE if m == "rf_landsat" else GREY
    ax.plot(x, y, "o", ms=5.5, color=c, mec="white", mew=0.6, zorder=3)
    dx, dy, ha = off[m]
    ax.annotate(NAMES[m], (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=7.2,
                color=c if c != GREY else DARK)
ax.set_xlabel("RMSE against Landsat, 100 m (K)"); ax.set_ylabel("RMSE against source MODIS (K)")
ax.set_xlim(2.0, 3.4); ax.set_ylim(-0.15, 3.0); ax.grid(alpha=0.25, lw=0.5)
save(fig, "Fig3_accuracy_vs_consistency")

# ------------------------------------------------------------------ Fig 4: spatial -> temporal change (Run C minus Run A)
C_ = ci(os.path.join(AN, "runC_temporal", "bootstrap_ci.csv"))
order = ["rf_landsat", "phyco_teacher:full", "phyco_student:full", "modis_smooth", "modis_nearest", "tsharp", "rf"]
d = [float(C_[m]["ls_rmse"]) - float(A[m]["ls_rmse"]) for m in order]
fig, ax = plt.subplots(figsize=(SINGLE, SINGLE * 0.78))
yy = np.arange(len(order))[::-1]
ax.axvspan(-0.05, 0.05, color=LIGHT, zorder=0)
ax.text(0.06, len(order) - 0.35, "retraining noise", fontsize=6.8, color="#666666", va="bottom")
ax.barh(yy, d, height=0.55, color=[ORANGE if m == "rf_landsat" else GREY for m in order], zorder=2)
for y, v in zip(yy, d):
    ax.text(v + (0.04 if v >= 0 else -0.04), y, "%+.2f" % v, va="center", ha="left" if v >= 0 else "right", fontsize=7)
ax.axvline(0, color=DARK, lw=0.6)
ax.set_yticks(yy); ax.set_yticklabels([NAMES[m] for m in order])
ax.set_xlabel("Change in RMSE against Landsat (K), temporal minus spatial folds")
ax.set_xlim(-0.35, 2.35)
save(fig, "Fig4_cv_design_shift")

# ------------------------------------------------------------------ Fig 5: ablations (Run B)
B = pw(os.path.join(AN, "runB_ablations", "bootstrap_pairwise.csv"))
abl = [("no_harmonise", "Harmonisation"), ("no_bridge", "Scale bridge"), ("no_con", "Contrastive term"),
       ("laplace", "Gaussian interpolation"), ("no_sar", "SAR channels"), ("no_pde", "Physics residual"),
       ("no_cons", "Cloud consistency")]
fig, axs = plt.subplots(1, 2, figsize=(DOUBLE * 0.82, 2.5), sharey=True)
yy = np.arange(len(abl))[::-1]
for ax, (met, lab, lim) in zip(axs, [("ls_rmse", "Change in RMSE against Landsat (K)", (-0.25, 1.95)),
                                     ("ls_gradcorr", "Change in gradient correlation", (-0.45, 0.12))]):
    if met == "ls_rmse":
        ax.axvspan(-0.05, 0.05, color=LIGHT, zorder=0)
    for y, (v, name) in zip(yy, abl):
        dd, lo, hi = B[("phyco_student:" + v, met)]
        c = DARK if (lo > 0 or hi < 0) else GREY
        ax.errorbar(dd, y, xerr=[[dd - lo], [hi - dd]], fmt="o", ms=4, color=c, ecolor=c, elinewidth=0.9, capsize=2)
    ax.axvline(0, color=DARK, lw=0.6); ax.set_xlabel(lab); ax.set_xlim(*lim); ax.grid(axis="x", alpha=0.25, lw=0.5)
axs[0].set_yticks(yy); axs[0].set_yticklabels([n for _, n in abl])
axs[0].set_title("(a) accuracy, positive = removal hurts", loc="left", fontsize=8)
axs[1].set_title("(b) structure, negative = removal hurts", loc="left", fontsize=8)
fig.tight_layout()
save(fig, "Fig5_ablations")

# ------------------------------------------------------------------ Fig 6: group Shapley shares
S = list(csv.DictReader(open(os.path.join(REC, "runA_spatial", "explain", "shapley_strata.csv"))))
keep = ["all pixels", "WorldCover: Built-up", "WorldCover: Bare/sparse", "WorldCover: Grassland",
        "WorldCover: Cropland", "WorldCover: Shrubland", "WorldCover: Tree cover", "WorldCover: Water"]
S = [next(r for r in S if r["stratum"] == k) for k in keep]
groups = [("modis", "MODIS", "#c9ced6"), ("optical", "Optical", BLUE), ("sar", "SAR", ORANGE),
          ("terrain", "Terrain", "#4c9a6a"), ("forcing", "ERA5 forcing", "#7a5195")]
fig, ax = plt.subplots(figsize=(DOUBLE * 0.82, 2.6))
yy = np.arange(len(S))[::-1]
left = np.zeros(len(S))
for g, lab, col in groups:
    v = np.array([float(r["share_" + g]) for r in S])
    ax.barh(yy, v, left=left, color=col, height=0.62, label=lab, edgecolor="white", linewidth=0.6)
    for y, l, w in zip(yy, left, v):
        if w > 0.06:
            ax.text(l + w / 2, y, "%d%%" % round(100 * w), ha="center", va="center", fontsize=6.8,
                    color=DARK if col == "#c9ced6" else "white")
    left += v
ax.set_yticks(yy)
ax.set_yticklabels([r["stratum"].replace("WorldCover: ", "") + "  (%.2f M px)" % (int(r["pixels"]) / 1e6) for r in S])
ax.set_xlim(0, 1); ax.set_xlabel("Share of mean absolute group Shapley value")
ax.legend(frameon=False, ncol=5, loc="lower center", bbox_to_anchor=(0.45, 1.0), fontsize=7)
save(fig, "Fig6_shapley_shares")

# ------------------------------------------------------------------ Fig 7: cloud stress
CS = list(csv.DictReader(open(os.path.join(REC, "runA_spatial", "cloud_stress.csv"))))
fig, ax = plt.subplots(figsize=(SINGLE, SINGLE * 0.8))
for m, col in [("phyco_student:full", BLUE), ("rf_landsat", ORANGE), ("rf", GREY), ("tsharp", "#555555")]:
    pts = sorted((float(r["cloud_frac"]), float(r["rmse"])) for r in CS if r["method"] == m)
    x, y = zip(*pts)
    ax.plot(x, y, "-o", ms=3.5, lw=1.3, color=col)
    ax.text(1.03, y[-1] + {"tsharp": 0.022, "rf_landsat": -0.012}.get(m, 0.0), NAMES[m], va="center", fontsize=7, color=col)
ax.set_xlabel("Synthetic optical cloud fraction"); ax.set_ylabel("RMSE against Landsat (K)")
ax.set_xlim(-0.03, 1.0); ax.grid(alpha=0.25, lw=0.5)
save(fig, "Fig7_cloud_stress")

# ------------------------------------------------------------------ Fig 8: one tile, prediction and attribution
Z = np.load(os.path.join(REC, "runA_spatial", "explain", "example_maps.npz"))
panels = [("T", "(a) Predicted LST (K)", "magma", None), ("phi_modis", "(b) MODIS (K)", "RdBu_r", "sym"),
          ("phi_optical", "(c) Optical (K)", "RdBu_r", "sym"), ("phi_sar", "(d) SAR (K)", "RdBu_r", "sym"),
          ("phi_terrain", "(e) Terrain (K)", "RdBu_r", "sym"), ("phi_forcing", "(f) ERA5 forcing (K)", "RdBu_r", "sym")]
fig, axs = plt.subplots(2, 3, figsize=(DOUBLE, DOUBLE * 0.62))
for ax, (k, title, cmap, mode) in zip(axs.flat, panels):
    a = Z[k]
    if mode == "sym":
        v = np.nanpercentile(np.abs(a), 99); im = ax.imshow(a, cmap=cmap, vmin=-v, vmax=v)
    else:
        im = ax.imshow(a, cmap=cmap, vmin=np.nanpercentile(a, 1), vmax=np.nanpercentile(a, 99))
    ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, loc="left", fontsize=8)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.ax.tick_params(labelsize=6.5); cb.outline.set_linewidth(0.4)
axs[0, 0].plot([20, 120], [380, 380], color="white", lw=2); axs[0, 0].text(20, 370, "1 km", color="white", fontsize=7)
fig.tight_layout()
save(fig, "Fig8_example_maps")
