"""
PhyCo-LST — Phase 4, step 1: cross-validation folds that respect spatial and temporal autocorrelation.

1. Range of spatial autocorrelation: empirical semivariogram of Landsat LST (100 m, each date
   de-meaned, training blocks only), exponential model, practical range a.
2. Spatial blocks of side B = max(a, tile extent) rounded up to 1 km; tiles are assigned to the block
   holding their centre; blocks are dealt to K folds greedily to balance tile-date counts.
   Buffer: any training tile whose footprint comes within `buffer` (default a) of a test tile's
   footprint is dropped — overlapping tiles share pixels, and pixels closer than a are correlated.
3. Temporal folds: 30-day blocks dealt round-robin to K folds (every fold spans all seasons);
   training drops dates within ±S2_WINDOW_DAYS of any test date (shared S2 mosaics).
4. Space-time (leave-location-and-time-out, Meyer et al. 2018): test = spatial_k ∩ temporal_k,
   train = spatial-train_k ∩ temporal-train_k.
5. Random K-fold over tile-dates (no blocking, no buffer) — the naive design, kept only to show
   how much it inflates skill.

Output: folds/<mode>_k<k>_{train,test}.json (row indices into tiles.csv), folds/folds.json
(summary), folds/variogram.png, folds/spatial_folds.png.
Usage:  python 06_cv_folds.py [--n-folds 5] [--block-m 4000] [--buffer-m 1500]
"""
import argparse
import csv
import json
import math
from datetime import date
from pathlib import Path

import numpy as np

import config as C
from phyco_eval import GRID, INK, MUTED, empirical_variogram, exp_model, fit_exponential


def landsat_fields(arrays, max_dates=40):
    out = []
    for d in sorted(p for p in arrays.iterdir() if (p / "landsat.npy").exists()):
        if C.is_holdout(d.name):
            continue
        ls = np.load(d / "landsat.npy")
        out.append((ls[0], ls[2] > 0))
    return out[:max_dates]


def deal(weights, k, rng):
    """Greedy balanced assignment of items (with weights) to k folds."""
    order = rng.permutation(len(weights))
    order = order[np.argsort(-np.asarray(weights)[order], kind="stable")]
    load, fold = np.zeros(k), np.zeros(len(weights), int)
    for i in order:
        f = int(np.argmin(load))
        fold[i], load[f] = f, load[f] + weights[i]
    return fold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", default=C.CITY, help="study area; read by config.py (also PHYCO_CITY)")
    ap.add_argument("--arrays", default=str(C.ARRAY_DIR))
    ap.add_argument("--out", default=str(C.FOLD_DIR))
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--block-m", type=float, default=None, help="override block size [m]")
    ap.add_argument("--buffer-m", type=float, default=None, help="override spatial buffer [m]")
    ap.add_argument("--buffer-days", type=int, default=C.S2_WINDOW_DAYS)
    ap.add_argument("--max-lag", type=float, default=8000.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    arrays, out = Path(a.arrays), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    grid = json.load(open(arrays / "grid.json"))
    res, T = grid["fine_res"], grid["tile"]
    Tm = T * res
    with open(arrays / "tiles.csv") as fh:
        rows = list(csv.DictReader(fh))
    K = a.n_folds

    # ---------------------------------------------------------------- 1. variogram
    fields = landsat_fields(arrays)
    vg = dict(source="none", range=None)
    if fields:
        h, g, n = empirical_variogram(fields, grid["coarse_res"], a.max_lag, seed=a.seed)
        if len(h) >= 4:
            fit = fit_exponential(h, g, n, max_range=3 * a.max_lag)
            vg = dict(source=f"Landsat 100 m, {len(fields)} training dates", **fit,
                      lags=h.tolist(), gamma=g.tolist(), npairs=n.tolist())
    rng_m = vg["range"] if vg["range"] else 2000.0
    if not vg["range"]:
        print("WARNING: no Landsat variogram available — assuming a 2 km range")
    block = a.block_m or max(math.ceil(rng_m / 1000.0) * 1000.0, Tm)
    buffer = a.buffer_m if a.buffer_m is not None else math.ceil(rng_m / 100.0) * 100.0
    print(f"autocorrelation range {rng_m:.0f} m -> block {block:.0f} m, buffer {buffer:.0f} m")

    # ---------------------------------------------------------------- 2. spatial
    wins = sorted({(int(r["row"]), int(r["col"])) for r in rows})
    widx = {w: i for i, w in enumerate(wins)}
    cx = np.array([(c + T / 2) * res for _, c in wins])
    cy = np.array([(r + T / 2) * res for r, _ in wins])
    bid = [(int(y // block), int(x // block)) for x, y in zip(cx, cy)]
    blocks = sorted(set(bid))
    count = {b: 0 for b in blocks}
    for r in rows:
        count[bid[widx[(int(r["row"]), int(r["col"]))]]] += 1
    if len(blocks) < K:
        raise SystemExit(f"only {len(blocks)} spatial blocks for {K} folds — use --block-m smaller or fewer folds")
    bfold = dict(zip(blocks, deal([count[b] for b in blocks], K, rng)))
    wfold = np.array([bfold[b] for b in bid])
    gx = np.maximum(np.abs(cx[:, None] - cx[None]) - Tm, 0)
    gy = np.maximum(np.abs(cy[:, None] - cy[None]) - Tm, 0)
    gap = np.hypot(gx, gy)                                       # footprint-to-footprint distance
    overlap = (np.abs(cx[:, None] - cx[None]) < Tm) & (np.abs(cy[:, None] - cy[None]) < Tm)

    def spatial(k):
        test = wfold == k
        near = ((gap[:, test] < buffer) | overlap[:, test]).any(1) if test.any() else np.zeros(len(wins), bool)
        return test, ~test & ~near

    # ---------------------------------------------------------------- 3. temporal
    d0 = date.fromisoformat(C.START_DATE)
    dates = sorted({r["date"] for r in rows})
    dnum = {d: (date.fromisoformat(d) - d0).days for d in dates}
    dfold = {d: (dnum[d] // C.HOLDOUT_BLOCK_DAYS) % K for d in dates}

    def temporal(k):
        test = {d for d in dates if dfold[d] == k}
        tn = np.array([dnum[d] for d in test]) if test else np.array([])
        train = {d for d in dates if d not in test and (tn.size == 0 or np.abs(tn - dnum[d]).min() > a.buffer_days)}
        return test, train

    # ---------------------------------------------------------------- 4/5. assemble
    summary = dict(range_m=rng_m, block_m=block, buffer_m=buffer, buffer_days=a.buffer_days,
                   n_folds=K, n_rows=len(rows), n_windows=len(wins), variogram=vg, folds={})
    perm = rng.permutation(len(rows))
    for k in range(K):
        s_test, s_train = spatial(k)
        t_test, t_train = temporal(k)
        win_of = lambda r: widx[(int(r["row"]), int(r["col"]))]
        rnd_test = set(perm[k::K].tolist())
        sets = {
            "random": ([i for i in range(len(rows)) if i not in rnd_test], sorted(rnd_test)),
            "spatial": ([i for i, r in enumerate(rows) if s_train[win_of(r)]],
                        [i for i, r in enumerate(rows) if s_test[win_of(r)]]),
            "temporal": ([i for i, r in enumerate(rows) if r["date"] in t_train],
                         [i for i, r in enumerate(rows) if r["date"] in t_test]),
            "spacetime": ([i for i, r in enumerate(rows) if s_train[win_of(r)] and r["date"] in t_train],
                          [i for i, r in enumerate(rows) if s_test[win_of(r)] and r["date"] in t_test]),
        }
        for mode, (tr, te) in sets.items():
            json.dump([int(i) for i in tr], open(out / f"{mode}_k{k}_train.json", "w"))
            json.dump([int(i) for i in te], open(out / f"{mode}_k{k}_test.json", "w"))
            summary["folds"].setdefault(mode, []).append(dict(train=len(tr), test=len(te)))
            if not tr or not te:
                print(f"WARNING: {mode} fold {k}: train {len(tr)}, test {len(te)}")
    json.dump(summary, open(out / "folds.json", "w"), indent=1)
    for mode, f in summary["folds"].items():
        print(f"  {mode:9s} " + "  ".join(f"k{k}: {x['train']}/{x['test']}" for k, x in enumerate(f)) + "  (train/test tile-dates)")

    # ---------------------------------------------------------------- figures
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle
        plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                             "xtick.color": MUTED, "ytick.color": MUTED})
        if vg.get("lags"):
            fig, ax = plt.subplots(figsize=(4.6, 3.2))
            hh = np.array(vg["lags"])
            ax.plot(hh / 1000, vg["gamma"], "o", ms=4, color="#2a78d6", label="empirical")
            xs = np.linspace(0, hh.max(), 200)
            ax.plot(xs / 1000, exp_model(xs, vg["nugget"], vg["sill"], vg["range"]), lw=2, color="#eb6834",
                    label=f"exponential, range {vg['range'] / 1000:.2f} km")
            ax.axvline(vg["range"] / 1000, color=MUTED, lw=1, ls="--")
            ax.set_xlabel("lag [km]"); ax.set_ylabel("semivariance [K²]")
            ax.grid(color=GRID, lw=0.6); ax.legend(frameon=False)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            fig.tight_layout(); fig.savefig(out / "variogram.png", dpi=200); plt.close(fig)
        H, W = grid["shape"]
        fig, axs = plt.subplots(1, K, figsize=(2.9 * K, 3.3), squeeze=False, layout="constrained")
        roles = [("test", "#eb6834", "o", True), ("train", "#2a78d6", "o", True), ("dropped (buffer/overlap)", MUTED, "x", False)]
        for k, ax in enumerate(axs[0]):
            te, tr = spatial(k)
            role = np.where(te, 0, np.where(tr, 1, 2))
            for j, (lab, col, mk, filled) in enumerate(roles):
                sel = role == j
                ax.scatter(cx[sel] / 1000, -cy[sel] / 1000, s=28, marker=mk, color=col, linewidths=1.2,
                           edgecolors="white" if filled else None, label=lab if k == 0 else None, zorder=3)
            for xb in np.arange(0, W * res + 1, block):
                ax.axvline(xb / 1000, color=GRID, lw=0.8, zorder=1)
            for yb in np.arange(0, H * res + 1, block):
                ax.axhline(-yb / 1000, color=GRID, lw=0.8, zorder=1)
            i_ex = int(np.argmax(te)) if te.any() else 0       # outline of one test tile footprint
            ax.add_patch(Rectangle(((cx[i_ex] - Tm / 2) / 1000, -(cy[i_ex] + Tm / 2) / 1000), Tm / 1000, Tm / 1000,
                                   fill=False, ec="#eb6834", lw=1.2, ls="--", zorder=2))
            ax.set_xlim(0, W * res / 1000); ax.set_ylim(-H * res / 1000, 0); ax.set_aspect("equal")
            ax.set_title(f"fold {k}: {int(te.sum())} test / {int(tr.sum())} train tiles", fontsize=8.5)
            ax.set_xlabel("east [km]")
            if k == 0:
                ax.set_ylabel("north [km]")
        fig.legend(loc="lower center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.12))
        fig.suptitle(f"Spatial folds — block {block / 1000:.1f} km, buffer {buffer / 1000:.1f} km "
                     f"(dashed: one tile footprint)", fontsize=9)
        fig.savefig(out / "spatial_folds.png", dpi=200, bbox_inches="tight"); plt.close(fig)
    except ImportError:
        pass
    print(f"folds -> {out}")


if __name__ == "__main__":
    main()
