"""
PhyCo-LST — Phase 2, step 3 ("Step 0" of the method): MODIS -> Landsat cross-sensor harmonisation.

MOD11A1 and Landsat C2 ST disagree systematically (split-window vs single-channel retrieval,
classification-based vs ASTER-GED emissivity, view geometry). If both supervise the same field
unharmonised, the network is asked to satisfy two contradictory labels. We therefore map MODIS
onto the Landsat scale before training:

    T_L,agg(J) = a_c + b_c · T_MODIS(J) + δ_s    per WorldCover class c of footprint J, season s

T_L,agg(J) is the radiance-consistent aggregate of time-corrected Landsat (moved to the MODIS
overpass with ERA5-Land skin temperature) over MODIS footprint J, weighted by S2 emissivity:
    T_L,agg = ( Σ ε_i T_i^4 / Σ ε_i )^(1/4)
Only footprints that are >=90% covered by valid Landsat and lie wholly inside the AOI are used.
Slopes use the Theil–Sen estimator (robust to residual cloud edges); intercepts and the seasonal
offsets δ_s are 5 %-trimmed means of the residuals, so the map is unbiased in the mean (the
median-based Theil–Sen intercept left a −1 K mean bias in the pilot because residuals are skewed). Hold-out dates are never
used for fitting; they are reported as an independent check of the harmonisation itself.

Output: data/arrays/harmonisation.json  (+ harmonisation.png if matplotlib is installed)
Usage : python 03_harmonise.py [--arrays data/arrays]
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import theilslopes

import config as C


def landsat_on_modis(ls, emis, local, counts, interior):
    f = C.COARSE_RES // C.FINE_RES
    st = np.repeat(np.repeat(ls[0], f, 0), f, 1)
    ok = np.repeat(np.repeat(ls[2], f, 0), f, 1) > 0
    sel = ok & (local >= 0)
    ids, e, t = local[sel], emis[sel].astype(np.float64), st[sel].astype(np.float64)
    n = counts.size
    num = np.bincount(ids, weights=e * t ** 4, minlength=n)
    den = np.bincount(ids, weights=e, minlength=n)
    cnt = np.bincount(ids, minlength=n)
    good = (cnt >= C.HARMONISE_MIN_FOOTPRINT * counts) & interior & (den > 0)
    agg = np.full(n, np.nan)
    agg[good] = (num[good] / den[good]) ** 0.25
    return agg


def tmean(x, trim=None):
    x = np.sort(np.asarray(x, np.float64))
    k = int(len(x) * (C.HARMONISE_TRIM if trim is None else trim))
    return float(x[k:len(x) - k].mean()) if len(x) > 2 * k else float(x.mean())


def fit(tm, tl):
    b, _, _, _ = theilslopes(tl, tm)
    return tmean(tl - b * tm), float(b)


def metrics(tl, tm_corr):
    d = tl - tm_corr
    return dict(n=int(d.size), bias=float(d.mean()) if d.size else None,
                rmse=float(np.sqrt(np.mean(d ** 2))) if d.size else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", default=C.CITY, help="study area; read by config.py (also PHYCO_CITY)")
    ap.add_argument("--arrays", default=str(C.ARRAY_DIR))
    args = ap.parse_args()
    out = Path(args.arrays)
    grid = json.load(open(out / "grid.json"))
    local = np.load(out / "modis_local.npy")
    counts = np.load(out / "modis_counts.npy")
    cls = np.load(out / "modis_class.npy")
    pos = counts[counts > 0]
    interior = counts >= 0.9 * np.percentile(pos, 90)
    emis_ch = grid["fine_channels"].index("EMIS")

    seasons = sorted(set(C.SEASONS.values()))
    rec = []   # (holdout, class, T_MODIS, T_Landsat_agg, season index)
    for ddir in sorted(p for p in out.iterdir() if (p / "landsat.npy").exists()):
        d = ddir.name
        ls = np.load(ddir / "landsat.npy")
        emis = np.load(ddir / "fine.npy", mmap_mode="r")[emis_ch].astype(np.float32)
        m = np.load(ddir / "modis.npz")
        agg = landsat_on_modis(ls, emis, local, counts, interior)
        ok = np.isfinite(agg) & (m["q"] > 0)
        for j in np.flatnonzero(ok):
            rec.append((int(C.is_holdout(d)), int(cls[j]), float(m["lst"][j]), float(agg[j]),
                        seasons.index(C.season(d))))
    if not rec:
        raise SystemExit("No MODIS–Landsat pairs found (need landsat.npy in data/arrays/<date>/).")
    rec = np.array(rec)
    tr, ho = rec[rec[:, 0] == 0], rec[rec[:, 0] == 1]
    if len(tr) < C.HARMONISE_MIN_N:
        raise SystemExit(f"Only {len(tr)} training pairs; need >= {C.HARMONISE_MIN_N}.")

    a_g, b_g = fit(tr[:, 2], tr[:, 3])
    classes = {}
    for c in np.unique(tr[:, 1]).astype(int):
        sub = tr[tr[:, 1] == c]
        if len(sub) >= C.HARMONISE_MIN_N:
            a, b = fit(sub[:, 2], sub[:, 3])
            classes[str(c)] = dict(a=a, b=b, n=int(len(sub)))

    def apply(r, offsets=None):
        a = np.array([classes.get(str(int(c)), dict(a=a_g))["a"] for c in r[:, 1]])
        b = np.array([classes.get(str(int(c)), dict(b=b_g))["b"] for c in r[:, 1]])
        off = np.array([(offsets or {}).get(seasons[int(k)], 0.0) for k in r[:, 4]])
        return a + b * r[:, 2] + off

    # seasonal offsets of the class map (residual trimmed means; seasons with too few pairs get 0)
    resid = tr[:, 3] - apply(tr)
    season_offsets = {s: tmean(resid[tr[:, 4] == i]) for i, s in enumerate(seasons)
                      if (tr[:, 4] == i).sum() >= C.HARMONISE_MIN_N}
    print("seasonal offsets [K]:", {k: round(v, 2) for k, v in season_offsets.items()})
    apply_s = lambda r: apply(r, season_offsets)

    res = dict(direction="T_landsat_scale = a + b * T_MODIS + season_offset",
               estimator="Theil-Sen slope, 5%-trimmed-mean intercepts / seasonal offsets",
               global_fit=dict(a=a_g, b=b_g, n=int(len(tr))), classes=classes, season_offsets=season_offsets,
               holdout_by_season={s: metrics(ho[ho[:, 4] == i, 3], apply_s(ho[ho[:, 4] == i]))
                                  for i, s in enumerate(seasons) if (ho[:, 4] == i).any()} if len(ho) else {},
               train=dict(before=metrics(tr[:, 3], tr[:, 2]), after=metrics(tr[:, 3], apply_s(tr))),
               holdout=dict(before=metrics(ho[:, 3], ho[:, 2]),
                            after=metrics(ho[:, 3], apply_s(ho)) if len(ho) else metrics(ho[:, 3], ho[:, 2])))
    with open(out / "harmonisation.json", "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps({k: res[k] for k in ("global_fit", "train", "holdout")}, indent=1))
    print(f"Per-class fits: {sorted(classes)}  -> {out / 'harmonisation.json'}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(9, 4.2), sharex=True, sharey=True)
        for axi, (x, title) in zip(ax, [(tr[:, 2], "MODIS (raw)"), (apply_s(tr), "MODIS (harmonised)")]):
            axi.scatter(x, tr[:, 3], s=4, alpha=0.4, label="train")
            if len(ho):
                axi.scatter(ho[:, 2] if "raw" in title else apply_s(ho), ho[:, 3], s=6, alpha=0.6, label="hold-out")
            lo, hi = np.percentile(rec[:, 2:4], [0.5, 99.5])
            axi.plot([lo, hi], [lo, hi], "k--", lw=0.8)
            axi.set_xlabel(f"{title} LST [K]")
            axi.set_title(title)
        ax[0].set_ylabel("Landsat aggregated to MODIS footprint [K]")
        ax[1].legend(loc="lower right")
        fig.tight_layout()
        fig.savefig(out / "harmonisation.png", dpi=200)
    except ImportError:
        pass


if __name__ == "__main__":
    main()
