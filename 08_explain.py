"""
PhyCo-LST — Phase 4, step 3: explainability — why does the network put heat where it does?

1. Exact group Shapley values (SHAP with an interventional baseline) for every output pixel.
   Players = input groups; "removing" a group means replacing it with what the model would see
   if that source were unavailable:
     optical  current-date S2 masked out (as if fully cloudy): reflectance hidden, albedo/NDVI/ε fall
              back to the multi-date clear-sky composite, token gate routes to SAR
     sar      S1 features set to their climatological mean (0 in normalised units), SAR mask off
     terrain  DEM and slope set to their mean
     forcing  ERA5-Land fields replaced by their tile mean (removes within-tile forcing gradients)
     modis    day-of MODIS replaced by its ERA5-skin-temperature fallback (what the model gets
              when MODIS is cloudy) — measures how much the day's coarse observation drives the map
   With G = 5 groups all 2^G = 32 coalitions are evaluated, so the values are exact (no sampling)
   and satisfy efficiency per pixel:  Σ_g φ_g(x) = T_all(x) - T_none(x)  (checked and reported).
2. Stratification: group shares mean|φ_g| / Σ mean|φ| over all pixels, clear vs cloudy pixels,
   and ESA WorldCover classes; synthetic-cloud experiment: SAR share as the optical cloud
   fraction of clear tiles is raised from 0 to 100 %.
3. Integrated gradients (Sundararajan et al., 2017) within groups: contribution of each S2 band and
   each SAR feature (VV, VH, VH-VV, moisture index) to the tile-mean temperature, baseline = channel
   mean; completeness error reported.
4. Physics interpretation: learned ℓ, τ, f_G, H(u) per scale; evaporative fraction and exchange
   coefficient per land-cover class.
5. Optional cross-check with the `shap` package (KernelExplainer over group-presence vectors).

Outputs (results/explain/): shapley_tiles.csv, shapley_strata.csv, sar_share_vs_cloud.csv,
ig_channels.csv, physics_by_class.csv, phys_params.json, figures *.png, example_maps.npz
Usage: python 08_explain.py --ckpt runs/student_seed0.pt [--teacher-ckpt runs/teacher_seed0.pt]
                            [--rows-json folds/spatial_k0_test.json] [--n-tiles 32]
"""
import argparse
import csv
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

import config as C
from phyco_data import PhyCoTiles, collate
from phyco_eval import DIVERGING, GRID, GROUP_COLORS, INK, MUTED
from phyco_model import S2_BANDS, load_model

GROUPS = ["optical", "sar", "terrain", "forcing", "modis"]
SAR_CH = ["VV", "VH", "VH−VV", "moisture idx"]
WC = {10: "Tree cover", 20: "Shrubland", 30: "Grassland", 40: "Cropland", 50: "Built-up", 60: "Bare/sparse",
      70: "Snow/ice", 80: "Water", 90: "Wetland", 95: "Mangroves", 100: "Moss/lichen"}


def remove(b, g):
    b = dict(b)
    if g == "optical":
        b["opt_clear"] = torch.zeros_like(b["opt_clear"])
        b["opt_clear_tilde"] = torch.zeros_like(b["opt_clear_tilde"])
    elif g == "sar":
        b["sar"] = torch.zeros_like(b["sar"])
        b["sar_valid"] = torch.zeros_like(b["sar_valid"])
    elif g == "terrain":
        b["static"] = torch.zeros_like(b["static"])
    elif g == "forcing":
        b["era5"] = b["era5"].mean((-2, -1), keepdim=True).expand_as(b["era5"]).clone()
    elif g == "modis":                       # day-of MODIS unavailable -> ERA5-skin fallback field
        b["tmod"] = b["tmod_fill"].clone()
        b["tmod_valid"] = torch.zeros_like(b["tmod_valid"])
    return b


@torch.no_grad()
def coalitions(model, b, groups):
    out = {}
    for r in range(len(groups) + 1):
        for S in itertools.combinations(groups, r):
            bb = b
            for g in groups:
                if g not in S:
                    bb = remove(bb, g)
            out[frozenset(S)] = model.dense(model.encode(bb))["T"].double().cpu().numpy()
    return out


def shapley(outs, groups):
    G, phi = len(groups), {}
    for g in groups:
        others = [x for x in groups if x != g]
        acc = 0.0
        for r in range(G):
            w = math.factorial(r) * math.factorial(G - r - 1) / math.factorial(G)
            for S in itertools.combinations(others, r):
                acc = acc + w * (outs[frozenset(S) | {g}] - outs[frozenset(S)])
        phi[g] = acc
    return phi


def integrated_gradients(model, b, steps=32):
    xo, xs = b["opt"], b["sar"]
    go, gs = torch.zeros_like(xo), torch.zeros_like(xs)
    for k in range(steps):
        a = (k + 0.5) / steps
        bb = dict(b)
        bb["opt"] = (a * xo).detach().requires_grad_(True)
        bb["sar"] = (a * xs).detach().requires_grad_(True)
        T = model.dense(model.encode(bb))["T"].mean()
        g1, g2 = torch.autograd.grad(T, [bb["opt"], bb["sar"]])
        go += g1; gs += g2
    ig_o, ig_s = xo * go / steps, xs * gs / steps
    with torch.no_grad():
        f1 = model.dense(model.encode(b))["T"].mean()
        b0 = dict(b); b0["opt"], b0["sar"] = torch.zeros_like(xo), torch.zeros_like(xs)
        f0 = model.dense(model.encode(b0))["T"].mean()
    err = float(ig_o.sum() + ig_s.sum() - (f1 - f0))      # completeness: Σ IG = f(x) - f(baseline)
    return ig_o.sum((-1, -2))[0].detach().cpu().numpy(), ig_s.sum((-1, -2))[0].detach().cpu().numpy(), err, float(f1 - f0)


def at_query_res(a, f):
    return a if f == 1 else a[f // 2::f, f // 2::f]


def stratum_add(acc, key, phi, mask):
    if mask.any():
        for g in phi:
            acc[key][g] += float(np.abs(phi[g][mask]).sum())
        acc[key]["_n"] += int(mask.sum())


def shares(d):
    tot = sum(d[g] for g in GROUPS if g in d)
    return {g: d[g] / tot if tot > 0 else np.nan for g in GROUPS if g in d}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", default=C.CITY, help="study area; read by config.py (also PHYCO_CITY)")
    ap.add_argument("--ckpt", required=True, help="student (or teacher) checkpoint to explain")
    ap.add_argument("--teacher-ckpt", default=None, help="for the per-scale physics comparison")
    ap.add_argument("--arrays", default=str(C.ARRAY_DIR))
    ap.add_argument("--rows-json", default=None, help="tiles.csv row indices (use a fold's test set)")
    ap.add_argument("--n-tiles", type=int, default=32)
    ap.add_argument("--stress", default="0,0.25,0.5,0.75,1.0")
    ap.add_argument("--stress-tiles", type=int, default=8)
    ap.add_argument("--ig-steps", type=int, default=32)
    ap.add_argument("--ig-tiles", type=int, default=8)
    ap.add_argument("--out", default=str(C.RESULTS_DIR / "explain"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    stats = json.load(open(Path(a.arrays) / "stats.json"))
    model = load_model(a.ckpt, stats, a.device)
    f = int(round(model.cfg.query_res / model.cfg.fine_res))

    with open(Path(a.arrays) / "tiles.csv") as fh:
        rows = list(csv.DictReader(fh))
    idx = json.load(open(a.rows_json)) if a.rows_json else list(range(len(rows)))
    rng = np.random.default_rng(0)
    if len(idx) > a.n_tiles:
        idx = sorted(rng.choice(idx, a.n_tiles, replace=False).tolist())
    ds = PhyCoTiles(a.arrays, rows=[rows[i] for i in idx])
    to_dev = lambda b: {k: (v.to(a.device) if torch.is_tensor(v) else v) for k, v in b.items()}

    # ---------------------------------------------------------------- 1-2. exact group Shapley
    acc = defaultdict(lambda: defaultdict(float))
    tile_rows, eff_err, example = [], [], None
    phys_cls = defaultdict(lambda: defaultdict(list))
    for i in range(len(ds)):
        it = ds[i]
        b = to_dev(collate([it]))
        outs = coalitions(model, b, GROUPS)
        phi = {g: v[0] for g, v in shapley(outs, GROUPS).items()}
        full, none = outs[frozenset(GROUPS)][0], outs[frozenset()][0]
        eff_err.append(float(np.abs(sum(phi.values()) - (full - none)).max()))
        clear = at_query_res(it["opt_clear"].numpy(), f)
        wc = at_query_res(it["worldcover"].numpy(), f)
        stratum_add(acc, "all pixels", phi, np.ones_like(clear))
        stratum_add(acc, "clear-sky pixels", phi, clear)
        stratum_add(acc, "cloud-covered pixels", phi, ~clear)
        for c in np.unique(wc):
            stratum_add(acc, f"WorldCover: {WC.get(int(c), int(c))}", phi, wc == c)
        m = {g: float(np.abs(phi[g]).mean()) for g in GROUPS}
        tile_rows.append(dict(date=it["meta"]["date"], row=it["meta"]["row"], col=it["meta"]["col"],
                              clear_frac=float(clear.mean()), T_mean=float(full.mean()),
                              **{f"mean_abs_{g}": m[g] for g in GROUPS},
                              **{f"share_{g}": v for g, v in shares(m).items()}, efficiency_err=eff_err[-1]))
        with torch.no_grad():
            dense = model.dense(model.encode(b))
        for c in np.unique(wc):
            sel = wc == c
            for k in ("EF", "H", "Q"):
                phys_cls[int(c)][k].append(float(dense[k][0].cpu().numpy()[sel].mean()))
        if example is None or (clear.mean() < 0.8 and example["clear"].mean() >= 0.8):
            example = dict(T=full, clear=clear, **{f"phi_{g}": phi[g] for g in GROUPS},
                           EF=dense["EF"][0].cpu().numpy(), H=dense["H"][0].cpu().numpy())
        print(f"  tile {i + 1}/{len(ds)}: shares " + ", ".join(f"{g} {tile_rows[-1]['share_' + g]:.2f}" for g in GROUPS)
              + f" | efficiency err {eff_err[-1]:.1e} K")

    strata = [dict(stratum=k, pixels=int(v["_n"]), **{f"share_{g}": s for g, s in shares(v).items()},
                   **{f"mean_abs_{g}_K": v[g] / max(v["_n"], 1) for g in GROUPS}) for k, v in acc.items()]
    np.savez_compressed(out / "example_maps.npz", **example)

    # ---------------------------------------------------------------- synthetic cloud: SAR takes over?
    from scipy.ndimage import gaussian_filter

    def cloud(T, p, seed):
        if p <= 0:
            return np.zeros((T, T), bool)
        if p >= 1:
            return np.ones((T, T), bool)
        g = gaussian_filter(np.random.default_rng(seed).normal(size=(T, T)), T / 10)
        return g < np.quantile(g, p)
    fracs = [float(x) for x in a.stress.split(",")] if a.stress else []
    clear_tiles = [i for i in range(len(ds)) if float(ds.rows[i]["opt_clear_frac"]) > 0.9][: a.stress_tiles]
    sv = []
    for p in fracs:
        agg_all, agg_cm = defaultdict(float), defaultdict(float)
        for i in clear_tiles:
            it = ds[i]
            cm = cloud(ds.T, p, seed=1000 + i)
            b = to_dev(collate([it]))
            cmt = torch.from_numpy(cm).to(a.device)
            b["opt_clear"] = b["opt_clear"] & ~cmt
            b["opt_clear_tilde"] = b["opt_clear_tilde"] & ~cmt
            phi = {g: v[0] for g, v in shapley(coalitions(model, b, GROUPS), GROUPS).items()}
            cmq = at_query_res(cm, f)
            for g in GROUPS:
                agg_all[g] += float(np.abs(phi[g]).mean())
                if cmq.any():
                    agg_cm[g] += float(np.abs(phi[g][cmq]).mean())
        if clear_tiles:
            sa, sc = shares(agg_all), shares(agg_cm) if agg_cm else {g: np.nan for g in GROUPS}
            sv.append(dict(cloud_frac=p, tiles=len(clear_tiles), **{f"share_{g}": sa[g] for g in GROUPS},
                           **{f"share_{g}_under_cloud": sc[g] for g in GROUPS}))
            print(f"  synthetic cloud {p:.2f}: SAR share {sa['sar']:.2f}, optical share {sa['optical']:.2f}")

    # ---------------------------------------------------------------- 3. integrated gradients
    ig_o, ig_s, ig_err, ig_delta = 0, 0, [], []
    for i in range(min(a.ig_tiles, len(ds))):
        b = to_dev(collate([ds[i]]))
        o, s, err, dlt = integrated_gradients(model, b, a.ig_steps)
        ig_o, ig_s = ig_o + np.abs(o), ig_s + np.abs(s)
        ig_err.append(err); ig_delta.append(dlt)
    safe = lambda v, tot: float(v / tot) if np.sum(tot) > 0 else np.nan
    ig_rows = [dict(group="optical", channel=c, share_within_group=safe(v, np.sum(ig_o))) for c, v in zip(S2_BANDS, np.atleast_1d(ig_o))] + \
              [dict(group="sar", channel=c, share_within_group=safe(v, np.sum(ig_s))) for c, v in zip(SAR_CH, np.atleast_1d(ig_s))]
    print(f"  integrated gradients: completeness error {np.mean(np.abs(ig_err)):.2e} K "
          f"(attributed difference {np.mean(np.abs(ig_delta)):.2e} K)")

    # ---------------------------------------------------------------- 4. physics
    phys = {"student" if model.cfg.stage == "student" else "teacher": {k: float(v.detach()) for k, v in model.phys_params().items()}}
    if a.teacher_ckpt:
        tm = load_model(a.teacher_ckpt, stats, a.device)
        phys["teacher"] = {k: float(v.detach()) for k, v in tm.phys_params().items()}
    json.dump(phys, open(out / "phys_params.json", "w"), indent=1)
    pc = [dict(worldcover=WC.get(c, c), tiles=len(v["EF"]), EF=np.mean(v["EF"]), H_Wm2K=np.mean(v["H"]), Q_Wm2=np.mean(v["Q"]))
          for c, v in sorted(phys_cls.items())]

    # ---------------------------------------------------------------- 5. shap cross-check
    shap_note = "shap not installed"
    try:
        import shap
        it = ds[0]
        outs = coalitions(model, to_dev(collate([it])), GROUPS)
        def fz(Z):
            return np.array([outs[frozenset(g for g, z in zip(GROUPS, zr) if z > 0.5)].mean() for zr in Z])
        ex = shap.KernelExplainer(fz, np.zeros((1, len(GROUPS))))
        sv_k = ex.shap_values(np.ones((1, len(GROUPS))), nsamples=2 ** len(GROUPS), silent=True)
        exact = shapley(outs, GROUPS)
        dif = max(abs(float(np.ravel(sv_k)[j]) - float(exact[g].mean())) for j, g in enumerate(GROUPS))
        shap_note = f"shap.KernelExplainer vs exact (tile-mean T): max |Δφ| = {dif:.2e} K"
    except ImportError:
        pass
    print(f"  {shap_note}")

    for name, data in (("shapley_tiles.csv", tile_rows), ("shapley_strata.csv", strata), ("sar_share_vs_cloud.csv", sv),
                       ("ig_channels.csv", ig_rows), ("physics_by_class.csv", pc)):
        if data:
            with open(out / name, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(data[0].keys()))
                w.writeheader(); w.writerows(data)
    json.dump(dict(efficiency_max_err_K=float(np.max(eff_err)), ig_completeness_err_K=float(np.mean(np.abs(ig_err))),
                   shap_check=shap_note, tiles=len(ds)), open(out / "checks.json", "w"), indent=1)

    # ---------------------------------------------------------------- figures
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    except ImportError:
        return
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
    # (a) 100 % stacked group shares per stratum, values labelled
    st = [s for s in strata if s["stratum"] in ("all pixels", "clear-sky pixels", "cloud-covered pixels")] + \
         sorted([s for s in strata if s["stratum"].startswith("WorldCover")], key=lambda s: -s["pixels"])[:5]
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(st) + 1.3))
    for j, s in enumerate(st):
        left = 0.0
        for g in GROUPS:
            v = s[f"share_{g}"] if np.isfinite(s[f"share_{g}"]) else 0
            ax.barh(j, v, left=left, color=GROUP_COLORS[g], edgecolor="white", linewidth=2, height=0.7,
                    label=g if j == 0 else None)
            if v >= 0.06:
                ax.text(left + v / 2, j, f"{v:.0%}", ha="center", va="center", fontsize=8, color="white")
            left += v
        ax.text(1.02, j, " · ".join(f"{g[:4]} {s[f'share_{g}']:.0%}" for g in GROUPS if np.isfinite(s[f"share_{g}"])),
                va="center", fontsize=7.5, color=INK)          # every share labelled, small ones included
    ax.set_yticks(range(len(st))); ax.set_yticklabels([s["stratum"] for s in st]); ax.invert_yaxis()
    ax.set_xlim(0, 1); ax.set_xlabel("share of mean |Shapley value|")
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    ax.legend(ncol=4, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=8)
    fig.tight_layout(); fig.savefig(out / "group_shares.png", dpi=200); plt.close(fig)
    # (b) SAR / optical share vs synthetic cloud fraction
    if sv:
        fig, ax = plt.subplots(figsize=(4.8, 3.2))
        for g in ("optical", "sar"):
            xs, ys = [r["cloud_frac"] for r in sv], [r[f"share_{g}"] for r in sv]
            ax.plot(xs, ys, "-o", lw=2, ms=6, color=GROUP_COLORS[g], mec="white", label=g)
            ax.annotate(g, (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points", color=INK, fontsize=8, va="center")
        ax.set_xlabel("synthetic optical cloud fraction"); ax.set_ylabel("share of mean |φ|")
        ax.set_ylim(0, 1); ax.grid(color=GRID, lw=0.6); ax.legend(frameon=False, fontsize=8)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        fig.tight_layout(); fig.savefig(out / "sar_share_vs_cloud.png", dpi=200); plt.close(fig)
    # (c) example maps
    cmap = LinearSegmentedColormap.from_list("div", DIVERGING)
    fig, axs = plt.subplots(1, 1 + len(GROUPS), figsize=(2.9 * (1 + len(GROUPS)), 3.0), layout="constrained")
    im = axs[0].imshow(example["T"], cmap="magma"); axs[0].set_title("predicted LST [K]", fontsize=9)
    fig.colorbar(im, ax=axs[0], shrink=0.8, pad=0.02)
    for ax_, g in zip(axs[1:], GROUPS):                      # own symmetric scale per group
        lim = float(np.abs(example[f"phi_{g}"]).max()) or 1e-3
        im = ax_.imshow(example[f"phi_{g}"], cmap=cmap, norm=TwoSlopeNorm(0, -lim, lim))
        ax_.set_title(f"φ {g} [K]", fontsize=9)
        fig.colorbar(im, ax=ax_, shrink=0.8, pad=0.02)
    for ax_ in axs:
        ax_.set_xticks([]); ax_.set_yticks([])
    fig.savefig(out / "example_maps.png", dpi=200, bbox_inches="tight"); plt.close(fig)
    # (d) IG channel shares
    fig, axs = plt.subplots(1, 2, figsize=(8, 3.2), gridspec_kw=dict(width_ratios=[10, 4]))
    for ax_, g, chans in ((axs[0], "optical", S2_BANDS), (axs[1], "sar", SAR_CH)):
        vals = [r["share_within_group"] if np.isfinite(r["share_within_group"]) else 0.0 for r in ig_rows if r["group"] == g]
        ax_.barh(range(len(vals)), vals, color=GROUP_COLORS[g], height=0.7)
        for j, v in enumerate(vals):
            ax_.text(v, j, f" {v:.0%}", va="center", fontsize=8, color=INK)
        ax_.set_yticks(range(len(vals))); ax_.set_yticklabels(chans); ax_.invert_yaxis()
        ax_.set_title(f"{g}: |IG| share within group", fontsize=9)
        ax_.set_xlim(0, max(max(vals) * 1.3, 0.05) if vals else 1)
        for s_ in ("top", "right"):
            ax_.spines[s_].set_visible(False)
    fig.tight_layout(); fig.savefig(out / "ig_channels.png", dpi=200); plt.close(fig)
    print(f"explanations -> {out}")


if __name__ == "__main__":
    main()
