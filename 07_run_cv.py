"""
PhyCo-LST — Phase 4, step 2: cross-validated evaluation, ablations, baselines, cloud stress test.

For every CV mode (random / spatial / temporal / spacetime), fold k and model variant:
  train teachers (ensemble) -> export fold-specific teacher targets -> train student
  -> predict the fold's test tiles -> score against references the model never saw:
       Landsat 100 m (all dates of test tiles, incl. hold-out blocks)  : bias, RMSE, ubRMSE, r, R²
       ECOSTRESS 70 m (whole pixels inside test tiles)                 : same
       MODIS (whole footprints)                                        : reconstruction RMSE (consistency)
       physics                                                         : mean |PDE residual| [K]
       spatial structure                                               : Moran's I of residuals,
                                                                         gradient correlation, std ratio
Baselines (MODIS nearest / smoothed, TsHARP, random forest) are scored on the same tiles.

Variants (ablations):
  full          teachers + bridge + physics + contrastive + cloud transplant + harmonised MODIS
  direct        A: 1 km -> 10 m in one step (no Landsat, no teacher)
  no_harmonise  B: bridge without Step-0 harmonisation
  no_bridge     C: Landsat supervision on Landsat days only, no teacher
  no_pde, no_sar, no_con, no_cons   physics / SAR / contrastive / consistency removed
  laplace       pure-diffusion physics (H = Q = τ = 0): shows why the energy-balance terms are needed

Outputs (results/): cv_tiles.csv, cv_summary.csv, cv_summary_cloud.csv, cloud_stress.csv,
cv_summary.md, cv_modes.png, cloud_stress.png
Usage (paper run):  python 07_run_cv.py --modes random,spatial,spacetime --variants full,direct,no_bridge,no_pde,no_sar
"""
import argparse
import csv
import glob
import json
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter

import config as C
import phyco_losses as L
from phyco_baselines import SceneBaselines
from phyco_data import PhyCoTiles, collate
from phyco_eval import (DIVERGING, GRID, GROUP_COLORS, INK, MUTED, SUM_KEYS, from_sums, grad_corr,  # noqa: F401
                        morans_i, radiance_agg, std_ratio, sums)
from phyco_infer import predict_date
from phyco_model import load_model

# name: (train teachers?, ablation flags, init student from teacher?)
VARIANTS = {
    "full": (True, "", True),
    "direct": (False, "no_bridge,no_landsat", False),
    "no_harmonise": (True, "no_harmonise", True),
    "no_bridge": (False, "no_bridge", False),
    "no_pde": (True, "no_pde", True),
    "no_sar": (True, "no_sar", True),
    "no_con": (True, "no_con", True),
    "no_cons": (True, "no_cons", True),
    "laplace": (True, "laplace", True),
}
METHOD_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", default=C.CITY, help="study area; read by config.py (also PHYCO_CITY)")
    ap.add_argument("--arrays", default=str(C.ARRAY_DIR))
    ap.add_argument("--folds", default=str(C.FOLD_DIR))
    ap.add_argument("--runs", default=str(C.ROOT / "runs_cv" / C.CITY))
    ap.add_argument("--out", default=str(C.RESULTS_DIR))
    ap.add_argument("--modes", default="random,spatial,temporal,spacetime")
    ap.add_argument("--fold-ids", default=None, help="comma list, default all")
    ap.add_argument("--variants", default="full,direct,no_bridge,no_pde,no_sar")
    ap.add_argument("--n-teachers", type=int, default=C.N_TEACHERS)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--max-steps-teacher", type=int, default=None)
    ap.add_argument("--max-steps-student", type=int, default=None)
    ap.add_argument("--batch-teacher", type=int, default=8)
    ap.add_argument("--batch-student", type=int, default=2)
    ap.add_argument("--backbone", default="prithvi_eo_v2_300")
    ap.add_argument("--finetune", default="lora")
    ap.add_argument("--cfg", default="{}")
    ap.add_argument("--n-colloc", type=int, default=None)
    ap.add_argument("--stress", default="0,0.25,0.5,0.75,1.0", help="synthetic cloud fractions ('' = off)")
    ap.add_argument("--stress-tiles", type=int, default=20)
    ap.add_argument("--no-baselines", action="store_true")
    ap.add_argument("--limit-tiles", type=int, default=None, help="subsample test tiles (quick runs)")
    ap.add_argument("--resume", action="store_true", help="reuse existing checkpoints")
    ap.add_argument("--landsat-frac", type=float, default=1.0,
                    help="data-efficiency study: share of dates whose 100 m Landsat the models may train on")
    ap.add_argument("--no-landsat-baseline", action="store_true", help="skip the Landsat-supervised RF baseline")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return ap.parse_args()


# ------------------------------------------------------------------ training orchestration
def sh(args):
    t0 = time.time()
    r = subprocess.run([sys.executable] + args, cwd=C.ROOT, capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-2000:], r.stderr[-4000:])
        raise SystemExit(f"failed: {' '.join(args[:3])}")
    return time.time() - t0


def train_variant(a, mode, k, v):
    use_t, ablate, init = VARIANTS[v]
    run, runs = f"{mode}_k{k}_{v}", Path(a.runs)
    rows_json = str(Path(a.folds) / f"{mode}_k{k}_train.json")
    common = ["--arrays", a.arrays, "--out", str(runs), "--rows-json", rows_json, "--backbone", a.backbone,
              "--finetune", a.finetune, "--cfg", a.cfg, "--device", a.device, "--epochs", str(a.epochs),
              "--landsat-frac", str(a.landsat_frac)]
    if a.n_colloc:
        common += ["--n-colloc", str(a.n_colloc)]
    t_ablate = ",".join(x for x in ablate.split(",") if x in ("no_harmonise", "no_pde", "no_sar", "no_con", "no_cons", "laplace"))
    if use_t:
        for s in range(a.n_teachers):
            ck = runs / f"{run}_teacher_s{s}.pt"
            if not (a.resume and ck.exists()):
                extra = ["--max-steps", str(a.max_steps_teacher)] if a.max_steps_teacher else []
                dt = sh(["04_train.py", "--stage", "teacher", "--seed", str(s), "--tag", f"{run}_teacher_s{s}",
                         "--batch", str(a.batch_teacher), "--ablate", t_ablate] + common + extra)
                print(f"    trained {ck.name} ({dt:.0f} s)")
        sh(["05_export_teacher.py", "--arrays", a.arrays, "--ckpts", str(runs / f"{run}_teacher_s*.pt"),
            "--name", f"teacher_{run}", "--device", a.device] + (["--no-harmonise"] if v == "no_harmonise" else []))
    ck = runs / f"{run}_student.pt"
    if not (a.resume and ck.exists()):
        extra = ["--max-steps", str(a.max_steps_student)] if a.max_steps_student else []
        if init:
            extra += ["--init", str(runs / f"{run}_teacher_s0.pt")]
        dt = sh(["04_train.py", "--stage", "student", "--tag", f"{run}_student", "--teacher-name", f"teacher_{run}",
                 "--batch", str(a.batch_student), "--ablate", ablate] + common + extra)
        print(f"    trained {ck.name} ({dt:.0f} s)")
    return run


# ------------------------------------------------------------------ scoring helpers
def agg100_np(T10, emis, f=10):
    H, W = T10.shape
    r = (emis * (T10 / 300.0) ** 4).reshape(H // f, f, W // f, f).mean((1, 3))
    e = emis.reshape(H // f, f, W // f, f).mean((1, 3))
    return 300.0 * (r / e) ** 0.25


class EcoCache:
    def __init__(self, arrays):
        self.dir, self.c = Path(arrays), {}

    def get(self, d):
        if d not in self.c:
            p = self.dir / d / "eco.npz"
            self.c[d] = (np.load(self.dir / d / "eco_local.npy", mmap_mode="r"), dict(np.load(p))) if p.exists() else None
        return self.c[d]


def score_tile(item, T10, eco):
    emis = item["emis"][0].numpy().astype(np.float64)
    T10 = T10.astype(np.float64)
    rec = {}
    # Landsat (100 m)
    P = agg100_np(T10, emis)
    lv = item["landsat_valid"].numpy() & np.isfinite(P)
    ls = item["landsat_lst"].numpy()
    s = sums(P[lv], ls[lv])
    rec.update({f"ls_{k}": v for k, v in s.items()})
    rec["ls_moran"] = morans_i(np.where(lv, P - ls, np.nan), lv) if lv.sum() > 20 else np.nan
    rec["ls_gradcorr"] = grad_corr(P, ls, lv) if lv.sum() > 20 else np.nan
    rec["ls_stdratio"] = std_ratio(P, ls, lv) if lv.sum() > 20 else np.nan
    # MODIS consistency (whole footprints)
    K = int(item["modis_mask"].sum())
    if K:
        agg, _ = radiance_agg(T10, emis, item["modis_idx"].numpy(), K)
        rec["modis_rmse"] = float(np.sqrt(np.nanmean((agg - item["modis_lst"][:K].numpy()) ** 2)))
    # ECOSTRESS (70 m, whole pixels only)
    if eco is not None:
        loc_full, e = eco
        r0, c0, T = item["meta"]["row"], item["meta"]["col"], T10.shape[0]
        loc = np.asarray(loc_full[r0:r0 + T, c0:c0 + T]).astype(np.int64)
        agg, cnt = radiance_agg(T10, emis, loc, len(e["lst_tm"]))
        nominal = (70.0 / 10.0) ** 2
        full = (cnt >= 0.95 * e["counts"]) & (e["counts"] >= 0.8 * nominal) & e["valid"] & (cnt > 0)
        s = sums(agg[full], e["lst_tm"][full])
        rec.update({f"eco_{k}": v for k, v in s.items()})
    return rec


def pde_abs(model, item, mod, device, n=512):
    b = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in collate([item]).items()}
    if mod:
        b = mod(b)
    with torch.no_grad():
        enc = model.encode(b)
    cfg = model.cfg
    with torch.enable_grad():
        x = L.collocation(1, n, cfg.extent, 2 * cfg.query_res, device)
        r, _, _ = L.pde_residual(lambda z: model.query(enc, z), x, model.phys_params(), cfg.H_ref, cfg.delta_T)
    return float(r.abs().mean().detach()) * cfg.delta_T


def zero_sar(b):
    b["sar"] = torch.zeros_like(b["sar"])
    b["sar_valid"] = torch.zeros_like(b["sar_valid"])
    return b


def synthetic_cloud(T, frac, seed):
    """Spatially coherent cloud mask covering `frac` of a T x T tile (thresholded Gaussian field)."""
    if frac <= 0:
        return np.zeros((T, T), bool)
    if frac >= 1:
        return np.ones((T, T), bool)
    f = gaussian_filter(np.random.default_rng(seed).normal(size=(T, T)), T / 10)
    return f < np.quantile(f, frac)


# ------------------------------------------------------------------ summaries
def summarise(recs, keys):
    groups = defaultdict(list)
    for r in recs:
        groups[tuple(r[k] for k in keys)].append(r)
    out = []
    for g, rs in sorted(groups.items()):
        row = dict(zip(keys, g), tiles=len(rs))
        for pre in ("ls", "eco"):
            s = {k: sum(float(r.get(f"{pre}_{k}", 0) or 0) for r in rs) for k in SUM_KEYS}
            m = from_sums(s)
            row.update({f"{pre}_{k}": m[k] for k in ("n", "bias", "rmse", "ubrmse", "r", "r2")})
        for k in ("ls_moran", "ls_gradcorr", "ls_stdratio", "modis_rmse", "pde_abs"):
            v = [float(r[k]) for r in rs if r.get(k) not in (None, "") and np.isfinite(float(r[k]))]
            row[k] = float(np.mean(v)) if v else np.nan
        out.append(row)
    return out


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def plots(out, summary, stress):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
    methods = sorted({r["method"] for r in summary})
    modes = [m for m in ("random", "spatial", "temporal", "spacetime") if any(r["mode"] == m for r in summary)]
    if modes and methods:
        fig, ax = plt.subplots(figsize=(6.4, 0.45 * len(methods) + 1.4))
        for j, mo in enumerate(modes):
            ys, xs = [], []
            for i, me in enumerate(methods):
                r = [x for x in summary if x["mode"] == mo and x["method"] == me]
                if r and np.isfinite(r[0]["ls_rmse"]):
                    ys.append(i + (j - (len(modes) - 1) / 2) * 0.15); xs.append(r[0]["ls_rmse"])
            ax.plot(xs, ys, "o", ms=8, color=METHOD_COLORS[j], mec="white", mew=1.5, label=mo, ls="none")
        ax.set_yticks(range(len(methods))); ax.set_yticklabels(methods)
        ax.set_xlabel("RMSE vs held-out Landsat, 100 m [K]")
        ax.grid(axis="x", color=GRID, lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.legend(title="CV design", frameon=False, loc="lower right", fontsize=8)
        fig.tight_layout(); fig.savefig(out / "cv_modes.png", dpi=200); plt.close(fig)
    if stress:
        fig, ax = plt.subplots(figsize=(5.2, 3.4))
        names = sorted({r["method"] for r in stress})
        for j, me in enumerate(names):
            pts = sorted((r["cloud_frac"], r["rmse"]) for r in stress if r["method"] == me and np.isfinite(r["rmse"]))
            if pts:
                xs, ys = zip(*pts)
                ax.plot(xs, ys, "-o", lw=2, ms=6, color=METHOD_COLORS[j % 8], mec="white", label=me)
                ax.annotate(me, (xs[-1], ys[-1]), xytext=(5, 0), textcoords="offset points", fontsize=8, color=INK, va="center")
        ax.set_xlabel("synthetic optical cloud fraction"); ax.set_ylabel("RMSE vs Landsat [K]")
        ax.grid(color=GRID, lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout(); fig.savefig(out / "cloud_stress.png", dpi=200); plt.close(fig)


# ------------------------------------------------------------------ main
def main():
    a = parse()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    Path(a.runs).mkdir(parents=True, exist_ok=True)
    with open(Path(a.arrays) / "tiles.csv") as fh:
        all_rows = list(csv.DictReader(fh))
    stats = json.load(open(Path(a.arrays) / "stats.json"))
    variants = [v.strip() for v in a.variants.split(",") if v.strip()]
    for v in variants:
        assert v in VARIANTS, f"unknown variant {v}"
    n_folds = json.load(open(Path(a.folds) / "folds.json"))["n_folds"]
    fold_ids = [int(x) for x in a.fold_ids.split(",")] if a.fold_ids else list(range(n_folds))
    eco = EcoCache(a.arrays)
    sb = None if a.no_baselines else SceneBaselines(a.arrays)
    recs, stress = [], []
    rng = np.random.default_rng(0)

    for mode in [m.strip() for m in a.modes.split(",") if m.strip()]:
        for k in fold_ids:
            test_idx = json.load(open(Path(a.folds) / f"{mode}_k{k}_test.json"))
            if a.limit_tiles and len(test_idx) > a.limit_tiles:
                test_idx = sorted(rng.choice(test_idx, a.limit_tiles, replace=False).tolist())
            if not test_idx:
                continue
            test_rows = [all_rows[i] for i in test_idx]
            by_date = defaultdict(list)
            for i, r in enumerate(test_rows):
                by_date[r["date"]].append(i)
            print(f"[{mode} k{k}] {len(test_rows)} test tile-dates on {len(by_date)} dates")

            # ---- baselines (independent of the variant)
            if sb is not None:
                ds_b = PhyCoTiles(a.arrays, rows=test_rows, use_holdout_landsat=True)
                H, W = ds_b.grid["shape"]
                methods = ("modis_nearest", "modis_smooth", "tsharp", "rf")
                if not a.no_landsat_baseline:
                    tr_idx = json.load(open(Path(a.folds) / f"{mode}_k{k}_train.json"))
                    n_fit = sb.fit_landsat_rf([all_rows[i] for i in tr_idx], ds_b.T, holdout=C.is_holdout)
                    print(f"    rf_landsat fitted on {n_fit} training 100 m cells")
                    methods += ("rf_landsat",) if n_fit else ()
                for d, idxs in by_date.items():
                    region = np.zeros((H, W), bool)
                    for i in idxs:
                        region[ds_b.rows[i]["row"]:ds_b.rows[i]["row"] + ds_b.T, ds_b.rows[i]["col"]:ds_b.rows[i]["col"] + ds_b.T] = True
                    B = sb.run(d, region, methods=methods)
                    for i in idxs:
                        it = ds_b[i]
                        r0, c0 = it["meta"]["row"], it["meta"]["col"]
                        for name, F_ in B.items():
                            rec = score_tile(it, F_[r0:r0 + ds_b.T, c0:c0 + ds_b.T], eco.get(d))
                            rec.update(mode=mode, fold=k, variant="baseline", method=name, date=d, row=r0, col=c0,
                                       clear_frac=float(test_rows[i]["opt_clear_frac"]))
                            recs.append(rec)

            # ---- model variants
            for v in variants:
                run = train_variant(a, mode, k, v)
                student = load_model(Path(a.runs) / f"{run}_student.pt", stats, a.device)
                tps = sorted(glob.glob(str(Path(a.runs) / f"{run}_teacher_s*.pt")))
                teachers = [load_model(p, stats, a.device) for p in tps]
                mod = zero_sar if v == "no_sar" else None
                ds = PhyCoTiles(a.arrays, rows=test_rows, use_holdout_landsat=True, harmonise=v != "no_harmonise")
                for d, idxs in by_date.items():
                    wins = [(ds.rows[i]["row"], ds.rows[i]["col"]) for i in idxs]
                    hz = v != "no_harmonise"
                    P10 = predict_date([student], a.arrays, d, windows=wins, batch_mod=mod, device=a.device, aux=False,
                                       harmonise=hz)["mu"]
                    P100 = predict_date(teachers, a.arrays, d, windows=wins, batch_mod=mod, device=a.device,
                                        aux=False, harmonise=hz)["mu"] if teachers else None
                    for i in idxs:
                        it = ds[i]
                        r0, c0, T = it["meta"]["row"], it["meta"]["col"], ds.T
                        meth = {"phyco_student": P10[r0:r0 + T, c0:c0 + T]}
                        if P100 is not None:
                            t = P100[r0 // 10:(r0 + T) // 10, c0 // 10:(c0 + T) // 10]
                            meth["phyco_teacher"] = np.repeat(np.repeat(t, 10, 0), 10, 1)
                        for name, T10 in meth.items():
                            rec = score_tile(it, T10, eco.get(d))
                            if name == "phyco_student":
                                rec["pde_abs"] = pde_abs(student, it, mod, a.device)
                            rec.update(mode=mode, fold=k, variant=v, method=f"{name}:{v}", date=d, row=r0, col=c0,
                                       clear_frac=float(test_rows[i]["opt_clear_frac"]))
                            recs.append(rec)

                # ---- cloud stress test (spatial / spacetime folds, clear test tiles with Landsat)
                if a.stress and mode in ("spatial", "spacetime") and v in ("full", "no_sar"):
                    fracs = [float(x) for x in a.stress.split(",")]
                    cand = [i for i, r in enumerate(test_rows) if float(r["opt_clear_frac"]) > 0.9 and int(r["n_landsat"]) > 50]
                    for i in cand[: a.stress_tiles]:
                        it0 = ds[i]
                        d, r0, c0, T = test_rows[i]["date"], it0["meta"]["row"], it0["meta"]["col"], ds.T
                        base = None
                        for p in fracs:
                            cm = synthetic_cloud(T, p, seed=int(d.replace("-", "")) + 7919 * r0 + 104729 * c0)
                            cmt = torch.from_numpy(cm)

                            def mod_c(b, cmt=cmt):
                                b = zero_sar(b) if v == "no_sar" else b
                                b["opt_clear"] = b["opt_clear"] & ~cmt.to(b["opt_clear"].device)
                                b["opt_clear_tilde"] = b["opt_clear_tilde"] & ~cmt.to(b["opt_clear"].device)
                                return b
                            T10 = predict_date([student], a.arrays, d, windows=[(r0, c0)], batch_mod=mod_c,
                                               device=a.device, aux=False)["mu"][r0:r0 + T, c0:c0 + T]
                            base = T10 if p == 0 else base
                            sc = score_tile(it0, T10, None)
                            m = from_sums({kk: sc[f"ls_{kk}"] for kk in SUM_KEYS})
                            shift = float(np.abs(T10 - base)[cm].mean()) if (base is not None and cm.any()) else 0.0
                            stress.append(dict(mode=mode, fold=k, method=f"phyco_student:{v}", date=d, row=r0, col=c0,
                                               cloud_frac=p, rmse=m["rmse"], bias=m["bias"], shift_under_cloud=shift))
                            if sb is not None and v == "full":
                                full_cm = np.zeros(tuple(ds.grid["shape"]), bool)
                                full_cm[r0:r0 + T, c0:c0 + T] = cm
                                reg = np.zeros_like(full_cm); reg[r0:r0 + T, c0:c0 + T] = True
                                for name, F_ in sb.run(d, reg, extra_cloud=full_cm, methods=("tsharp", "rf", "rf_landsat")).items():
                                    scb = score_tile(it0, F_[r0:r0 + T, c0:c0 + T], None)
                                    mb = from_sums({kk: scb[f"ls_{kk}"] for kk in SUM_KEYS})
                                    stress.append(dict(mode=mode, fold=k, method=name, date=d, row=r0, col=c0,
                                                       cloud_frac=p, rmse=mb["rmse"], bias=mb["bias"]))
            write_csv(out / "cv_tiles.csv", recs)            # checkpoint results after every fold

    summary = summarise(recs, ["mode", "variant", "method"])
    for r in recs:
        cf = r["clear_frac"]
        r["clear_bin"] = "0-25%" if cf < .25 else "25-50%" if cf < .5 else "50-75%" if cf < .75 else "75-100%"
    write_csv(out / "cv_summary.csv", summary)
    write_csv(out / "cv_summary_cloud.csv", summarise(recs, ["mode", "method", "clear_bin"]))
    st_sum = []
    for key in sorted({(r["method"], r["cloud_frac"]) for r in stress}):
        rs = [r for r in stress if (r["method"], r["cloud_frac"]) == key and np.isfinite(r["rmse"])]
        if rs:
            st_sum.append(dict(method=key[0], cloud_frac=key[1], tiles=len(rs), rmse=float(np.mean([r["rmse"] for r in rs])),
                               shift_under_cloud=float(np.mean([r.get("shift_under_cloud", np.nan) for r in rs]))))
    write_csv(out / "cloud_stress.csv", st_sum)
    with open(out / "cv_summary.md", "w") as fh:
        fh.write("| CV | method | tiles | Landsat RMSE | bias | R² | ECOSTRESS RMSE | MODIS RMSE | Moran's I | grad r | |PDE| |\n")
        fh.write("|---|---|---|---|---|---|---|---|---|---|---|\n")
        f = lambda x: "–" if x is None or not np.isfinite(x) else f"{x:.2f}"
        for r in summary:
            fh.write(f"| {r['mode']} | {r['method']} | {r['tiles']} | {f(r['ls_rmse'])} | {f(r['ls_bias'])} | {f(r['ls_r2'])} | "
                     f"{f(r['eco_rmse'])} | {f(r['modis_rmse'])} | {f(r['ls_moran'])} | {f(r['ls_gradcorr'])} | {f(r['pde_abs'])} |\n")
    plots(out, summary, st_sum)
    print(open(out / "cv_summary.md").read())
    print(f"results -> {out}")


if __name__ == "__main__":
    main()
