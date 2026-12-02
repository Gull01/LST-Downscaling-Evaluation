"""
PhyCo-LST — Wald-protocol test of the first bridge step (Wald et al., 1997).

On Landsat dates of held-out tiles, the day's MODIS is replaced by Landsat itself, radiance-
aggregated to the MODIS footprints ("pseudo-MODIS"). The model then has to recover the 100 m
Landsat field from its own 1 km aggregate. Because input and reference come from one sensor,
this isolates the 1 km -> 100 m inverse problem from MODIS-Landsat differences; baselines get
the same pseudo-MODIS.

Usage:
  python 10_wald_test.py --teachers "runs_cv/islamabad/spatial_k0_full_teacher_s*.pt" \
      --student runs_cv/islamabad/spatial_k0_full_student.pt --rows-json data/islamabad/folds/spatial_k0_test.json
Outputs: results/<city>/wald/wald_tiles.csv, wald_summary.csv, wald_summary.md
"""
import argparse
import csv
import glob
import importlib.util
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

import config as C
from phyco_baselines import SceneBaselines
from phyco_data import PhyCoTiles
from phyco_infer import predict_date
from phyco_model import load_model


def pseudo_modis(arrays, d, local, counts, interior, emis_ch, min_cover=0.9):
    """Landsat (moved to MODIS time) aggregated to MODIS footprints: (lst, q) vectors."""
    dd = Path(arrays) / d
    ls = np.load(dd / "landsat.npy")
    f = C.COARSE_RES // C.FINE_RES
    st = np.repeat(np.repeat(ls[0], f, 0), f, 1).astype(np.float64)
    ok = np.repeat(np.repeat(ls[2], f, 0), f, 1) > 0
    emis = np.load(dd / "fine.npy", mmap_mode="r")[emis_ch].astype(np.float64)
    sel = ok & (local >= 0)
    n = counts.size
    num = np.bincount(local[sel], weights=emis[sel] * (st[sel] / 300.0) ** 4, minlength=n)
    den = np.bincount(local[sel], weights=emis[sel], minlength=n)
    cnt = np.bincount(local[sel], minlength=n)
    good = (cnt >= min_cover * counts) & interior & (den > 0)
    lst = np.zeros(n, np.float32)
    lst[good] = 300.0 * (num[good] / den[good]) ** 0.25
    return lst, good.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", default=C.CITY, help="study area; read by config.py (also PHYCO_CITY)")
    ap.add_argument("--arrays", default=str(C.ARRAY_DIR))
    ap.add_argument("--teachers", required=True, help="glob of teacher checkpoints")
    ap.add_argument("--student", default=None)
    ap.add_argument("--rows-json", required=True, help="held-out tiles (a fold's test set)")
    ap.add_argument("--out", default=str(C.RESULTS_DIR / "wald"))
    ap.add_argument("--no-baselines", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    spec = importlib.util.spec_from_file_location("run_cv", C.ROOT / "07_run_cv.py")
    cv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cv)
    arrays, out = Path(a.arrays), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stats = json.load(open(arrays / "stats.json"))
    teachers = [load_model(p, stats, a.device) for p in sorted(glob.glob(a.teachers))]
    student = load_model(a.student, stats, a.device) if a.student else None
    grid = json.load(open(arrays / "grid.json"))
    local = np.load(arrays / "modis_local.npy")
    counts = np.load(arrays / "modis_counts.npy")
    interior = counts >= 0.9 * np.percentile(counts[counts > 0], 90)
    emis_ch = grid["fine_channels"].index("EMIS")

    with open(arrays / "tiles.csv") as fh:
        all_rows = list(csv.DictReader(fh))
    rows = [all_rows[i] for i in json.load(open(a.rows_json))
            if (arrays / all_rows[i]["date"] / "landsat.npy").exists() and int(all_rows[i]["n_landsat"]) > 50]
    if not rows:
        raise SystemExit("no held-out tiles with Landsat")
    by_date = defaultdict(list)
    for r in rows:
        by_date[r["date"]].append(r)
    sb = None if a.no_baselines else SceneBaselines(arrays)
    recs = []
    T = grid["tile"]
    for d, rs in sorted(by_date.items()):
        lst, q = pseudo_modis(arrays, d, local, counts, interior, emis_ch)
        if q.sum() < 4:
            continue

        def hook(ds, lst=lst, q=q, d=d):
            D = ds._date(d)
            D["lst"], D["q"] = lst, q
            D["tmod"] = ds._coarse_field(D)        # harmonise=False below: pseudo-MODIS is already Landsat-scale
        wins = [(int(r["row"]), int(r["col"])) for r in rs]
        kw = dict(windows=wins, device=a.device, aux=False, harmonise=False, ds_hook=hook)
        P100 = predict_date(teachers, arrays, d, **kw)["mu"]
        P10 = predict_date([student], arrays, d, **kw)["mu"] if student else None
        B = {}
        if sb is not None:
            region = np.zeros(tuple(grid["shape"]), bool)
            for r0, c0 in wins:
                region[r0:r0 + T, c0:c0 + T] = True
            B = sb.run(d, region, coarse_override=(lst, q), methods=("modis_nearest", "tsharp", "rf"))
        ds = PhyCoTiles(arrays, rows=rs, use_holdout_landsat=True, harmonise=False)
        for i in range(len(ds)):
            it = ds[i]
            r0, c0 = it["meta"]["row"], it["meta"]["col"]
            t = P100[r0 // 10:(r0 + T) // 10, c0 // 10:(c0 + T) // 10]
            meth = {"phyco_teacher": np.repeat(np.repeat(t, 10, 0), 10, 1)}
            if P10 is not None:
                meth["phyco_student"] = P10[r0:r0 + T, c0:c0 + T]
            meth.update({k: v[r0:r0 + T, c0:c0 + T] for k, v in B.items()})
            for name, F_ in meth.items():
                rec = cv.score_tile(it, F_, None)
                rec.update(method=name, date=d, row=r0, col=c0)
                recs.append({k: v for k, v in rec.items() if not k.startswith("modis") and not k.startswith("eco")})
        print(f"  {d}: {len(rs)} tiles")
    cv.write_csv(out / "wald_tiles.csv", recs)
    summ = cv.summarise(recs, ["method"])
    cv.write_csv(out / "wald_summary.csv", summ)
    f = lambda x: "–" if x is None or not np.isfinite(x) else f"{x:.2f}"
    with open(out / "wald_summary.md", "w") as fh:
        fh.write("Wald test: recover 100 m Landsat from its own 1 km aggregate (held-out tiles)\n\n")
        fh.write("| method | tiles | RMSE (K) | bias (K) | R² | grad r | std ratio |\n|---|---|---|---|---|---|---|\n")
        for r in summ:
            fh.write(f"| {r['method']} | {r['tiles']} | {f(r['ls_rmse'])} | {f(r['ls_bias'])} | {f(r['ls_r2'])} | "
                     f"{f(r['ls_gradcorr'])} | {f(r['ls_stdratio'])} |\n")
    print(open(out / "wald_summary.md").read())


if __name__ == "__main__":
    main()
