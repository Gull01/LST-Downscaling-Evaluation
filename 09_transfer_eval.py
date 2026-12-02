"""
PhyCo-LST — zero-shot transfer to a city the model has never seen.

The checkpoints trained in a source city (or several) are applied unchanged to a target city:
no fine-tuning, no target Landsat anywhere in the inputs. To keep that strict, the target is
normalised with the SOURCE stats.json and its MODIS is harmonised with the SOURCE
harmonisation.json — the target's own harmonisation is fitted on target Landsat, which is
the evaluation reference here. Baselines get exactly the same coarse inputs.

Scored on every target tile-date against target Landsat (100 m) and ECOSTRESS (70 m), with
MODIS consistency, physics residual, Moran's I and sharpness as in 07_run_cv.py.

Usage:
  python 09_transfer_eval.py --source-arrays data/islamabad/arrays --target-arrays data/lahore/arrays \
      --student runs/student_seed0.pt --teachers "runs/teacher_seed*.pt"
Outputs: results/transfer_<target>/transfer_tiles.csv, transfer_summary.csv, transfer_summary_cloud.csv, transfer_summary.md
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


def _cv():
    spec = importlib.util.spec_from_file_location("run_cv", C.ROOT / "07_run_cv.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", default=C.CITY, help="study area; read by config.py (also PHYCO_CITY)")
    ap.add_argument("--source-arrays", required=True, help="arrays dir of the training city (stats + harmonisation)")
    ap.add_argument("--target-arrays", required=True, help="arrays dir of the unseen city")
    ap.add_argument("--student", required=True)
    ap.add_argument("--teachers", default=None, help="glob of teacher checkpoints (optional)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--limit-tiles", type=int, default=None)
    ap.add_argument("--no-baselines", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    cv = _cv()
    src, tgt = Path(a.source_arrays), Path(a.target_arrays)
    target_name = tgt.parent.name
    out = Path(a.out) if a.out else C.ROOT / "results" / f"transfer_{target_name}"
    out.mkdir(parents=True, exist_ok=True)

    stats_path = src / "stats.json"
    hpath = src / "harmonisation.json"
    harmonise = hpath.exists()
    if not harmonise:
        print("source has no harmonisation.json -> raw MODIS everywhere (the target's own fit is never used)")
    stats = json.load(open(stats_path))
    student = load_model(a.student, stats, a.device)
    teachers = [load_model(p, stats, a.device) for p in sorted(glob.glob(a.teachers))] if a.teachers else []

    with open(tgt / "tiles.csv") as fh:
        rows = list(csv.DictReader(fh))
    if a.limit_tiles and len(rows) > a.limit_tiles:
        rows = [rows[i] for i in sorted(np.random.default_rng(0).choice(len(rows), a.limit_tiles, replace=False))]
    ds = PhyCoTiles(tgt, rows=rows, use_holdout_landsat=True, harmonise=harmonise, stats_path=stats_path,
                    harmonisation_path=hpath if harmonise else None)
    sb = None if a.no_baselines else SceneBaselines(tgt, harmonise=harmonise, harmonisation_path=hpath if harmonise else None)
    eco = cv.EcoCache(tgt)
    by_date = defaultdict(list)
    for i, r in enumerate(ds.rows):
        by_date[r["date"]].append(i)
    print(f"zero-shot: {src.parent.name} -> {target_name}: {len(ds)} tile-dates on {len(by_date)} dates")

    recs = []
    H, W = ds.grid["shape"]
    T = ds.T
    kw = dict(device=a.device, aux=False, stats_path=stats_path, harmonisation_path=hpath if harmonise else None,
              harmonise=harmonise)
    for d, idxs in sorted(by_date.items()):
        wins = [(ds.rows[i]["row"], ds.rows[i]["col"]) for i in idxs]
        P10 = predict_date([student], tgt, d, windows=wins, **kw)["mu"]
        P100 = predict_date(teachers, tgt, d, windows=wins, **kw)["mu"] if teachers else None
        B = {}
        if sb is not None:
            region = np.zeros((H, W), bool)
            for r0, c0 in wins:
                region[r0:r0 + T, c0:c0 + T] = True
            B = sb.run(d, region)
        for i in idxs:
            it = ds[i]
            r0, c0 = it["meta"]["row"], it["meta"]["col"]
            meth = {"phyco_student": P10[r0:r0 + T, c0:c0 + T]}
            if P100 is not None:
                t = P100[r0 // 10:(r0 + T) // 10, c0 // 10:(c0 + T) // 10]
                meth["phyco_teacher"] = np.repeat(np.repeat(t, 10, 0), 10, 1)
            meth.update({k: v[r0:r0 + T, c0:c0 + T] for k, v in B.items()})
            for name, T10 in meth.items():
                rec = cv.score_tile(it, T10, eco.get(d))
                if name == "phyco_student":
                    rec["pde_abs"] = cv.pde_abs(student, it, None, a.device)
                cf = float(ds.rows[i]["opt_clear_frac"])
                rec.update(source=src.parent.name, target=target_name, method=name, date=d, row=r0, col=c0,
                           clear_frac=cf, clear_bin="0-25%" if cf < .25 else "25-50%" if cf < .5 else "50-75%" if cf < .75 else "75-100%")
                recs.append(rec)
        print(f"  {d}: {len(idxs)} tiles")

    cv.write_csv(out / "transfer_tiles.csv", recs)
    summ = cv.summarise(recs, ["source", "target", "method"])
    cv.write_csv(out / "transfer_summary.csv", summ)
    cv.write_csv(out / "transfer_summary_cloud.csv", cv.summarise(recs, ["target", "method", "clear_bin"]))
    f = lambda x: "–" if x is None or not np.isfinite(x) else f"{x:.2f}"
    with open(out / "transfer_summary.md", "w") as fh:
        fh.write(f"Zero-shot transfer {src.parent.name} -> {target_name} (no target labels, source harmonisation)\n\n")
        fh.write("| method | tiles | Landsat RMSE | bias | R² | ECOSTRESS RMSE | MODIS RMSE | Moran's I | grad r | |PDE| |\n")
        fh.write("|---|---|---|---|---|---|---|---|---|---|\n")
        for r in summ:
            fh.write(f"| {r['method']} | {r['tiles']} | {f(r['ls_rmse'])} | {f(r['ls_bias'])} | {f(r['ls_r2'])} | "
                     f"{f(r['eco_rmse'])} | {f(r['modis_rmse'])} | {f(r['ls_moran'])} | {f(r['ls_gradcorr'])} | {f(r['pde_abs'])} |\n")
    print(open(out / "transfer_summary.md").read())


if __name__ == "__main__":
    main()
