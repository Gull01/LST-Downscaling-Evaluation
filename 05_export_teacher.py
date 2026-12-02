"""
PhyCo-LST — Phase 3: export the Stage-1 teacher ensemble as the bridge target for Stage 2.

For every date in data/arrays, runs all teacher checkpoints over the whole AOI (overlapping
windows, Hann-blended) and writes <date>/teacher.npy = float32 (2, h, w) on the 100 m grid:
    [0] μ_T  ensemble mean  [K]
    [1] σ_T  ensemble spread [K]   -> weights L_bridge by 1/(σ_T² + σ_0²)
Also writes <date>/teacher_aux.npz with EF, H, Q maps (interpretation, Phase 4).

Usage: python 05_export_teacher.py [--ckpts "runs/teacher_seed*.pt"] [--batch 4]
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
import torch

import config as C
from phyco_infer import predict_date
from phyco_model import load_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", default=C.CITY, help="study area; read by config.py (also PHYCO_CITY)")
    ap.add_argument("--arrays", default=str(C.ARRAY_DIR), help="one arrays dir, or a comma list (multi-city)")
    ap.add_argument("--stats", default=None, help="stats.json the teachers were trained with (default: first arrays dir)")
    ap.add_argument("--ckpts", default=str(C.ROOT / "runs" / "teacher_seed*.pt"))
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--name", default="teacher", help="output file stem per date (CV folds use teacher_<fold>)")
    ap.add_argument("--no-harmonise", action="store_true", help="teachers trained on raw MODIS (ablation B)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    paths = sorted(glob.glob(a.ckpts))
    if not paths:
        raise SystemExit(f"no checkpoints match {a.ckpts}")
    if len(paths) < C.N_TEACHERS:
        print(f"WARNING: {len(paths)} teacher(s) found, {C.N_TEACHERS} planned — σ_T will be underestimated")
    arrays = [x.strip() for x in a.arrays.split(",") if x.strip()]
    stats_path = a.stats or str(Path(arrays[0]) / "stats.json")
    stats = json.load(open(stats_path))
    models = [load_model(p, stats, a.device) for p in paths]
    assert all(m.cfg.stage == "teacher" for m in models), "these are not teacher checkpoints"
    n = 0
    for arr in arrays:
        dates = sorted(p.name for p in Path(arr).iterdir() if (p / "fine.npy").exists())
        for d in dates:
            res = predict_date(models, arr, d, batch=a.batch, device=a.device, stats_path=stats_path,
                               harmonise=not a.no_harmonise)
            np.save(Path(arr) / d / f"{a.name}.npy", np.stack([res["mu"], res["sigma"]]).astype(np.float32))
            np.savez(Path(arr) / d / f"{a.name}_aux.npz", EF=res["EF"], H=res["H"], Q=res["Q"])
            print(f"  {Path(arr).parent.name} {d}: μ_T {res['mu'].mean():.2f} K, mean σ_T {res['sigma'].mean():.3f} K")
            n += 1
    dates = range(n)
    print(f"teacher targets written for {len(dates)} dates from {len(models)} teachers")


if __name__ == "__main__":
    main()
