"""
PhyCo-LST — scene-level inference shared by teacher export (Phase 3) and evaluation (Phase 4).

predict_date() slides TILE windows over the whole AOI (stride TILE/2, last window flush with
the edge), runs every model in an ensemble, and blends overlapping windows with a Hann taper.
Returns the ensemble mean and spread on the model's query grid (100 m teacher, 10 m student),
plus the physics maps (EF, H, Q) of the ensemble mean for interpretation.
"""
import csv
import json
from pathlib import Path

import numpy as np
import torch

from phyco_data import PhyCoTiles, collate


def window_origins(n, tile, stride):
    o = list(range(0, n - tile + 1, stride))
    if o[-1] != n - tile:
        o.append(n - tile)
    return o


def _date_dt(array_dir, date):
    p = Path(array_dir) / "tiles.csv"
    if p.exists():
        with open(p) as fh:
            for r in csv.DictReader(fh):
                if r["date"] == date:
                    return dict(s1_dt=r["s1_dt"], s2_dt=r["s2_dt"], s1_pass=r.get("s1_pass", ""))
    return dict(s1_dt=0, s2_dt=0, s1_pass="")


@torch.no_grad()
def predict_date(models, array_dir, date, batch=4, device="cpu", aux=True, windows=None, batch_mod=None,
                 stats_path=None, harmonisation_path=None, harmonise=True, ds_hook=None):
    """windows: optional list of (row, col) tile origins to evaluate (default: cover the AOI).
    batch_mod: optional callable(batch) -> batch applied before the forward pass (masking experiments).
    Returns full-grid arrays (NaN where no window was evaluated)."""
    grid = json.load(open(Path(array_dir) / "grid.json"))
    H, W = grid["shape"]
    T, stride = grid["tile"], grid["tile"] // 2
    cfg = models[0].cfg
    f = int(round(cfg.query_res / grid["fine_res"]))           # 10 (teacher) or 1 (student)
    n = T // f
    dt = _date_dt(array_dir, date)
    if windows is None:
        windows = [(r, c) for r in window_origins(H, T, stride) for c in window_origins(W, T, stride)]
    rows = [dict(date=date, row=r, col=c, holdout=0, **dt) for r, c in windows]
    # harmonise must match training: the day-of MODIS field is a model input
    ds = PhyCoTiles(array_dir, rows=rows, harmonise=harmonise, stats_path=stats_path,
                    harmonisation_path=harmonisation_path)
    if ds_hook is not None:          # e.g. the Wald test swaps MODIS for aggregated Landsat
        ds_hook(ds)

    taper = np.outer(np.hanning(n + 2)[1:-1], np.hanning(n + 2)[1:-1]) + 0.05
    keys = ["mu", "m2"] + (["EF", "H", "Q"] if aux else [])
    acc = {k: np.zeros((H // f, W // f), np.float64) for k in keys}
    wsum = np.zeros((H // f, W // f), np.float64)
    for s in range(0, len(ds), batch):
        items = [ds[i] for i in range(s, min(s + batch, len(ds)))]
        b = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in collate(items).items()}
        if batch_mod is not None:
            b = batch_mod(b)
        outs = []
        for m in models:
            m.eval()
            outs.append(m.dense(m.encode(b)))
        Ts = torch.stack([o["T"] for o in outs]).cpu().numpy()            # [M,B,n,n]
        mean, var = Ts.mean(0), Ts.var(0)
        for k, it in enumerate(items):
            r0, c0 = it["meta"]["row"] // f, it["meta"]["col"] // f
            sl = (slice(r0, r0 + n), slice(c0, c0 + n))
            acc["mu"][sl] += taper * mean[k]
            acc["m2"][sl] += taper * (var[k] + mean[k] ** 2)
            if aux:
                for a in ("EF", "H", "Q"):
                    acc[a][sl] += taper * torch.stack([o[a][k] for o in outs]).mean(0).cpu().numpy()
            wsum[sl] += taper
    with np.errstate(invalid="ignore", divide="ignore"):
        out = {k: np.where(wsum > 0, acc[k] / np.maximum(wsum, 1e-12), np.nan) for k in keys}
    out["sigma"] = np.sqrt(np.maximum(out.pop("m2") - out["mu"] ** 2, 0.0))
    return {k: v.astype(np.float32) for k, v in out.items()}
