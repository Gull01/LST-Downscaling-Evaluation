"""
PhyCo-LST — Phase 3: training (Stage 1 teacher ensemble, Stage 2 student).

Curriculum (fractions of total steps, Phase 1):
  [0, warmup)       contrastive SAR–optical alignment only
  [warmup, ...)     + data losses (MODIS, Landsat; student also L_bridge) + EF prior
  PDE weight        ramps linearly 0 -> 1 over [warmup, warmup + pde_ramp)
  [cons_start, 1]   + cloud-transplant consistency

Typical use
  # Stage 1: five teachers (different seeds), 1 km -> 100 m
  for s in 0 1 2 3 4: python 04_train.py --stage teacher --seed $s
  python 05_export_teacher.py                          # writes <date>/teacher.npy
  # Stage 2: student, 100 m -> 10 m, initialised from teacher 0
  python 04_train.py --stage student --init runs/teacher_seed0.pt

Hold-out tiles stay in training (their Landsat label is hidden by the Dataset): the model
legitimately sees MODIS for those days, exactly as at inference.
For cross-validation (Phase 4) pass --rows-json with the training tile indices of a fold.
"""
import argparse
import csv
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import config as C
import phyco_losses as L
from phyco_data import PhyCoTiles, make_loader
from phyco_model import ModelCfg, PhyCoLST, save_model

BASE_W = dict(modis=1.0, landsat=1.0, bridge=1.0, pde=0.1, con=0.1, cons=0.5, rq=0.1)   # rq 0.01 -> 0.1: EF stayed ~0.55 everywhere in the pilot


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", default=C.CITY, help="study area; read by config.py (also PHYCO_CITY)")
    ap.add_argument("--stage", choices=["teacher", "student"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--arrays", default=str(C.ARRAY_DIR), help="one arrays dir, or a comma list (multi-city)")
    ap.add_argument("--stats", default=None, help="stats.json for normalisation (default: first arrays dir)")
    ap.add_argument("--out", default=str(C.ROOT / "runs"))
    ap.add_argument("--init", default=None, help="student: teacher checkpoint to start from")
    ap.add_argument("--landsat-frac", type=float, default=1.0,
                    help="train with 100 m Landsat supervision on only this share of dates (data-efficiency study)")
    ap.add_argument("--rows-json", default=None, help="JSON list of tiles.csv row indices to train on")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None, help="default 8 teacher / 2 student")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--phys-lr-mult", type=float, default=50.0, help="lr multiplier for the physical scalars")
    ap.add_argument("--head-lr-mult", type=float, default=10.0, help="lr multiplier for the EF / H heads")
    ap.add_argument("--n-colloc", type=int, default=None, help="default 1024 teacher / 2048 student")
    ap.add_argument("--warmup", type=float, default=0.10)
    ap.add_argument("--pde-ramp", type=float, default=0.20)
    ap.add_argument("--cons-start", type=float, default=0.50)
    ap.add_argument("--transplant", type=float, default=0.5)
    ap.add_argument("--augment", action="store_true")
    ap.add_argument("--no-balance", action="store_true")
    ap.add_argument("--backbone", default="prithvi_eo_v2_300")
    ap.add_argument("--finetune", default="lora", choices=["lora", "frozen", "full"])
    ap.add_argument("--cfg", default="{}", help="JSON overrides for ModelCfg (e.g. small test models)")
    ap.add_argument("--amp", action="store_true", help="bf16 autocast for the encoders (CUDA)")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--tag", default=None, help="run name (default <stage>_seed<k>)")
    ap.add_argument("--teacher-name", default="teacher", help="per-date teacher file stem (CV folds)")
    ap.add_argument("--ablate", default="", help="comma list: no_pde,no_sar,no_con,no_cons,no_bridge,"
                    "no_landsat,no_harmonise,laplace  (variant 'direct' = no_bridge,no_landsat without --init;"
                    " 'laplace' = pure-diffusion physics, H = Q = tau = 0)")
    return ap.parse_args()


def to_dev(b, dev):
    return {k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) else v) for k, v in b.items()}


def main():
    a = parse()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = a.tag or f"{a.stage}_seed{a.seed}"
    ab = {x.strip() for x in a.ablate.split(",") if x.strip()}
    if "no_cons" in ab:
        a.transplant = 0.0
    arrays = [x.strip() for x in a.arrays.split(",") if x.strip()]
    stats_path = a.stats or str(Path(arrays[0]) / "stats.json")   # one normalisation for all cities
    stats = json.load(open(stats_path))

    cfg = ModelCfg(stage=a.stage, backbone=a.backbone, finetune=a.finetune, **json.loads(a.cfg))
    model = PhyCoLST(cfg, stats)
    if a.init:
        ck = torch.load(a.init, map_location="cpu", weights_only=False)
        scalars = {"raw_ell", "raw_tau", "raw_fG", "h_a", "h_b"}   # scale-specific physics: re-learned
        state = {k: v for k, v in ck["state"].items() if k not in scalars}
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"init from {a.init}: physics scalars re-initialised (scale-specific); "
              f"{len(unexpected)} unexpected keys")
    model.to(a.device)

    rows = None
    if a.rows_json:
        assert len(arrays) == 1, "--rows-json selects tiles of a single city"
        with open(Path(arrays[0]) / "tiles.csv") as fh:
            all_rows = list(csv.DictReader(fh))
        rows = [all_rows[i] for i in json.load(open(a.rows_json))]
    dsets = [PhyCoTiles(p, rows=rows, transplant_prob=a.transplant, augment=a.augment, seed=a.seed + i,
                        harmonise="no_harmonise" not in ab, teacher_name=a.teacher_name,
                        stats_path=stats_path, pos_offset=1e7 * i,
                        landsat_frac=a.landsat_frac) for i, p in enumerate(arrays)]
    ds = dsets[0] if len(dsets) == 1 else torch.utils.data.ConcatDataset(dsets)
    if len(dsets) > 1:
        print("multi-city training: " + ", ".join(f"{Path(p).parent.name} ({len(d)} tiles)" for p, d in zip(arrays, dsets)))
    if a.stage == "student":
        n_t = sum((Path(d.dir) / dt / f"{a.teacher_name}.npy").exists() for d in dsets for dt in {r["date"] for r in d.rows})
        print(f"teacher targets available for {n_t} dates")
        if n_t == 0 and "no_bridge" not in ab:
            print("WARNING: no teacher.npy found — run 05_export_teacher.py first; L_bridge will be 0")
    bs = a.batch or (8 if a.stage == "teacher" else 2)
    dl = make_loader(ds, batch_size=bs, shuffle=True, num_workers=a.workers, drop_last=len(ds) > bs)
    n_colloc = a.n_colloc or (1024 if a.stage == "teacher" else 2048)

    params = [p for p in model.parameters() if p.requires_grad]
    net, heads, scal = model.param_groups()
    lora = [p for n, p in net if n.startswith("optical.")]
    other = [p for n, p in net if not n.startswith("optical.")]
    groups = [dict(params=other, lr=a.lr), dict(params=lora, lr=a.lr * 0.5),
              dict(params=[p for _, p in heads], lr=a.lr * a.head_lr_mult),
              dict(params=[p for _, p in scal], lr=a.lr * a.phys_lr_mult, weight_decay=0.0)]
    opt = torch.optim.AdamW([g for g in groups if g["params"]], weight_decay=1e-4)
    total = a.max_steps or a.epochs * max(1, len(dl))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, int(0.05 * total))) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    bal = L.GradBalancer(["pde", "landsat", "bridge", "cons"]) if not a.no_balance else None
    dec_params = list(model.decoder.parameters())
    n_trainable = sum(p.numel() for p in params)
    print(f"{tag}: {len(ds)} tiles, batch {bs}, {total} steps, {n_trainable / 1e6:.2f} M trainable params, "
          f"optical dim {model.optical.dim}, device {a.device}")

    log = open(out / f"{tag}_log.csv", "w", newline="")
    wr = None
    step, t0 = 0, time.time()
    f = int(cfg.coarse_res // cfg.fine_res)
    while step < total:
        for batch in dl:
            if step >= total:
                break
            model.train()
            b = to_dev(batch, a.device)
            if "no_sar" in ab:
                b["sar"] = torch.zeros_like(b["sar"])
                b["sar_valid"] = torch.zeros_like(b["sar_valid"])
            p = step / total
            data_on = p >= a.warmup
            ramp = min(1.0, max(0.0, (p - a.warmup) / max(a.pde_ramp, 1e-6)))
            cons_on = p >= a.cons_start and a.transplant > 0

            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.amp and a.device.startswith("cuda")):
                enc = model.encode(b)
            enc = {k: v.float() for k, v in enc.items()}
            losses = {}

            # ---- contrastive alignment (clear optical, valid SAR tokens)
            keep = (enc["cloud_tok"] < 0.1).flatten(1) & (enc["sar_tok"] > 0.9).flatten(1)
            h, w = enc["cloud_tok"].shape[-2:]
            pos = L.token_positions(b["meta"], h, w, cfg.patch, cfg.fine_res, a.device)
            if "no_con" not in ab:
                losses["con"] = L.info_nce(enc["uo"], enc["us"], keep, pos)

            if data_on:
                dense = model.dense(enc)
                T_q = dense["T"]                                                  # [B,n,n]
                emis = b["emis"][:, 0]
                T10 = T_q.repeat_interleave(f, 1).repeat_interleave(f, 2) if a.stage == "teacher" else T_q
                K = b["modis_lst"].shape[1]
                agg, _ = L.modis_aggregate(T10, emis, b["modis_idx"], K)
                losses["modis"] = L.modis_loss(agg, b["modis_lst"], b["modis_q"], b["modis_mask"])
                T100 = T_q if a.stage == "teacher" else L.agg_100(T10, emis, f)
                if "no_landsat" not in ab:
                    losses["landsat"] = L.landsat_loss(T100, b["landsat_lst"], b["landsat_unc"],
                                                       b["landsat_valid"])
                if a.stage == "student" and "no_bridge" not in ab:
                    losses["bridge"] = L.bridge_loss(T100, b["teacher_mu"], b["teacher_sigma"], b["has_teacher"])
                ndvi_q = b["ndvi"][:, 0] if a.stage == "student" else F.avg_pool2d(b["ndvi"], f)[:, 0]
                losses["rq"] = L.ef_prior_loss(dense["EF"], ndvi_q)
                if ramp > 0 and "no_pde" not in ab:
                    losses["pde"], _ = L.pde_loss(model, enc, n_colloc, laplace="laplace" in ab)
                if cons_on:
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.amp and a.device.startswith("cuda")):
                        enc2 = model.encode(b, clear_key="opt_clear_tilde")
                    enc2 = {k: v.float() for k, v in enc2.items()}
                    T2 = model.dense(enc2)["T"]
                    clr = b["opt_clear"] if a.stage == "student" else F.avg_pool2d(b["opt_clear"].float().unsqueeze(1), f)[:, 0] > 0.5
                    losses["cons"] = L.consistency_loss(T2, T_q, clr)

            lam = bal.update(step, losses, dec_params) if (bal and data_on) else {}
            wts = {k: BASE_W[k] * lam.get(k, 1.0) * (ramp if k == "pde" else 1.0) for k in losses}
            if not data_on:
                wts = {"con": 1.0}
                if "con" not in losses:                       # alignment ablated: nothing to do yet
                    step += 1
                    continue
            total_loss = sum(wts[k] * losses[k] for k in losses if k in wts)
            opt.zero_grad(set_to_none=True)
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()

            if step % a.log_every == 0 or step == total - 1:
                pp = {k: float(v.detach()) for k, v in model.phys_params().items()}
                rec = dict(step=step, phase="align" if not data_on else ("full" if cons_on else "data+pde"),
                           total=float(total_loss), **{f"L_{k}": float(v) for k, v in losses.items()},
                           **{f"w_{k}": wts.get(k, 0.0) for k in losses}, **pp,
                           lr=sched.get_last_lr()[0], sec=round(time.time() - t0, 1))
                if wr is None:
                    keys = ["step", "phase", "total"] + [f"L_{k}" for k in BASE_W] + [f"w_{k}" for k in BASE_W] \
                        + list(pp) + ["lr", "sec"]
                    wr = csv.DictWriter(log, fieldnames=keys, extrasaction="ignore")
                    wr.writeheader()
                wr.writerow(rec)
                log.flush()
                print(f"[{tag}] step {step:5d} {rec['phase']:8s} total {rec['total']:.4f} "
                      + " ".join(f"{k}={float(v):.4f}" for k, v in losses.items())
                      + f" | ℓ={pp['ell']:.1f} m τ={pp['tau']:.1f} s f_G={pp['fG']:.2f}")
            step += 1
        # per-epoch snapshot under a different name: a run killed mid-training must not leave a
        # file that 07_run_cv.py --resume would mistake for a finished checkpoint
        save_model(out / f"{tag}.partial.pt", model, extra=dict(step=step, args=vars(a)))
    save_model(out / f"{tag}.pt", model, extra=dict(step=step, args=vars(a)))
    (out / f"{tag}.partial.pt").unlink(missing_ok=True)
    log.close()
    print(f"saved {out / f'{tag}.pt'}")


if __name__ == "__main__":
    main()
