"""
Phase 3 tests (CPU, tiny model, synthetic arrays from the Phase 2 test).

  1. C∞ interpolation: point queries == dense evaluation at pixel centres
  2. autograd ∇T and ∇²T == finite differences (and bilinear interpolation has ∇² = 0)
  3. PDE residual vanishes for an analytic solution; each term enters with the right sign
  4. radiance-consistent aggregation operators (MODIS footprints, 100 m cells)
  5. InfoNCE excludes same-ground tokens from the negatives
  6. LoRA: zero change at initialisation, only adapters trainable
  7. full model: dense output == point queries (teacher and student)
  8. end-to-end: 2 teachers -> teacher export -> student, losses finite, MODIS loss decreases

Run from the project folder:   python tests/test_phase3_synthetic.py
"""
import csv
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
import phyco_losses as L  # noqa: E402
from phyco_model import (ModelCfg, PhyCoLST, SimpleViT, apply_lora, interp_dense,  # noqa: E402
                         interp_points)

torch.manual_seed(0)
TINY = dict(simple_dim=64, simple_depth=1, d_sar=64, sar_depth=1, d_fuse=64, fuse_layers=1, heads=4,
            d_ctx=32, d_det=16, d_hidden=32, dec_layers=3, d_proj=32, n_fourier=2)


def check_interp():
    E = 4000.0
    fmap = torch.randn(2, 3, 25, 25)
    dense = interp_dense(fmap, 400, 10.0, 160.0, E)
    idx = torch.arange(400, dtype=torch.float32)
    east = (idx + 0.5) * 10 - E / 2
    xx = torch.stack(torch.meshgrid(-east, east, indexing="ij")[::-1], -1).reshape(1, -1, 2).expand(2, -1, -1)
    pts = interp_points(fmap, xx, 160.0, E).transpose(1, 2).reshape(2, 3, 400, 400)
    err = (dense - pts).abs().max().item()
    print(f"[1] point vs dense interpolation max diff {err:.1e}")
    assert err < 1e-5


def check_derivatives():
    E, s = 4000.0, 100.0
    fmap = torch.randn(1, 1, 40, 40, dtype=torch.float64)
    x = (torch.rand(1, 64, 2, dtype=torch.float64) - 0.5) * (E - 600)
    x.requires_grad_(True)
    f = lambda z: interp_points(fmap, z, s, E)[..., 0]
    T = f(x)
    g = torch.autograd.grad(T.sum(), x, create_graph=True)[0]
    lap = sum(torch.autograd.grad(g[..., i].sum(), x, create_graph=True)[0][..., i] for i in range(2))
    h = 0.5
    with torch.no_grad():
        e = torch.zeros_like(x)
        fd_g, fd_lap = [], 0
        for i in range(2):
            e.zero_(); e[..., i] = h
            fp, fm, f0 = f(x + e), f(x - e), f(x)
            fd_g.append((fp - fm) / (2 * h))
            fd_lap = fd_lap + (fp - 2 * f0 + fm) / h ** 2
        fd_g = torch.stack(fd_g, -1)
    eg = ((g - fd_g).abs().max() / fd_g.abs().max()).item()
    el = ((lap - fd_lap).abs().max() / fd_lap.abs().max()).item()
    # bilinear (grid_sample) for comparison: piecewise linear -> Laplacian is 0 almost everywhere
    gs = lambda z: F.grid_sample(fmap, torch.stack([z[..., 0] / (E / 2), -z[..., 1] / (E / 2)], -1)[:, None],
                                 mode="bilinear", align_corners=False)[:, 0, 0]
    with torch.no_grad():
        bl = sum((gs(x + d) - 2 * gs(x) + gs(x - d)) / h ** 2
                 for d in (torch.tensor([h, 0.0], dtype=torch.float64), torch.tensor([0.0, h], dtype=torch.float64)))
    print(f"[2] autograd vs finite differences: rel. err ∇T {eg:.1e}, ∇²T {el:.1e}; "
          f"median |∇²T| smooth {fd_lap.abs().median():.2e} vs bilinear {bl.abs().median():.1e} K/m² "
          f"(bilinear: zero inside cells, spikes on cell edges)")
    assert eg < 1e-4 and el < 1e-3 and bl.abs().median() < 1e-6 * fd_lap.abs().median()


def check_pde():
    A, kx, ky, Ta, Hv, u, v, ell, tau, H_ref = 3.0, 2 * np.pi / 400, 2 * np.pi / 700, 300.0, 25.0, 2.0, -1.0, 30.0, 60.0, 30.0
    pp = dict(ell=torch.tensor(ell), tau=torch.tensor(tau))

    def q(sign_adv=1.0):
        def fn(x):
            X, Y = x[..., 0], x[..., 1]
            T = Ta + A * torch.sin(kx * X) * torch.cos(ky * Y)
            Tx = A * kx * torch.cos(kx * X) * torch.cos(ky * Y)
            Ty = -A * ky * torch.sin(kx * X) * torch.sin(ky * Y)
            lap = -(kx ** 2 + ky ** 2) * (T - Ta)
            Q = H_ref * (-(ell ** 2) * lap + sign_adv * tau * (u * Tx + v * Ty) + (Hv / H_ref) * (T - Ta))
            one = torch.ones_like(T)
            return dict(T=T, H=Hv * one, Q=Q.detach(), Ta=Ta * one, u=u * one, v=v * one)
        return fn
    x = ((torch.rand(2, 128, 2) - 0.5) * 3000).requires_grad_(True)
    r, _, _ = L.pde_residual(q(), x, pp, H_ref, 10.0)
    r_bad, _, _ = L.pde_residual(q(-1.0), x, pp, H_ref, 10.0)
    print(f"[3] PDE residual on analytic solution {r.abs().max():.1e}; with flipped advection {r_bad.abs().mean():.2e}")
    assert r.abs().max() < 1e-4 and r_bad.abs().mean() > 1e-2


def check_aggregation():
    T = torch.full((1, 20, 20), 300.0)
    T[:, :, 10:] = 310.0
    e = torch.full((1, 20, 20), 0.97)
    e[:, :, 10:] = 0.95
    idx = torch.full((1, 20, 20), -1, dtype=torch.long)
    idx[:, 5:15, 5:15] = 0
    agg, n = L.modis_aggregate(T, e, idx, 2)
    m = idx[0] == 0
    ref = ((e[0][m] * T[0][m] ** 4).sum() / e[0][m].sum()) ** 0.25
    a100 = L.agg_100(T, e, 10)
    ref100 = ((0.97 * 300 ** 4 + 0.95 * 310 ** 4) / (0.97 + 0.95)) ** 0.25
    print(f"[4] MODIS aggregate {agg[0, 0]:.4f} K (ref {ref:.4f}), empty target count {int(n[0, 1])}; "
          f"A_100 constant cells exact, mixed n/a, plain mean would be 305.0 vs radiance {ref100:.3f}")
    assert abs(agg[0, 0] - ref) < 1e-3 and n[0, 1] == 0 and torch.allclose(a100[0, :, 0], torch.tensor(300.0))


def check_infonce():
    u = F.normalize(torch.randn(2, 4, 8), dim=-1)
    pos = torch.tensor([[[0, 0], [1000, 0], [2000, 0], [3000, 0]]] * 2, dtype=torch.float32)  # 2 dates, same ground
    keep = torch.ones(2, 4, dtype=torch.bool)
    l_ex = L.info_nce(u, u, keep, pos, exclude_m=500)
    l_no = L.info_nce(u, u, keep, pos, exclude_m=0)
    print(f"[5] InfoNCE identical pairs: with same-ground exclusion {l_ex:.3f}, without {l_no:.3f}")
    assert l_ex < l_no


def check_lora():
    net = SimpleViT(10, 64, 2, 4, 16)
    x = torch.randn(1, 10, 64, 64)
    y0 = net(x)
    for p in net.parameters():
        p.requires_grad_(False)
    n = apply_lora(net, 4)
    y1 = net(x)
    tr = [n_ for n_, p in net.named_parameters() if p.requires_grad]
    print(f"[6] LoRA wrapped {n} projections; output change at init {(y1 - y0).abs().max():.1e}; trainable {len(tr)} tensors")
    assert (y1 - y0).abs().max() < 1e-6 and all(t.endswith((".A", ".B")) for t in tr)


def check_model(arrays):
    from phyco_data import PhyCoTiles, collate
    stats = json.load(open(arrays / "stats.json"))
    ds = PhyCoTiles(arrays)
    b = collate([ds[0]])
    for stage, n in (("teacher", 40), ("student", 400)):
        m = PhyCoLST(ModelCfg(stage=stage, backbone="simple", **TINY), stats).eval()
        with torch.no_grad():
            enc = m.encode(b)
            d = m.dense(enc)
            idx = torch.tensor([3, n // 2, n - 4])
            ii, jj = torch.meshgrid(idx, idx, indexing="ij")
            res = m.cfg.query_res
            x = torch.stack([(jj.flatten() + 0.5) * res - 2000, 2000 - (ii.flatten() + 0.5) * res], -1)[None].float()
            pt = m.query(enc, x)["T"].reshape(3, 3)
        err = (pt - d["T"][0][ii, jj]).abs().max().item()
        print(f"[7] {stage}: dense T {tuple(d['T'].shape)}, dense vs point max diff {err:.1e} K, "
              f"T range {d['T'].min():.1f}–{d['T'].max():.1f} K, H {d['H'].mean():.1f} W/m²K, EF {d['EF'].mean():.2f}")
        assert d["T"].shape[-1] == n and err < 1e-3


def run(args, cwd):
    r = subprocess.run([sys.executable] + args, cwd=cwd, capture_output=True, text=True,
                       env={**os.environ, "PYTHONUNBUFFERED": "1"})
    if r.returncode:
        print(r.stdout[-3000:], r.stderr[-3000:])
        raise SystemExit(f"failed: {' '.join(args)}")
    return r.stdout


def check_training(arrays, runs):
    common = ["--arrays", str(arrays), "--out", str(runs), "--backbone", "simple", "--finetune", "full",
              "--cfg", json.dumps(TINY), "--n-colloc", "256", "--log-every", "1", "--device", "cpu"]
    for seed in (0, 1):
        run(["04_train.py", "--stage", "teacher", "--seed", str(seed), "--max-steps", "40", "--batch", "2"] + common, ROOT)
    with open(runs / "teacher_seed0_log.csv") as fh:
        log = [r for r in csv.DictReader(fh) if r["phase"] != "align"]
    m = [float(r["L_modis"]) for r in log]
    pde = [float(r["L_pde"]) for r in log if r["L_pde"]]
    print(f"[8a] teacher: L_MODIS {np.mean(m[:5]):.3f} -> {np.mean(m[-5:]):.3f}; "
          f"L_PDE {pde[0]:.3f} -> {pde[-1]:.3f}; phases {sorted({r['phase'] for r in log})}")
    assert np.mean(m[-5:]) < np.mean(m[:5]) and all(np.isfinite(m)) and all(np.isfinite(pde))

    out = run(["05_export_teacher.py", "--arrays", str(arrays), "--ckpts", str(runs / "teacher_seed*.pt"),
               "--device", "cpu"], ROOT)
    t = np.load(next(arrays.glob("*/teacher.npy")))
    print(f"[8b] teacher export: {out.strip().splitlines()[-1]}; teacher.npy {t.shape}, σ_T mean {t[1].mean():.3f} K")
    assert t.shape == (2, 80, 80) and np.isfinite(t).all() and t[1].mean() > 0

    run(["04_train.py", "--stage", "student", "--init", str(runs / "teacher_seed0.pt"), "--max-steps", "6",
         "--batch", "1", "--warmup", "0.0", "--cons-start", "0.5"] + common, ROOT)
    with open(runs / "student_seed0_log.csv") as fh:
        log = list(csv.DictReader(fh))
    br = [float(r["L_bridge"]) for r in log if r["L_bridge"]]
    cons = [float(r["L_cons"]) for r in log if r["L_cons"]]
    print(f"[8c] student: L_bridge {br[0]:.3f} -> {br[-1]:.3f}, L_cons present {bool(cons)}, "
          f"ℓ={float(log[-1]['ell']):.1f} m")
    assert br and all(np.isfinite(br)) and cons


def main():
    check_interp()
    check_derivatives()
    check_pde()
    check_aggregation()
    check_infonce()
    check_lora()
    import test_phase2_synthetic as p2
    tmp = Path(tempfile.mkdtemp())
    print("building synthetic arrays (Phase 2 fixture)…")
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        arrays = p2.main(tmp / "p2")
    check_model(arrays)
    check_training(arrays, tmp / "runs")
    print("ALL PHASE 3 CHECKS PASSED")


if __name__ == "__main__":
    main()
