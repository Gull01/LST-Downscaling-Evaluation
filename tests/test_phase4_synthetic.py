"""
Phase 4 tests (CPU, tiny model, synthetic 16 x 16 km scene from the Phase 2 fixture).

  1. variogram fitting recovers the practical range of a field with known exponential covariance
  2. Moran's I: ≈ -1/(N-1) for white noise, high for a smooth field
  3. fold builder: no spatial leakage (train tiles never overlap / approach test tiles), no
     temporal leakage (buffer days), space-time test ⊂ spatial ∩ temporal, random folds partition
  4. CV runner end-to-end (1 fold, 2 variants, baselines, cloud stress) -> finite metrics, tables, figures
  5. explanations: Shapley efficiency per pixel, agreement with shap.KernelExplainer, IG completeness
  6. zero-shot transfer to a second synthetic city with the source city's stats and harmonisation
  7. Wald test: pseudo-MODIS from Landsat, recovery of the 100 m field

Run from the project folder:   python tests/test_phase4_synthetic.py
"""
import contextlib
import csv
import io
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from phyco_eval import empirical_variogram, fit_exponential, morans_i  # noqa: E402

TINY = dict(simple_dim=64, simple_depth=1, d_sar=64, sar_depth=1, d_fuse=64, fuse_layers=1, heads=4,
            d_ctx=32, d_det=16, d_hidden=32, dec_layers=3, d_proj=32, n_fourier=2)


def run(args):
    r = subprocess.run([sys.executable] + args, cwd=ROOT, capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-3000:], r.stderr[-5000:])
        raise SystemExit(f"failed: {' '.join(args[:2])}")
    return r.stdout


def exp_field(n, res, a, seed):
    """Stationary Gaussian field with covariance exp(-3h/a) by circulant embedding (FFT)."""
    m = 2 * n
    y, x = np.meshgrid(np.minimum(np.arange(m), m - np.arange(m)), np.minimum(np.arange(m), m - np.arange(m)), indexing="ij")
    cov = np.exp(-3 * np.hypot(x, y) * res / a)
    lam = np.maximum(np.fft.fft2(cov).real, 0)
    rng = np.random.default_rng(seed)
    z = np.fft.ifft2(np.sqrt(lam) * np.fft.fft2(rng.normal(size=(m, m)))).real
    return z[:n, :n] / z[:n, :n].std()


def check_variogram():
    a_true, res = 2000.0, 100.0
    fields = [(exp_field(160, res, a_true, s), np.ones((160, 160), bool)) for s in range(6)]
    h, g, n = empirical_variogram(fields, res, 6000, n_pairs=600_000)
    fit = fit_exponential(h, g, n, max_range=20000)
    print(f"[1] variogram: practical range {fit['range']:.0f} m (true {a_true:.0f} m), sill {fit['sill']:.2f}")
    assert abs(fit["range"] - a_true) / a_true < 0.35


def check_moran():
    rng = np.random.default_rng(0)
    w = rng.normal(size=(60, 60))
    s = exp_field(60, 100, 3000, 1)
    iw, is_ = morans_i(w), morans_i(s)
    print(f"[2] Moran's I: white noise {iw:.3f} (expected {-1 / 3599:.4f}), smooth field {is_:.3f}")
    assert abs(iw) < 0.05 and is_ > 0.8


def check_folds(arrays, folds):
    out = run(["06_cv_folds.py", "--arrays", str(arrays), "--out", str(folds), "--n-folds", "2",
               "--block-m", "8000", "--buffer-m", "500"])
    print("[3] fold builder:\n    " + "\n    ".join(out.strip().splitlines()))
    with open(arrays / "tiles.csv") as fh:
        rows = list(csv.DictReader(fh))
    T = json.load(open(arrays / "grid.json"))["tile"] * 10
    for k in range(2):
        tr = json.load(open(folds / f"spatial_k{k}_train.json"))
        te = json.load(open(folds / f"spatial_k{k}_test.json"))
        assert tr and te and not set(tr) & set(te)
        tw = {(int(rows[i]["row"]), int(rows[i]["col"])) for i in te}
        for i in tr:
            r, c = int(rows[i]["row"]) * 10, int(rows[i]["col"]) * 10
            for rt, ct in tw:
                gx = max(abs(c - ct * 10) - T, 0); gy = max(abs(r - rt * 10) - T, 0)
                overlap = abs(c - ct * 10) < T and abs(r - rt * 10) < T
                assert not overlap and np.hypot(gx, gy) >= 500, "spatial leakage"
        tt = json.load(open(folds / f"temporal_k{k}_test.json"))
        ttr = json.load(open(folds / f"temporal_k{k}_train.json"))
        from datetime import date
        td = {date.fromisoformat(rows[i]["date"]) for i in tt}
        assert all(min(abs((date.fromisoformat(rows[i]["date"]) - d).days) for d in td) > 5 for i in ttr)
        st = set(json.load(open(folds / f"spacetime_k{k}_test.json")))
        assert st <= set(te) & set(tt)
    rnd = [set(json.load(open(folds / f"random_k{k}_test.json"))) for k in range(2)]
    assert not rnd[0] & rnd[1] and len(rnd[0] | rnd[1]) == len(rows)
    print("    no spatial overlap/buffer violations, no temporal buffer violations, space-time ⊂ both, random partitions")


def check_cv(arrays, folds, tmp):
    run(["07_run_cv.py", "--arrays", str(arrays), "--folds", str(folds), "--runs", str(tmp / "runs_cv"),
         "--out", str(tmp / "results"), "--modes", "spatial", "--fold-ids", "0", "--variants", "full,no_pde",
         "--n-teachers", "1", "--max-steps-teacher", "6", "--max-steps-student", "3", "--batch-teacher", "2",
         "--batch-student", "1", "--backbone", "simple", "--finetune", "full", "--cfg", json.dumps(TINY),
         "--n-colloc", "128", "--stress", "0,0.5,1.0", "--stress-tiles", "1", "--limit-tiles", "4", "--device", "cpu"])
    res = tmp / "results"
    with open(res / "cv_summary.csv") as fh:
        summ = list(csv.DictReader(fh))
    methods = {r["method"] for r in summ}
    print(f"[4] CV runner: {len(summ)} summary rows; methods {sorted(methods)}")
    for r in summ:
        print(f"    {r['method']:28s} Landsat RMSE {float(r['ls_rmse']):6.2f} K  bias {float(r['ls_bias']):6.2f}  "
              f"ECOSTRESS n {int(float(r['eco_n'] or 0)):4d}  MODIS RMSE {float(r['modis_rmse']):5.2f}  "
              f"Moran {float(r['ls_moran']):5.2f}  |PDE| {r['pde_abs'] or '-'}")
    assert {"phyco_student:full", "phyco_teacher:full", "phyco_student:no_pde", "rf", "tsharp", "modis_smooth"} <= methods
    assert all(np.isfinite(float(r["ls_rmse"])) for r in summ)
    with open(res / "cloud_stress.csv") as fh:
        st = list(csv.DictReader(fh))
    print(f"    cloud stress rows: {len(st)}; files: {sorted(p.name for p in res.iterdir())}")
    assert st and (res / "cv_summary.md").exists() and (res / "cv_modes.png").exists()
    return tmp / "runs_cv" / "spatial_k0_full_student.pt", tmp / "runs_cv" / "spatial_k0_full_teacher_s0.pt"


def check_explain(arrays, folds, student, teacher, tmp):
    out = run(["08_explain.py", "--ckpt", str(student), "--teacher-ckpt", str(teacher), "--arrays", str(arrays),
               "--rows-json", str(folds / "spatial_k0_test.json"), "--n-tiles", "3", "--stress", "0,1.0",
               "--stress-tiles", "1", "--ig-steps", "4", "--ig-tiles", "1", "--out", str(tmp / "explain"), "--device", "cpu"])
    chk = json.load(open(tmp / "explain" / "checks.json"))
    with open(tmp / "explain" / "shapley_strata.csv") as fh:
        strata = list(csv.DictReader(fh))
    print(f"[5] explanations: Shapley efficiency max err {chk['efficiency_max_err_K']:.1e} K; {chk['shap_check']}; "
          f"IG completeness err {chk['ig_completeness_err_K']:.1e} K")
    for s in strata[:3]:
        print(f"    {s['stratum']:22s} " + "  ".join(f"{g} {float(s['share_' + g]):.2f}" for g in ("optical", "sar", "terrain", "forcing", "modis")
                                                    if s.get("share_" + g) not in (None, "", "nan")))
    assert chk["efficiency_max_err_K"] < 1e-6
    assert "max |Δφ|" in chk["shap_check"] and float(chk["shap_check"].split("=")[1].split()[0]) < 1e-6
    figs = sorted(p.name for p in (tmp / "explain").glob("*.png"))
    print(f"    figures: {figs}")
    assert len(figs) >= 4


def check_transfer(arrays_src, student, teacher, tmp):
    import test_phase2_synthetic as p2
    with contextlib.redirect_stdout(io.StringIO()):
        tgt = p2.main(tmp / "city_b", size=800)
    out = run(["09_transfer_eval.py", "--source-arrays", str(arrays_src), "--target-arrays", str(tgt),
               "--student", str(student), "--teachers", str(teacher), "--limit-tiles", "4",
               "--out", str(tmp / "transfer"), "--device", "cpu"])
    with open(tmp / "transfer" / "transfer_summary.csv") as fh:
        summ = list(csv.DictReader(fh))
    print(f"[6] zero-shot transfer: {len(summ)} methods scored on the unseen city; "
          + ", ".join(f"{r['method']} {float(r['ls_rmse']):.2f} K" for r in summ))
    assert {"phyco_student", "phyco_teacher", "rf", "tsharp"} <= {r["method"] for r in summ}
    assert all(np.isfinite(float(r["ls_rmse"])) for r in summ)


def check_wald(arrays, folds, student, teacher, tmp):
    run(["10_wald_test.py", "--arrays", str(arrays), "--teachers", str(teacher), "--student", str(student),
         "--rows-json", str(folds / "spatial_k0_test.json"), "--out", str(tmp / "wald"), "--device", "cpu"])
    with open(tmp / "wald" / "wald_summary.csv") as fh:
        summ = list(csv.DictReader(fh))
    print("[7] Wald test (recover 100 m Landsat from its 1 km aggregate): "
          + ", ".join(f"{r['method']} {float(r['ls_rmse']):.2f} K" for r in summ))
    assert {"phyco_teacher", "phyco_student", "rf"} <= {r["method"] for r in summ}


def main():
    check_variogram()
    check_moran()
    import test_phase2_synthetic as p2
    tmp = Path(tempfile.mkdtemp())
    print("building synthetic 16 x 16 km arrays (Phase 2 fixture)…")
    with contextlib.redirect_stdout(io.StringIO()):
        arrays = p2.main(tmp / "p2", size=1600)
    folds = tmp / "folds"
    check_folds(arrays, folds)
    student, teacher = check_cv(arrays, folds, tmp)
    check_explain(arrays, folds, student, teacher, tmp)
    check_transfer(arrays, student, teacher, tmp)
    check_wald(arrays, folds, student, teacher, tmp)
    print("ALL PHASE 4 CHECKS PASSED")


if __name__ == "__main__":
    main()
