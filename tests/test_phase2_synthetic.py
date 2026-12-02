"""
Synthetic end-to-end test of the Phase 2 local pipeline (no Earth Engine needed).

Writes fake exports with the real CRSs (UTM 43N, MODIS sinusoidal, a non-aligned 70 m
ECOSTRESS grid), runs 02_build_arrays.py, 03_harmonise.py and the PyTorch Dataset, and
checks independently that:
  1. the analytic MODIS footprint lookup agrees with a rasterio nearest-neighbour reprojection;
  2. every MODIS target in a tile is assigned exactly its own 10 m pixels;
  3. ERA5 bilinear interpolation reproduces a linear field exactly;
  4. flips/rotations keep the wind vector consistent with the transported field;
  5. Landsat 100 m targets are time-corrected and aligned with the tile;
  6. hold-out Landsat dates never reach the training targets;
  7. the ECOSTRESS lookup agrees with a rasterio reprojection;
  8. Step-0 harmonisation recovers a known MODIS->Landsat bias and gain.

Run from the project folder:   python tests/test_phase2_synthetic.py
"""
import csv
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import Affine
from rasterio.warp import Resampling, reproject

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import config as C  # noqa: E402

SINU = "+proj=sinu +lon_0=0 +x_0=0 +y_0=0 +R=6371007.181 +units=m +no_defs"
UTM = f"EPSG:{C.UTM_EPSG}"
A_TRUE, B_TRUE = 2.0, 0.97          # MODIS -> Landsat-scale map the harmonisation must recover
DSKIN = 1.5                         # Landsat-time -> MODIS-time correction [K]


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def write(path, arr, transform, crs, names=None):
    with rasterio.open(path, "w", driver="GTiff", height=arr.shape[1], width=arr.shape[2],
                       count=arr.shape[0], dtype=arr.dtype, crs=crs, transform=transform) as ds:
        ds.write(arr)
        if names:
            ds.descriptions = tuple(names)


def reproject_nearest(path, band, dst_tf, shape):
    ref = np.zeros(shape, np.float32)
    with rasterio.open(path) as ds:
        reproject(ds.read(band), ref, src_transform=ds.transform, src_crs=ds.crs,
                  dst_transform=dst_tf, dst_crs=UTM, resampling=Resampling.nearest)
    return ref


def main(tmp=None, size=800):
    C.TILE, C.STRIDE, C.MIN_FULL_MODIS, C.HARMONISE_MIN_N = 400, 200, 2, 20
    build, harm = load("build", "02_build_arrays.py"), load("harm", "03_harmonise.py")
    rng = np.random.default_rng(1)
    tmp = Path(tmp) if tmp else Path(tempfile.mkdtemp())
    tmp.mkdir(parents=True, exist_ok=True)
    raw, out = tmp / "raw", tmp / "arrays"
    raw.mkdir()

    H = W = size
    x0, y1 = 318000.0, 3730000.0
    ftf = Affine(10, 0, x0, 0, -10, y1)
    ctf = Affine(100, 0, x0, 0, -100, y1)
    h, w = H // 10, W // 10
    ii, jj = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")

    dem = 500 + 0.5 * ii + 20 * np.sin(jj / 40)
    st = np.stack([dem, np.full_like(dem, 5.0), np.full_like(dem, 50.0),
                   np.full_like(dem, -16.0), np.full_like(dem, -6.0)]).astype(np.float32)
    write(raw / "static.tif", st, ftf, UTM, ["dem", "slope", "worldcover", "VVp05_ASC", "VVp95_ASC"])

    # MODIS window around the AOI on the global sinusoidal grid
    from pyproj import Transformer
    tr = Transformer.from_crs(UTM, 4326, always_xy=True)
    lon, lat = tr.transform([x0, x0 + W * 10, x0, x0 + W * 10], [y1, y1, y1 - H * 10, y1 - H * 10])
    xs = C.MODIS_R * np.radians(lon) * np.cos(np.radians(lat))
    ys = C.MODIS_R * np.radians(lat)
    c0 = int(np.floor((min(xs) - C.MODIS_X0) / C.MODIS_PIX)) - 2
    r0 = int(np.floor((C.MODIS_Y0 - max(ys)) / C.MODIS_PIX)) - 2
    mw = int(np.ceil((max(xs) - C.MODIS_X0) / C.MODIS_PIX)) + 2 - c0
    mh = int(np.ceil((C.MODIS_Y0 - min(ys)) / C.MODIS_PIX)) + 2 - r0
    mtf = Affine(C.MODIS_PIX, 0, C.MODIS_X0 + c0 * C.MODIS_PIX, 0, -C.MODIS_PIX, C.MODIS_Y0 - r0 * C.MODIS_PIX)
    local, _ = build.modis_lookup(ftf, (H, W), mtf, (mh, mw))
    counts = np.bincount(local[local >= 0], minlength=mh * mw)

    ei, ej = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    era5 = np.stack([300 + 0.01 * ej + 0.02 * ei, np.full((h, w), 3.0), np.full((h, w), -1.0),
                     np.full((h, w), 800.0), np.full((h, w), 305.0)]).astype(np.float32)

    # ECOSTRESS-like native grid: 70 m, origin NOT aligned with ours
    etf = Affine(70, 0, x0 - 333, 0, -70, y1 + 217)
    eh, ew = int(H * 10 / 70) + 12, int(W * 10 / 70) + 12

    dates = ["2024-01-20", "2024-02-10", "2024-03-10"]      # last one falls in a hold-out block
    assert [C.is_holdout(d) for d in dates] == [False, False, True]
    rows, l_true = [], {}
    for k, d in enumerate(dates):
        tag = d.replace("-", "")
        s2 = np.full((10, H, W), 1500, np.int16)
        s2[2], s2[6] = 1000, 3000                               # B4, B8 -> NDVI 0.5 -> constant emissivity
        s2 += rng.integers(-5, 5, s2.shape).astype(np.int16)
        cs = np.full((1, H, W), 9000, np.int16)
        cs[:, 100 + 60 * k:300 + 60 * k, 200:420] = 1000        # a different cloud each date
        vv = (-1000 + 250 * np.sin(jj / 45.0) * np.cos(ii / 60.0) + 40 * k)[None].astype(np.int16)  # structured SAR
        vh = (vv - 700 + (60 * np.cos(jj / 30.0))[None]).astype(np.int16)
        vv[:, :20, :20] = C.NODATA_I16                           # simulated layover patch
        write(raw / f"fine_{tag}.tif", np.concatenate([s2, cs, vv, vh]), ftf, UTM)

        # "true" 100 m LST at the MODIS time; Landsat is delivered at its own time (minus DSKIN)
        lt = (300 + 4 * np.sin(ei / 7.0) + 3 * np.cos(ej / 5.0) + k).astype(np.float32)
        l_true[d] = lt
        valid = np.ones((h, w), np.float32)
        valid[10:15, 10:15] = 0.5                               # a cloudy 500 m patch
        write(raw / f"landsat_{tag}.tif", np.stack([lt - DSKIN, np.full_like(lt, 1.0), valid,
                                                     np.full_like(lt, DSKIN)]), ctf, UTM)

        # MODIS = inverse harmonisation of the radiance aggregate of the true field
        fine_t = np.repeat(np.repeat(lt, 10, 0), 10, 1).astype(np.float64)
        num = np.bincount(local[local >= 0], weights=fine_t[local >= 0] ** 4, minlength=mh * mw)
        agg = np.where(counts > 0, (num / np.maximum(counts, 1)) ** 0.25, 290.0)
        mlst = ((agg - A_TRUE) / B_TRUE).reshape(mh, mw).astype(np.float32)
        qc = np.zeros((mh, mw), np.float32)
        qc[0, 0] = 2                                            # one "not produced" pixel
        write(raw / f"modis_{tag}.tif", np.stack([mlst, qc, np.full_like(mlst, 10.5), np.full_like(mlst, 0.97),
                                                  np.full_like(mlst, 0.98)]).astype(np.float32), mtf, SINU)
        write(raw / f"era5_{tag}.tif", era5, ctf, UTM)
        eco_file = ""
        if k == 1:
            eco_vals = (300 + 0.001 * np.arange(eh * ew)).reshape(eh, ew).astype(np.float32)
            write(raw / f"eco_{tag}.tif", np.stack([eco_vals, np.full_like(eco_vals, 1.2),
                                                    np.full_like(eco_vals, 0.97), np.full_like(eco_vals, -0.5)]),
                  etf, UTM)
            eco_file = f"eco_{tag}.tif"
        rows.append(dict(date=d, s2_dt=0, s1_dt=1, s1_pass="ASCENDING", holdout=int(C.is_holdout(d)),
                         fine_file=f"fine_{tag}.tif", modis_file=f"modis_{tag}.tif", era5_file=f"era5_{tag}.tif",
                         landsat_file=f"landsat_{tag}.tif", eco_file=eco_file))
    with open(tmp / "manifest.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)

    # ---- run the builder and the harmonisation
    sys.argv = ["02", "--raw", str(raw), "--out", str(out), "--manifest", str(tmp / "manifest.csv")]
    build.main()
    sys.argv = ["03", "--arrays", str(out)]
    harm.main()

    # ---- check 1: MODIS footprint lookup vs. independent reprojection
    lst0 = np.load(out / dates[0] / "modis.npz")["lst"]
    ref = reproject_nearest(raw / f"modis_{dates[0].replace('-', '')}.tif", 1, ftf, (H, W))
    agree = np.mean(lst0[np.load(out / "modis_local.npy")] == ref)
    print(f"[1] MODIS lookup vs rasterio reprojection agreement: {agree:.4%}")
    assert agree > 0.995

    from phyco_data import PhyCoTiles, make_loader
    ds = PhyCoTiles(array_dir=out, transplant_prob=1.0, seed=0)
    b = next(iter(make_loader(ds, batch_size=2, shuffle=False)))
    for k_, v in b.items():
        if hasattr(v, "shape"):
            print(f"    {k_:16s} {tuple(v.shape)} {v.dtype}")

    # ---- check 2: each target's pixels carry exactly that target's LST
    s = ds[0]
    T = ds.T
    rr, cc = ds.rows[0]["row"], ds.rows[0]["col"]
    ref_win = ref[rr:rr + T, cc:cc + T]
    for kk in range(int(s["modis_mask"].sum())):
        px = ref_win[s["modis_idx"].numpy() == kk]
        assert px.size > 0.9 * (C.MODIS_PIX / 10) ** 2 and np.mean(px == s["modis_lst_raw"][kk].item()) > 0.99
    print(f"[2] {int(s['modis_mask'].sum())} full MODIS targets in tile 0, footprints correct")
    assert (s["opt_clear_tilde"] <= s["opt_clear"]).all()

    # ---- check 3: ERA5 bilinear interpolation of a linear field
    t2m = s["era5"][0].numpy()
    fi, fj = np.meshgrid(np.arange(T), np.arange(T), indexing="ij")
    ci, cj = (rr + fi + 0.5) / 10 - 0.5, (cc + fj + 0.5) / 10 - 0.5
    interior = (ci > 0) & (cj > 0) & (ci < h - 1) & (cj < w - 1)
    err = np.abs(t2m - (300 + 0.01 * cj + 0.02 * ci))[interior].max()
    print(f"[3] ERA5 interpolation max error: {err:.2e} K")
    assert err < 1e-3 and s["era5"].shape[0] == 5

    # ---- check 4: augmentation keeps wind parallel to the gradient of an advected field
    aug = PhyCoTiles(array_dir=out, augment=True, seed=0)
    for _ in range(16):
        n = 32
        gi, gj = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        theta = rng.uniform(0, 2 * np.pi)
        u, v = np.cos(theta), np.sin(theta)
        e = np.zeros((5, n, n), np.float32)
        e[1], e[2] = u, v
        s2_ = aug._augment(dict(field=(u * gj + v * (-gi))[None].astype(np.float32), era5=e,
                                coarse=np.arange(16, dtype=np.float32).reshape(4, 4)))
        f2 = s2_["field"][0]
        gx, gy = np.mean(np.diff(f2, axis=1)), -np.mean(np.diff(f2, axis=0))
        uu, vv = s2_["era5"][1].mean(), s2_["era5"][2].mean()
        assert abs(gx * vv - gy * uu) < 1e-4 and gx * uu + gy * vv > 0
    print("[4] augmentation transforms the wind with the scene")

    # ---- check 5: Landsat bridge targets
    t = T // 10
    expect = l_true[dates[0]][rr // 10:rr // 10 + t, cc // 10:cc // 10 + t]
    lv = s["landsat_valid"].numpy()
    assert s["landsat_lst"].shape == (t, t) and lv.sum() > 0
    lerr = np.abs(s["landsat_lst"].numpy() - expect)[lv].max()
    print(f"[5] Landsat bridge: {int(lv.sum())} valid 100 m cells, max error after time correction {lerr:.1e} K")
    assert lerr < 1e-3

    # ---- check 6: hold-out dates carry no Landsat label (unless explicitly requested)
    ho = [i for i, r in enumerate(ds.rows) if r["holdout"]]
    assert ho and all(not ds[i]["landsat_valid"].any() for i in ho)
    ds_ho = PhyCoTiles(array_dir=out, use_holdout_landsat=True)
    assert ds_ho[ho[0]]["landsat_valid"].any()
    print(f"[6] {len(ho)} hold-out tiles: Landsat hidden in training, available for evaluation")

    # ---- check 7: ECOSTRESS lookup vs reprojection
    ed = out / dates[1]
    eco_local = np.load(ed / "eco_local.npy")
    eco = np.load(ed / "eco.npz")
    eref = reproject_nearest(raw / f"eco_{dates[1].replace('-', '')}.tif", 1, ftf, (H, W))
    agree = np.mean(eco["lst_raw"][eco_local] == eref)
    print(f"[7] ECOSTRESS lookup vs rasterio reprojection agreement: {agree:.4%}")
    assert agree > 0.995 and np.allclose(eco["lst_tm"][eco["valid"]], eco["lst_raw"][eco["valid"]] - 0.5)

    # ---- check 8: harmonisation recovers the planted bias/gain
    hres = json.load(open(out / "harmonisation.json"))
    g = hres["global_fit"]
    print(f"[8] harmonisation: a={g['a']:.3f} (true {A_TRUE}), b={g['b']:.4f} (true {B_TRUE}), "
          f"n={g['n']}; hold-out RMSE before {hres['holdout']['before']['rmse']:.2f} K "
          f"-> after {hres['holdout']['after']['rmse']:.3f} K")
    assert abs(g["a"] - A_TRUE) < 0.05 and abs(g["b"] - B_TRUE) < 2e-4
    assert hres["holdout"]["after"]["rmse"] < 0.05
    K = int(s["modis_mask"].sum())
    assert np.allclose(s["modis_lst"][:K], g["a"] + g["b"] * s["modis_lst_raw"][:K], atol=1e-3)
    print("ALL PHASE 2 CHECKS PASSED")
    return out


if __name__ == "__main__":
    main()
