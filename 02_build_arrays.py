"""
PhyCo-LST — Phase 2, step 2: GeoTIFF exports -> tensor-ready NumPy arrays + tile index.

Input  : data/raw/{static,fine_*,modis_*,era5_*,landsat_*,eco_*}.tif  (downloaded from Drive)
         data/manifest.csv                                          (written by 01_gee_extract.py)
Output : data/arrays/
    static.npy          float32 (2,H,W)   dem [m], slope [deg]
    worldcover.npy      uint8   (H,W)     ESA WorldCover class codes
    modis_local.npy     int32   (H,W)     index of the MODIS pixel containing each 10 m pixel
                                          (flat index into the native MODIS window; -1 = none)
    modis_counts.npy    int32   (K,)      10 m pixels per MODIS pixel inside the AOI
    modis_class.npy     uint8   (K,)      majority WorldCover class per MODIS pixel (harmonisation)
    clear_composite.npy float32 (3,H,W)   clear-sky median ALBEDO, NDVI, EMIS (gap-fill under cloud)
    grid.json           grid geometry, MODIS window, channel names
    stats.json          per-channel mean/std for network-input normalisation
    tiles.csv           one row per usable (date, tile window)
    window_full_ids.json  MODIS pixels fully inside each tile window (date-independent)
    <date>/fine.npy     float16 (18,H,W)  channels listed in grid.json["fine_channels"]
    <date>/masks.npy    uint8   (3,H,W)   s2_valid, opt_clear, sar_valid
    <date>/modis.npz    float32 vectors over the MODIS window: lst, q, view_time, emis31, emis32
    <date>/era5.npy     float32 (5,h,w)   t2m [K], u10, v10 [m/s], ssrd [W/m²], skt [K] (100 m grid)
    <date>/landsat.npy  float32 (3,h,w)   ST moved to MODIS time [K], uncertainty [K], valid (0/1)
    <date>/eco_local.npy, eco.npz         ECOSTRESS validation (native 70 m pixels), if present

Usage:  python 02_build_arrays.py [--raw data/raw] [--out data/arrays]
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import rasterio
from pyproj import Transformer

import config as C

FINE_CHANNELS = C.S2_BANDS + ["CS", "VV", "VH", "XPR", "MS", "NDVI", "ALBEDO", "EMIS"]
MASK_CHANNELS = ["s2_valid", "opt_clear", "sar_valid"]
ERA5_CHANNELS = ["t2m", "u10", "v10", "ssrd", "skt"]
LANDSAT_CHANNELS = ["st_tm", "unc", "valid"]


# ------------------------------------------------------------------ physics-side features
def albedo_liang(r):
    """Broadband shortwave albedo, Liang (2001) narrow-to-broadband coefficients
    applied to the S2 equivalents of Landsat bands 1,3,4,5,7 (B2,B4,B8,B11,B12)."""
    return (0.356 * r["B2"] + 0.130 * r["B4"] + 0.373 * r["B8"]
            + 0.085 * r["B11"] + 0.072 * r["B12"] - 0.0018)


def emissivity_ndvi_thm(ndvi, ndvi_s=0.2, ndvi_v=0.5):
    """NDVI threshold method (Sobrino et al., 2004): soil / mixed / full-vegetation regimes."""
    pv = np.clip((ndvi - ndvi_s) / (ndvi_v - ndvi_s), 0, 1) ** 2
    eps = 0.004 * pv + 0.986
    eps = np.where(ndvi < ndvi_s, 0.973, eps)
    eps = np.where(ndvi > ndvi_v, 0.990, eps)
    eps = np.where(ndvi < 0.0, 0.991, eps)      # open water
    return eps


def modis_q_weight(qc):
    """L_data weights from QC_Day: mandatory QA in {0,1}; LST error <=1 K -> 1, <=2 K -> 0.5."""
    qc = qc.astype(np.int64)
    mandatory = qc & 3
    err = (qc >> 6) & 3
    q = np.where(err == 0, 1.0, np.where(err == 1, 0.5, 0.0))
    return np.where(mandatory <= 1, q, 0.0).astype(np.float32)


# ------------------------------------------------------------------ grid helpers
def read_tif(path):
    with rasterio.open(path) as ds:
        return ds.read(), ds.transform, ds.crs, list(ds.descriptions)


def fine_pixel_xy(transform, shape):
    h, w = shape
    jj, ii = np.meshgrid(np.arange(w), np.arange(h))
    return transform.c + (jj + 0.5) * transform.a, transform.f + (ii + 0.5) * transform.e


def fine_pixel_lonlat(transform, shape):
    x, y = fine_pixel_xy(transform, shape)
    tr = Transformer.from_crs(C.UTM_EPSG, 4326, always_xy=True)
    lon, lat = tr.transform(x.ravel(), y.ravel())
    return lon.reshape(shape), lat.reshape(shape)


def modis_lookup(fine_tf, shape, modis_tf, modis_shape):
    """Assign each 10 m pixel centre to the MODIS sinusoidal pixel that contains it.
    Sinusoidal forward: x = R·λ·cosφ, y = R·φ (central meridian 0)."""
    lon, lat = fine_pixel_lonlat(fine_tf, shape)
    lam, phi = np.radians(lon), np.radians(lat)
    xs = C.MODIS_R * lam * np.cos(phi)
    ys = C.MODIS_R * phi
    col_g = np.floor((xs - C.MODIS_X0) / C.MODIS_PIX).astype(np.int64)
    row_g = np.floor((C.MODIS_Y0 - ys) / C.MODIS_PIX).astype(np.int64)
    c0 = (modis_tf.c - C.MODIS_X0) / C.MODIS_PIX
    r0 = (C.MODIS_Y0 - modis_tf.f) / C.MODIS_PIX
    assert abs(c0 - round(c0)) < 1e-3 and abs(r0 - round(r0)) < 1e-3, \
        "MODIS export is not aligned to the global sinusoidal grid"
    c0, r0 = int(round(c0)), int(round(r0))
    mh, mw = modis_shape
    lc, lr = col_g - c0, row_g - r0
    inside = (lc >= 0) & (lc < mw) & (lr >= 0) & (lr < mh)
    local = np.where(inside, lr * mw + lc, -1).astype(np.int32)
    return local, dict(col0=c0, row0=r0, height=mh, width=mw)


def native_lookup(fine_tf, shape, src_crs, src_tf, src_shape):
    """Generic version for any north-up native grid (used for ECOSTRESS)."""
    x, y = fine_pixel_xy(fine_tf, shape)
    tr = Transformer.from_crs(C.UTM_EPSG, src_crs.to_wkt(), always_xy=True)
    xs, ys = tr.transform(x.ravel(), y.ravel())
    col = np.floor((np.asarray(xs) - src_tf.c) / src_tf.a).astype(np.int64).reshape(shape)
    row = np.floor((np.asarray(ys) - src_tf.f) / src_tf.e).astype(np.int64).reshape(shape)
    h, w = src_shape
    inside = (col >= 0) & (col < w) & (row >= 0) & (row < h)
    return np.where(inside, row * w + col, -1).astype(np.int32)


def majority_class(local, worldcover, n):
    classes = np.unique(worldcover)
    votes = np.stack([np.bincount(local[(local >= 0) & (worldcover == c)], minlength=n) for c in classes])
    return classes[np.argmax(votes, axis=0)].astype(np.uint8)


def window_full_ids(local, counts, tile, stride):
    """MODIS pixels whose entire AOI footprint lies inside each tile window.
    Footprints cut by the AOI edge are excluded (their aggregate would be biased)."""
    pos = counts[counts > 0]
    interior = counts >= 0.9 * np.percentile(pos, 90)
    h, w = local.shape
    out = {}
    for r in range(0, h - tile + 1, stride):
        for c in range(0, w - tile + 1, stride):
            win = local[r:r + tile, c:c + tile]
            ids, n = np.unique(win[win >= 0], return_counts=True)
            keep = ids[(n >= 0.98 * counts[ids]) & interior[ids]]
            out[f"{r}_{c}"] = keep.tolist()
    return out


# ------------------------------------------------------------------ per-date decoding
def decode_fine(arr, s1_pass, static_refs):
    nod = C.NODATA_I16
    nb = len(C.S2_BANDS)
    s2_raw = arr[:nb]
    s2_valid = np.all(s2_raw != nod, axis=0) & (s2_raw[0] > 0)
    refl = {b: np.where(s2_valid, s2_raw[i] / 10000.0, np.nan) for i, b in enumerate(C.S2_BANDS)}
    cs = np.where(arr[nb] != nod, arr[nb] / 10000.0, 0.0)
    vv_raw, vh_raw = arr[nb + 1], arr[nb + 2]
    sar_valid = (vv_raw != nod) & (vh_raw != nod)
    vv = np.where(sar_valid, vv_raw / 100.0, np.nan)
    vh = np.where(sar_valid, vh_raw / 100.0, np.nan)
    xpr = vh - vv                                       # cross-pol ratio [dB]

    p05, p95 = static_refs[s1_pass]                     # change-detection moisture index
    rng = p95 - p05
    ok = sar_valid & (p05 != C.NODATA_F32) & (p95 != C.NODATA_F32) & (rng >= 1.0)
    ms = np.where(ok, np.clip((vv - p05) / np.where(ok, rng, 1.0), 0, 1), 0.5)

    ndvi = (refl["B8"] - refl["B4"]) / (refl["B8"] + refl["B4"] + 1e-6)
    alb = albedo_liang(refl)
    emis = emissivity_ndvi_thm(np.nan_to_num(ndvi, nan=0.3))
    opt_clear = s2_valid & (cs >= C.CS_CLEAR)

    chans = [refl[b] for b in C.S2_BANDS] + [cs, vv, vh, xpr, ms, ndvi, alb, emis]
    fine = np.stack(chans).astype(np.float32)
    fine = np.nan_to_num(fine, nan=0.0).astype(np.float16)
    masks = np.stack([s2_valid, opt_clear, sar_valid]).astype(np.uint8)
    return fine, masks


def decode_landsat(arr):
    """Bands: st [K], unc [K], clear fraction, dskin [K] -> (st at MODIS time, unc, valid)."""
    st, unc, clear, ds = arr
    nod = C.NODATA_F32
    valid = ((st != nod) & (st > 200) & (unc != nod) & (unc <= C.LANDSAT_MAX_UNC)
             & (clear != nod) & (clear >= C.LANDSAT_MIN_PIXEL_CLEAR) & (ds != nod))
    st_tm = np.where(valid, st + ds, 0.0)
    return np.stack([st_tm, np.where(valid, unc, 0.0), valid.astype(np.float32)]).astype(np.float32)


def decode_eco(arr):
    lst, err, emis, ds = [a.ravel().astype(np.float64) for a in arr]
    nod = C.NODATA_F32
    ok = (lst != nod) & (ds != nod) & (lst > 0)
    if ok.any() and np.median(lst[ok]) > 1000:          # scaled integer delivery -> K
        lst = np.where(ok, lst * 0.02, lst)
    valid = ok & (lst > 200) & (lst < 360)
    return dict(lst_tm=np.where(valid, lst + ds, 0).astype(np.float32),
                lst_raw=np.where(valid, lst, 0).astype(np.float32),
                err=np.where(valid, err, 0).astype(np.float32),
                emis=np.where(valid, emis, 0).astype(np.float32), valid=valid)


def clear_composite(out, dates, shape, chans, rows_per_chunk=100):
    """Per-pixel median over clear dates of the optical-derived physics fields (ALBEDO, NDVI, EMIS).
    Used wherever current optical data are missing (cloud, cloud transplant, attribution masking),
    so no cloud reflectance and no current-date optical information leaks into those paths."""
    H, W = shape
    comp = np.full((len(chans), H, W), np.nan, np.float32)
    for r0 in range(0, H, rows_per_chunk):
        sl = slice(r0, min(H, r0 + rows_per_chunk))
        stack, clear = [], []
        for d in dates:
            stack.append(np.load(out / d / "fine.npy", mmap_mode="r")[chans, sl].astype(np.float32))
            clear.append(np.load(out / d / "masks.npy", mmap_mode="r")[1, sl].astype(bool))
        arr = np.stack(stack)                                   # [D,C,h,W]
        arr[~np.stack(clear)[:, None].repeat(len(chans), 1)] = np.nan
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                comp[:, sl] = np.nanmedian(arr, axis=0)
    for c in range(len(chans)):                                 # never-clear pixels -> scene median
        med = np.nanmedian(comp[c]) if np.isfinite(comp[c]).any() else 0.0
        comp[c] = np.where(np.isfinite(comp[c]), comp[c], med)
    return comp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", default=C.CITY, help="study area; read by config.py (also PHYCO_CITY)")
    ap.add_argument("--raw", default=str(C.RAW_DIR))
    ap.add_argument("--out", default=str(C.ARRAY_DIR))
    ap.add_argument("--manifest", default=str(C.MANIFEST))
    args = ap.parse_args()
    raw, out = Path(args.raw), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    with open(args.manifest) as fh:
        rows = [r for r in csv.DictReader(fh)
                if all((raw / r[k]).exists() for k in ("fine_file", "modis_file", "era5_file"))]
    if not rows:
        raise SystemExit(f"No complete date triplets found in {raw}")
    print(f"{len(rows)} dates with fine/MODIS/ERA5 present")

    # ---- static layers
    st, fine_tf, fine_crs, desc = read_tif(raw / "static.tif")
    shape = st.shape[1:]
    assert shape[0] % 10 == 0 and shape[1] % 10 == 0, "fine grid must nest in the 100 m grid"
    passes = sorted({r["s1_pass"] for r in rows})
    names = desc if all(desc) else ["dem", "slope", "worldcover"] + \
        [f"VV{q}_{p[:3]}" for p in passes for q in ("p05", "p95")]
    band = {n: st[i] for i, n in enumerate(names)}
    np.save(out / "static.npy", np.stack([band["dem"], band["slope"]]).astype(np.float32))
    worldcover = np.clip(band["worldcover"], 0, 255).astype(np.uint8)
    np.save(out / "worldcover.npy", worldcover)
    refs = {p: (band[f"VVp05_{p[:3]}"], band[f"VVp95_{p[:3]}"]) for p in passes}

    # ---- MODIS footprint lookup (once per AOI)
    m0, m_tf, _, _ = read_tif(raw / rows[0]["modis_file"])
    local, mwin = modis_lookup(fine_tf, shape, m_tf, m0.shape[1:])
    n_modis = mwin["height"] * mwin["width"]
    counts = np.bincount(local[local >= 0].ravel(), minlength=n_modis).astype(np.int32)
    np.save(out / "modis_local.npy", local)
    np.save(out / "modis_counts.npy", counts)
    np.save(out / "modis_class.npy", majority_class(local, worldcover, n_modis))
    full = window_full_ids(local, counts, C.TILE, C.STRIDE)
    with open(out / "window_full_ids.json", "w") as fh:
        json.dump(full, fh)

    # ---- per-date arrays + running statistics
    rng = np.random.default_rng(0)
    samples = {c: [] for c in FINE_CHANNELS}
    tiles, n_ls, n_eco = [], 0, 0
    for k, r in enumerate(rows):
        d = r["date"]
        ddir = out / d
        ddir.mkdir(exist_ok=True)
        arr, tf, _, _ = read_tif(raw / r["fine_file"])
        assert arr.shape[1:] == shape and tf.almost_equals(fine_tf), f"{d}: fine grid mismatch"
        fine, masks = decode_fine(arr.astype(np.int32), r["s1_pass"], refs)
        np.save(ddir / "fine.npy", fine)
        np.save(ddir / "masks.npy", masks)

        m, tf_m, _, _ = read_tif(raw / r["modis_file"])
        assert tf_m.almost_equals(m_tf) and m.shape[1:] == m0.shape[1:], f"{d}: MODIS window mismatch"
        lst = m[0].ravel()
        q = modis_q_weight(np.where(m[1] == C.NODATA_F32, 255, m[1]).ravel())
        q = np.where((lst == C.NODATA_F32) | (lst < 200), 0.0, q).astype(np.float32)
        np.savez(ddir / "modis.npz", lst=lst.astype(np.float32), q=q,
                 view_time=m[2].ravel(), emis31=m[3].ravel(), emis32=m[4].ravel())

        e, tf_e, _, _ = read_tif(raw / r["era5_file"])
        assert abs(tf_e.c - fine_tf.c) < 1e-6 and abs(tf_e.f - fine_tf.f) < 1e-6, f"{d}: ERA5 origin mismatch"
        np.save(ddir / "era5.npy", e.astype(np.float32))

        ls_arr = None
        if r.get("landsat_file") and (raw / r["landsat_file"]).exists():
            la, tf_l, _, _ = read_tif(raw / r["landsat_file"])
            assert abs(tf_l.c - fine_tf.c) < 1e-6 and abs(tf_l.f - fine_tf.f) < 1e-6 \
                and abs(tf_l.a - C.COARSE_RES) < 1e-6, f"{d}: Landsat grid mismatch"
            ls_arr = decode_landsat(la)
            np.save(ddir / "landsat.npy", ls_arr)
            n_ls += 1

        has_eco = False
        if r.get("eco_file") and (raw / r["eco_file"]).exists():
            ea, tf_eco, crs_eco, _ = read_tif(raw / r["eco_file"])
            eco_local = native_lookup(fine_tf, shape, crs_eco, tf_eco, ea.shape[1:])
            np.save(ddir / "eco_local.npy", eco_local)
            np.savez(ddir / "eco.npz", **decode_eco(ea),
                     counts=np.bincount(eco_local[eco_local >= 0], minlength=ea.shape[1] * ea.shape[2]))
            has_eco, n_eco = True, n_eco + 1

        if k % max(1, len(rows) // 30) == 0:  # ~30 dates feed the normalisation stats
            idx = rng.choice(shape[0] * shape[1], size=min(200_000, shape[0] * shape[1]), replace=False)
            s2v, sarv = masks[0].ravel()[idx].astype(bool), masks[2].ravel()[idx].astype(bool)
            for ci, cname in enumerate(FINE_CHANNELS):
                v = fine[ci].ravel()[idx].astype(np.float32)
                sel = sarv if cname in ("VV", "VH", "XPR", "MS") else s2v
                samples[cname].append(v[sel])

        holdout = int(r.get("holdout", 0) or 0)
        for key, ids in full.items():
            rr, cc = map(int, key.split("_"))
            ids = np.asarray(ids, dtype=np.int64)
            n_valid = int((q[ids] > 0).sum()) if ids.size else 0
            win = masks[:, rr:rr + C.TILE, cc:cc + C.TILE]
            sar_frac = float(win[2].mean())
            n_land = 0
            if ls_arr is not None:
                f = C.COARSE_RES // C.FINE_RES
                n_land = int(ls_arr[2, rr // f:(rr + C.TILE) // f, cc // f:(cc + C.TILE) // f].sum())
            if n_valid < C.MIN_FULL_MODIS or sar_frac < C.MIN_SAR_VALID:
                continue
            tiles.append(dict(date=d, row=rr, col=cc, n_modis=n_valid, n_landsat=n_land,
                              holdout=holdout, has_eco=int(has_eco),
                              opt_clear_frac=round(float(win[1].mean()), 4),
                              s2_valid_frac=round(float(win[0].mean()), 4),
                              sar_valid_frac=round(sar_frac, 4),
                              x_c=fine_tf.c + (cc + C.TILE / 2) * fine_tf.a,
                              y_c=fine_tf.f + (rr + C.TILE / 2) * fine_tf.e,
                              s2_dt=r["s2_dt"], s1_dt=r["s1_dt"], s1_pass=r["s1_pass"]))
        print(f"  [{k + 1}/{len(rows)}] {d}: landsat={'y' if ls_arr is not None else '-'} "
              f"eco={'y' if has_eco else '-'} tiles so far {len(tiles)}")

    comp_ch = [FINE_CHANNELS.index(c) for c in ("ALBEDO", "NDVI", "EMIS")]
    np.save(out / "clear_composite.npy", clear_composite(out, [r["date"] for r in rows], shape, comp_ch))
    print("  clear-sky composite of ALBEDO/NDVI/EMIS written")

    stats = {c: dict(mean=float(np.mean(np.concatenate(v))), std=float(np.std(np.concatenate(v)) + 1e-6))
             for c, v in samples.items() if sum(len(x) for x in v)}
    stt = np.load(out / "static.npy")
    for i, c in enumerate(["dem", "slope"]):
        v = stt[i][stt[i] != C.NODATA_F32]
        stats[c] = dict(mean=float(v.mean()), std=float(v.std() + 1e-6))
    with open(out / "stats.json", "w") as fh:
        json.dump(stats, fh, indent=1)

    with open(out / "grid.json", "w") as fh:
        json.dump(dict(crs=str(fine_crs), transform=list(fine_tf)[:6], shape=list(shape),
                       coarse_res=C.COARSE_RES, fine_res=C.FINE_RES, tile=C.TILE, stride=C.STRIDE,
                       modis_window=mwin, fine_channels=FINE_CHANNELS, mask_channels=MASK_CHANNELS,
                       era5_channels=ERA5_CHANNELS, landsat_channels=LANDSAT_CHANNELS), fh, indent=1)
    if tiles:
        with open(out / "tiles.csv", "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(tiles[0].keys()))
            wr.writeheader()
            wr.writerows(tiles)
    print(f"Done: {len(tiles)} tiles over {len(rows)} dates "
          f"({n_ls} with Landsat, {n_eco} with ECOSTRESS) -> {out}")


if __name__ == "__main__":
    main()
