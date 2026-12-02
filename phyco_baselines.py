"""
PhyCo-LST — Phase 4: reference downscaling methods (same inputs, no fine-scale labels).

All baselines start from the *harmonised* MODIS LST of the day (the same coarse information the
network sees) and use composite-filled optical predictors under cloud (the same gap-fill the
network gets), so differences reflect the method, not the inputs.

  modis_nearest  each 10 m pixel takes its MODIS pixel's value (no downscaling)
  modis_smooth   normalised Gaussian smoothing of modis_nearest (≈ bilinear interpolation)
  tsharp         TsHARP (Agam et al., 2007): LST = a + b·f_c, f_c = 1 - (1 - NDVI/NDVI_max)^0.625,
                 fitted per date at MODIS scale, applied at 10 m + MODIS-pixel residual correction
  rf             DisTrad-style random forest (cf. Hutengs & Vohland, 2016): per date, RF trained on
                 footprint-mean predictors (NDVI, albedo, VV, VH, cross-pol ratio, moisture index,
                 DEM, slope) -> MODIS LST, applied at 10 m + residual correction
  rf_landsat     the same supervision PhyCo gets: one random forest per CV fold, trained on the fold's
                 TRAINING tiles at 100 m (block-mean predictors + smoothed harmonised MODIS + season)
                 -> Landsat 100 m LST (hold-out dates excluded), applied at 10 m. Separates the gain
                 due to Landsat supervision from the gain due to the network / physics.
"""
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

import config as C

FEATS = ["NDVI", "ALBEDO", "VV", "VH", "XPR", "MS", "dem", "slope"]


class SceneBaselines:
    def __init__(self, array_dir, harmonise=True, rf_trees=100, seed=0, harmonisation_path=None):
        self.dir = Path(array_dir)
        self.grid = json.load(open(self.dir / "grid.json"))
        self.ch = {n: i for i, n in enumerate(self.grid["fine_channels"])}
        self.local = np.load(self.dir / "modis_local.npy")
        self.counts = np.load(self.dir / "modis_counts.npy")
        pos = self.counts[self.counts > 0]
        self.interior = self.counts >= 0.9 * np.percentile(pos, 90)
        self.static = np.load(self.dir / "static.npy", mmap_mode="r")
        cp = self.dir / "clear_composite.npy"
        self.comp = np.load(cp, mmap_mode="r") if cp.exists() else None
        n = self.counts.size
        self.a, self.b = np.zeros(n, np.float32), np.ones(n, np.float32)
        self.h_json = None
        hp = Path(harmonisation_path) if harmonisation_path else self.dir / "harmonisation.json"
        if harmonise and hp.exists():
            h = self.h_json = json.load(open(hp))
            cls = np.load(self.dir / "modis_class.npy")
            for j in range(n):
                p = h["classes"].get(str(int(cls[j])), h["global_fit"])
                self.a[j], self.b[j] = p["a"], p["b"]
        self.rf_trees, self.seed = rf_trees, seed
        self.ls_rf = None

    def _features(self, d, extra_cloud=None):
        fine = np.load(self.dir / d / "fine.npy", mmap_mode="r")
        clear = np.load(self.dir / d / "masks.npy", mmap_mode="r")[1].astype(bool)
        if extra_cloud is not None:
            clear = clear & ~extra_cloud
        f = {}
        for i, n in enumerate(("ALBEDO", "NDVI")):
            cur = np.asarray(fine[self.ch[n]], np.float32)
            fill = np.asarray(self.comp[1 if n == "NDVI" else 0], np.float32) if self.comp is not None else cur
            f[n] = np.where(clear, cur, fill)
        for n in ("VV", "VH", "XPR", "MS"):
            f[n] = np.asarray(fine[self.ch[n]], np.float32)
        f["dem"], f["slope"] = np.asarray(self.static[0], np.float32), np.asarray(self.static[1], np.float32)
        return f

    def _coarse(self, field):
        m = self.local >= 0
        s = np.bincount(self.local[m], weights=field[m], minlength=self.counts.size)
        with np.errstate(invalid="ignore", divide="ignore"):
            return s / self.counts

    def _modis_fields(self, d):
        m = np.load(self.dir / d / "modis.npz")
        lst = np.where(m["q"] > 0, self.a + self.b * m["lst"] + C.harmonisation_offset(self.h_json, d), np.nan)
        loc = self.local
        nearest = np.where(loc >= 0, lst[np.maximum(loc, 0)], np.nan).astype(np.float32)
        sig = 0.4 * 926.6 / self.grid["fine_res"]
        v = np.isfinite(nearest)
        num = gaussian_filter(np.where(v, nearest, 0), sig)
        den = gaussian_filter(v.astype(np.float32), sig)
        with np.errstate(invalid="ignore", divide="ignore"):
            smooth = np.where(v, num / den, np.nan).astype(np.float32)
        return lst, nearest, smooth

    @staticmethod
    def _doy(d):
        t = 2 * np.pi * (np.datetime64(d) - np.datetime64(d[:4] + "-01-01")).astype(int) / 365.25
        return np.float32(np.sin(t)), np.float32(np.cos(t))

    def _ls_X(self, f, smooth, d, sel):
        s, c = self._doy(d)
        cols = [f[k].ravel()[sel] for k in FEATS] + [smooth.ravel()[sel]]
        n = len(sel)
        return np.stack(cols + [np.full(n, s), np.full(n, c)], 1)

    def fit_landsat_rf(self, train_rows, tile, n_max=300_000, holdout=None):
        """Fit rf_landsat on the training tile-dates of one CV fold (100 m samples)."""
        from collections import defaultdict
        from sklearn.ensemble import RandomForestRegressor
        holdout = holdout or (lambda d: False)
        f = int(self.grid["coarse_res"] // self.grid["fine_res"])
        H, W = self.grid["shape"]
        by_date = defaultdict(list)
        for r in train_rows:
            if (self.dir / r["date"] / "landsat.npy").exists() and not holdout(r["date"]):
                by_date[r["date"]].append((int(r["row"]), int(r["col"])))
        rng = np.random.default_rng(self.seed)
        Xs, ys = [], []
        per = max(1000, n_max // max(1, len(by_date)))
        for d, wins in by_date.items():
            ls = np.load(self.dir / d / "landsat.npy")
            cells = np.zeros((H // f, W // f), bool)
            for r0, c0 in wins:
                cells[r0 // f:(r0 + tile) // f, c0 // f:(c0 + tile) // f] = True
            ok = cells & (ls[2] > 0) & np.isfinite(ls[0])
            if ok.sum() < 20:
                continue
            feats = self._features(d)
            _, _, smooth = self._modis_fields(d)
            blk = lambda a: np.nanmean(a[:H // f * f, :W // f * f].reshape(H // f, f, W // f, f), (1, 3))
            fb = {k: blk(v) for k, v in feats.items()}
            sm = blk(smooth)
            idx = np.flatnonzero(ok.ravel() & np.isfinite(sm.ravel()))
            idx = rng.choice(idx, min(per, len(idx)), replace=False)
            Xs.append(self._ls_X(fb, sm, d, idx))
            ys.append(ls[0].ravel()[idx])
        if not Xs:
            self.ls_rf = None
            return 0
        X, y = np.concatenate(Xs), np.concatenate(ys)
        good = np.all(np.isfinite(X), 1) & np.isfinite(y)
        self.ls_rf = RandomForestRegressor(n_estimators=self.rf_trees, min_samples_leaf=5, max_depth=24,
                                           n_jobs=-1, random_state=self.seed).fit(X[good], y[good])
        return int(good.sum())

    def run(self, d, region=None, extra_cloud=None, methods=("modis_nearest", "modis_smooth", "tsharp", "rf"),
            coarse_override=None):
        """Returns {method: [H,W] float32} (NaN outside `region` or where MODIS is missing).
        coarse_override: (lst, q) vectors replacing the day's MODIS (Wald test); used as given."""
        H, W = self.grid["shape"]
        region = np.ones((H, W), bool) if region is None else region
        if coarse_override is not None:
            lst = np.where(coarse_override[1] > 0, coarse_override[0], np.nan)
        else:
            m = np.load(self.dir / d / "modis.npz")
            lst = np.where(m["q"] > 0, self.a + self.b * m["lst"] + C.harmonisation_offset(self.h_json, d), np.nan)
        loc = self.local
        nearest = np.where(loc >= 0, lst[np.maximum(loc, 0)], np.nan).astype(np.float32)
        out = {}
        if "modis_nearest" in methods:
            out["modis_nearest"] = np.where(region, nearest, np.nan)
        if "modis_smooth" in methods:
            sig = 0.4 * 926.6 / self.grid["fine_res"]
            v = np.isfinite(nearest)
            num = gaussian_filter(np.where(v, nearest, 0), sig)
            den = gaussian_filter(v.astype(np.float32), sig)
            with np.errstate(invalid="ignore", divide="ignore"):
                out["modis_smooth"] = np.where(region & v, num / den, np.nan).astype(np.float32)
        if not ({"tsharp", "rf", "rf_landsat"} & set(methods)):
            return out
        f = self._features(d, extra_cloud)
        if "rf_landsat" in methods and self.ls_rf is not None and coarse_override is None:
            _, _, smooth = self._modis_fields(d)
            rows_all = np.flatnonzero(region.ravel() & np.isfinite(smooth.ravel()))
            pred = np.full(H * W, np.nan, np.float32)
            for s in range(0, len(rows_all), 500_000):
                r = rows_all[s:s + 500_000]
                pred[r] = self.ls_rf.predict(self._ls_X(f, smooth, d, r))
            out["rf_landsat"] = pred.reshape(H, W)
        good = self.interior & np.isfinite(lst)
        if good.sum() < 10:
            return out
        rows = np.flatnonzero(region & (loc >= 0))
        jj = loc.ravel()[rows]
        if "tsharp" in methods:
            nmax = max(np.percentile(f["NDVI"], 99), 0.3)
            fc = lambda ndvi: 1 - (1 - np.clip(ndvi, 0, nmax) / nmax) ** 0.625
            fcc = fc(self._coarse(f["NDVI"]))
            b, a = np.polyfit(fcc[good], lst[good], 1)
            res = lst - (a + b * fcc)
            pred = np.full(H * W, np.nan, np.float32)
            pred[rows] = a + b * fc(f["NDVI"].ravel()[rows]) + res[jj]
            out["tsharp"] = pred.reshape(H, W)
        if "rf" in methods:
            from sklearn.ensemble import RandomForestRegressor
            Xc = np.stack([self._coarse(f[k]) for k in FEATS], 1)
            rf = RandomForestRegressor(n_estimators=self.rf_trees, min_samples_leaf=3, n_jobs=-1,
                                       random_state=self.seed).fit(Xc[good], lst[good])
            res = lst - rf.predict(np.nan_to_num(Xc))
            pred = np.full(H * W, np.nan, np.float32)
            for s in range(0, len(rows), 500_000):
                r = rows[s:s + 500_000]
                X = np.stack([f[k].ravel()[r] for k in FEATS], 1)
                pred[r] = rf.predict(X) + res[loc.ravel()[r]]
            out["rf"] = pred.reshape(H, W)
        return out
