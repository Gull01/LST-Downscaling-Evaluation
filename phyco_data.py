"""
PhyCo-LST — Phase 2: PyTorch Dataset / DataLoader over the tensor-ready arrays.

Each sample is one TILE x TILE window (10 m) on one date. With TILE = 400 the window is
exactly 40 x 40 cells of the 100 m bridge grid. Returned dict of tensors:

  10 m fields (T x T)
  opt            (10,T,T)  normalised S2 reflectance (zeroed where not clear)  -> optical encoder
  sar            (4,T,T)   normalised VV, VH, cross-pol ratio, moisture index -> SAR encoder
  cloud          (1,T,T)   1 - Cloud Score+ cs_cdf (token gate c_j in the fusion)
  opt_clear      (T,T)     bool, clear & valid optical pixel
  opt_clear_tilde(T,T)     bool, clear mask after cloud transplant (== opt_clear if none)
  sar_valid      (T,T)     bool, no layover/shadow
  static         (2,T,T)   normalised DEM, slope
  worldcover     (T,T)     int, ESA WorldCover class (analysis / stratification only)
  albedo, emis, ndvi (1,T,T) physical units -> Q_phys and the aggregation operators; current value
                           where optical is clear, multi-date clear-sky median elsewhere
  albedo_fill, emis_fill, ndvi_fill (1,T,T) the clear-sky median alone (used when optical is masked)
  era5           (5,T,T)   t2m [K], u10, v10 [m/s], ssrd [W m^-2], skt [K] at 10 m pixel centres
  tmod           (1,T,T)   day-of coarse LST: harmonised MODIS, smoothed, ERA5-skin gap-fill [K]
  tmod_valid     (1,T,T)   share of MODIS support behind tmod (0 = pure gap-fill)
  tmod_fill      (1,T,T)   the ERA5-only fallback field (used when MODIS is "removed" in attribution)
  coords         (2,T,T)   x east, y north [m] relative to tile centre -> implicit decoder input
  modis_idx      (T,T)     long, k in [0,K) = which MODIS target the pixel belongs to, -1 otherwise

  100 m bridge fields (T/10 x T/10)
  landsat_lst    (t,t)     Landsat ST moved to the MODIS overpass time [K]
  landsat_unc    (t,t)     Landsat ST uncertainty [K]
  landsat_valid  (t,t)     bool (all False on dates without Landsat, and on hold-out dates
                           unless use_holdout_landsat=True)
  teacher_mu     (t,t)     Stage-1 teacher ensemble mean [K]   (written in Phase 3; zeros before)
  teacher_sigma  (t,t)     Stage-1 teacher ensemble spread [K]
  has_landsat, has_teacher ()  bool
  s1_dt, s2_dt   ()        days between the MODIS date and the S1 / S2 acquisition

  MODIS targets (padded to KMAX)
  modis_lst      (KMAX,)   MODIS LST harmonised to the Landsat scale [K] (raw if no harmonisation.json)
  modis_lst_raw  (KMAX,)   MODIS LST as delivered [K]
  modis_q        (KMAX,)   QC weight q_J (0 for padding)
  modis_mask     (KMAX,)   bool, real target
  meta           date, row, col, s1_pass, holdout

Only MODIS pixels whose whole footprint falls inside the tile are used as targets,
so the aggregation A_J[T] in L_MODIS never sees a truncated footprint.

Optional physics-consistent augmentation: flips and 90° rotations transform the wind
vector with the scene (east-west flip -> u -> -u, etc.), so the advection term in
L_PDE stays valid; 10 m and 100 m fields are transformed identically. SAR has a fixed
look direction, so keep augment=False for headline runs and report it as an ablation.
"""
import csv
import json
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter, map_coordinates
from torch.utils.data import DataLoader, Dataset

import config as C

OPT = C.S2_BANDS
SAR = ["VV", "VH", "XPR", "MS"]


class PhyCoTiles(Dataset):
    def __init__(self, array_dir=C.ARRAY_DIR, rows=None, augment=False, transplant_prob=0.0,
                 kmax=C.KMAX_MODIS, use_holdout_landsat=False, harmonise=True, seed=None,
                 teacher_name="teacher", stats_path=None, harmonisation_path=None, pos_offset=0.0,
                 landsat_frac=1.0):
        """stats_path / harmonisation_path: use another city's normalisation and MODIS->Landsat map
        (zero-shot transfer: the target city's Landsat must not be touched). pos_offset [m] separates
        cities in the contrastive same-ground exclusion when several cities are trained together.
        landsat_frac < 1: keep the 100 m Landsat supervision on only that share of the dates (a fixed,
        seed-independent subset, so every variant sees exactly the same labels) — the data-efficiency
        experiment: does the PDE term substitute for scarce fine-scale labels? Evaluation is never
        subsetted; only training datasets pass landsat_frac."""
        self.dir = Path(array_dir)
        self.grid = json.load(open(self.dir / "grid.json"))
        self.stats = json.load(open(stats_path or self.dir / "stats.json"))
        self.pos_offset = float(pos_offset)
        self.T = self.grid["tile"]
        self.f = self.grid["coarse_res"] // self.grid["fine_res"]
        assert self.T % self.f == 0, "tile must be a whole number of 100 m cells"
        self.ch = {n: i for i, n in enumerate(self.grid["fine_channels"])}
        self.static = np.load(self.dir / "static.npy", mmap_mode="r")
        self.worldcover = np.load(self.dir / "worldcover.npy", mmap_mode="r")
        self.local = np.load(self.dir / "modis_local.npy", mmap_mode="r")
        cp = self.dir / "clear_composite.npy"
        self.comp = np.load(cp, mmap_mode="r") if cp.exists() else None
        self.teacher_name = teacher_name
        mw = self.grid["modis_window"]
        self.n_modis = mw["height"] * mw["width"]
        self.full = {k: np.asarray(v, dtype=np.int64)
                     for k, v in json.load(open(self.dir / "window_full_ids.json")).items()}

        # Step-0 harmonisation: per-MODIS-pixel affine map onto the Landsat scale
        self.h_a = np.zeros(self.n_modis, np.float32)
        self.h_b = np.ones(self.n_modis, np.float32)
        self.h_json = None
        hpath = Path(harmonisation_path) if harmonisation_path else self.dir / "harmonisation.json"
        if harmonise and hpath.exists():
            h = self.h_json = json.load(open(hpath))
            cls = np.load(self.dir / "modis_class.npy")
            for j in range(self.n_modis):
                p = h["classes"].get(str(int(cls[j])), h["global_fit"])
                self.h_a[j], self.h_b[j] = p["a"], p["b"]
        self.harmonised = harmonise and hpath.exists()

        if rows is None:
            with open(self.dir / "tiles.csv") as fh:
                rows = list(csv.DictReader(fh))
        self.rows = [dict(r, row=int(r["row"]), col=int(r["col"]), holdout=int(r.get("holdout", 0)))
                     for r in rows]
        self.landsat_dates = None
        if landsat_frac < 1.0:
            have = sorted({r["date"] for r in self.rows} & {p.parent.name for p in self.dir.glob("*/landsat.npy")})
            k = max(1, int(round(landsat_frac * len(have))))
            order = np.random.default_rng(20261028).permutation(len(have))     # fixed across variants/seeds
            self.landsat_dates = {have[i] for i in order[:k]}
            print(f"landsat_frac {landsat_frac}: 100 m supervision on {k}/{len(have)} dates")
        self.by_window = {}
        for r in self.rows:
            self.by_window.setdefault((r["row"], r["col"]), []).append(r["date"])
        self.augment, self.p_tr, self.kmax = augment, transplant_prob, kmax
        self.use_holdout_landsat = use_holdout_landsat
        self.rng = np.random.default_rng(seed)
        self._cache = {}
        self._mu = lambda names: np.array([self.stats[n]["mean"] for n in names], np.float32)[:, None, None]
        self._sd = lambda names: np.array([self.stats[n]["std"] for n in names], np.float32)[:, None, None]

    # -------------------------------------------------------------- cached per-date arrays
    def _date(self, d):
        if d not in self._cache:  # fine/masks are memory-mapped; the rest is small
            dd = self.dir / d
            m = np.load(dd / "modis.npz")
            self._cache[d] = dict(
                fine=np.load(dd / "fine.npy", mmap_mode="r"),
                masks=np.load(dd / "masks.npy", mmap_mode="r"),
                lst=m["lst"], q=m["q"], era5=np.load(dd / "era5.npy"),
                h_off=C.harmonisation_offset(self.h_json, d),
                landsat=np.load(dd / "landsat.npy") if (dd / "landsat.npy").exists() else None,
                teacher=(np.load(dd / f"{self.teacher_name}.npy")
                         if (dd / f"{self.teacher_name}.npy").exists() else None))
            self._cache[d]["tmod"] = self._coarse_field(self._cache[d])
        return self._cache[d]

    def _coarse_field(self, D):
        """Day-of coarse LST as a smooth 100 m field: harmonised MODIS at each 100 m cell centre,
        gaps (cloud / bad QC) filled with ERA5-Land skin temperature + the scene's median MODIS-skin
        offset, then Gaussian-smoothed (σ = half a MODIS pixel). Returns (3,h,w):
        [field, MODIS support (0-1), ERA5-only fallback field]."""
        f = self.f
        loc = np.asarray(self.local[f // 2::f, f // 2::f], dtype=np.int64)
        val = np.where(D["q"] > 0, self.h_a + self.h_b * D["lst"] + D.get("h_off", 0.0), np.nan)
        field = np.where(loc >= 0, val[np.maximum(loc, 0)], np.nan)
        era5 = D["era5"]
        skt = era5[4] if era5.shape[0] > 4 else era5[0]
        ok = np.isfinite(field)
        off = float(np.nanmedian(field - skt)) if ok.any() else 0.0
        fill = skt + off
        sig = 0.5 * C.MODIS_PIX / self.grid["coarse_res"]
        g = lambda a: gaussian_filter(a.astype(np.float64), sig, mode="nearest")
        return np.stack([g(np.where(ok, field, fill)), g(ok.astype(float)), g(fill)]).astype(np.float32)

    def _era5_window(self, era5, r0, c0):
        T, f = self.T, self.f
        ii, jj = np.meshgrid(np.arange(T), np.arange(T), indexing="ij")
        ci = (r0 + ii + 0.5) / f - 0.5          # fine pixel centre -> coarse index space
        cj = (c0 + jj + 0.5) / f - 0.5
        return np.stack([map_coordinates(b, [ci, cj], order=1, mode="nearest") for b in era5]).astype(np.float32)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        d, r0, c0, T, f = r["date"], r["row"], r["col"], self.T, self.f
        D = self._date(d)
        win = (slice(r0, r0 + T), slice(c0, c0 + T))
        cwin = (slice(r0 // f, (r0 + T) // f), slice(c0 // f, (c0 + T) // f))
        t = T // f
        fine = np.asarray(D["fine"][(slice(None),) + win], dtype=np.float32)
        masks = np.asarray(D["masks"][(slice(None),) + win]).astype(bool)
        s2_valid, opt_clear, sar_valid = masks

        opt = (fine[[self.ch[b] for b in OPT]] - self._mu(OPT)) / self._sd(OPT)
        opt *= opt_clear[None]
        sar = (fine[[self.ch[b] for b in SAR]] - self._mu(SAR)) / self._sd(SAR)
        sar *= sar_valid[None]
        st = np.asarray(self.static[(slice(None),) + win], dtype=np.float32)
        st = (st - self._mu(["dem", "slope"])) / self._sd(["dem", "slope"])
        st[~np.isfinite(st) | (np.abs(st) > 50)] = 0.0

        # cloud transplant: a real cloud mask from another date, same window (trains L_cons)
        clear_tilde = opt_clear.copy()
        if self.p_tr > 0 and self.rng.random() < self.p_tr:
            others = [o for o in self.by_window[(r0, c0)] if o != d]
            if others:
                d2 = others[self.rng.integers(len(others))]
                clear_tilde &= np.asarray(self._date(d2)["masks"][(1,) + win]).astype(bool)

        # MODIS targets fully inside this tile, re-indexed 0..K-1, harmonised to the Landsat scale
        ids = self.full.get(f"{r0}_{c0}", np.zeros(0, np.int64))
        ids = ids[(D["q"][ids] > 0)][: self.kmax]
        lut = np.full(self.n_modis, -1, np.int64)
        lut[ids] = np.arange(len(ids))
        loc = np.asarray(self.local[win], dtype=np.int64)
        midx = np.where(loc >= 0, lut[np.maximum(loc, 0)], -1)
        K = len(ids)
        lst_raw = np.zeros(self.kmax, np.float32); lst_raw[:K] = D["lst"][ids]
        lst = np.zeros(self.kmax, np.float32); lst[:K] = self.h_a[ids] + self.h_b[ids] * D["lst"][ids] + D["h_off"]
        q = np.zeros(self.kmax, np.float32); q[:K] = D["q"][ids]
        mmask = np.zeros(self.kmax, bool); mmask[:K] = True

        # 100 m bridge targets
        use_ls = (D["landsat"] is not None and (not r["holdout"] or self.use_holdout_landsat)
                  and (self.landsat_dates is None or d in self.landsat_dates))
        if use_ls:
            ls = D["landsat"][(slice(None),) + cwin]
            ls_lst, ls_unc, ls_valid = ls[0].copy(), ls[1].copy(), ls[2] > 0
        else:
            ls_lst, ls_unc, ls_valid = (np.zeros((t, t), np.float32), np.zeros((t, t), np.float32),
                                        np.zeros((t, t), bool))
        if D["teacher"] is not None:
            th = D["teacher"][(slice(None),) + cwin]
            t_mu, t_sd = th[0].astype(np.float32), th[1].astype(np.float32)
        else:
            t_mu, t_sd = np.zeros((t, t), np.float32), np.zeros((t, t), np.float32)

        era5 = self._era5_window(D["era5"], r0, c0)
        tm = self._era5_window(D["tmod"], r0, c0)                    # (3,T,T) at 10 m centres
        half = T / 2
        ii, jj = np.meshgrid(np.arange(T), np.arange(T), indexing="ij")
        coords = np.stack([(jj + 0.5 - half), -(ii + 0.5 - half)]).astype(np.float32) * self.grid["fine_res"]

        g = lambda n: fine[self.ch[n]][None]
        # optical-derived physics fields: current value where clear, clear-sky composite elsewhere
        if self.comp is not None:
            comp = np.asarray(self.comp[(slice(None),) + win], dtype=np.float32)
        else:
            comp = np.stack([g("ALBEDO")[0], g("NDVI")[0], g("EMIS")[0]])
        fill = {n: comp[i][None] for i, n in enumerate(("ALBEDO", "NDVI", "EMIS"))}
        best = {n: np.where(opt_clear[None], g(n), fill[n]) for n in fill}
        spatial = dict(opt=opt, sar=sar, cloud=1.0 - g("CS"), static=st,
                       albedo=best["ALBEDO"], emis=best["EMIS"], ndvi=best["NDVI"],
                       albedo_fill=fill["ALBEDO"], emis_fill=fill["EMIS"], ndvi_fill=fill["NDVI"], era5=era5,
                       tmod=tm[0:1], tmod_valid=tm[1:2], tmod_fill=tm[2:3],
                       opt_clear=opt_clear, opt_clear_tilde=clear_tilde, sar_valid=sar_valid,
                       worldcover=np.asarray(self.worldcover[win]).astype(np.int64), modis_idx=midx,
                       landsat_lst=ls_lst, landsat_unc=ls_unc, landsat_valid=ls_valid,
                       teacher_mu=t_mu, teacher_sigma=t_sd)
        if self.augment:
            spatial = self._augment(spatial)

        out = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in spatial.items()}
        out.update(coords=torch.from_numpy(coords), modis_lst=torch.from_numpy(lst),
                   modis_lst_raw=torch.from_numpy(lst_raw), modis_q=torch.from_numpy(q),
                   modis_mask=torch.from_numpy(mmask),
                   has_landsat=torch.tensor(bool(use_ls and ls_valid.any())),
                   has_teacher=torch.tensor(D["teacher"] is not None),
                   s1_dt=torch.tensor(float(r.get("s1_dt", 0) or 0)),
                   s2_dt=torch.tensor(float(r.get("s2_dt", 0) or 0)),
                   meta=dict(date=d, row=r0, col=c0, s1_pass=r.get("s1_pass", ""), holdout=r["holdout"],
                             city=self.dir.parent.name, offset=self.pos_offset))
        return out

    # -------------------------------------------------------------- augmentation
    def _augment(self, s):
        """Flip / rotate every spatial field (10 m and 100 m alike) and transform the wind
        vector with it. Axes: rows = south-ward, cols = east-ward. u = eastward, v = northward."""
        def apply(fn):
            for k in s:
                s[k] = fn(s[k])
        if self.rng.random() < 0.5:                       # east-west mirror
            apply(lambda a: a[..., ::-1])
            s["era5"][1] *= -1
        if self.rng.random() < 0.5:                       # north-south mirror
            apply(lambda a: a[..., ::-1, :])
            s["era5"][2] *= -1
        k = int(self.rng.integers(4))                     # k x 90° counter-clockwise
        if k:
            apply(lambda a: np.rot90(a, k, axes=(-2, -1)))
            u, v = s["era5"][1].copy(), s["era5"][2].copy()
            for _ in range(k):
                u, v = -v, u                              # CCW rotation of (u, v)
            s["era5"][1], s["era5"][2] = u, v
        return s


def collate(batch):
    out = {k: torch.stack([b[k] for b in batch]) for k in batch[0] if k != "meta"}
    out["meta"] = [b["meta"] for b in batch]
    return out


def make_loader(ds, batch_size=8, shuffle=True, num_workers=0, **kw):
    """num_workers > 0 works on Windows only under `if __name__ == "__main__":`."""
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                      collate_fn=collate, pin_memory=torch.cuda.is_available(), **kw)


if __name__ == "__main__":
    ds = PhyCoTiles(transplant_prob=0.5, augment=False, seed=0)
    print(f"{len(ds)} tiles, {len({r['date'] for r in ds.rows})} dates, "
          f"harmonised MODIS: {ds.harmonised}")
    b = next(iter(make_loader(ds, batch_size=4)))
    for k, v in b.items():
        if torch.is_tensor(v):
            print(f"  {k:16s} {tuple(v.shape)} {v.dtype}")
    print("  MODIS targets per tile:", b["modis_mask"].sum(1).tolist())
    print("  Landsat cells per tile:", b["landsat_valid"].flatten(1).sum(1).tolist())
