"""
PhyCo-LST — Phase 4: evaluation metrics and geostatistics (NumPy only).

  sums / from_sums      exact pooled metrics from per-tile sufficient statistics
  basic                 n, bias, RMSE, MAE, ubRMSE, r, R²
  morans_i              global Moran's I of a gridded field (rook contiguity)
  grad_corr, std_ratio  sharpness: does the prediction keep the reference's spatial gradients/contrast?
  radiance_agg          (Σ ε T⁴ / Σ ε)^(1/4) per target index (ECOSTRESS / MODIS footprints)
  empirical_variogram, fit_exponential   range of spatial autocorrelation -> CV block size
"""
import numpy as np
from scipy.optimize import curve_fit

# figure palette (validated with the dataviz validator, light mode): groups in fixed order
GROUP_COLORS = {"optical": "#2a78d6", "sar": "#eb6834", "terrain": "#1baf7a", "forcing": "#eda100", "modis": "#e87ba4"}
DIVERGING = ("#2a78d6", "#f0efec", "#e34948")   # blue - neutral gray - red
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"

SUM_KEYS = ("n", "sd", "sdd", "sp", "spp", "sr", "srr", "spr")


def sums(pred, ref):
    p, r = np.asarray(pred, np.float64).ravel(), np.asarray(ref, np.float64).ravel()
    ok = np.isfinite(p) & np.isfinite(r)
    p, r = p[ok], r[ok]
    d = p - r
    return dict(n=int(ok.sum()), sd=d.sum(), sdd=(d * d).sum(), sp=p.sum(), spp=(p * p).sum(),
                sr=r.sum(), srr=(r * r).sum(), spr=(p * r).sum())


def from_sums(s):
    n = s["n"]
    if n < 2:
        return dict(n=n, bias=np.nan, rmse=np.nan, mae=np.nan, ubrmse=np.nan, r=np.nan, r2=np.nan)
    bias = s["sd"] / n
    rmse = np.sqrt(s["sdd"] / n)
    vp = s["spp"] / n - (s["sp"] / n) ** 2
    vr = s["srr"] / n - (s["sr"] / n) ** 2
    cov = s["spr"] / n - (s["sp"] / n) * (s["sr"] / n)
    r = cov / np.sqrt(vp * vr) if vp > 0 and vr > 0 else np.nan
    r2 = 1 - (s["sdd"] / n) / vr if vr > 0 else np.nan
    return dict(n=n, bias=bias, rmse=rmse, mae=np.nan, ubrmse=np.sqrt(max(rmse ** 2 - bias ** 2, 0)), r=r, r2=r2)


def basic(pred, ref):
    out = from_sums(sums(pred, ref))
    p, r = np.asarray(pred, float).ravel(), np.asarray(ref, float).ravel()
    ok = np.isfinite(p) & np.isfinite(r)
    out["mae"] = float(np.abs(p[ok] - r[ok]).mean()) if ok.any() else np.nan
    return out


def morans_i(z, valid=None):
    """Global Moran's I with binary rook weights; ≈ -1/(N-1) for spatially random residuals."""
    z = np.asarray(z, np.float64)
    v = np.isfinite(z) if valid is None else (valid & np.isfinite(z))
    if v.sum() < 10:
        return np.nan
    zc = np.where(v, z - z[v].mean(), 0.0)
    num, wsum = 0.0, 0
    for dy, dx in ((0, 1), (1, 0)):
        H, W = zc.shape
        a, b = zc[:H - dy, :W - dx], zc[dy:, dx:]
        m = v[:H - dy, :W - dx] & v[dy:, dx:]
        num += 2 * (a * b)[m].sum()
        wsum += 2 * m.sum()
    den = (zc[v] ** 2).sum()
    return float(v.sum() / wsum * num / den) if wsum and den > 0 else np.nan


def _gmag(f):
    gy, gx = np.gradient(np.asarray(f, np.float64))
    return np.hypot(gx, gy)


def grad_corr(pred, ref, valid):
    """Pearson r between gradient magnitudes (only where the 3x3 neighbourhood is valid)."""
    from scipy.ndimage import binary_erosion
    v = binary_erosion(valid & np.isfinite(pred) & np.isfinite(ref))
    if v.sum() < 10:
        return np.nan
    a, b = _gmag(np.where(np.isfinite(pred), pred, 0))[v], _gmag(np.where(np.isfinite(ref), ref, 0))[v]
    return float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else np.nan


def std_ratio(pred, ref, valid):
    v = valid & np.isfinite(pred) & np.isfinite(ref)
    return float(np.std(pred[v]) / np.std(ref[v])) if v.sum() > 2 and np.std(ref[v]) > 0 else np.nan


def radiance_agg(T, emis, idx, n):
    """Radiance-consistent mean of T per target index in [0, n); returns agg [n], pixel count [n]."""
    m = (idx >= 0) & np.isfinite(T)
    i = idx[m]
    rad = np.bincount(i, weights=emis[m] * (T[m] / 300.0) ** 4, minlength=n)
    den = np.bincount(i, weights=emis[m], minlength=n)
    cnt = np.bincount(i, minlength=n)
    with np.errstate(invalid="ignore", divide="ignore"):
        agg = 300.0 * (rad / den) ** 0.25
    return agg, cnt


# =============================================================== variogram
def empirical_variogram(fields, res, max_lag, n_pairs=400_000, bin_w=None, seed=0):
    """fields: list of (2-D array, valid mask) on a grid of spacing `res` [m]; each field is
    de-meaned separately (pooling across dates removes date-level offsets)."""
    rng = np.random.default_rng(seed)
    bin_w = bin_w or res
    lags, sq = [], []
    per = max(1, n_pairs // max(1, len(fields)))
    for z, v in fields:
        ii, jj = np.nonzero(v & np.isfinite(z))
        if len(ii) < 50:
            continue
        vals = z[ii, jj] - z[ii, jj].mean()
        a, b = rng.integers(len(ii), size=per), rng.integers(len(ii), size=per)
        d = np.hypot(ii[a] - ii[b], jj[a] - jj[b]) * res
        k = (d > 0) & (d <= max_lag)
        lags.append(d[k])
        sq.append(0.5 * (vals[a] - vals[b])[k] ** 2)
    if not lags:
        return np.array([]), np.array([]), np.array([])
    lags, sq = np.concatenate(lags), np.concatenate(sq)
    edges = np.arange(0, max_lag + bin_w, bin_w)
    k = np.digitize(lags, edges) - 1
    h, g, n = [], [], []
    for b in range(len(edges) - 1):
        s = k == b
        if s.sum() >= 30:
            h.append(lags[s].mean()); g.append(sq[s].mean()); n.append(s.sum())
    return np.array(h), np.array(g), np.array(n)


def exp_model(h, nugget, sill, a):
    """Exponential model with *practical* range a (95% of the sill reached at h = a)."""
    return nugget + sill * (1 - np.exp(-3 * h / a))


def fit_exponential(h, g, n, max_range):
    p0 = [max(g.min(), 0), max(g.max() - g.min(), 1e-6), max(h.max() / 3, 1.0)]
    popt, _ = curve_fit(exp_model, h, g, p0=p0, sigma=1 / np.sqrt(n),
                        bounds=([0, 0, 1.0], [np.inf, np.inf, max_range]), maxfev=20000)
    return dict(nugget=float(popt[0]), sill=float(popt[1]), range=float(popt[2]))
