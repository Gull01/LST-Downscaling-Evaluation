"""
PhyCo-LST - offline significance analysis (CPU, no GPU, no arrays needed).

Every number the paper claims gets a 95 % confidence interval, and every comparison between
two methods gets a *paired* interval. This is the step that decides which findings are real
and which sit inside run-to-run noise (~0.03-0.05 K on this setup).

    python 11_analysis.py results_main/islamabad/cv_tiles.csv --out analysis_main
    python 11_analysis.py "bundles/**/cv_tiles.csv" --ref phyco_student:full --unit date

Why a *cluster* bootstrap: tiles on the same date share an atmosphere, a MODIS granule and a
Landsat scene, so they are nowhere near independent. Resampling individual tiles would shrink
the intervals by roughly sqrt(tiles-per-date) and make everything look significant. The honest
unit is the acquisition date (default); --unit block resamples spatial blocks instead, and
--unit tile exists only to show how much the naive choice would flatter us.

cv_tiles.csv stores per-tile sufficient statistics (n, sd, sdd, sp, spp, sr, srr, spr), so a
resample is an exact re-aggregation, not an approximation. Each draw is therefore a row of
multinomial counts over units times the per-unit statistics matrix - the whole bootstrap is a
single matrix product per method, which keeps it fast on the full result set.
"""
import argparse
import csv
import glob
import json
import os
from collections import defaultdict

import numpy as np

SUM_KEYS = ("n", "sd", "sdd", "sp", "spp", "sr", "srr", "spr")
METRICS = {"ls": ("rmse", "bias", "ubrmse", "r2"), "eco": ("rmse", "bias", "ubrmse", "r2")}
PLAIN = ("modis_rmse", "ls_gradcorr", "ls_stdratio", "ls_moran", "pde_abs")


def metrics(S):
    """Vectorised RMSE / bias / ubRMSE / r2 from an (..., 8) array of summed sufficient stats."""
    S = np.atleast_2d(np.asarray(S, float))
    n = S[:, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        bias = S[:, 1] / n
        mse = S[:, 2] / n
        var_p = np.maximum(S[:, 4] / n - (S[:, 3] / n) ** 2, 0.0)
        var_r = np.maximum(S[:, 6] / n - (S[:, 5] / n) ** 2, 0.0)
        cov = S[:, 7] / n - (S[:, 3] / n) * (S[:, 5] / n)
        r = np.where((var_p > 0) & (var_r > 0), cov / np.sqrt(var_p * var_r), np.nan)
        out = dict(n=n, bias=bias, rmse=np.sqrt(np.maximum(mse, 0)),
                   ubrmse=np.sqrt(np.maximum(mse - bias ** 2, 0.0)), r=r, r2=r * r)
    bad = n < 2
    for k in ("bias", "rmse", "ubrmse", "r", "r2"):
        out[k] = np.where(bad, np.nan, out[k])
    return out


def fnum(v):
    try:
        x = float(v)
        return x if np.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def load(patterns):
    rows, files = [], []
    for pat in patterns:
        files += sorted(glob.glob(pat, recursive=True))
    if not files:
        raise SystemExit(f"no cv_tiles.csv matched: {patterns}")
    for f in files:
        with open(f, newline="") as fh:
            rows += list(csv.DictReader(fh))
    print(f"loaded {len(rows)} tile records from {len(files)} file(s)")
    return rows


def unit_key(r, unit, block_px):
    if unit == "date":
        return r.get("date", "")
    if unit == "tile":
        return (r.get("date", ""), r.get("row", ""), r.get("col", ""))
    row, col = fnum(r.get("row")) or 0.0, fnum(r.get("col")) or 0.0
    return (int(row // block_px), int(col // block_px))


def pack(recs, uidx):
    """Per-unit sums: {pre: (U,8)} for the metric families, {key: (U,2)} for tile-mean columns."""
    U = len(uidx)
    S = {pre: np.zeros((U, len(SUM_KEYS))) for pre in METRICS}
    P = {k: np.zeros((U, 2)) for k in PLAIN}
    for r, u in recs:
        i = uidx[u]
        for pre in METRICS:
            for j, k in enumerate(SUM_KEYS):
                v = fnum(r.get(f"{pre}_{k}"))
                if v is not None:
                    S[pre][i, j] += v
        for k in PLAIN:
            v = fnum(r.get(k))
            if v is not None:
                P[k][i, 0] += v
                P[k][i, 1] += 1
    return S, P


def ci(a, lo=2.5, hi=97.5):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    if a.size < 10:
        return float("nan"), float("nan")
    return float(np.percentile(a, lo)), float(np.percentile(a, hi))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+", help="cv_tiles.csv path(s) or glob(s)")
    ap.add_argument("--out", default="analysis")
    ap.add_argument("--unit", default="date", choices=["date", "block", "tile"],
                    help="cluster-bootstrap resampling unit (default: acquisition date)")
    ap.add_argument("--block-px", type=int, default=1200)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--ref", default=None, help="method to compare against (default: the *:full one)")
    ap.add_argument("--split-by", default="mode,fold")
    ap.add_argument("--seed", type=int, default=20261029)
    a = ap.parse_args()

    rows = load(a.csv)
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    cols = [c for c in a.split_by.split(",") if c]

    experiments = defaultdict(lambda: defaultdict(list))
    for r in rows:
        experiments[tuple(r.get(c, "") for c in cols)][r.get("method", "?")].append(r)

    summary, pairwise = [], []
    for exp, by_method in sorted(experiments.items()):
        label = " ".join(f"{c}={v}" for c, v in zip(cols, exp) if v != "")
        ref = a.ref or next((m for m in sorted(by_method) if m.endswith(":full")), None)
        tagged = {m: [(r, unit_key(r, a.unit, a.block_px)) for r in rs] for m, rs in by_method.items()}
        units = sorted({u for rs in tagged.values() for _, u in rs}, key=repr)
        if len(units) < 3:
            print(f"-- {label}: only {len(units)} {a.unit}(s); intervals would be meaningless, skipped")
            continue
        uidx = {u: i for i, u in enumerate(units)}
        U = len(units)
        # one shared set of draws, so differences between methods stay paired
        counts = rng.multinomial(U, np.full(U, 1.0 / U), size=a.n_boot).astype(float)
        print(f"-- {label}: {len(by_method)} methods, {U} {a.unit}(s), ref={ref}")

        boot, point = {}, {}
        for m, recs in tagged.items():
            S, P = pack(recs, uidx)
            boot[m] = {pre: metrics(counts @ S[pre]) for pre in METRICS}
            point[m] = {pre: metrics(S[pre].sum(0, keepdims=True)) for pre in METRICS}
            pb, pp = {}, {}
            for k in PLAIN:
                tot = counts @ P[k]
                with np.errstate(divide="ignore", invalid="ignore"):
                    pb[k] = np.where(tot[:, 1] > 0, tot[:, 0] / tot[:, 1], np.nan)
                s = P[k].sum(0)
                pp[k] = s[0] / s[1] if s[1] > 0 else float("nan")
            boot[m]["plain"], point[m]["plain"] = pb, pp

            row = dict(zip(cols, exp), method=m, tiles=len(recs), units=U)
            for pre, mets in METRICS.items():
                row[f"{pre}_n"] = int(point[m][pre]["n"][0])
                for k in mets:
                    lo, hi = ci(boot[m][pre][k])
                    row[f"{pre}_{k}"] = float(point[m][pre][k][0])
                    row[f"{pre}_{k}_lo"], row[f"{pre}_{k}_hi"] = lo, hi
            for k in PLAIN:
                lo, hi = ci(pb[k])
                row[k], row[f"{k}_lo"], row[f"{k}_hi"] = pp[k], lo, hi
            summary.append(row)

        if ref and ref in boot:
            for m in sorted(boot):
                if m == ref:
                    continue
                pairs = [(pre, k) for pre in METRICS for k in ("rmse", "bias")]
                pairs += [("plain", k) for k in PLAIN]
                for pre, k in pairs:
                    if True:
                        d = np.asarray(boot[m][pre][k], float) - np.asarray(boot[ref][pre][k], float)
                        d = d[np.isfinite(d)]
                        if d.size < 10:
                            continue
                        lo, hi = ci(d)
                        pm, pr = point[m][pre], point[ref][pre]
                        pt = float((pm[k] if pre == "plain" else pm[k][0])
                                   - (pr[k] if pre == "plain" else pr[k][0]))
                        pairwise.append(dict(zip(cols, exp), reference=ref, method=m,
                                             metric=(k if pre == "plain" else f"{pre}_{k}"),
                                             diff=pt, lo=lo, hi=hi,
                                             p_worse_than_ref=float((d > 0).mean()),
                                             significant=bool(lo > 0 or hi < 0)))

    def write(path, rowlist):
        if not rowlist:
            return
        keys = list(dict.fromkeys(k for r in rowlist for k in r))
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rowlist)
        print("wrote", path, f"({len(rowlist)} rows)")

    write(f"{a.out}/bootstrap_ci.csv", summary)
    write(f"{a.out}/bootstrap_pairwise.csv", pairwise)

    with open(f"{a.out}/bootstrap_ci.md", "w") as fh:
        fh.write(f"# Significance analysis\n\nCluster bootstrap, {a.n_boot} draws, resampling unit "
                 f"= **{a.unit}**. Intervals are 95 % percentile intervals.\n")
        for exp in sorted({tuple(r[c] for c in cols) for r in summary}):
            label = " ".join(f"{c}={v}" for c, v in zip(cols, exp) if v != "")
            fh.write(f"\n## {label}\n\n| method | tiles | Landsat RMSE [K] | Landsat bias [K] "
                     f"| ECOSTRESS RMSE [K] | MODIS RMSE [K] | grad r |\n|---|---|---|---|---|---|---|\n")
            for r in [x for x in summary if tuple(x[c] for c in cols) == exp]:
                def c3(k):
                    v, lo, hi = r.get(k), r.get(f"{k}_lo"), r.get(f"{k}_hi")
                    if v is None or not np.isfinite(v):
                        return "-"
                    if lo is None or not np.isfinite(lo):
                        return f"{v:.3f}"
                    return f"{v:.3f} [{lo:.3f}, {hi:.3f}]"
                fh.write(f"| {r['method']} | {r['tiles']} | {c3('ls_rmse')} | {c3('ls_bias')} "
                         f"| {c3('eco_rmse')} | {c3('modis_rmse')} | {c3('ls_gradcorr')} |\n")
        if pairwise:
            fh.write("\n\n## Paired differences (method - reference)\n\nNegative means the method "
                     "beats the reference. `significant` is true only when the 95 % interval excludes\n"
                     "zero; anything else is inside run-to-run noise and must not be described as an\n"
                     "improvement in the paper.\n\n| experiment | method | metric | diff [K] | 95 % CI "
                     "| significant |\n|---|---|---|---|---|---|\n")
            for r in pairwise:
                if r["metric"] not in ("ls_rmse", "eco_rmse", "modis_rmse", "ls_gradcorr"):
                    continue
                label = " ".join(f"{c}={r[c]}" for c in cols if r.get(c, "") != "")
                fh.write(f"| {label} | {r['method']} | {r['metric']} | {r['diff']:+.3f} "
                         f"| [{r['lo']:+.3f}, {r['hi']:+.3f}] | {'**yes**' if r['significant'] else 'no'} |\n")
    print("wrote", f"{a.out}/bootstrap_ci.md")
    json.dump(vars(a), open(f"{a.out}/analysis_args.json", "w"), indent=1)


if __name__ == "__main__":
    main()
