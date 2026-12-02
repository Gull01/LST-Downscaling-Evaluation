"""
PhyCo-LST — the CPU part of the pipeline on a local Windows / Linux PC (no GPU needed).

    conda activate phyco
    python run_local.py                 # all CPU steps for the Islamabad pilot box
    python run_local.py --steps check   # only check the environment and the data folder

Steps (each one is skipped when its output already exists; --force redoes it):
  check     packages + raw GeoTIFFs + manifest present
  arrays    02_build_arrays.py   GeoTIFFs -> data/<city>/arrays           (~10-30 min, ~7 GB)
  harmonise 03_harmonise.py      Step-0 MODIS -> Landsat map (seasonal, mean-unbiased)
  folds     06_cv_folds.py       variogram-sized CV blocks (buffer capped at 2 km for the pilot box)
  baselines 07_run_cv.py --variants ""   all baselines incl. the Landsat-supervised RF on spatial fold 0
  pack      data/<city>/kaggle_upload/  arrays + folds split into <= 1.9 GB zip parts for a Kaggle dataset

Everything printed is also appended to local_run.log (Claude reads that file).
Raw data layout expected:
  data/<city>/raw/*.tif          every GeoTIFF from the Drive export folder(s) (static.tif, fine_*.tif, ...)
  data/<city>/manifest.csv       = MyDrive/PhyCo_LST/manifest_<city>.csv
"""
import argparse
import importlib
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOG = ROOT / "local_run.log"


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def run(args, env):
    log("RUN  python " + " ".join(args))
    t0 = time.time()
    p = subprocess.Popen([sys.executable] + args, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    with open(LOG, "a", encoding="utf-8") as fh:
        for line in p.stdout:
            print(line, end="", flush=True)
            fh.write(line)
    rc = p.wait()
    log(f"EXIT {rc} after {time.time() - t0:.0f} s")
    if rc:
        raise SystemExit(f"step failed: {' '.join(args[:1])} (see {LOG})")


def check(data, raw):
    ok = True
    for mod in ("numpy", "scipy", "rasterio", "pyproj", "sklearn", "matplotlib", "torch"):
        try:
            m = importlib.import_module(mod)
            log(f"OK   {mod} {getattr(m, '__version__', '')}")
        except Exception as e:  # noqa: BLE001
            ok = False
            log(f"MISSING {mod}: {e}")
    tifs = sorted(raw.glob("*.tif"))
    kinds = {k: sum(p.name.startswith(k) for p in tifs) for k in ("static", "fine_", "modis_", "era5_", "landsat_", "eco_")}
    log(f"raw folder {raw}: {len(tifs)} GeoTIFFs {kinds}")
    nested = [p for p in raw.rglob("*.tif") if p.parent != raw]
    if nested:
        ok = False
        log(f"PROBLEM {len(nested)} GeoTIFFs are inside sub-folders (e.g. {nested[0].relative_to(raw)}); "
            f"move them directly into {raw}")
    if not kinds["static"]:
        ok = False
        log("PROBLEM static.tif not found")
    man = data / "manifest.csv"
    log(f"manifest {'found' if man.exists() else 'MISSING'}: {man}")
    ok &= man.exists()
    log("check " + ("passed" if ok else "FAILED"))
    return ok


def pack(data, out, part_gb=1.9):
    """Split arrays/ + folds/ into zip parts (stored, no compression: the arrays barely compress)."""
    out.mkdir(parents=True, exist_ok=True)
    files = [p for d in ("arrays", "folds") for p in sorted((data / d).rglob("*")) if p.is_file()]
    limit, part, size, zf = part_gb * 1024 ** 3, 0, 0, None
    for p in files:
        s = p.stat().st_size
        if zf is None or size + s > limit:
            if zf:
                zf.close()
            part += 1
            size = 0
            zf = zipfile.ZipFile(out / f"phyco_{data.name}_part{part:02d}.zip", "w", zipfile.ZIP_STORED, allowZip64=True)
        zf.write(p, p.relative_to(data))
        size += s
    if zf:
        zf.close()
    total = sum(p.stat().st_size for p in out.glob("*.zip")) / 1024 ** 3
    log(f"packed {len(files)} files into {part} zip part(s), {total:.1f} GB -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", default="islamabad_pilot")
    ap.add_argument("--steps", default="check,arrays,harmonise,folds,baselines")
    ap.add_argument("--n-folds", type=int, default=3)
    ap.add_argument("--buffer-m", default="2000", help="'auto' = variogram range (use for the full city)")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    data = ROOT / "data" / a.city
    raw = data / "raw"
    # tolerate the usual download layouts: GeoTIFFs inside one or more sub-folders of raw/,
    # and a manifest saved as manifest.csv.csv / manifest_<city>.csv
    if raw.exists() and not list(raw.glob("*.tif")):
        subs = sorted({p.parent for p in raw.rglob("*.tif")})
        if len(subs) == 1:
            raw = subs[0]
        elif len(subs) > 1:
            import shutil
            for p in raw.rglob("*.tif"):
                if p.parent != raw and not (raw / p.name).exists():
                    shutil.move(str(p), raw / p.name)
    if not (data / "manifest.csv").exists():
        import shutil
        for alt in ("manifest.csv.csv", f"manifest_{a.city}.csv", f"manifest_{a.city}.csv.csv"):
            if (data / alt).exists():
                shutil.copy(data / alt, data / "manifest.csv")
                break
    env = dict(os.environ, PHYCO_CITY=a.city, PHYCO_DATA_ROOT=str(ROOT / "data"), PHYCO_RAW_DIR=str(raw),
               PHYCO_RESULTS_ROOT=str(ROOT / "results_local"), PYTHONIOENCODING="utf-8")
    steps = [s.strip() for s in a.steps.split(",") if s.strip()]
    log(f"===== run_local.py city={a.city} steps={steps} python={sys.version.split()[0]} cpus={os.cpu_count()}")

    log(f"raw GeoTIFF folder: {raw}")
    if "check" in steps and not check(data, raw):
        raise SystemExit("fix the problems above, then run again")
    arrays = data / "arrays"
    if "arrays" in steps:
        if (arrays / "tiles.csv").exists() and not a.force:
            log("arrays exist - skipped (use --force to rebuild)")
        else:
            run(["02_build_arrays.py", "--city", a.city], env)
    if "harmonise" in steps:
        run(["03_harmonise.py", "--city", a.city], env)          # cheap; always refit
    if "folds" in steps:
        if (data / "folds" / "folds.json").exists() and not a.force:
            log("folds exist - skipped")
        else:
            extra = [] if a.buffer_m == "auto" else ["--buffer-m", a.buffer_m]
            run(["06_cv_folds.py", "--city", a.city, "--n-folds", str(a.n_folds)] + extra, env)
    if "baselines" in steps:
        run(["07_run_cv.py", "--city", a.city, "--modes", "spatial", "--fold-ids", "0", "--variants", "",
             "--device", "cpu", "--out", str(ROOT / "results_local" / a.city / "baselines")], env)
    if "pack" in steps:
        pack(data, data / "kaggle_upload")
    log("===== done")


if __name__ == "__main__":
    main()
