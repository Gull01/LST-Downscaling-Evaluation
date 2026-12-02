"""
PhyCo-LST — shared configuration for all phases.

Choose the city with `--city <name>` on any script, or the environment variable PHYCO_CITY
(PowerShell: $env:PHYCO_CITY="lahore"). Default: islamabad (full twin-city extent).
Each city keeps its own data/<city>/{raw,arrays,manifest.csv,folds}; results go to results/<city>/.

    python 01_gee_extract.py --city islamabad --dry-run   # check the date matching first
    python 01_gee_extract.py --city islamabad             # start the Earth Engine exports
    python 02_build_arrays.py --city islamabad            # after downloading the GeoTIFFs
    python 03_harmonise.py --city islamabad               # Step 0: MODIS -> Landsat scale
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# ---------------------------------------------------------------- Earth Engine
GEE_PROJECT = os.environ.get("PHYCO_GEE_PROJECT", "your-gcp-project-id")   # <-- your EE Cloud project

# ---------------------------------------------------------------- Study areas
# W, S, E, N in degrees; UTM zone of the Sentinel-2 tiles; Köppen class (verify before citing).
# Islamabad–Rawalpindi is the development site (cross-validation); the others are zero-shot
# transfer targets in different climates (09_transfer_eval.py). Boxes are ~25–35 km wide;
# check them against the built-up extent you want before exporting.
CITIES = {
    "islamabad":       dict(aoi=(72.85, 33.50, 73.25, 33.80), epsg=32643, climate="Cwa, humid subtropical, monsoon"),
    "islamabad_pilot": dict(aoi=(72.95, 33.60, 73.15, 33.75), epsg=32643, climate="Cwa (pilot box, quick tests)"),
    "lahore":          dict(aoi=(74.18, 31.40, 74.48, 31.65), epsg=32643, climate="BSh, hot semi-arid"),
    "peshawar":        dict(aoi=(71.45, 33.93, 71.65, 34.07), epsg=32642, climate="BSh, hot semi-arid, basin"),
    "karachi":         dict(aoi=(66.90, 24.80, 67.20, 25.05), epsg=32642, climate="BWh, hot desert, coastal"),
    "quetta":          dict(aoi=(66.90, 30.12, 67.08, 30.28), epsg=32642, climate="BSk, cold semi-arid, ~1,700 m"),
}


def _city_from_argv():
    for i, arg in enumerate(sys.argv):
        if arg == "--city" and i + 1 < len(sys.argv):
            return sys.argv[i + 1]
        if arg.startswith("--city="):
            return arg.split("=", 1)[1]
    return None


CITY = _city_from_argv() or os.environ.get("PHYCO_CITY", "islamabad")
if CITY not in CITIES:
    raise SystemExit(f"unknown city '{CITY}'; choose from {sorted(CITIES)}")
AOI_LONLAT = CITIES[CITY]["aoi"]
UTM_EPSG = CITIES[CITY]["epsg"]
DRIVE_FOLDER = f"PhyCo_LST_{CITY}"       # Google Drive folder that receives exports

START_DATE = os.environ.get("PHYCO_START_DATE", "2023-01-01")
END_DATE = os.environ.get("PHYCO_END_DATE", "2025-12-31")      # inclusive

# ---------------------------------------------------------------- Grids
FINE_RES = 10       # m — Sentinel-1/2 and the student's LST grid
COARSE_RES = 100    # m — Landsat bridge, teacher output, ERA5-Land (nests exactly in FINE grid)

# MODIS sinusoidal grid (global constants of the MODIS land tiling system)
MODIS_R = 6371007.181
MODIS_X0 = -20015109.354
MODIS_Y0 = 10007554.677
MODIS_PIX = 926.625433055833

# ---------------------------------------------------------------- Collections
MODIS_ID = "MODIS/061/MOD11A1"           # Terra, ~10:30 local solar time
# Set to "MODIS/061/MYD11A1" for Aqua (~13:30): a separate experiment, since
# the surface energy balance differs at that hour.
S2_ID = "COPERNICUS/S2_SR_HARMONIZED"
CSPLUS_ID = "GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED"
S1_ID = "COPERNICUS/S1_GRD"
ERA5_ID = "ECMWF/ERA5_LAND/HOURLY"
DEM_ID = "USGS/SRTMGL1_003"
WORLDCOVER_ID = "ESA/WorldCover/v200"

S2_BANDS = ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]

# ---------------------------------------------------------------- Scale bridge (100 m)
# Landsat 8/9 Collection-2 Level-2 surface temperature (TIRS native 100 m; the
# 30 m product is a cubic resample, so we only ever use it at 100 m).
L8_ID = "LANDSAT/LC08/C02/T1_L2"
L9_ID = "LANDSAT/LC09/C02/T1_L2"
L_ST_SCALE, L_ST_OFFSET = 0.00341802, 149.0   # ST_B10 -> K
L_STQA_SCALE = 0.01                           # ST_QA  -> K (uncertainty)
LANDSAT_MIN_CLEAR = 0.30        # AOI share of clear Landsat pixels on a MODIS day
LANDSAT_MIN_PIXEL_CLEAR = 0.90  # share of clear 30 m pixels inside a 100 m cell
LANDSAT_MAX_UNC = 3.0           # K, ST_QA uncertainty ceiling

# ---------------------------------------------------------------- Independent check (70 m)
ECO_ID = "NASA/ECOSTRESS/L2T_LSTE/V2"         # never used in training
ECO_WINDOW_MIN = 180            # |t_ECOSTRESS - t_MODIS| in minutes (90 gave 2 dates in the pilot;
                                # the gap is bridged by the ERA5-Land skin-temperature correction ΔT_skin)
ECO_MIN_VALID = 0.30            # AOI share of good-quality ECOSTRESS pixels

# ---------------------------------------------------------------- Temporal hold-out
# Landsat labels on hold-out dates are never used for training or harmonisation;
# they serve as a second independent reference (alongside ECOSTRESS). Blocks of
# 30 days, every 5th block held out, so hold-out dates are not 8 days away from
# a training Landsat scene of the same S2 mosaic.
HOLDOUT_BLOCK_DAYS = 30
HOLDOUT_EVERY = 5


def is_holdout(date_str):
    from datetime import date
    d0 = date.fromisoformat(START_DATE)
    k = (date.fromisoformat(date_str) - d0).days // HOLDOUT_BLOCK_DAYS
    return k % HOLDOUT_EVERY == HOLDOUT_EVERY - 1


# ---------------------------------------------------------------- Harmonisation (Step 0)
HARMONISE_MIN_FOOTPRINT = 0.90  # share of a MODIS footprint covered by valid Landsat
HARMONISE_MIN_N = 30            # pairs per land-cover class, else the pooled fit is used
HARMONISE_TRIM = 0.05           # intercepts from a 5 %-trimmed mean of residuals (the Theil-Sen
                                # median intercept left a -1 K mean bias in the pilot: skewed residuals)
SEASONS = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
           6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}


def season(date_str):
    return SEASONS[int(str(date_str)[5:7])]


def harmonisation_offset(h, date_str):
    """Additive seasonal correction of the Step-0 map (0 if absent / no harmonisation)."""
    return float((h or {}).get("season_offsets", {}).get(season(date_str), 0.0))

# ---------------------------------------------------------------- Teacher / student
N_TEACHERS = 5                  # teacher ensemble size (Phase 3)

# ---------------------------------------------------------------- Matching rules
MODIS_MIN_VALID = 0.70   # share of AOI MODIS pixels with good QC (error <= 2 K)
S2_WINDOW_DAYS = 5       # search window around the MODIS date
S2_MIN_CLEAR = 0.20      # keep cloudy scenes too: they are the SAR gap-filling cases
S2_SELECTION = "clearest"  # "clearest" or "nearest" within the window
CS_CLEAR = 0.60          # Cloud Score+ cs_cdf threshold for "clear"
S1_WINDOW_DAYS = 3
S1_MIN_COVER = 0.95      # AOI share covered by the S1 mosaic
S1_TERRAIN_FLATTEN = True  # Vollrath et al. (2020) volume-model flattening

# ---------------------------------------------------------------- Local storage (per city)
# Colab / cluster overrides: PHYCO_DATA_ROOT (fast local disk for arrays), PHYCO_RAW_DIR (where the
# Earth Engine GeoTIFFs are, e.g. the mounted Drive export folder), PHYCO_RESULTS_ROOT (persistent).
DATA_DIR = Path(os.environ.get("PHYCO_DATA_ROOT", ROOT / "data")) / CITY
RAW_DIR = Path(os.environ.get("PHYCO_RAW_DIR", DATA_DIR / "raw"))   # downloaded GeoTIFFs
ARRAY_DIR = DATA_DIR / "arrays"          # tensor-ready output of 02_build_arrays.py
MANIFEST = DATA_DIR / "manifest.csv"
FOLD_DIR = DATA_DIR / "folds"            # 06_cv_folds.py
RESULTS_DIR = Path(os.environ.get("PHYCO_RESULTS_ROOT", ROOT / "results")) / CITY   # 07/08/09 outputs

# ---------------------------------------------------------------- Tiling
TILE = 400               # px (4 km) = 40 x 40 Landsat-scale cells; divisible by ViT patches 8 and 16
STRIDE = 200             # px; multiple of 10 so tiles stay aligned to the 100 m grid
MIN_FULL_MODIS = 4       # min. MODIS pixels fully inside a tile with good QC
MIN_SAR_VALID = 0.80     # min. share of tile without SAR layover/shadow
KMAX_MODIS = 32          # padding length for MODIS targets per tile

# ---------------------------------------------------------------- Encoding
NODATA_I16 = -32768
NODATA_F32 = -9999.0
