"""
PhyCo-LST — Phase 2, step 1: Earth Engine extraction and temporal alignment.

Scale hierarchy (the "bridge"):   MODIS 1 km  ->  Landsat 100 m  ->  Sentinel 10 m
Independent reference (never trained on): ECOSTRESS 70 m, Landsat on hold-out dates.

For every MODIS Terra day with a mostly clear AOI, the script finds the best
Sentinel-2 mosaic (±5 d), the nearest Sentinel-1 mosaic (±3 d), a same-day
Landsat 8/9 scene (if any) and an ECOSTRESS overpass within ±90 min (if any),
and exports:

  fine_<d>.tif     UTM 43N, 10 m, int16    S2 B2..B12 (DN), cs_cdf×1e4, VV, VH (γ0 dB×100)
  modis_<d>.tif    MODIS sinusoidal, native 926.6 m, float32  LST [K], QC, view time [h], ε31, ε32
  era5_<d>.tif     UTM 43N, 100 m, float32  t2m [K], u10, v10 [m/s], SSRD [W/m²], skin T [K] at MODIS time
  landsat_<d>.tif  UTM 43N, 100 m, float32  ST [K], ST uncertainty [K], clear fraction, ΔT_skin [K]
  eco_<d>.tif      ECOSTRESS native grid (70 m), float32  LST [K], LST_err [K], EmisWB, ΔT_skin [K]
  static.tif       UTM 43N, 10 m, float32  DEM, slope, WorldCover, S1 dry/wet VV refs per pass

ΔT_skin = ERA5-Land skin temperature at the MODIS time minus that at the sensor's own
overpass time; adding it moves Landsat / ECOSTRESS LST to the MODIS overpass time.

The 10 m and 100 m grids share one origin snapped to 100 m, so they nest exactly.
MODIS and ECOSTRESS stay on their native grids; each 10 m pixel is assigned to the
native pixel containing it in 02_build_arrays.py (re-gridding would blur footprints).

Usage:
    earthengine authenticate          # once
    python 01_gee_extract.py --dry-run
    python 01_gee_extract.py [--max-dates 80] [--skip-static]
"""
import argparse
import csv
import math
from datetime import date, datetime, timedelta

import ee
from pyproj import Transformer

import config as C


# =============================================================== grid helpers
def utm_bounds():
    """AOI bounds in UTM, snapped outward to COARSE_RES so both grids nest."""
    tr = Transformer.from_crs(4326, C.UTM_EPSG, always_xy=True)
    w, s, e, n = C.AOI_LONLAT
    pts = [tr.transform(x, y) for x, y in [(w, s), (w, n), (e, s), (e, n)]]
    xs, ys = zip(*pts)
    snap = C.COARSE_RES
    return (math.floor(min(xs) / snap) * snap, math.floor(min(ys) / snap) * snap,
            math.ceil(max(xs) / snap) * snap, math.ceil(max(ys) / snap) * snap)


def grids():
    x0, y0, x1, y1 = utm_bounds()
    crs = f"EPSG:{C.UTM_EPSG}"
    region = ee.Geometry.Rectangle([x0, y0, x1, y1], proj=crs, geodesic=False)
    fine_tf = [C.FINE_RES, 0, x0, 0, -C.FINE_RES, y1]
    coarse_tf = [C.COARSE_RES, 0, x0, 0, -C.COARSE_RES, y1]
    shape = (int((y1 - y0) / C.FINE_RES), int((x1 - x0) / C.FINE_RES))
    return region, crs, fine_tf, coarse_tf, shape


def dstr(d):
    return d.strftime("%Y-%m-%d")


def pdate(s):
    return datetime.strptime(s, "%Y-%m-%d").date()


def as_datetime(d, utc_hours):
    return datetime.combine(pdate(d), datetime.min.time()) + timedelta(hours=utc_hours)


# =============================================================== light metadata queries
# One reduceRegion per IMAGE (not per daily mosaic), in half-year chunks: daily mosaics over a
# three-year archive in one request exceed Earth Engine's per-request memory.
def _chunks(start, end, months=6):
    a, b = pdate(start), pdate(end)
    while a < b:
        m = a.month - 1 + months
        nxt = date(a.year + m // 12, m % 12 + 1, 1)
        yield dstr(a), dstr(min(nxt, b))
        a = nxt


def _per_image(col, fn, cols, start, end):
    out = []
    for a, b in _chunks(start, end):
        fc = ee.FeatureCollection(col.filterDate(a, b).map(fn)).filter(ee.Filter.notNull(cols))
        out += fc.reduceColumns(ee.Reducer.toList(len(cols)), cols).get("list").getInfo()
    return out


def _frac(img, band, region, crs):
    return img.reduceRegion(ee.Reducer.mean(), region, scale=200, crs=crs, maxPixels=1e9,
                            tileScale=4).get(band)


def _sum_by(rows, key_idx, val_idx):
    acc = {}
    for r in rows:
        acc[r[key_idx]] = min(1.0, acc.get(r[key_idx], 0.0) + float(r[val_idx]))
    return acc


# =============================================================== MODIS
def modis_good(img):
    """Good-quality mask: mandatory QA in {00, 01} and LST error flag <= 2 K."""
    qc = img.select("QC_Day")
    mandatory = qc.bitwiseAnd(3)
    lst_err = qc.rightShift(6).bitwiseAnd(3)
    lst_ok = img.select("LST_Day_1km").mask().gt(0)
    return mandatory.lte(1).And(lst_err.lte(1)).And(lst_ok).unmask(0)


def modis_daily_stats(col, region):
    def f(img):
        good = modis_good(img).rename("good")
        vt = img.select("Day_view_time").multiply(0.1).rename("vt")
        st = good.addBands(vt).reduceRegion(ee.Reducer.mean(), region, scale=1000, maxPixels=1e9)
        return ee.Feature(None, {"date": img.date().format("YYYY-MM-dd"),
                                 "valid": st.get("good"), "vt": st.get("vt")})
    fc = ee.FeatureCollection(col.map(f)).filter(ee.Filter.notNull(["valid", "vt"]))
    return fc.reduceColumns(ee.Reducer.toList(3), ["date", "valid", "vt"]).get("list").getInfo()


def modis_export_image(col, d):
    img = ee.Image(col.filterDate(d, dstr(pdate(d) + timedelta(days=1))).first())
    lst = img.select("LST_Day_1km").multiply(0.02).rename("LST_K")
    qc = img.select("QC_Day").rename("QC")
    vt = img.select("Day_view_time").multiply(0.1).rename("view_time_h")
    e31 = img.select("Emis_31").multiply(0.002).add(0.49).rename("emis31")
    e32 = img.select("Emis_32").multiply(0.002).add(0.49).rename("emis32")
    return ee.Image.cat([lst, qc, vt, e31, e32]).toFloat().unmask(C.NODATA_F32)


# =============================================================== Sentinel-2
def s2_collection(region, start, end):
    csp = ee.ImageCollection(C.CSPLUS_ID)
    return (ee.ImageCollection(C.S2_ID)
            .filterBounds(region).filterDate(start, end)
            .linkCollection(csp, ["cs_cdf"])
            .map(lambda im: im.set("date", im.date().format("YYYY-MM-dd"))))


def s2_daily_stats(s2, region, crs, start, end):
    """Clear fraction of the AOI per day (sum over that day's images, capped at 1)."""
    def f(im):
        clear = im.select("cs_cdf").gte(C.CS_CLEAR).unmask(0).rename("c")
        return ee.Feature(None, {"date": im.get("date"), "clear": _frac(clear, "c", region, crs)})
    rows = _per_image(s2, f, ["date", "clear"], start, end)
    return sorted(_sum_by(rows, 0, 1).items())

def s2_mosaic(s2, d):
    day = s2.filter(ee.Filter.eq("date", d)).map(lambda im: im.resample("bilinear"))
    m = day.mosaic()
    refl = m.select(C.S2_BANDS).clamp(0, 32767).toInt16()
    cs = m.select("cs_cdf").multiply(10000).round().toInt16()
    return refl.addBands(cs)


# =============================================================== Sentinel-1
def dem():
    return ee.Image(C.DEM_ID).select("elevation")


def s1_flatten(img):
    """Radiometric terrain flattening, volume model (Vollrath, Mullissa & Reiche 2020,
    Remote Sensing 12(11):1867) + 3x3 boxcar speckle filter in linear power.
    Returns gamma0 (dB) with layover/active-shadow masked."""
    d2r = math.pi / 180.0
    theta_i = img.select("angle")
    phi_i = ee.Terrain.aspect(theta_i).reduceRegion(
        ee.Reducer.mean(), img.geometry(), 1000).get("aspect")
    alpha_s = ee.Terrain.slope(dem()).multiply(d2r)
    phi_s = ee.Terrain.aspect(dem())
    phi_r = ee.Image.constant(phi_i).subtract(phi_s).multiply(d2r)
    theta = theta_i.multiply(d2r)
    ninety = ee.Image.constant(math.pi / 2)

    alpha_r = alpha_s.tan().multiply(phi_r.cos()).atan()      # range-direction slope
    alpha_az = alpha_s.tan().multiply(phi_r.sin()).atan()     # azimuth-direction slope
    theta_lia = alpha_az.cos().multiply(theta.subtract(alpha_r).cos()).acos()

    sigma0 = ee.Image.constant(10).pow(img.select(["VV", "VH"]).divide(10))
    gamma0 = sigma0.divide(theta.cos())
    scf = ninety.subtract(theta).add(alpha_r).tan().divide(ninety.subtract(theta).tan())
    g_flat = gamma0.divide(scf)

    no_layover = alpha_r.lt(theta)
    no_shadow = theta_lia.lt(85 * d2r)
    g_flat = g_flat.focalMean(radius=1, kernelType="square", units="pixels")
    out = g_flat.log10().multiply(10).rename(["VV", "VH"]).updateMask(no_layover.And(no_shadow))
    return ee.Image(out.copyProperties(img, img.propertyNames())).set(
        "system:time_start", img.get("system:time_start"))


def s1_simple(img):
    lin = ee.Image.constant(10).pow(img.select(["VV", "VH"]).divide(10))
    lin = lin.focalMean(radius=1, kernelType="square", units="pixels")
    out = lin.log10().multiply(10).rename(["VV", "VH"])
    return ee.Image(out.copyProperties(img, img.propertyNames())).set(
        "system:time_start", img.get("system:time_start"))


def s1_raw(region, start, end):
    return (ee.ImageCollection(C.S1_ID)
            .filterBounds(region).filterDate(start, end)
            .filter(ee.Filter.eq("instrumentMode", "IW"))
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH")))


def s1_collection(region, start, end):
    col = s1_raw(region, start, end)
    col = col.map(s1_flatten if C.S1_TERRAIN_FLATTEN else s1_simple)
    return col.map(lambda im: im.set({
        "date": im.date().format("YYYY-MM-dd"),
        "key": im.date().format("YYYY-MM-dd").cat("_").cat(im.get("orbitProperties_pass"))}))

def s1_daily_stats(s1_raw, region, crs, start, end):
    """AOI coverage per date and orbit direction, from the raw GRD footprints (terrain flattening
    is only needed for the exported pixels, not to decide which dates exist)."""
    def f(im):
        cov = im.select("VV").mask().gt(0).unmask(0).rename("v")
        key = im.date().format("YYYY-MM-dd").cat("_").cat(im.get("orbitProperties_pass"))
        return ee.Feature(None, {"key": key, "cover": _frac(cov, "v", region, crs)})
    rows = _per_image(s1_raw, f, ["key", "cover"], start, end)
    return sorted(_sum_by(rows, 0, 1).items())

def s1_mosaic(s1, key):
    m = s1.filter(ee.Filter.eq("key", key)).mosaic()
    return m.select(["VV", "VH"]).multiply(100).round().toInt16()


# =============================================================== ERA5-Land
def _era5_pair(t):
    col = ee.ImageCollection(C.ERA5_ID)
    h0 = t.replace(minute=0, second=0, microsecond=0)
    h1 = h0 + timedelta(hours=1)

    def at(tt):
        img = ee.Image(col.filterDate(tt.isoformat(), (tt + timedelta(minutes=1)).isoformat()).first())
        return img.resample("bilinear")   # applied at the source, so every derived field is bilinear
    return at(h0), at(h1), (t - h0).total_seconds() / 3600.0, h0


def era5_instant(t, bands):
    """Instantaneous ERA5-Land fields linearly interpolated in time to datetime t (UTC)."""
    i0, i1, w, _ = _era5_pair(t)
    return i0.select(bands).multiply(1 - w).add(i1.select(bands).multiply(w))


def era5_at_overpass(d, utc_hours):
    """t2m/u10/v10/skin T interpolated to the MODIS overpass; SSRD de-accumulated over
    the hour containing it. ERA5-Land accumulations run from 00 UTC; the 00 UTC field
    holds the previous day's 24 h total, hence the special case."""
    t = as_datetime(d, utc_hours)
    i0, i1, w, h0 = _era5_pair(t)
    inst = ["temperature_2m", "u_component_of_wind_10m", "v_component_of_wind_10m"]
    x = i0.select(inst).multiply(1 - w).add(i1.select(inst).multiply(w))
    skt = i0.select("skin_temperature").multiply(1 - w).add(i1.select("skin_temperature").multiply(w))
    ss = "surface_solar_radiation_downwards"
    ssrd = i1.select(ss).divide(3600) if h0.hour == 0 else \
        i1.select(ss).subtract(i0.select(ss)).divide(3600)
    img = x.addBands(ssrd).addBands(skt).rename(["t2m", "u10", "v10", "ssrd", "skt"])
    return img.resample("bilinear").toFloat(), dstr(h0) + f"T{h0.hour:02d}"


def dskin(d, utc_target, utc_sensor):
    """ΔT_skin [K] that moves a sensor's LST from its own overpass to the MODIS overpass."""
    a = era5_instant(as_datetime(d, utc_target), ["skin_temperature"])
    b = era5_instant(as_datetime(d, utc_sensor), ["skin_temperature"])
    return a.subtract(b).rename("dskin").resample("bilinear")


# =============================================================== Landsat 8/9 (bridge)
def landsat_collection(region, start, end):
    col = ee.ImageCollection(C.L8_ID).merge(ee.ImageCollection(C.L9_ID)) \
        .filterBounds(region).filterDate(start, end)

    def prep(im):
        qa = im.select("QA_PIXEL")
        # bits 1-5: dilated cloud, cirrus, cloud, cloud shadow, snow
        clear = qa.bitwiseAnd(0b111110).eq(0).And(im.select("ST_B10").gt(0))
        st = im.select("ST_B10").multiply(C.L_ST_SCALE).add(C.L_ST_OFFSET).rename("st")
        unc = im.select("ST_QA").multiply(C.L_STQA_SCALE).rename("unc")
        out = st.addBands(unc).updateMask(clear).addBands(clear.unmask(0).rename("clear").toFloat())
        return ee.Image(out.copyProperties(im, ["SPACECRAFT_ID"])).set({
            "system:time_start": im.get("system:time_start"),
            "date": im.date().format("YYYY-MM-dd"),
            "minute": im.date().getRelative("minute", "day")})
    return col.map(prep)


def landsat_daily_stats(ls, region, crs, start, end):
    def f(im):
        return ee.Feature(None, {"date": im.get("date"), "minute": im.get("minute"),
                                 "clear": _frac(im.select("clear"), "clear", region, crs)})
    rows = _per_image(ls, f, ["date", "clear", "minute"], start, end)
    frac = _sum_by(rows, 0, 1)
    minute = {r[0]: r[2] for r in rows}
    return sorted((d, c, minute[d]) for d, c in frac.items())

def landsat_export_image(ls, d, utc_modis, utc_landsat, crs, coarse_tf):
    """Area-weighted mean of 30 m pixels into the 100 m grid (ST/unc over clear pixels
    only, 'clear' = fraction of clear 30 m pixels), plus the time-correction band."""
    def to100(im):
        return im.reduceResolution(ee.Reducer.mean(), maxPixels=128).reproject(crs=crs, crsTransform=coarse_tf)
    day = ls.filter(ee.Filter.eq("date", d)).map(to100).mosaic()
    img = day.select(["st", "unc", "clear"]).addBands(dskin(d, utc_modis, utc_landsat))
    return img.toFloat().unmask(C.NODATA_F32)


# =============================================================== ECOSTRESS (validation only)
def eco_good(im):
    """ECOSTRESS L2 LSTE V2 quality (ECOL2 User Guide V2): QC holds 2-bit fields —
    bits 0-1 mandatory QA (00 produced, 01 degraded, 11 not produced), bits 2-3 L1B data quality
    (00 good), bits 14-15 LST accuracy (00 > 2 K ... 11 < 1 K). The V2 QC ignores clouds
    (LP DAAC notice, 3 Sep 2024), so the separate cloud and water masks are applied too."""
    qc = im.select("QC").toInt()
    mandatory = qc.bitwiseAnd(3)
    l1b = qc.rightShift(2).bitwiseAnd(3)
    lst_acc = qc.rightShift(14).bitwiseAnd(3)
    clear = im.select("cloud").toInt().eq(0)
    land = im.select("water").toInt().eq(0)
    return mandatory.lte(1).And(l1b.eq(0)).And(lst_acc.gte(1)).And(clear).And(land)


def eco_collection(region, start, end):
    return (ee.ImageCollection(C.ECO_ID).filterBounds(region).filterDate(start, end)
            .map(lambda im: im.set({"date": im.date().format("YYYY-MM-dd"),
                                    "minute": im.date().getRelative("minute", "day")})))


def eco_image_stats(eco, region, crs, start, end):
    def f(im):
        good = eco_good(im).unmask(0).rename("g")
        return ee.Feature(None, {"id": im.get("system:index"), "date": im.get("date"),
                                 "minute": im.get("minute"), "valid": _frac(good, "g", region, crs)})
    return _per_image(eco, f, ["id", "date", "minute", "valid"], start, end)

def eco_export_image(eco, ids, d, utc_modis, utc_eco):
    sel = eco.filter(ee.Filter.inList("system:index", ids))
    first = ee.Image(sel.first())
    m = sel.map(lambda im: im.select(["LST", "LST_err", "EmisWB"]).updateMask(eco_good(im))).mosaic()
    img = m.rename(["lst", "err", "emis"]).addBands(dskin(d, utc_modis, utc_eco))
    proj = first.select("LST").projection().getInfo()
    return img.toFloat().unmask(C.NODATA_F32), proj.get("crs") or proj.get("wkt"), proj["transform"]


# =============================================================== static layers
def static_image(s1, passes):
    slope = ee.Terrain.slope(dem()).rename("slope")
    wc = ee.ImageCollection(C.WORLDCOVER_ID).first().select("Map").rename("worldcover")
    bands = [dem().rename("dem"), slope, wc]
    for p in passes:  # per-pass dry/wet references for the change-detection moisture index
        ref = (s1.filter(ee.Filter.eq("orbitProperties_pass", p)).select("VV")
               .reduce(ee.Reducer.percentile([5, 95])))
        bands.append(ref.rename([f"VVp05_{p[:3]}", f"VVp95_{p[:3]}"]))
    return ee.Image.cat(bands).toFloat().unmask(C.NODATA_F32)


# =============================================================== exports
_SUBMITTED = set()


def export(img, name, region, crs, transform):
    if name in _SUBMITTED:
        return None
    task = ee.batch.Export.image.toDrive(
        image=img, description=name[:100], folder=C.DRIVE_FOLDER, fileNamePrefix=name,
        region=region, crs=crs, crsTransform=transform, maxPixels=1e10,
        fileFormat="GeoTIFF", formatOptions={"cloudOptimized": True})
    task.start()
    return task.id


# =============================================================== matching
def match(modis_rows, s2_rows, s1_rows, lon_c, ls_rows=(), eco_rows=()):
    s2 = {pdate(d): c for d, c in s2_rows if c is not None and c >= C.S2_MIN_CLEAR}
    s1 = [(pdate(k.split("_")[0]), k.split("_")[1], k) for k, cov in s1_rows
          if cov is not None and cov >= C.S1_MIN_COVER]
    ls = {d: (c, m / 60.0) for d, c, m in ls_rows if c is not None and c >= C.LANDSAT_MIN_CLEAR}
    eco = {}
    for i, d, m, v in eco_rows:
        if v is not None and v >= C.ECO_MIN_VALID:
            eco.setdefault(d, []).append((m, i, v))
    out = []
    for d, valid, vt in modis_rows:
        if valid < C.MODIS_MIN_VALID:
            continue
        dm = pdate(d)
        if not (pdate(C.START_DATE) <= dm <= pdate(C.END_DATE)):
            continue
        c2 = [(sd, cl) for sd, cl in s2.items() if abs((sd - dm).days) <= C.S2_WINDOW_DAYS]
        c1 = [(abs((sd - dm).days), sd, p, k) for sd, p, k in s1
              if abs((sd - dm).days) <= C.S1_WINDOW_DAYS]
        if not c2 or not c1:
            continue
        if C.S2_SELECTION == "clearest":
            sd, cl = max(c2, key=lambda t: (round(t[1], 2), -abs((t[0] - dm).days)))
        else:
            sd, cl = min(c2, key=lambda t: (abs((t[0] - dm).days), -t[1]))
        _, s1d, p, k = min(c1)
        utc = vt - lon_c / 15.0  # MODIS view time is local solar time
        row = dict(date=d, modis_valid=round(valid, 3), view_time_lst=round(vt, 2),
                   utc_hours=round(utc, 3), s2_date=dstr(sd), s2_dt=(sd - dm).days,
                   s2_clear=round(cl, 3), s1_key=k, s1_date=dstr(s1d),
                   s1_dt=(s1d - dm).days, s1_pass=p, holdout=int(C.is_holdout(d)),
                   landsat_clear="", landsat_utc="", eco_ids="", eco_utc="", eco_valid="")
        if d in ls:                                   # same-day Landsat only
            row.update(landsat_clear=round(ls[d][0], 3), landsat_utc=round(ls[d][1], 3))
        if d in eco:                                  # closest ECOSTRESS overpass within the window
            cands = [t for t in eco[d] if abs(t[0] - utc * 60) <= C.ECO_WINDOW_MIN]
            if cands:
                m0 = min(cands, key=lambda t: abs(t[0] - utc * 60))[0]
                same = [t for t in cands if abs(t[0] - m0) <= 5]   # tiles of the same overpass
                row.update(eco_ids="|".join(t[1] for t in same), eco_utc=round(m0 / 60, 3),
                           eco_valid=round(max(t[2] for t in same), 3))
        out.append(row)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", default=C.CITY, help="study area; read by config.py (also PHYCO_CITY)")
    ap.add_argument("--dry-run", action="store_true", help="match dates, write manifest, no exports")
    ap.add_argument("--max-dates", type=int, default=None,
                    help="cap the number of dates (Landsat and ECOSTRESS dates are always kept)")
    ap.add_argument("--skip-static", action="store_true")
    ap.add_argument("--only", default="all", choices=["all", "eco"],
                    help="'eco': export only the ECOSTRESS images (validation top-up, reuses every other file)")
    ap.add_argument("--dates-from", default=None,
                    help="CSV with a 'date' column: keep only these dates (overrides --max-dates), so a "
                         "top-up export cannot pull in new dates that would need their own 10 m stacks")
    ap.add_argument("--skip-existing", action="store_true",
                    help="do not resubmit exports whose task is queued, running or completed")
    args = ap.parse_args()

    ee.Initialize(project=C.GEE_PROJECT)
    region, crs, fine_tf, coarse_tf, shape = grids()
    lon_c = (C.AOI_LONLAT[0] + C.AOI_LONLAT[2]) / 2
    pad = max(C.S2_WINDOW_DAYS, C.S1_WINDOW_DAYS) + 1
    start = dstr(pdate(C.START_DATE) - timedelta(days=pad))
    end = dstr(pdate(C.END_DATE) + timedelta(days=pad + 1))
    print(f"Fine grid {shape[0]} x {shape[1]} px at {C.FINE_RES} m, {crs}")

    modis = ee.ImageCollection(C.MODIS_ID).filterDate(C.START_DATE, dstr(pdate(C.END_DATE) + timedelta(days=1)))
    modis_proj = ee.Image(modis.first()).select("LST_Day_1km").projection().getInfo()
    m_crs, m_tf = modis_proj.get("crs") or modis_proj.get("wkt"), modis_proj["transform"]
    assert abs(m_tf[0] - C.MODIS_PIX) < 1e-3 and abs(m_tf[2] - C.MODIS_X0) < 1 \
        and abs(m_tf[5] - C.MODIS_Y0) < 1, f"unexpected MODIS grid {m_tf}"
    halo = region.buffer(2500, maxError=10)  # include every native footprint touching the AOI
    s2 = s2_collection(region, start, end)
    s1 = s1_collection(region, start, end)
    ls = landsat_collection(region, start, end)
    eco = eco_collection(region, start, end)

    print("Querying MODIS / S2 / S1 / Landsat / ECOSTRESS metadata…")
    m_rows = modis_daily_stats(modis, region)
    s2_rows = s2_daily_stats(s2, region, crs, start, end)
    s1_rows = s1_daily_stats(s1_raw(region, start, end), region, crs, start, end)
    ls_rows = landsat_daily_stats(ls, region, crs, start, end)
    eco_rows = eco_image_stats(eco, region, crs, start, end)
    print(f"  MODIS days {len(m_rows)}, S2 days {len(s2_rows)}, S1 mosaics {len(s1_rows)}, "
          f"Landsat days {len(ls_rows)}, ECOSTRESS scenes {len(eco_rows)}")

    rows = match(m_rows, s2_rows, s1_rows, lon_c, ls_rows, eco_rows)
    if args.dates_from:
        keep_d = {r["date"] for r in csv.DictReader(open(args.dates_from))}
        before = sum(bool(r["eco_ids"]) for r in rows)
        rows = [r for r in rows if r["date"] in keep_d]
        print(f"  restricted to the {len(rows)}/{len(keep_d)} dates of the existing manifest "
              f"({before} of all matched dates have ECOSTRESS at the current window)")
    elif args.max_dates and len(rows) > args.max_dates:
        # priority: every ECOSTRESS date (the only sensor independent of training), then Landsat
        # bridge dates spread evenly over the record, then the remaining dates. Over a long record
        # the Landsat dates alone can exceed the budget, so each pool is subsampled, not appended.
        pools = ([r for r in rows if r["eco_ids"]],
                 [r for r in rows if r["landsat_clear"] != "" and not r["eco_ids"]],
                 [r for r in rows if r["landsat_clear"] == "" and not r["eco_ids"]])
        sel = []
        for pool in pools:
            n = max(0, args.max_dates - len(sel))
            if n and pool:
                step = max(1, len(pool) // n)
                sel += pool[::step][:n]
        rows = sorted(sel, key=lambda r: r["date"])
    n_ls = sum(r["landsat_clear"] != "" for r in rows)
    n_eco = sum(bool(r["eco_ids"]) for r in rows)
    n_ho = sum(r["holdout"] and r["landsat_clear"] != "" for r in rows)
    print(f"  matched dates: {len(rows)} (Landsat bridge {n_ls}, of which hold-out {n_ho}; ECOSTRESS {n_eco})")

    C.MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    for r in rows:
        tag = r["date"].replace("-", "")
        r.update(fine_file=f"fine_{tag}.tif", modis_file=f"modis_{tag}.tif", era5_file=f"era5_{tag}.tif",
                 landsat_file=f"landsat_{tag}.tif" if r["landsat_clear"] != "" else "",
                 eco_file=f"eco_{tag}.tif" if r["eco_ids"] else "")
        _, r["era5_hour"] = era5_at_overpass(r["date"], r["utc_hours"])
    if rows:
        with open(C.MANIFEST, "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            wr.writerows(rows)
    print(f"  manifest -> {C.MANIFEST}")
    if args.dry_run:
        return

    if args.skip_existing:
        for t in ee.batch.Task.list():
            st = t.status()
            if st.get("state") in ("READY", "RUNNING", "COMPLETED"):
                _SUBMITTED.add(st.get("description"))
        print(f"  {len(_SUBMITTED)} exports already submitted — skipped")
    n_tasks = 0
    if args.only == "eco":
        for r in rows:
            if r["eco_file"]:
                tag, d, utc = r["date"].replace("-", ""), r["date"], r["utc_hours"]
                img, e_crs, e_tf = eco_export_image(eco, r["eco_ids"].split("|"), d, utc, r["eco_utc"])
                export(img, f"eco_{tag}", halo, e_crs, e_tf)
                n_tasks += 1
        print(f"Started {n_tasks} ECOSTRESS export tasks. "
              f"Monitor at https://code.earthengine.google.com/tasks")
        return
    if not args.skip_static:
        passes = sorted({r["s1_pass"] for r in rows})
        export(static_image(s1, passes), "static", region, crs, fine_tf)
        n_tasks += 1
    for r in rows:
        tag, d, utc = r["date"].replace("-", ""), r["date"], r["utc_hours"]
        fine = s2_mosaic(s2, r["s2_date"]).addBands(s1_mosaic(s1, r["s1_key"])).unmask(C.NODATA_I16)
        export(fine, f"fine_{tag}", region, crs, fine_tf)
        export(modis_export_image(modis, d), f"modis_{tag}", halo, m_crs, m_tf)
        export(era5_at_overpass(d, utc)[0], f"era5_{tag}", region, crs, coarse_tf)
        n_tasks += 3
        if r["landsat_file"]:
            img = landsat_export_image(ls, d, utc, r["landsat_utc"], crs, coarse_tf)
            export(img, f"landsat_{tag}", region, crs, coarse_tf)
            n_tasks += 1
        if r["eco_file"]:
            img, e_crs, e_tf = eco_export_image(eco, r["eco_ids"].split("|"), d, utc, r["eco_utc"])
            export(img, f"eco_{tag}", halo, e_crs, e_tf)
            n_tasks += 1
    print(f"Started {n_tasks} export tasks. Monitor at https://code.earthengine.google.com/tasks")


if __name__ == "__main__":
    main()
