#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
rainintensityall.py

Single entrypoint for all rain-intensity maps:
  - Greece (WGS84 degrees) + snowflakes + snowline altitude labels (local lapse regression)
  - Attica / Crete / NE Greece / SW Greece (EGSA87 EPSG:2100 meters) + snowflakes + snowline altitude labels
  - Cyprus (UTM 36N EPSG:32636 meters) + snowflakes + snowline altitude labels

Outputs:
  Greece + EGSA regions: ./rainintensitymaps/
  Cyprus:               ./cyprusrainintensitymaps/

FTP:
  Optional everywhere. If FTP_HOST/FTP_USER/FTP_PASS missing -> upload/prune skipped.

Encrypted assets (Greece + EGSA regions only):
  - greece.geojson.enc -> greece.geojson (password: GEOJSON_PASS)
  - altitude.zip.enc   -> extracts GRC_alt.vrt (+ .grd/.gri) next to script (password: GEOJSON_PASS)

Feed URL:
  PRIVATE_WEATHERNOW_URL and PRIVATE_WEATHERNOW_TOKEN must be set.
"""

import os
import re
import sys
import time
import math
import json
import shutil
import random
import socket
import zipfile
import argparse
import subprocess
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from io import StringIO

import numpy as np
import pandas as pd
import geopandas as gpd
import numpy.ma as ma

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe

from matplotlib.colors import ListedColormap, BoundaryNorm
from mpl_toolkits.axes_grid1 import make_axes_locatable

from scipy.spatial import cKDTree
from scipy.ndimage import zoom

import rasterio
from rasterio.warp import transform as rio_transform
from pyproj import Transformer

from ftplib import FTP_TLS, error_perm
from shapely.geometry import box, Polygon, MultiPolygon
from shapely.ops import unary_union

import requests


# =============================================================================
# GLOBAL CONFIG
# =============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ATHENS_TZ = ZoneInfo("Europe/Athens")

CURRENTWEATHER_URL = os.environ.get("PRIVATE_WEATHERNOW_URL", "").strip()
if not CURRENTWEATHER_URL:
    raise SystemExit("❌ PRIVATE_WEATHERNOW_URL secret/env not set.")

PRIVATE_WEATHERNOW_TOKEN = os.environ.get("PRIVATE_WEATHERNOW_TOKEN", "").strip()
if not PRIVATE_WEATHERNOW_TOKEN:
    raise SystemExit("❌ PRIVATE_WEATHERNOW_TOKEN secret/env not set.")

BRAND_NAME = os.environ.get("BRAND_NAME", "").strip()

EXCLUDE_RAININTENSITY_WEBCODES = {
    "hnms3_megara",
    "iaasars_mandraektropi",
    "ntua_zografou",
    "wu_afidnes",
    "wu_sykamino",
    "hnms3_prokopi",
    "wl_velestino",
    "wu_lefki",
    "hcmr_georganades",
    "hcmr_raxa",
    "age_kissavos"
}

# Optional FTP
FTP_HOST = os.environ.get("FTP_HOST", "").strip()
FTP_USER = os.environ.get("FTP_USER", "").strip()
FTP_PASS = os.environ.get("FTP_PASS", "").strip()

# Test switch: DRY_RUN=1 builds the PNGs and JSON files but uploads and deletes nothing.
DRY_RUN = os.environ.get("DRY_RUN", "").strip().lower() in ("1", "true", "yes")
if DRY_RUN:
    print("🧪 DRY_RUN is on: maps are built, nothing is uploaded or deleted on the server.")

def ftp_enabled():
    return bool(FTP_HOST and FTP_USER and FTP_PASS) and not DRY_RUN

def transparent_bbox(pad=0.3, rounded=True):
    """
    Fully transparent text bbox (no fill, no border), but keeps the padding/shape.
    """
    boxstyle = ("round,pad=" + str(pad)) if rounded else ("square,pad=" + str(pad))
    return dict(
        facecolor=(1, 1, 1, 0.0),  # transparent fill
        edgecolor=(0, 0, 0, 0.0),  # transparent border
        boxstyle=boxstyle,
    )

def fmt_data_until(dtval) -> str:
    """
    Format the latest Datetime used in the map, in Athens time, without seconds.
    Accepts pandas Timestamp or datetime.
    """
    if dtval is None or (isinstance(dtval, float) and np.isnan(dtval)):
        return "—"
    try:
        ts = pd.to_datetime(dtval)
        # Ensure Athens tz
        if getattr(ts, "tzinfo", None) is None and getattr(ts, "tz", None) is None:
            ts = ts.tz_localize("Europe/Athens", ambiguous="NaT", nonexistent="NaT")
        else:
            ts = ts.tz_convert("Europe/Athens")
        if pd.isna(ts):
            return "—"
        return ts.strftime("%Y-%m-%d %H:%M")
    except Exception:
        try:
            return dtval.strftime("%Y-%m-%d %H:%M")
        except Exception:
            return "—"

def prepare_rainintensity_data(df: pd.DataFrame) -> pd.DataFrame:
    rr = df.copy()

    if "webcode" in rr.columns:
        rr["webcode_norm"] = (
            rr["webcode"].astype(str)
            .str.replace("\ufeff", "", regex=False)
            .str.replace("ï»¿", "", regex=False)
            .str.strip()
            .str.lower()
        )

        exclude = {w.strip().lower() for w in EXCLUDE_RAININTENSITY_WEBCODES}
        present = sorted(set(rr.loc[rr["webcode_norm"].isin(exclude), "webcode_norm"].unique()))
        if present:
            print("🌧️ Excluding from RainIntensity:", present)

        rr = rr[~rr["webcode_norm"].isin(exclude)].copy()

    return rr
  
def athens_abbrev(dt: datetime) -> str:
    """
    Returns EET or EEST for Athens time, reliably.
    """
    try:
        dt_ath = dt.astimezone(ATHENS_TZ)
        is_dst = bool(dt_ath.dst()) and dt_ath.dst() != timedelta(0)
        return "EEST" if is_dst else "EET"
    except Exception:
        return "EET"


def ftps_connect_with_retries(host, user, passwd, attempts=6, base_sleep=5, timeout=60):
    """
    Retries FTPS connect/login. Fixes transient runner DNS failures like:
      [Errno -3] Temporary failure in name resolution
    """
    last_err = None
    for i in range(attempts):
        try:
            ftps = FTP_TLS()
            ftps.connect(host, 21, timeout=timeout)
            ftps.login(user=user, passwd=passwd)
            ftps.prot_p()
            ftps.set_pasv(True)
            return ftps
        except (socket.gaierror, OSError) as e:
            last_err = e
            sleep_s = base_sleep * (2 ** i)
            print(f"⚠️ FTPS connect failed ({type(e).__name__}: {e}). Retry in {sleep_s}s...")
            time.sleep(sleep_s)
    raise last_err


# Encrypted assets (Greece + EGSA)
GEOJSON_PASS = os.environ.get("GEOJSON_PASS", "").strip()
GREECE_GEOJSON_PATH = os.path.join(BASE_DIR, "greece.geojson")
GREECE_GEOJSON_ENC  = os.path.join(BASE_DIR, "greece.geojson.enc")
ALT_VRT_PATH        = os.path.join(BASE_DIR, "GRC_alt.vrt")
ALT_ENC             = os.path.join(BASE_DIR, "altitude.zip.enc")
ALT_ZIP             = os.path.join(BASE_DIR, "altitude.zip")

# Cyprus assets
CYPRUS_GEOJSON_PATH = os.path.join(BASE_DIR, "cyprus.geojson")
CYPRUS_ALT_TIF_PATH = os.path.join(BASE_DIR, "cyprus_dsm_90m.tif")

# Common thresholds
SNOW_T_C = 2.0          # old air-temperature criterion (no longer used for the maps)
RAIN_THRESH = 0.0

# Precipitation type from wet-bulb temperature (Tw)
SNOW_TW_C = 0.5         # Tw <= 0.5 °C           -> snow
SLEET_TW_C = 1.5        # 0.5 < Tw <= 1.5 °C     -> sleet (χιονόνερο)
                        # Tw > 1.5 °C            -> rain
RH_FALLBACK = 90.0      # % RH assumed where no humidity station is close enough

# Lapse bounds (degC per meter)
LAPSE_DEFAULT = -0.0065
LAPSE_MIN = -0.0120
LAPSE_MAX = -0.0010

# Local regression controls (Greece + EGSA)
TEMP_COARSE_N = 120
def iso_athens(dtval):
    """Athens time as ISO 8601 with offset (e.g. 2026-12-14T08:40+02:00), or None."""
    if dtval is None:
        return None
    try:
        ts = pd.to_datetime(dtval)
        if pd.isna(ts):
            return None
        if ts.tzinfo is None:
            ts = ts.tz_localize("Europe/Athens", ambiguous="NaT", nonexistent="NaT")
        else:
            ts = ts.tz_convert("Europe/Athens")
        if pd.isna(ts):
            return None
        return ts.isoformat(timespec="minutes")
    except Exception:
        return None


MAP_JSON_SCHEMA = 1


def rain_map_meta(region, athens_now, data_until, intensity, snow_mask, sleet_mask,
                  lapse_c_per_km=None, version=None):
    """
    Everything the map used to print as text, for the web page to show in its own language.
    The PNG itself carries no words.
    """
    inten = np.asarray(intensity, dtype=float)
    wet = np.isfinite(inten) & (inten >= 0.1)
    snow = np.asarray(snow_mask, dtype=bool) & wet
    sleet = np.asarray(sleet_mask, dtype=bool) & wet & ~snow
    rain = wet & ~snow & ~sleet
    max_mmh = float(np.nanmax(inten[wet])) if wet.any() else 0.0
    return {
        "schema": MAP_JSON_SCHEMA,
        "map": "rain_intensity",
        "region": region,
        "created": athens_now.isoformat(timespec="minutes"),
        "data_until": iso_athens(data_until),
        "version": version,
        "unit": "mm/h",
        "snow_tw_max_c": SNOW_TW_C,
        "sleet_tw_max_c": SLEET_TW_C,
        "lapse_rate_c_per_km": None if lapse_c_per_km is None or not np.isfinite(lapse_c_per_km)
                               else round(float(lapse_c_per_km), 2),
        "cells": {"rain": int(rain.sum()), "sleet": int(sleet.sum()), "snow": int(snow.sum())},
        "has_rain": bool(rain.any()),
        "has_sleet": bool(sleet.any()),
        "has_snow": bool(snow.any()),
        "max_intensity_mmh": round(max_mmh, 1),
    }


def write_map_json(png_path, meta, source_png=None):
    """
    Writes <same name>.json next to the PNG, e.g. latest.png -> latest.json.
    `image` is that PNG; `frame` is the timestamped PNG it was copied from (same as image if none).
    """
    out = dict(meta)
    out["image"] = os.path.basename(png_path)
    out["frame"] = os.path.basename(source_png or png_path)
    json_path = os.path.splitext(png_path)[0] + ".json"
    tmp = json_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    os.replace(tmp, json_path)
    print(f"✅ Saved: {json_path}")
    return json_path


def save_map_with_json(fig, out_png, out_latest, meta):
    """Saves the timestamped PNG, its latest copy, and a JSON next to each. Returns upload order."""
    plt.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0)
    shutil.copy(out_png, out_latest)
    plt.close(fig)
    print(f"✅ Saved: {out_png}")
    print(f"✅ Saved: {out_latest}")
    out_json = write_map_json(out_png, meta)
    latest_json = write_map_json(out_latest, meta, source_png=out_png)
    # Image before its JSON, timestamped before latest: the page reads the JSON first and opens
    # the image it names, so it never pairs a new image with old text or the reverse.
    return (out_png, out_json, out_latest, latest_json)


K_LOCAL = 25
R_LOCAL_M = 150_000
ALT_RANGE_MIN_M = 400
MIN_NBR = 8
USE_DISTANCE_WEIGHTS = True

# Snowflake controls (common defaults, region overrides allowed)
DEFAULT_SNOW_FONTSIZE = 6
DEFAULT_SNOW_STROKE_W = 1.2
DEFAULT_MAX_SNOWFLAKES = 5000
DEFAULT_SNOW_SEED = 123


# Label controls (common defaults, region overrides allowed)
DEFAULT_LABEL_EVERY_N = 10
DEFAULT_LABEL_FONTSIZE = 6
DEFAULT_LABEL_STROKE_W = 1.2
ISO_ALT_ROUND_M = 50
ISO_ALT_MIN_M = 0
ISO_ALT_MAX_M = 5000

# Rain colours (Greece + EGSA)
CMAP_GREECE_EGSA = ListedColormap(["#deebf7", "#9ecae1", "#4292c6", "#08519c"])
CMAP_GREECE_EGSA.set_under("#ffffff")
CMAP_GREECE_EGSA.set_over("#08306b")
CMAP_GREECE_EGSA.set_bad("#ffffff")
BOUNDS_GREECE_EGSA = [0.1, 2, 6, 36, 100]
NORM_GREECE_EGSA = BoundaryNorm(boundaries=BOUNDS_GREECE_EGSA, ncolors=CMAP_GREECE_EGSA.N)

# Snow colours use the same intensity breaks as rain.
# Magenta/violet ramp: a clearly different hue from the blue rain ramp,
# and darker/more saturated at every step, so even light snow stands out.
CMAP_SNOW_GREECE_EGSA = ListedColormap(["#f4a6dd", "#e05cc4", "#b5179e", "#7209b7"])
# Trace snow below the first break (0.1 mm/h) still gets a pale pink, so no
# snowflake ever sits on a white cell.
CMAP_SNOW_GREECE_EGSA.set_under("#fce4f5")
CMAP_SNOW_GREECE_EGSA.set_over("#3a0ca3")
CMAP_SNOW_GREECE_EGSA.set_bad("#ffffff")

# Snow visibility controls
SNOW_ALPHA = 0.9                 # rain stays at 0.7; snow drawn more opaque
SNOW_OUTLINE_COLOR = "#5a0a8a"   # outline around snowing areas
SNOW_OUTLINE_WIDTH = 1.4
SNOW_HATCH = None                # e.g. "...." or "xx" to add hatching; None = off

# Sleet (χιονόνερο) colours: amber/orange ramp, same intensity breaks as rain/snow
CMAP_SLEET_GREECE_EGSA = ListedColormap(["#fde3b0", "#f8bd5b", "#e8892b", "#b85a0d"])
CMAP_SLEET_GREECE_EGSA.set_under("#fff1d6")
CMAP_SLEET_GREECE_EGSA.set_over("#7a3a06")
CMAP_SLEET_GREECE_EGSA.set_bad("#ffffff")

SLEET_ALPHA = 0.9
SLEET_OUTLINE_COLOR = "#9a4a08"  # dashed outline around sleet areas
SLEET_OUTLINE_WIDTH = 1.2
SLEET_SYMBOL = "❄•"
SLEET_SYMBOL_COLOR = "#4a2604"

# Legend marks above the colour bars (language-neutral, same as the map symbols)
LEGEND_MARK_RAIN = "•"
LEGEND_MARK_FONTSIZE = 12

# Cyprus rain colours
CMAP_CYPRUS = ListedColormap(["#ffffff", "#deebf7", "#9ecae1", "#4292c6", "#08519c"])
CMAP_CYPRUS.set_under("#ffffff")
CMAP_CYPRUS.set_over("#08306b")
CMAP_CYPRUS.set_bad("#ffffff")
BOUNDS_CYPRUS = [0.0, 0.2, 2, 6, 40, 100]
NORM_CYPRUS = BoundaryNorm(boundaries=BOUNDS_CYPRUS, ncolors=CMAP_CYPRUS.N)

CMAP_SNOW_CYPRUS = ListedColormap(["#fbd3ef", "#f4a6dd", "#e05cc4", "#b5179e", "#7209b7"])
CMAP_SNOW_CYPRUS.set_under("#ffffff")
CMAP_SNOW_CYPRUS.set_over("#3a0ca3")
CMAP_SNOW_CYPRUS.set_bad("#ffffff")

CMAP_SLEET_CYPRUS = ListedColormap(["#fff1d6", "#fde3b0", "#f8bd5b", "#e8892b", "#b85a0d"])
CMAP_SLEET_CYPRUS.set_under("#ffffff")
CMAP_SLEET_CYPRUS.set_over("#7a3a06")
CMAP_SLEET_CYPRUS.set_bad("#ffffff")

def plot_rain_snow_layers(
    ax,
    intensity,
    snow_mask,
    extent,
    rain_cmap,
    snow_cmap,
    norm,
    alpha=0.7,
    snow_alpha=SNOW_ALPHA,
    sleet_mask=None,
    sleet_cmap=None,
    sleet_alpha=SLEET_ALPHA,
):
    """
    Draws rain, sleet and snow as separate layers.
    Returns (rain_image, snow_image, sleet_image); sleet_image is None when
    no sleet colour map is given.
    """
    intensity_array = np.asarray(intensity, dtype=float)
    valid_intensity = ma.masked_invalid(intensity_array)
    finite = np.isfinite(intensity_array)

    snow_cells = np.asarray(snow_mask, dtype=bool) & finite

    if sleet_mask is not None:
        sleet_cells = np.asarray(sleet_mask, dtype=bool) & finite & ~snow_cells
    else:
        sleet_cells = np.zeros_like(snow_cells)

    rain_array = ma.masked_where(snow_cells | sleet_cells, valid_intensity)
    snow_array = ma.masked_where(~snow_cells, valid_intensity)
    sleet_array = ma.masked_where(~sleet_cells, valid_intensity)

    # Make masked cells transparent so the layers do not cover each other.
    rain_cmap_display = rain_cmap.copy()
    rain_cmap_display.set_bad((1, 1, 1, 0))

    snow_cmap_display = snow_cmap.copy()
    snow_cmap_display.set_bad((1, 1, 1, 0))

    rain_image = ax.imshow(
        rain_array,
        extent=extent,
        origin="lower",
        cmap=rain_cmap_display,
        norm=norm,
        alpha=alpha,
    )
    z0 = rain_image.get_zorder()

    sleet_image = None
    if sleet_cmap is not None:
        sleet_cmap_display = sleet_cmap.copy()
        sleet_cmap_display.set_bad((1, 1, 1, 0))
        sleet_image = ax.imshow(
            sleet_array,
            extent=extent,
            origin="lower",
            cmap=sleet_cmap_display,
            norm=norm,
            alpha=sleet_alpha,
            zorder=z0 + 1,
        )

    snow_image = ax.imshow(
        snow_array,
        extent=extent,
        origin="lower",
        cmap=snow_cmap_display,
        norm=norm,
        alpha=snow_alpha,
        zorder=z0 + 2,
    )

    # Dashed outline around sleet areas
    if sleet_cells.any():
        ax.contour(
            sleet_cells.astype(float), levels=[0.5], colors=SLEET_OUTLINE_COLOR,
            linewidths=SLEET_OUTLINE_WIDTH, linestyles="--",
            extent=extent, origin="lower", zorder=z0 + 3,
        )

    # Outline (and optional hatching) around snowing areas
    if snow_cells.any():
        snow_field = snow_cells.astype(float)
        if SNOW_HATCH:
            ax.contourf(
                snow_field, levels=[0.5, 1.5], colors="none",
                hatches=[SNOW_HATCH], extent=extent, origin="lower", zorder=z0 + 3,
            )
        ax.contour(
            snow_field, levels=[0.5], colors=SNOW_OUTLINE_COLOR,
            linewidths=SNOW_OUTLINE_WIDTH, extent=extent, origin="lower", zorder=z0 + 3,
        )

    return rain_image, snow_image, sleet_image


def add_rain_snow_colorbars(ax, rain_img, snow_img, boundaries=None,
                            ticks=None, ticklabels=None, extend="neither",
                            sleet_img=None):
    """
    Adjacent colourbars (rain • | sleet ❄• | snow ❄) sharing the same intensity breaks.
    """
    # Colourbars are placed relative to the map's own frame (axes coordinates),
    # so they stay right next to it even when the map keeps a fixed aspect ratio.
    bar_w, first_gap, gap = 0.03, 0.015, 0.045
    x = 1.0 + first_gap
    cax_rain = ax.inset_axes([x, 0.0, bar_w, 1.0])
    x += bar_w + gap
    cax_sleet = None
    if sleet_img is not None:
        cax_sleet = ax.inset_axes([x, 0.0, bar_w, 1.0])
        x += bar_w + gap
    cax_snow = ax.inset_axes([x, 0.0, bar_w, 1.0])

    kw = {"extend": extend}
    if boundaries is not None:
        kw["boundaries"] = boundaries

    cb_rain = plt.colorbar(rain_img, cax=cax_rain, **kw)
    cb_sleet = plt.colorbar(sleet_img, cax=cax_sleet, **kw) if cax_sleet is not None else None
    cb_snow = plt.colorbar(snow_img, cax=cax_snow, **kw)

    for cb in (cb_rain, cb_sleet, cb_snow):
        if cb is not None and ticks is not None:
            cb.set_ticks(ticks)
    if ticks is not None and ticklabels is not None:
        cb_snow.set_ticklabels(ticklabels)
    cb_rain.ax.tick_params(labelright=False)
    if cb_sleet is not None:
        cb_sleet.ax.tick_params(labelright=False)

    # No words: the same marks as on the map (rain •, sleet ❄•, snow ❄) above each bar.
    cax_rain.set_title(LEGEND_MARK_RAIN, fontsize=LEGEND_MARK_FONTSIZE, pad=8, color="black")
    if cax_sleet is not None:
        cax_sleet.set_title(SLEET_SYMBOL, fontsize=LEGEND_MARK_FONTSIZE, pad=8, color=SLEET_SYMBOL_COLOR)
    cax_snow.set_title("❄", fontsize=LEGEND_MARK_FONTSIZE, pad=8, color="black")
    cb_snow.set_label("mm/h", fontsize=12)
    return cb_rain, cb_snow

# =============================================================================
# ENCRYPTED ASSET HELPERS (Greece + EGSA only)
# =============================================================================
def ensure_geojson_and_altitude_bundle():
    """
    Ensures:
      - greece.geojson exists (decrypt from greece.geojson.enc if needed)
      - GRC_alt.vrt exists (decrypt+unzip altitude.zip.enc if needed)
    Uses GEOJSON_PASS.
    """
    # GeoJSON
    if not os.path.exists(GREECE_GEOJSON_PATH) and os.path.exists(GREECE_GEOJSON_ENC):
        if not GEOJSON_PASS:
            raise SystemExit("❌ greece.geojson missing and GEOJSON_PASS not set to decrypt greece.geojson.enc")
        _openssl_decrypt(GREECE_GEOJSON_ENC, GREECE_GEOJSON_PATH, GEOJSON_PASS)

    # Altitude bundle
    if os.path.exists(ALT_VRT_PATH):
        return

    if not os.path.exists(ALT_ENC):
        return

    if not GEOJSON_PASS:
        raise SystemExit("❌ DEM bundle missing and GEOJSON_PASS not set to decrypt altitude.zip.enc")

    _openssl_decrypt(ALT_ENC, ALT_ZIP, GEOJSON_PASS)

    try:
        with zipfile.ZipFile(ALT_ZIP, "r") as zf:
            zf.extractall(BASE_DIR)
    finally:
        try:
            os.remove(ALT_ZIP)
        except Exception:
            pass

    if not os.path.exists(ALT_VRT_PATH):
        raise SystemExit("❌ Decrypted altitude bundle didn’t contain GRC_alt.vrt next to the script.")


def _openssl_decrypt(enc_path: str, out_path: str, password: str):
    try:
        subprocess.check_call([
            "openssl", "enc", "-d", "-aes-256-cbc", "-pbkdf2",
            "-in", enc_path, "-out", out_path,
            "-pass", "pass:" + password
        ])
    except FileNotFoundError:
        raise SystemExit("❌ OpenSSL not found. Install it or decrypt in CI before running.")
    except subprocess.CalledProcessError as e:
        raise SystemExit(f"❌ OpenSSL decryption failed for {os.path.basename(enc_path)}: {e}")


# =============================================================================
# FETCH HELPERS
# =============================================================================
def robust_fetch_text(url: str, cache_txt: str, timeout: int = 60, tries: int = 6):
    """
    Returns (text, source) where source is one of:
      "network", "curl", "cache", "localfile"

    Supports:
      - url starting with file://
      - url being a local path
    """
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0 Safari/537.36"
        ),
        "Accept": "text/plain,text/*;q=0.9,*/*;q=0.8",
        "Connection": "close",
        "X-EKairos-Token": PRIVATE_WEATHERNOW_TOKEN,
    }
  
    # local file fast path
    if url.startswith("file://"):
        path = url[7:]
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                return f.read(), "localfile"

    if os.path.exists(url):
        with open(url, "r", encoding="utf-8", errors="replace") as f:
            return f.read(), "localfile"

    last_err = None
    session = requests.Session()

    for attempt in range(1, tries + 1):
        try:
            r = session.get(url, headers=headers, timeout=timeout)
            r.raise_for_status()
            text = r.text or ""
            if not text.strip():
                raise RuntimeError("Empty response body.")
            # light sanity: must look like TSV-ish
            first_line = text.splitlines()[0].strip()
            looks_like_tsv = ("\t" in first_line) and (len(first_line) >= 10)
            if ("Datetime" not in text) and (not looks_like_tsv):
                raise RuntimeError("Response does not look like expected TSV.")
            return text, "network"
        except Exception as e:
            last_err = e
            sleep_s = min(2 ** attempt, 20) + random.random()
            print(f"[fetch] attempt {attempt}/{tries} failed: {e}. Retrying in {sleep_s:.1f}s")
            time.sleep(sleep_s)

    # curl fallback
    try:
        print("[fetch] falling back to curl...")
        cp = subprocess.run(
            [
                "curl",
                "-L",
                "-A", headers["User-Agent"],
                "-H", "X-EKairos-Token: " + PRIVATE_WEATHERNOW_TOKEN,
                "--max-time", str(timeout),
                url
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        text = cp.stdout or ""
        if text.strip():
            first_line = text.splitlines()[0].strip()
            looks_like_tsv = ("\t" in first_line) and (len(first_line) >= 10)
            if ("Datetime" in text) or looks_like_tsv:
                return text, "curl"
        raise RuntimeError("curl returned empty/non-TSV output.")
    except Exception as e:
        print(f"[fetch] curl fallback failed: {e}")

    # cached fallback
    if cache_txt and os.path.exists(cache_txt):
        print(f"[fetch] using cached file: {cache_txt}")
        with open(cache_txt, "r", encoding="utf-8", errors="replace") as f:
            return f.read(), "cache"

    raise RuntimeError("Failed to fetch feed") from last_err


def print_latest_rows(df: pd.DataFrame, n: int = 8, title: str = ""):
    if title:
        print(title)
    if df is None or df.empty or "Datetime" not in df.columns:
        print("ℹ️ No rows to preview.")
        return

    cols = [c for c in ["Datetime", "webcode", "Latitude", "Longitude", "TNow", "RainIntensity"] if c in df.columns]
    tmp = df.dropna(subset=["Datetime"]).copy()
    tmp = tmp.sort_values("Datetime", ascending=False).head(n)

    print(f"🕒 Latest {min(n, len(tmp))} rows (Datetime desc):")
    for _, r in tmp.iterrows():
        parts = []
        for c in cols:
            v = r.get(c, "")
            if c == "Datetime":
                try:
                    vv = pd.to_datetime(v)
                    parts.append(f"{c}={vv.strftime('%Y-%m-%d %H:%M:%S%z') if vv.tzinfo else vv.strftime('%Y-%m-%d %H:%M:%S')}")
                except Exception:
                    parts.append(f"{c}={v}")
            else:
                parts.append(f"{c}={v}")
        print("  - " + " | ".join(parts))




# =============================================================================
# FTP HELPERS (optional)
# =============================================================================
def ftp_upload_file(local_file: str, timeout: int = 60, ftps=None):
    if not ftp_enabled():
        print("ℹ️ FTP disabled (missing env). Skipping upload.")
        return

    remote_filename = os.path.basename(local_file)
    own_connection = ftps is None
    if own_connection:
        ftps = ftps_connect_with_retries(FTP_HOST, FTP_USER, FTP_PASS, attempts=6, base_sleep=5, timeout=timeout)

    try:
        with open(local_file, "rb") as f:
            ftps.storbinary("STOR " + remote_filename, f)
        print(f"📤 Uploaded: {remote_filename}")
    finally:
        try:
            if own_connection:
                ftps.quit()
        except Exception:
            pass


def ftp_prune_timestamped(prefix: str, latest_name: str, keep: int, ftps=None):
    """
    Delete old timestamped PNGs and their JSON files, matching:
      {prefix}YYYY-MM-DD-HH-MM.png / .json

    Keeps, separately for .png and .json:
      - latest_name (and its .json)
      - newest keep timestamped
    """
    if not ftp_enabled():
        print("ℹ️ FTP disabled (missing env). Skipping remote prune.")
        return

    stamp = r"\d{4}-\d{2}-\d{2}-\d{2}-\d{2}"
    patterns = [(ext, re.compile("^" + re.escape(prefix) + stamp + r"\." + ext + "$")) for ext in ("png", "json")]

    own_connection = ftps is None
    if own_connection:
        ftps = ftps_connect_with_retries(FTP_HOST, FTP_USER, FTP_PASS, attempts=6, base_sleep=5, timeout=60)


    try:
        try:
            names = ftps.nlst()
        except Exception as e:
            print("⚠️ Could not list remote directory:", e)
            return

        basenames = [os.path.basename(n) for n in names if n]
        latest_json = os.path.splitext(latest_name)[0] + ".json"

        for ext, pat in patterns:
            timestamped = sorted(n for n in basenames
                                 if pat.match(n) and n not in (latest_name, latest_json))
            if len(timestamped) <= keep:
                print(f"ℹ️ {len(timestamped)} timestamped files (.{ext}) ≤ keep={keep}. Nothing to delete.")
                continue

            for fname in timestamped[:-keep]:
                try:
                    ftps.delete(fname)
                    print("🧹 Deleted old remote file:", fname)
                except Exception as e:
                    print(f"⚠️ Failed to delete {fname}: {e}")

    finally:
        try:
            if own_connection:
                ftps.quit()
        except Exception:
            pass


# =============================================================================
# NUMERICS: ALTITUDE SAMPLING
# =============================================================================
def sample_altitude_vrt_m(vrt_path: str, lons, lats) -> np.ndarray:
    lons = np.asarray(lons, dtype=float)
    lats = np.asarray(lats, dtype=float)

    with rasterio.open(vrt_path) as src:
        if src.crs is None:
            raise RuntimeError("Altitude VRT has no CRS defined.")
        if src.crs.to_string() != "EPSG:4326":
            xs, ys = rio_transform("EPSG:4326", src.crs, lons.tolist(), lats.tolist())
        else:
            xs, ys = lons.tolist(), lats.tolist()

        samples = list(src.sample(zip(xs, ys)))
        arr = np.array(samples, dtype=float).reshape(-1)

        nodata = src.nodata
        if nodata is not None:
            arr = np.where(arr == nodata, np.nan, arr)

        arr = np.where(np.isfinite(arr), arr, np.nan)

    return arr


def sample_altitude_raster_m(raster_path: str, xs, ys, input_crs: str) -> np.ndarray:
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)

    with rasterio.open(raster_path) as src:
        if src.crs is None:
            raise RuntimeError("Altitude raster has no CRS defined.")

        if str(src.crs) != str(input_crs):
            x2, y2 = rio_transform(str(input_crs), src.crs, xs.tolist(), ys.tolist())
        else:
            x2, y2 = xs.tolist(), ys.tolist()

        samples = list(src.sample(zip(x2, y2)))
        arr = np.array(samples, dtype=float).reshape(-1)

        nodata = src.nodata
        if nodata is not None:
            arr = np.where(arr == nodata, np.nan, arr)

        arr = np.where(np.isfinite(arr), arr, np.nan)

    return arr


# =============================================================================
# NUMERICS: LAPSE
# =============================================================================
def fit_global_lapse_rate(tnow_c: np.ndarray, alt_m: np.ndarray) -> float:
    mask = np.isfinite(tnow_c) & np.isfinite(alt_m)
    if mask.sum() < 8:
        return LAPSE_DEFAULT
    x = alt_m[mask]
    y = tnow_c[mask]
    b, _a = np.polyfit(x, y, 1)
    if not (LAPSE_MIN <= b <= LAPSE_MAX):
        return LAPSE_DEFAULT
    return float(b)


# =============================================================================
# NUMERICS: WET-BULB TEMPERATURE AND PRECIPITATION TYPE
# =============================================================================
def wet_bulb_stull(t_c, rh_pct):
    """
    Wet-bulb temperature (°C) from air temperature (°C) and relative humidity (%),
    Stull (2011), J. Appl. Meteor. Climatol. 50, 2267-2269. Valid roughly for
    RH 5-99 % and T -20..50 °C at near sea-level pressure.
    """
    t = np.asarray(t_c, dtype=float)
    rh = np.clip(np.asarray(rh_pct, dtype=float), 5.0, 100.0)
    tw = (
        t * np.arctan(0.151977 * np.sqrt(rh + 8.313659))
        + np.arctan(t + rh)
        - np.arctan(rh - 1.676331)
        + 0.00391838 * rh ** 1.5 * np.arctan(0.023101 * rh)
        - 4.686035
    )
    # Wet-bulb can never exceed air temperature
    return np.minimum(tw, t)


def classify_precip_type(intensity, t_grid, rh_grid, base_mask):
    """
    Returns (snow_mask, sleet_mask, tw_grid) using wet-bulb thresholds:
      snow  : Tw <= SNOW_TW_C
      sleet : SNOW_TW_C < Tw <= SLEET_TW_C
      rain  : everything else that is precipitating
    """
    rh = np.where(np.isfinite(rh_grid), rh_grid, RH_FALLBACK)
    tw = wet_bulb_stull(t_grid, rh)

    precip = (
        np.asarray(base_mask, dtype=bool) &
        np.isfinite(intensity) &
        np.isfinite(tw) &
        (np.nan_to_num(intensity, nan=-1.0) > RAIN_THRESH)
    )
    snow = precip & (tw <= SNOW_TW_C)
    sleet = precip & (tw > SNOW_TW_C) & (tw <= SLEET_TW_C)
    return snow, sleet, tw


def snow_level_m(tw_grid, cell_alt_m, lapse):
    """
    Altitude (m) at which Tw drops to SNOW_TW_C, assuming Tw changes with height
    at the local temperature lapse rate (°C/m, negative).
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.asarray(cell_alt_m, dtype=float) + (SNOW_TW_C - np.asarray(tw_grid, dtype=float)) / lapse
    z = np.where(np.isfinite(z), z, np.nan)
    return np.clip(z, ISO_ALT_MIN_M, ISO_ALT_MAX_M)


def draw_sleet_symbols(ax, grid_x, grid_y, sleet_mask, min_sep, max_points,
                       seed, fontsize, stroke_w):
    sx, sy = downsample_mask_points(
        grid_x, grid_y, sleet_mask,
        max_points=max_points, min_sep=min_sep, seed=seed
    )
    for x, y in zip(sx, sy):
        ax.text(
            x, y, SLEET_SYMBOL,
            ha="center", va="center",
            fontsize=fontsize * 0.85,
            color=SLEET_SYMBOL_COLOR,
            zorder=6,
            path_effects=[pe.withStroke(linewidth=stroke_w, foreground="white")]
        )
    print(f"❄• Sleet symbols placed at {len(sx)} point(s).")
    return len(sx)


# =============================================================================
# NUMERICS: IDW (ANY-NEIGHBOR VALIDITY FIX)
# =============================================================================
def idw_any_neighbor(x, y, z, xi, yi, power=2, max_distance=1.0, k=8) -> np.ndarray:
    """
    Generic IDW:
      - x,y,z are station coordinates (same units)
      - xi,yi are grids
      - max_distance in same units
      - Valid if ANY neighbor within max_distance exists (not "all K finite")
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    z = np.asarray(z, dtype=float)

    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    x, y, z = x[ok], y[ok], z[ok]

    if len(z) < 3:
        return np.full_like(xi, np.nan, dtype=float)

    tree = cKDTree(np.c_[x, y])
    dist, idx = tree.query(
        np.c_[xi.ravel(), yi.ravel()],
        k=min(k, len(z)),
        distance_upper_bound=max_distance
    )

    if dist.ndim == 1:
        dist = dist.reshape(-1, 1)
        idx = idx.reshape(-1, 1)

    finite = np.isfinite(dist) & (idx < len(z))
    has_any = np.any(finite, axis=1)

    zi = np.full(dist.shape[0], np.nan, dtype=float)

    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.zeros_like(dist, dtype=float)
        w[finite] = 1.0 / np.power(dist[finite], power)
        w = np.where((dist == 0) & finite, 1e12, w)

        zv = np.zeros_like(dist, dtype=float)
        zv[finite] = z[idx[finite]]

        num = np.sum(w * zv, axis=1)
        den = np.sum(w, axis=1)

        good = has_any & (den > 0)
        zi[good] = num[good] / den[good]

    return zi.reshape(xi.shape)


# =============================================================================
# NUMERICS: THINNING (MIN-DISTANCE)
# =============================================================================
def downsample_mask_points(grid_x, grid_y, mask, max_points=5000, min_sep=0.04, seed=123):
    """
    Works in whatever units grid_x/grid_y are in.
    """
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return np.array([]), np.array([])

    pts = np.column_stack([grid_x[ys, xs], grid_y[ys, xs]])
    rng = np.random.default_rng(seed)
    pts = pts[rng.permutation(len(pts))]

    # Every candidate is checked against ALL kept points: a KD-tree of the
    # older ones (rebuilt every 150) plus a brute-force check of the recent ones.
    kept = []
    kept_tree = None
    tree_count = 0

    for p in pts:
        too_close = False
        if kept_tree is not None:
            d, _ = kept_tree.query(p, k=1)
            too_close = d < min_sep
        if not too_close and len(kept) > tree_count:
            recent = np.asarray(kept[tree_count:])
            too_close = np.min(np.hypot(recent[:, 0] - p[0], recent[:, 1] - p[1])) < min_sep
        if too_close:
            continue
        kept.append(p)
        if len(kept) - tree_count >= 150:
            kept_tree = cKDTree(np.array(kept))
            tree_count = len(kept)
        if len(kept) >= max_points:
            break

    kept = np.array(kept)
    return kept[:, 0], kept[:, 1]


# =============================================================================
# TEMPERATURE GRID: LOCAL REGRESSION (Greece WGS84)
# =============================================================================
def build_temperature_grid_local_lr_wgs(
    lon_min, lon_max, lat_min, lat_max,
    grid_lon, grid_lat,
    station_lons, station_lats,
    station_tnow, station_alt_m,
    alt_vrt_path,
    grid_n,
):
    to_egsa = Transformer.from_crs("EPSG:4326", "EPSG:2100", always_xy=True)
    st_x, st_y = to_egsa.transform(station_lons.tolist(), station_lats.tolist())
    st_x = np.asarray(st_x, dtype=float)
    st_y = np.asarray(st_y, dtype=float)

    st_t = np.asarray(station_tnow, dtype=float)
    st_alt = np.asarray(station_alt_m, dtype=float)

    ok = np.isfinite(st_x) & np.isfinite(st_y) & np.isfinite(st_t) & np.isfinite(st_alt)
    st_x, st_y, st_t, st_alt = st_x[ok], st_y[ok], st_t[ok], st_alt[ok]

    if len(st_t) < 10:
        shape = grid_lon.shape
        return (np.full(shape, np.nan), np.full(shape, np.nan), np.full(shape, np.nan), LAPSE_DEFAULT)

    b_global = fit_global_lapse_rate(st_t, st_alt)
    t0_global = np.nanmedian(st_t - b_global * st_alt)

    # Coarse lon/lat grid
    c_lon = np.linspace(lon_min, lon_max, TEMP_COARSE_N)
    c_lat = np.linspace(lat_min, lat_max, TEMP_COARSE_N)
    c_grid_lon, c_grid_lat = np.meshgrid(c_lon, c_lat)

    c_alt = sample_altitude_vrt_m(alt_vrt_path, c_grid_lon.ravel(), c_grid_lat.ravel()).reshape(c_grid_lon.shape)

    c_x, c_y = to_egsa.transform(c_grid_lon.ravel().tolist(), c_grid_lat.ravel().tolist())
    c_x = np.asarray(c_x, dtype=float)
    c_y = np.asarray(c_y, dtype=float)

    tree = cKDTree(np.c_[st_x, st_y])
    dists, idx = tree.query(
        np.c_[c_x, c_y],
        k=min(K_LOCAL, len(st_t)),
        distance_upper_bound=R_LOCAL_M
    )

    if dists.ndim == 1:
        dists = dists.reshape(-1, 1)
        idx = idx.reshape(-1, 1)

    pred = np.full(c_x.shape[0], np.nan, dtype=float)
    b_loc = np.full(c_x.shape[0], np.nan, dtype=float)
    a_loc = np.full(c_x.shape[0], np.nan, dtype=float)

    for i in range(c_x.shape[0]):
        di = dists[i]
        ii = idx[i]
        m = np.isfinite(di) & (ii < len(st_t))
        if not np.any(m):
            continue
        di = di[m]
        ii = ii[m]
        t = st_t[ii]
        a = st_alt[ii]

        m2 = np.isfinite(t) & np.isfinite(a)
        if m2.sum() < MIN_NBR:
            continue
        t = t[m2]
        a = a[m2]
        di = di[m2]

        if (np.nanmax(a) - np.nanmin(a)) < ALT_RANGE_MIN_M:
            continue

        try:
            if USE_DISTANCE_WEIGHTS:
                w = 1.0 / (di + 2000.0)
                b, intercept = np.polyfit(a, t, 1, w=w)
            else:
                b, intercept = np.polyfit(a, t, 1)
        except Exception:
            continue

        if not (LAPSE_MIN <= b <= LAPSE_MAX):
            continue

        alt_here = c_alt.ravel()[i]
        if not np.isfinite(alt_here):
            continue

        pred[i] = intercept + b * alt_here
        b_loc[i] = b
        a_loc[i] = intercept

    c_alt_flat = c_alt.ravel()
    fallback_temp = t0_global + b_global * c_alt_flat
    pred = np.where(np.isfinite(pred), pred, fallback_temp)

    missing = ~np.isfinite(b_loc) | ~np.isfinite(a_loc)
    b_loc = np.where(missing, b_global, b_loc)
    a_loc = np.where(missing, t0_global, a_loc)

    pred_coarse = pred.reshape(c_grid_lon.shape)
    b_coarse = b_loc.reshape(c_grid_lon.shape)
    a_coarse = a_loc.reshape(c_grid_lon.shape)

    zoom_factor = grid_n / float(TEMP_COARSE_N)
    temp_fine = zoom(pred_coarse, zoom=(zoom_factor, zoom_factor), order=1)
    b_fine = zoom(b_coarse, zoom=(zoom_factor, zoom_factor), order=1)
    a_fine = zoom(a_coarse, zoom=(zoom_factor, zoom_factor), order=1)

    def force_shape(arr, shape):
        if arr.shape == shape:
            return arr
        out = np.full(shape, np.nan, dtype=float)
        h = min(shape[0], arr.shape[0])
        w = min(shape[1], arr.shape[1])
        out[:h, :w] = arr[:h, :w]
        return out

    shape = grid_lon.shape
    temp_fine = force_shape(temp_fine, shape)
    b_fine = force_shape(b_fine, shape)
    a_fine = force_shape(a_fine, shape)

    return temp_fine, b_fine, a_fine, b_global


# =============================================================================
# TEMPERATURE GRID: LOCAL REGRESSION (EGSA regions)
# =============================================================================
def build_temperature_grid_local_lr_projected(
    grid_x_m, grid_y_m,
    station_x_m, station_y_m,
    station_tnow, station_alt_m,
    transformer_proj_to_wgs,
    alt_vrt_path,
    x_min, x_max, y_min, y_max,
    grid_n,
):
    st_x = np.asarray(station_x_m, dtype=float)
    st_y = np.asarray(station_y_m, dtype=float)
    st_t = np.asarray(station_tnow, dtype=float)
    st_alt = np.asarray(station_alt_m, dtype=float)

    ok = np.isfinite(st_x) & np.isfinite(st_y) & np.isfinite(st_t) & np.isfinite(st_alt)
    st_x, st_y, st_t, st_alt = st_x[ok], st_y[ok], st_t[ok], st_alt[ok]

    if len(st_t) < 10:
        shape = grid_x_m.shape
        return (np.full(shape, np.nan), np.full(shape, np.nan), np.full(shape, np.nan), LAPSE_DEFAULT)

    b_global = fit_global_lapse_rate(st_t, st_alt)
    t0_global = np.nanmedian(st_t - b_global * st_alt)

    c_x = np.linspace(x_min, x_max, TEMP_COARSE_N)
    c_y = np.linspace(y_min, y_max, TEMP_COARSE_N)
    c_grid_x, c_grid_y = np.meshgrid(c_x, c_y)

    c_lon, c_lat = transformer_proj_to_wgs.transform(c_grid_x.ravel().tolist(), c_grid_y.ravel().tolist())
    c_alt = sample_altitude_vrt_m(alt_vrt_path, np.array(c_lon), np.array(c_lat)).reshape(c_grid_x.shape)

    tree = cKDTree(np.c_[st_x, st_y])
    dists, idx = tree.query(
        np.c_[c_grid_x.ravel(), c_grid_y.ravel()],
        k=min(K_LOCAL, len(st_t)),
        distance_upper_bound=R_LOCAL_M
    )

    if dists.ndim == 1:
        dists = dists.reshape(-1, 1)
        idx = idx.reshape(-1, 1)

    pred = np.full(c_grid_x.size, np.nan, dtype=float)
    b_loc = np.full(c_grid_x.size, np.nan, dtype=float)
    a_loc = np.full(c_grid_x.size, np.nan, dtype=float)

    for i in range(c_grid_x.size):
        di = dists[i]
        ii = idx[i]
        m = np.isfinite(di) & (ii < len(st_t))
        if not np.any(m):
            continue
        di = di[m]
        ii = ii[m]
        t = st_t[ii]
        a = st_alt[ii]

        m2 = np.isfinite(t) & np.isfinite(a)
        if m2.sum() < MIN_NBR:
            continue
        t = t[m2]
        a = a[m2]
        di = di[m2]

        if (np.nanmax(a) - np.nanmin(a)) < ALT_RANGE_MIN_M:
            continue

        try:
            if USE_DISTANCE_WEIGHTS:
                w = 1.0 / (di + 2000.0)
                b, intercept = np.polyfit(a, t, 1, w=w)
            else:
                b, intercept = np.polyfit(a, t, 1)
        except Exception:
            continue

        if not (LAPSE_MIN <= b <= LAPSE_MAX):
            continue

        alt_here = c_alt.ravel()[i]
        if not np.isfinite(alt_here):
            continue

        pred[i] = intercept + b * alt_here
        b_loc[i] = b
        a_loc[i] = intercept

    c_alt_flat = c_alt.ravel()
    fallback_temp = t0_global + b_global * c_alt_flat
    pred = np.where(np.isfinite(pred), pred, fallback_temp)

    missing = ~np.isfinite(b_loc) | ~np.isfinite(a_loc)
    b_loc = np.where(missing, b_global, b_loc)
    a_loc = np.where(missing, t0_global, a_loc)

    pred_coarse = pred.reshape(c_grid_x.shape)
    b_coarse = b_loc.reshape(c_grid_x.shape)
    a_coarse = a_loc.reshape(c_grid_x.shape)

    zoom_factor = grid_n / float(TEMP_COARSE_N)
    temp_fine = zoom(pred_coarse, zoom=(zoom_factor, zoom_factor), order=1)
    b_fine = zoom(b_coarse, zoom=(zoom_factor, zoom_factor), order=1)
    a_fine = zoom(a_coarse, zoom=(zoom_factor, zoom_factor), order=1)

    def force_shape(arr, shape):
        if arr.shape == shape:
            return arr
        out = np.full(shape, np.nan, dtype=float)
        h = min(shape[0], arr.shape[0])
        w = min(shape[1], arr.shape[1])
        out[:h, :w] = arr[:h, :w]
        return out

    shape = grid_x_m.shape
    temp_fine = force_shape(temp_fine, shape)
    b_fine = force_shape(b_fine, shape)
    a_fine = force_shape(a_fine, shape)

    return temp_fine, b_fine, a_fine, b_global


# =============================================================================
# COMMON FEED CLEANING
# =============================================================================
def load_and_clean_feed(text: str, cache_txt: str = "", lon_min=None, lon_max=None) -> pd.DataFrame:
    df = pd.read_csv(StringIO(text), delimiter="\t", engine="python")
    df.columns = [str(c).replace("\ufeff", "").strip() for c in df.columns]

    needed = ["Latitude", "Longitude", "RainIntensity", "Datetime"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise RuntimeError("Missing columns in feed: " + ", ".join(missing))

    df["Latitude"] = pd.to_numeric(df["Latitude"], errors="coerce")
    df["Longitude"] = pd.to_numeric(df["Longitude"], errors="coerce")
    df["RainIntensity"] = pd.to_numeric(df["RainIntensity"], errors="coerce")

    if "TNow" in df.columns:
        df["TNow"] = pd.to_numeric(df["TNow"], errors="coerce")
    else:
        df["TNow"] = np.nan

    if "RHNow" in df.columns:
        df["RHNow"] = pd.to_numeric(df["RHNow"], errors="coerce")
        df.loc[(df["RHNow"] < 1) | (df["RHNow"] > 100), "RHNow"] = np.nan
    else:
        df["RHNow"] = np.nan

    df["Datetime"] = pd.to_datetime(df["Datetime"], errors="coerce")
    dt = df["Datetime"]
    try:
        if getattr(dt.dt, "tz", None) is None:
            dt = dt.dt.tz_localize("Europe/Athens", ambiguous="NaT", nonexistent="NaT")
        else:
            dt = dt.dt.tz_convert("Europe/Athens")
    except Exception as e:
        print(f"⚠️ Datetime tz handling failed ({e}); leaving as-is (may be naive).")
    df["Datetime"] = dt

    before = len(df)
    df = df.dropna(subset=["Latitude", "Longitude", "RainIntensity", "Datetime"]).copy()
    print(f"🧹 dropna essentials: {before} -> {len(df)} (removed {before - len(df)})")

    before = len(df)
    df = df[(df["Latitude"] != 0) & (df["Longitude"] != 0)].copy()
    print(f"🧹 drop zero lat/lon: {before} -> {len(df)} (removed {before - len(df)})")

    if "webcode" in df.columns:
        bad = ["agrivate_rizia"]
        before = len(df)
        df = df[~df["webcode"].astype(str).str.lower().isin(bad)].copy()
        print(f"🧹 remove bad webcodes {bad}: {before} -> {len(df)} (removed {before - len(df)})")

    # Optional lon/lat guard (region-specific)
    if lon_min is not None:
        before = len(df)
        df = df[df["Longitude"] >= float(lon_min)].copy()
        print(f"🧹 lon >= {lon_min}: {before} -> {len(df)} (removed {before - len(df)})")

    if lon_max is not None:
        before = len(df)
        df = df[df["Longitude"] <= float(lon_max)].copy()
        print(f"🧹 lon <= {lon_max}: {before} -> {len(df)} (removed {before - len(df)})")

    before = len(df)
    df = df.dropna(subset=["Datetime"]).copy()
    print(f"🧹 drop NaT after tz: {before} -> {len(df)} (removed {before - len(df)})")

    return df


# =============================================================================
# REGION RUNNERS: GREECE (WGS84)
# =============================================================================
def run_greece():
    print("\n====================")
    print("RUN: Greece (WGS84)")
    print("====================")

    ensure_geojson_and_altitude_bundle()

    if not os.path.exists(GREECE_GEOJSON_PATH):
        print(f"❌ Missing: {GREECE_GEOJSON_PATH}")
        return
    if not os.path.exists(ALT_VRT_PATH):
        print(f"❌ Missing: {ALT_VRT_PATH}")
        return

    # Greece region parameters (from your script)
    GRID_N = 300
    GRID_LON_MIN, GRID_LON_MAX = 19.0, 30.0
    GRID_LAT_MIN, GRID_LAT_MAX = 34.5, 42.5

    IDW_POWER = 2
    IDW_K = 8
    MAX_DISTANCE_DEG = 1.0
    DISTANCE_MASK_DEG = 1.5

    TIME_WINDOW_MIN = 45

    # snowflake thinning in degrees
    # ~0.15° ≈ 20 px at 300 dpi: flakes no longer stack into a solid block,
    # so the pink snow fill and its outline stay visible between them.
    MIN_SEP_DEG = 0.15
    MAX_SNOWFLAKES = DEFAULT_MAX_SNOWFLAKES
    SNOW_SEED = DEFAULT_SNOW_SEED
    SNOW_FONTSIZE = DEFAULT_SNOW_FONTSIZE
    SNOW_STROKE_W = DEFAULT_SNOW_STROKE_W

    # label density
    LABEL_EVERY_N = 1          # fewer flakes now, so consider every one...
    LABEL_MIN_SEP_DEG = 0.35   # ...but keep labels at least this far apart
    LABEL_FONTSIZE = 6
    LABEL_Y_OFFSET_DEG = 0.03

    output_dir = os.path.join(BASE_DIR, "rainintensitymaps")
    os.makedirs(output_dir, exist_ok=True)

    cache_txt = os.path.join(BASE_DIR, "weathernow_cached.txt")

    # Fetch
    try:
        text, source = shared_weather_feed(CURRENTWEATHER_URL, cache_txt=cache_txt, timeout=60, tries=6)
        print("source:", source)
        with open(cache_txt, "w", encoding="utf-8") as f:
            f.write(text)
    except Exception as e:
        print("❌ Failed to fetch data from feed.")
        return

    df = load_and_clean_feed(text, lon_max=30)
    print(f"📥 Raw(cleaned) rows: {len(df)}")
    print_latest_rows(df, n=8, title="(Cleaned feed preview)")

    # Time filter
    athens_now = datetime.now(ATHENS_TZ)

    time_threshold = athens_now - timedelta(minutes=TIME_WINDOW_MIN)
    print("athens_now:", athens_now)
    print("max file datetime:", df["Datetime"].max())
    print("min file datetime:", df["Datetime"].min())
    print("time_threshold:", time_threshold)

    before = len(df)
    df = df[df["Datetime"] >= time_threshold].copy()
    print(f"⏱️ time filter (last {TIME_WINDOW_MIN} min): {before} -> {len(df)} (removed {before - len(df)})")
    if df.empty:
      print("⚠️ No data points available within the time window. Exiting.")
      return

    data_until = df["Datetime"].max()
    data_until_str = fmt_data_until(data_until)


    # Optional Greece-only filter
    if "Country" in df.columns:
        before = len(df)
        c = df["Country"].astype(str).str.strip().str.upper()
        df = df[c.isin(["GR", "GREECE"])].copy()
        print(f"🇬🇷 Country filter: {before} -> {len(df)} (removed {before - len(df)})")

    print_latest_rows(df, n=8, title="(After time/country preview)")
    data_until = df["Datetime"].max()
    data_until_str = fmt_data_until(data_until)


    rain_df = prepare_rainintensity_data(df)
    if rain_df.empty:
        print("⚠️ No rain-intensity stations left after exclusions.")
        return
    lats = rain_df["Latitude"].values.astype(float)
    lons = rain_df["Longitude"].values.astype(float)
    intens = rain_df["RainIntensity"].values.astype(float)
    
    # keep temperature from full df so snowline/lapse still uses all valid stations
    tnow = df["TNow"].values.astype(float)
    temp_lats = df["Latitude"].values.astype(float)
    temp_lons = df["Longitude"].values.astype(float)

    # grid in degrees
    grid_x, grid_y = np.meshgrid(
        np.linspace(GRID_LON_MIN, GRID_LON_MAX, GRID_N),
        np.linspace(GRID_LAT_MIN, GRID_LAT_MAX, GRID_N)
    )

    # geometry mask
    greece = shared_greece_geometry()
    if greece.crs is None:
        greece = greece.set_crs("EPSG:4326")
    if greece.crs.to_string() != "EPSG:4326":
        greece = greece.to_crs("EPSG:4326")

    grid_points = gpd.GeoDataFrame(
        geometry=gpd.points_from_xy(grid_x.ravel(), grid_y.ravel()),
        crs="EPSG:4326"
    )
    try:
        boundary = greece.geometry.union_all()
    except AttributeError:
        boundary = greece.geometry.unary_union
    geo_mask = grid_points.geometry.within(boundary).values.reshape(grid_x.shape)

    # distance mask (degrees)
    st_tree = cKDTree(np.c_[lons, lats])
    dists, _ = st_tree.query(np.c_[grid_x.ravel(), grid_y.ravel()])
    distance_mask = dists.reshape(grid_x.shape) <= DISTANCE_MASK_DEG

    final_mask = geo_mask & distance_mask

    # interpolate intensity
    grid_intensity = idw_any_neighbor(
        lons, lats, intens, grid_x, grid_y,
        power=IDW_POWER,
        max_distance=MAX_DISTANCE_DEG,
        k=IDW_K
    )

    masked_intensity = np.full(grid_x.shape, np.nan, dtype=float)
    masked_intensity[final_mask] = grid_intensity[final_mask]

    # local regression temperature grid
    station_alt = sample_altitude_vrt_m(ALT_VRT_PATH, temp_lons, temp_lats)
    grid_tnow, grid_b, grid_a, b_global = build_temperature_grid_local_lr_wgs(
      GRID_LON_MIN, GRID_LON_MAX, GRID_LAT_MIN, GRID_LAT_MAX,
      grid_x, grid_y,
      temp_lons, temp_lats,
      tnow, station_alt,
      ALT_VRT_PATH,
      grid_n=GRID_N
    )

    # humidity grid -> wet-bulb temperature -> rain / sleet / snow
    rh_st = df["RHNow"].values.astype(float)
    grid_rh = idw_any_neighbor(
        temp_lons, temp_lats, rh_st, grid_x, grid_y,
        power=IDW_POWER, max_distance=MAX_DISTANCE_DEG, k=IDW_K
    )
    snow_mask, sleet_mask, grid_tw = classify_precip_type(
        masked_intensity, grid_tnow, grid_rh, final_mask
    )
    print(f"🌨️ cells: snow={int(snow_mask.sum())}, sleet={int(sleet_mask.sum())}")

    with np.errstate(divide="ignore", invalid="ignore"):
        cell_alt_m = (grid_tnow - grid_a) / grid_b
    iso_alt_m = snow_level_m(grid_tw, cell_alt_m, grid_b)

    # outputs
    ts = athens_now.strftime("%Y-%m-%d-%H-%M")
    prefix = "rain_intensity_"
    latest_name = "latest.png"

    out_png = os.path.join(output_dir, f"{prefix}{ts}.png")
    out_latest = os.path.join(output_dir, latest_name)

    # plot
    fig, ax = plt.subplots(figsize=(10, 10), dpi=300)

    img, snow_img, sleet_img = plot_rain_snow_layers(
        ax=ax,
        intensity=masked_intensity,
        snow_mask=snow_mask,
        sleet_mask=sleet_mask,
        extent=(GRID_LON_MIN, GRID_LON_MAX, GRID_LAT_MIN, GRID_LAT_MAX),
        rain_cmap=CMAP_GREECE_EGSA,
        snow_cmap=CMAP_SNOW_GREECE_EGSA,
        sleet_cmap=CMAP_SLEET_GREECE_EGSA,
        norm=NORM_GREECE_EGSA,
        alpha=0.7,
    )

    greece.boundary.plot(ax=ax, color="black", linewidth=0.5)

    contour_levels = [0.1, 2, 6, 36, 100]
    ax.contour(grid_x, grid_y, masked_intensity, levels=contour_levels, colors="black", linewidths=1)

    sx, sy = downsample_mask_points(
        grid_x, grid_y, snow_mask,
        max_points=MAX_SNOWFLAKES,
        min_sep=MIN_SEP_DEG,
        seed=SNOW_SEED
    )

    for x, y in zip(sx, sy):
        ax.text(
            x, y, "❄",
            ha="center", va="center",
            fontsize=SNOW_FONTSIZE,
            color="black",
            path_effects=[pe.withStroke(linewidth=SNOW_STROKE_W, foreground="white")]
        )

    if len(sx) > 0:
        print(f"❄ Snow flags placed at {len(sx)} point(s) (min_sep={MIN_SEP_DEG}).")
    else:
        print("❄ No snow grid points found with current thresholds.")



    draw_sleet_symbols(ax, grid_x, grid_y, sleet_mask, MIN_SEP_DEG,
                       MAX_SNOWFLAKES, SNOW_SEED + 1, SNOW_FONTSIZE, SNOW_STROKE_W)

    # labels
    if len(sx) > 0:
        x_axis = grid_x[0, :]
        y_axis = grid_y[:, 0]
        label_pts = []
        for k, (x, y) in enumerate(zip(sx, sy)):
            if LABEL_EVERY_N > 1 and (k % LABEL_EVERY_N) != 0:
                continue
            if label_pts and np.min(np.hypot(*(np.array(label_pts) - [x, y]).T)) < LABEL_MIN_SEP_DEG:
                continue
            j = int(np.argmin(np.abs(x_axis - x)))
            i = int(np.argmin(np.abs(y_axis - y)))
            z = iso_alt_m[i, j]
            if not np.isfinite(z):
                continue
            z_round = int(round(z / ISO_ALT_ROUND_M) * ISO_ALT_ROUND_M)
            label_pts.append([x, y])
            ax.text(
                x, y - LABEL_Y_OFFSET_DEG,
                f"{z_round}m+",
                ha="center", va="top",
                fontsize=LABEL_FONTSIZE,
                color="black",
                path_effects=[pe.withStroke(linewidth=1.2, foreground="white")]
            )

    add_rain_snow_colorbars(
        ax, img, snow_img, sleet_img=sleet_img,
        boundaries=BOUNDS_GREECE_EGSA,
        ticks=[2, 6, 36, 100],
        ticklabels=["2", "6", "36", "100"],
        extend="both",
    )

    # No title, axis titles or text boxes: times, version and thresholds go to the JSON.
    ax.tick_params(axis="both", which="major", labelsize=10, pad=2)

    plt.subplots_adjust(top=0.95, bottom=0.08, left=0.08, right=0.92)

    meta = rain_map_meta("greece", athens_now, data_until, masked_intensity, snow_mask, sleet_mask,
                         lapse_c_per_km=b_global * 1000, version="v4.0-local")
    files = save_map_with_json(fig, out_png, out_latest, meta)

    # FTP
    try:
        ftp_publish_map(files, prefix, latest_name, 48)
    except Exception as e:
        print(f"⚠️ FTP upload/prune failed: {e}")


# =============================================================================
# REGION RUNNERS: EGSA GENERIC (Attica/Crete/NE Greece/SW Greece)
# =============================================================================
def run_egsa_region(cfg: dict):
    """
    cfg keys:
      name, bbox (lon_min, lon_max, lat_min, lat_max),
      prefix, latest_name,
      time_window_min,
      grid_n,
      idw: power, k, max_distance_m, distance_mask_m,
      snow: min_sep_m, max_snowflakes, fontsize, stroke_w, seed,
      labels: every_n, min_sep_m, y_offset_m, fontsize,
      footer_version
    """
    print("\n====================")
    print(f"RUN: {cfg['name']} (EGSA87 EPSG:2100)")
    print("====================")

    ensure_geojson_and_altitude_bundle()
    if not os.path.exists(GREECE_GEOJSON_PATH):
        print(f"❌ Missing: {GREECE_GEOJSON_PATH}")
        return
    if not os.path.exists(ALT_VRT_PATH):
        print(f"❌ Missing: {ALT_VRT_PATH}")
        return

    CRS_WGS84 = "EPSG:4326"
    CRS_EGSA87 = "EPSG:2100"

    lon_min, lon_max, lat_min, lat_max = cfg["bbox"]
    GRID_N = int(cfg.get("grid_n", 300))

    # transforms
    wgs_to_egsa = Transformer.from_crs(CRS_WGS84, CRS_EGSA87, always_xy=True)
    egsa_to_wgs = Transformer.from_crs(CRS_EGSA87, CRS_WGS84, always_xy=True)

    # bbox corners to EGSA
    corners_lon = [lon_min, lon_min, lon_max, lon_max]
    corners_lat = [lat_min, lat_max, lat_min, lat_max]
    corners_x, corners_y = wgs_to_egsa.transform(corners_lon, corners_lat)
    x_min, x_max = float(np.min(corners_x)), float(np.max(corners_x))
    y_min, y_max = float(np.min(corners_y)), float(np.max(corners_y))

    output_dir = os.path.join(BASE_DIR, "rainintensitymaps")
    os.makedirs(output_dir, exist_ok=True)
    cache_txt = os.path.join(BASE_DIR, "weathernow_cached.txt")

    # fetch
    try:
        text, source = shared_weather_feed(CURRENTWEATHER_URL, cache_txt=cache_txt, timeout=60, tries=6)
        print("source:", source)
        with open(cache_txt, "w", encoding="utf-8") as f:
            f.write(text)
    except Exception as e:
        print(f"❌ Failed to fetch data: {e}")
        return

    df = load_and_clean_feed(text, lon_min=19, lon_max=30)

    print(f"📥 Raw(cleaned) rows: {len(df)}")

    # time filter
    athens_now = datetime.now(ATHENS_TZ)
    tw = int(cfg.get("time_window_min", 45))
    time_threshold = athens_now - timedelta(minutes=tw)

    print("athens_now:", athens_now)
    print("max file datetime:", df["Datetime"].max())
    print("min file datetime:", df["Datetime"].min())
    print("time_threshold:", time_threshold)

    before = len(df)
    df = df[df["Datetime"] >= time_threshold].copy()
    print(f"⏱️ time filter (last {tw} min): {before} -> {len(df)} (removed {before - len(df)})")

    # Greece only if column exists
    if "Country" in df.columns:
        c = df["Country"].astype(str).str.strip().str.upper()
        df = df[c.isin(["GR", "GREECE"])].copy()

    if df.empty:
        print("⚠️ No data points available within the time window. Exiting.")
        return

    # station arrays
    rain_df = prepare_rainintensity_data(df)

    if rain_df.empty:
      print("⚠️ No rain-intensity stations left after exclusions.")
      return

    lats = rain_df["Latitude"].values.astype(float)
    lons = rain_df["Longitude"].values.astype(float)
    intens = rain_df["RainIntensity"].values.astype(float)
    
    # keep temperature inputs from full df
    temp_lats = df["Latitude"].values.astype(float)
    temp_lons = df["Longitude"].values.astype(float)
    tnow = df["TNow"].values.astype(float)
    
    # project rain stations to EGSA
    st_x, st_y = wgs_to_egsa.transform(lons.tolist(), lats.tolist())
    st_x = np.asarray(st_x, dtype=float)
    st_y = np.asarray(st_y, dtype=float)
    
    # project temp stations separately
    temp_x, temp_y = wgs_to_egsa.transform(temp_lons.tolist(), temp_lats.tolist())
    temp_x = np.asarray(temp_x, dtype=float)
    temp_y = np.asarray(temp_y, dtype=float)

    # grid in EGSA meters
    grid_x_m, grid_y_m = np.meshgrid(
        np.linspace(x_min, x_max, GRID_N),
        np.linspace(y_min, y_max, GRID_N)
    )

    # load greece geometry in EGSA, clip to bbox
    greece = shared_greece_geometry()
    if greece.crs is None:
        raise RuntimeError("Greece GeoJSON has no CRS.")
    if greece.crs.to_string() != CRS_EGSA87:
        greece = greece.to_crs(CRS_EGSA87)

    bbox_poly = box(x_min, y_min, x_max, y_max)
    bbox_gdf = gpd.GeoDataFrame(geometry=[bbox_poly], crs=CRS_EGSA87)

    try:
        greece_clip = gpd.clip(greece, bbox_gdf)
    except Exception as e:
        print(f"⚠️ gpd.clip failed ({e}); plotting full Greece but forcing view limits.")
        greece_clip = greece

    grid_points = gpd.GeoDataFrame(
        geometry=gpd.points_from_xy(grid_x_m.ravel(), grid_y_m.ravel()),
        crs=CRS_EGSA87
    )
    try:
        boundary = greece_clip.geometry.union_all()
    except AttributeError:
        boundary = greece_clip.geometry.unary_union
    geo_mask = grid_points.geometry.within(boundary).values.reshape(grid_x_m.shape)

    # distance mask in meters
    dist_mask_m = float(cfg["idw"]["distance_mask_m"])
    st_tree = cKDTree(np.c_[st_x, st_y])
    dists, _ = st_tree.query(np.c_[grid_x_m.ravel(), grid_y_m.ravel()])
    distance_mask = dists.reshape(grid_x_m.shape) <= dist_mask_m

    final_mask = geo_mask & distance_mask

    # interpolate intensity (IDW in meters)
    grid_intensity = idw_any_neighbor(
        st_x, st_y, intens,
        grid_x_m, grid_y_m,
        power=float(cfg["idw"]["power"]),
        max_distance=float(cfg["idw"]["max_distance_m"]),
        k=int(cfg["idw"]["k"])
    )

    masked_intensity = np.full(grid_x_m.shape, np.nan, dtype=float)
    masked_intensity[final_mask] = grid_intensity[final_mask]

    # temperature local regression
    station_alt = sample_altitude_vrt_m(ALT_VRT_PATH, temp_lons, temp_lats)
    grid_tnow, grid_b, grid_a, b_global = build_temperature_grid_local_lr_projected(
        grid_x_m, grid_y_m,
        temp_x, temp_y,
        tnow, station_alt,
        egsa_to_wgs,
        ALT_VRT_PATH,
        x_min, x_max, y_min, y_max,
        grid_n=GRID_N
    )

    # humidity grid -> wet-bulb temperature -> rain / sleet / snow
    rh_st = df["RHNow"].values.astype(float)
    grid_rh = idw_any_neighbor(
        temp_x, temp_y, rh_st,
        grid_x_m, grid_y_m,
        power=float(cfg["idw"]["power"]),
        max_distance=float(cfg["idw"]["max_distance_m"]),
        k=int(cfg["idw"]["k"])
    )
    snow_mask, sleet_mask, grid_tw = classify_precip_type(
        masked_intensity, grid_tnow, grid_rh, final_mask
    )
    print(f"🌨️ cells: snow={int(snow_mask.sum())}, sleet={int(sleet_mask.sum())}")

    with np.errstate(divide="ignore", invalid="ignore"):
        cell_alt_m = (grid_tnow - grid_a) / grid_b
    iso_alt_m = snow_level_m(grid_tw, cell_alt_m, grid_b)

    # output
    ts = athens_now.strftime("%Y-%m-%d-%H-%M")
    prefix = cfg["prefix"]
    latest_name = cfg["latest_name"]
    out_png = os.path.join(output_dir, f"{prefix}{ts}.png")
    out_latest = os.path.join(output_dir, latest_name)

    # plot
    fig, ax = plt.subplots(figsize=(10, 10), dpi=300)
    img, snow_img, sleet_img = plot_rain_snow_layers(
        ax=ax,
        intensity=masked_intensity,
        snow_mask=snow_mask,
        sleet_mask=sleet_mask,
        extent=(x_min, x_max, y_min, y_max),
        rain_cmap=CMAP_GREECE_EGSA,
        snow_cmap=CMAP_SNOW_GREECE_EGSA,
        sleet_cmap=CMAP_SLEET_GREECE_EGSA,
        norm=NORM_GREECE_EGSA,
        alpha=0.7,
    )
    greece_clip.boundary.plot(ax=ax, color="black", linewidth=0.5)

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_aspect("equal", adjustable="box")

    # Reference places (only regions whose config has "places")
    for p_name, p_lat, p_lon in cfg.get("places", []):
        px, py = wgs_to_egsa.transform(p_lon, p_lat)
        if not (x_min <= px <= x_max and y_min <= py <= y_max):
            continue
        ax.plot(px, py, marker="o", markersize=2.5, color="black", zorder=7)
        ax.text(px + 1500, py + 1500, p_name, fontsize=7, color="black", zorder=7,
                path_effects=[pe.withStroke(linewidth=2, foreground="white")])

    # show lon/lat degrees on axes (labels only)
    from matplotlib.ticker import FuncFormatter, MaxNLocator
    y_ref_for_lon = y_min
    x_ref_for_lat = x_min
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))

    def fmt_lon(x, pos):
        lon, _lat = egsa_to_wgs.transform(x, y_ref_for_lon)
        return f"{lon:.2f}"

    def fmt_lat(y, pos):
        _lon, lat = egsa_to_wgs.transform(x_ref_for_lat, y)
        return f"{lat:.2f}"

    ax.xaxis.set_major_formatter(FuncFormatter(fmt_lon))
    ax.yaxis.set_major_formatter(FuncFormatter(fmt_lat))

    contour_levels = [0.1, 2, 6, 36, 100]
    ax.contour(grid_x_m, grid_y_m, masked_intensity, levels=contour_levels, colors="black", linewidths=1)

    # snowflakes
    snow_cfg = cfg["snow"]
    sx, sy = downsample_mask_points(
        grid_x_m, grid_y_m, snow_mask,
        max_points=int(snow_cfg.get("max_snowflakes", DEFAULT_MAX_SNOWFLAKES)),
        min_sep=float(snow_cfg.get("min_sep_m", 4500.0)),
        seed=int(snow_cfg.get("seed", DEFAULT_SNOW_SEED))
    )

    for x, y in zip(sx, sy):
        ax.text(
            x, y, "❄",
            ha="center", va="center",
            fontsize=float(snow_cfg.get("fontsize", DEFAULT_SNOW_FONTSIZE)),
            color="black",
            path_effects=[pe.withStroke(linewidth=float(snow_cfg.get("stroke_w", DEFAULT_SNOW_STROKE_W)), foreground="white")]
        )

    if len(sx) > 0:
        print(f"❄ Snow flags placed at {len(sx)} point(s).")
    else:
        print("❄ No snow grid points found with current thresholds.")



    draw_sleet_symbols(
        ax, grid_x_m, grid_y_m, sleet_mask,
        float(snow_cfg.get("min_sep_m", 4500.0)),
        int(snow_cfg.get("max_snowflakes", DEFAULT_MAX_SNOWFLAKES)),
        int(snow_cfg.get("seed", DEFAULT_SNOW_SEED)) + 1,
        float(snow_cfg.get("fontsize", DEFAULT_SNOW_FONTSIZE)),
        float(snow_cfg.get("stroke_w", DEFAULT_SNOW_STROKE_W))
    )

    # labels with crowd-control
    lab_cfg = cfg["labels"]
    if len(sx) > 0:
        x_axis = grid_x_m[0, :]
        y_axis = grid_y_m[:, 0]

        every_n = int(lab_cfg.get("every_n", DEFAULT_LABEL_EVERY_N))
        min_sep = float(lab_cfg.get("min_sep_m", 12000.0))
        y_off = float(lab_cfg.get("y_offset_m", 3000.0))
        fz = float(lab_cfg.get("fontsize", DEFAULT_LABEL_FONTSIZE))

        label_pts = []
        label_tree = None

        for k, (x, y) in enumerate(zip(sx, sy)):
            if every_n > 1 and (k % every_n) != 0:
                continue

            if min_sep and label_pts:
                lp = np.asarray(label_pts)
                if np.min(np.hypot(lp[:, 0] - x, lp[:, 1] - y)) < min_sep:
                    continue

            j = int(np.argmin(np.abs(x_axis - x)))
            i = int(np.argmin(np.abs(y_axis - y)))

            z = iso_alt_m[i, j]
            if not np.isfinite(z):
                continue

            z_round = int(round(z / ISO_ALT_ROUND_M) * ISO_ALT_ROUND_M)
            ax.text(
                x, y - y_off,
                f"{z_round}m+",
                ha="center", va="top",
                fontsize=fz,
                color="black",
                path_effects=[pe.withStroke(linewidth=1.2, foreground="white")]
            )

            label_pts.append([x, y])

    add_rain_snow_colorbars(
        ax, img, snow_img, sleet_img=sleet_img,
        boundaries=BOUNDS_GREECE_EGSA,
        ticks=[2, 6, 36, 100],
        ticklabels=["2", "6", "36", "100"],
        extend="both",
    )

    # No title, axis titles or text boxes: times, version and thresholds go to the JSON.
    ax.tick_params(axis="both", which="major", labelsize=10, pad=2)

    plt.subplots_adjust(top=0.95, bottom=0.08, left=0.08, right=0.92)

    region_key = os.path.splitext(latest_name)[0].replace("latest", "", 1) or cfg.get("name", "region").lower()
    meta = rain_map_meta(region_key, athens_now, df["Datetime"].max(), masked_intensity, snow_mask, sleet_mask,
                         lapse_c_per_km=b_global * 1000, version=cfg.get("footer_version", "v4.x-egsa2100"))
    files = save_map_with_json(fig, out_png, out_latest, meta)

    # FTP
    try:
        ftp_publish_map(files, prefix, latest_name, int(cfg.get("remote_keep", 216)))
    except Exception as e:
        print(f"⚠️ FTP upload/prune failed: {e}")


# =============================================================================
# REGION RUNNER: CYPRUS (UTM 36N)
# =============================================================================
def bounds_reasonable(geom, lon_min=31.0, lon_max=36.0, lat_min=34.0, lat_max=36.5):
    try:
        minx, miny, maxx, maxy = geom.bounds
        return (lon_min <= minx <= lon_max) and (lon_min <= maxx <= lon_max) and \
               (lat_min <= miny <= lat_max) and (lat_min <= maxy <= lat_max)
    except Exception:
        return False

def swap_geom(geom):
    if isinstance(geom, Polygon):
        x, y = geom.exterior.xy
        return Polygon(np.column_stack([y, x]))
    if isinstance(geom, MultiPolygon):
        return MultiPolygon([swap_geom(g) for g in geom.geoms])
    return geom

def plot_boundary_proj(ax, geom, linewidth=0.5, color="black"):
    if isinstance(geom, Polygon):
        x, y = geom.exterior.xy
        ax.plot(x, y, linewidth=linewidth, color=color, zorder=3)
    elif isinstance(geom, MultiPolygon):
        for poly in geom.geoms:
            x, y = poly.exterior.xy
            ax.plot(x, y, linewidth=linewidth, color=color, zorder=3)

def run_cyprus():
    print("\n====================")
    print("RUN: Cyprus (UTM 36N)")
    print("====================")

    if not os.path.exists(CYPRUS_GEOJSON_PATH):
        print("❌ cyprus.geojson not found (decrypt cyprus.geojson.enc before running).")
        return
    if not os.path.exists(CYPRUS_ALT_TIF_PATH):
        print(f"❌ Missing altitude GeoTIFF: {CYPRUS_ALT_TIF_PATH}")
        return

    # Cyprus config (from your script)
    CRS_WGS84 = "EPSG:4326"
    CRS_UTM = "EPSG:32636"
    GRID_N = 300

    # bbox for station filtering
    LON_MIN, LON_MAX = 32.0, 34.9
    LAT_MIN, LAT_MAX = 34.4, 35.9

    TIME_WINDOW_MIN = 30

    IDW_POWER = 2
    IDW_K = 8
    MAX_DISTANCE_M = 40000.0
    DISTANCE_MASK_M = 40000.0

    MIN_SEP_M = 1500.0
    MAX_SNOWFLAKES = DEFAULT_MAX_SNOWFLAKES
    SNOW_SEED = DEFAULT_SNOW_SEED
    SNOW_FONTSIZE = DEFAULT_SNOW_FONTSIZE
    SNOW_STROKE_W = DEFAULT_SNOW_STROKE_W

    LABEL_EVERY_N = 10
    LABEL_MIN_SEP_M = 12000.0
    LABEL_Y_OFFSET_M = 2500.0
    LABEL_FONTSIZE = 7
    LABEL_STROKE_W = 1.2

    output_dir = os.path.join(BASE_DIR, "cyprusrainintensitymaps")
    os.makedirs(output_dir, exist_ok=True)
    cache_txt = os.path.join(BASE_DIR, "weathernow_cyprus_cached.txt")

    # Load boundary
    cyprus = gpd.read_file(CYPRUS_GEOJSON_PATH)
    if cyprus.crs is None:
        cyprus = cyprus.set_crs(epsg=4326)
    cyprus = cyprus[~cyprus.geometry.is_empty]
    if not cyprus.geometry.is_valid.all():
        cyprus.geometry = cyprus.buffer(0)

    try:
        cyprus_boundary_ll = cyprus.union_all()
    except AttributeError:
        cyprus_boundary_ll = unary_union(cyprus.geometry)

    # Fix possible lat/lon swapped
    if not bounds_reasonable(cyprus_boundary_ll):
        cyprus.geometry = cyprus.geometry.apply(swap_geom)
        try:
            cyprus_boundary_ll = cyprus.union_all()
        except AttributeError:
            cyprus_boundary_ll = unary_union(cyprus.geometry)

    cyprus_utm = cyprus.to_crs(CRS_UTM)
    try:
        cyprus_boundary_utm = cyprus_utm.union_all()
    except AttributeError:
        cyprus_boundary_utm = unary_union(cyprus_utm.geometry)

    # fetch
    try:
        text, source = shared_weather_feed(CURRENTWEATHER_URL, cache_txt=cache_txt, timeout=60, tries=6)
        print("source:", source)
        with open(cache_txt, "w", encoding="utf-8") as f:
            f.write(text)
    except Exception as e:
        print(f"❌ Failed to fetch feed: {e}")
        return

    df = load_and_clean_feed(text)
    print(f"📥 Raw(cleaned) rows: {len(df)}")
    print_latest_rows(df, n=8, title="(Cleaned feed preview)")

    athens_now = datetime.now(ATHENS_TZ)
    time_threshold = athens_now - timedelta(minutes=TIME_WINDOW_MIN)
    print("athens_now:", athens_now)
    print("max file datetime:", df["Datetime"].max())
    print("min file datetime:", df["Datetime"].min())
    print("time_threshold:", time_threshold)

    before = len(df)
    df = df[df["Datetime"] >= time_threshold].copy()
    print(f"⏱️ time filter (last {TIME_WINDOW_MIN} min): {before} -> {len(df)} (removed {before - len(df)})")

    # bbox filter
    before = len(df)
    df = df[
        df["Longitude"].between(LON_MIN, LON_MAX) &
        df["Latitude"].between(LAT_MIN, LAT_MAX)
    ].copy()
    print(f"🗺️ bbox Cyprus lon[{LON_MIN},{LON_MAX}] lat[{LAT_MIN},{LAT_MAX}]: {before} -> {len(df)} (removed {before - len(df)})")

    if df.empty:
        print("⚠️ No data points after filters. Exiting.")
        return
    data_until = df["Datetime"].max()
    data_until_str = fmt_data_until(data_until)


    # stations in UTM
    to_utm = Transformer.from_crs(CRS_WGS84, CRS_UTM, always_xy=True)
    
    rain_df = prepare_rainintensity_data(df)
    if rain_df.empty:
        print("⚠️ No rain-intensity stations left after exclusions.")
        return
    lons = rain_df["Longitude"].values.astype(float)
    lats = rain_df["Latitude"].values.astype(float)
    easts, norths = to_utm.transform(lons, lats)
    intens = rain_df["RainIntensity"].values.astype(float)
    
    temp_lons = df["Longitude"].values.astype(float)
    temp_lats = df["Latitude"].values.astype(float)
    temp_easts, temp_norths = to_utm.transform(temp_lons, temp_lats)
    tnow = df["TNow"].values.astype(float)

    # grid over bbox corners
    corn_lon = np.array([LON_MIN, LON_MAX, LON_MIN, LON_MAX])
    corn_lat = np.array([LAT_MIN, LAT_MIN, LAT_MAX, LAT_MAX])
    corn_E, corn_N = to_utm.transform(corn_lon, corn_lat)
    E_MIN, E_MAX = float(np.min(corn_E)), float(np.max(corn_E))
    N_MIN, N_MAX = float(np.min(corn_N)), float(np.max(corn_N))

    grid_E, grid_N = np.meshgrid(
        np.linspace(E_MIN, E_MAX, GRID_N),
        np.linspace(N_MIN, N_MAX, GRID_N)
    )

    # interpolate intensity
    grid_intensity = idw_any_neighbor(
        easts, norths, intens,
        grid_E, grid_N,
        power=IDW_POWER,
        max_distance=MAX_DISTANCE_M,
        k=IDW_K
    )

    # mask inside boundary + within distance
    grid_points_utm = gpd.GeoDataFrame(
        geometry=gpd.points_from_xy(grid_E.ravel(), grid_N.ravel()),
        crs=CRS_UTM
    )
    geo_mask = grid_points_utm.geometry.within(cyprus_boundary_utm).values.reshape(grid_E.shape)

    st_tree = cKDTree(np.c_[easts, norths])
    dists, _ = st_tree.query(np.c_[grid_E.ravel(), grid_N.ravel()])
    distance_mask = dists.reshape(grid_E.shape) <= DISTANCE_MASK_M
    final_mask = geo_mask & distance_mask

    masked_intensity = np.full(grid_E.shape, np.nan, dtype=float)
    masked_intensity[final_mask] = grid_intensity[final_mask]

    # altitude + lapse (Cyprus uses global lapse only, per your script)
    station_alt = sample_altitude_raster_m(CYPRUS_ALT_TIF_PATH, temp_lons, temp_lats, input_crs=CRS_WGS84)
    lapse = fit_global_lapse_rate(tnow, station_alt)

    ok_t = np.isfinite(tnow) & np.isfinite(station_alt)
    t0 = np.full_like(tnow, np.nan, dtype=float)
    t0[ok_t] = tnow[ok_t] - lapse * station_alt[ok_t]

    grid_t0 = idw_any_neighbor(
        temp_easts, temp_norths, t0,
        grid_E, grid_N,
        power=IDW_POWER,
        max_distance=MAX_DISTANCE_M,
        k=IDW_K
    )
    grid_alt = sample_altitude_raster_m(
        CYPRUS_ALT_TIF_PATH,
        grid_E.ravel(), grid_N.ravel(),
        input_crs=CRS_UTM
    ).reshape(grid_E.shape)

    grid_tnow_adj = np.full(grid_E.shape, np.nan, dtype=float)
    ok_grid = np.isfinite(grid_t0) & np.isfinite(grid_alt)
    grid_tnow_adj[ok_grid] = grid_t0[ok_grid] + lapse * grid_alt[ok_grid]

    # humidity grid -> wet-bulb temperature -> rain / sleet / snow
    rh_st = df["RHNow"].values.astype(float)
    grid_rh = idw_any_neighbor(
        temp_easts, temp_norths, rh_st,
        grid_E, grid_N,
        power=IDW_POWER,
        max_distance=MAX_DISTANCE_M,
        k=IDW_K
    )
    snow_mask, sleet_mask, grid_tw = classify_precip_type(
        masked_intensity, grid_tnow_adj, grid_rh, final_mask
    )
    print(f"🌨️ cells: snow={int(snow_mask.sum())}, sleet={int(sleet_mask.sum())}")

    iso_alt_m = snow_level_m(grid_tw, grid_alt, lapse)
    iso_alt_m = np.where(final_mask, iso_alt_m, np.nan)

    # output names
    ts = athens_now.strftime("%Y-%m-%d-%H-%M")
    prefix = "cyprusrainintensity"
    latest_name = "cyprusrainintensity_latest.png"
    out_png = os.path.join(output_dir, f"{prefix}{ts}.png")
    out_latest = os.path.join(output_dir, latest_name)

    # plot
    fig, ax = plt.subplots(figsize=(10, 10), dpi=300)

    # degree-like tick labels while plotting in meters
    from matplotlib.ticker import FixedLocator
    lon0 = (LON_MIN + LON_MAX) / 2.0
    lat0 = (LAT_MIN + LAT_MAX) / 2.0
    lon_step = 0.5
    lat_step = 0.5

    lon_ticks = np.arange(np.floor(LON_MIN / lon_step) * lon_step, LON_MAX + 1e-9, lon_step)
    lat_ticks = np.arange(np.floor(LAT_MIN / lat_step) * lat_step, LAT_MAX + 1e-9, lat_step)

    x_ticks_m, _ = to_utm.transform(lon_ticks, np.full_like(lon_ticks, lat0))
    _, y_ticks_m = to_utm.transform(np.full_like(lat_ticks, lon0), lat_ticks)

    ax.xaxis.set_major_locator(FixedLocator(x_ticks_m))
    ax.yaxis.set_major_locator(FixedLocator(y_ticks_m))
    ax.set_xticklabels([f"{lon:.2f}°" for lon in lon_ticks])
    ax.set_yticklabels([f"{lat:.2f}°" for lat in lat_ticks])
    ax.grid(True, linewidth=0.3, alpha=0.5)

    img, snow_img, sleet_img = plot_rain_snow_layers(
        ax=ax,
        intensity=masked_intensity,
        snow_mask=snow_mask,
        sleet_mask=sleet_mask,
        extent=(E_MIN, E_MAX, N_MIN, N_MAX),
        rain_cmap=CMAP_CYPRUS,
        snow_cmap=CMAP_SNOW_CYPRUS,
        sleet_cmap=CMAP_SLEET_CYPRUS,
        norm=NORM_CYPRUS,
        alpha=0.7,
    )
  
    plot_boundary_proj(ax, cyprus_boundary_utm, linewidth=0.5, color="black")
    ax.set_aspect("equal")

    contour_levels = [0.2, 2, 6, 40]
    ax.contour(grid_E, grid_N, masked_intensity, levels=contour_levels, colors="black", linewidths=1)

    # snowflakes
    sx, sy = downsample_mask_points(
        grid_E, grid_N, snow_mask,
        max_points=MAX_SNOWFLAKES,
        min_sep=MIN_SEP_M,
        seed=SNOW_SEED
    )
    for x, y in zip(sx, sy):
        ax.text(
            x, y, "❄",
            ha="center", va="center",
            fontsize=SNOW_FONTSIZE,
            color="black",
            zorder=5,
            path_effects=[pe.withStroke(linewidth=SNOW_STROKE_W, foreground="white")]
        )

    if len(sx) > 0:
        print(f"❄ Snow flags placed at {len(sx)} point(s).")
    else:
        print("❄ No snow grid points found with current thresholds.")

    draw_sleet_symbols(ax, grid_E, grid_N, sleet_mask, MIN_SEP_M,
                       MAX_SNOWFLAKES, SNOW_SEED + 1, SNOW_FONTSIZE, SNOW_STROKE_W)

    # snowline altitude labels
    if len(sx) > 0:
        x_axis = grid_E[0, :]
        y_axis = grid_N[:, 0]

        label_pts = []
        label_tree = None

        for k, (x, y) in enumerate(zip(sx, sy)):
            if LABEL_EVERY_N > 1 and (k % LABEL_EVERY_N) != 0:
                continue

            if LABEL_MIN_SEP_M and label_pts:
                lp = np.asarray(label_pts)
                if np.min(np.hypot(lp[:, 0] - x, lp[:, 1] - y)) < LABEL_MIN_SEP_M:
                    continue

            j = int(np.argmin(np.abs(x_axis - x)))
            i = int(np.argmin(np.abs(y_axis - y)))

            z = iso_alt_m[i, j]
            if not np.isfinite(z):
                continue

            z_round = int(round(z / ISO_ALT_ROUND_M) * ISO_ALT_ROUND_M)
            z_round = max(ISO_ALT_MIN_M, min(ISO_ALT_MAX_M, z_round))

            ax.text(
                x, y - LABEL_Y_OFFSET_M,
                f"{z_round}m+",
                ha="center", va="top",
                fontsize=LABEL_FONTSIZE,
                color="black",
                zorder=6,
                path_effects=[pe.withStroke(linewidth=LABEL_STROKE_W, foreground="white")]
            )

            label_pts.append([x, y])

    add_rain_snow_colorbars(ax, img, snow_img, sleet_img=sleet_img)

    # No title, axis titles or text boxes: times and thresholds go to the JSON.
    ax.tick_params(axis="both", which="major", labelsize=10, pad=2)

    plt.subplots_adjust(top=0.95, bottom=0.08, left=0.08, right=0.92)

    meta = rain_map_meta("cyprus", athens_now, data_until, masked_intensity, snow_mask, sleet_mask,
                         lapse_c_per_km=lapse * 1000)
    files = save_map_with_json(fig, out_png, out_latest, meta)

    # FTP (optional). Cyprus prune pattern differs, so keep it separate:
    try:
        ftp_publish_map(files, prefix, latest_name, 48)
    except Exception as e:
        print(f"⚠️ FTP upload/prune failed: {e}")


# =============================================================================
# REGION CONFIGS
# =============================================================================
EGSA_REGIONS = {
    "attica": {
        "name": "Attica",
        "bbox": (22.7, 25.0, 37.5, 38.7),
        "prefix": "rain_intensity_attica_",
        "latest_name": "latestattica.png",
        "places": [
            ("Γλυφάδα", 37.89420, 23.76854),
            ("Ασπρόπυργος", 38.06393, 23.58795),
            ("Διόνυσος", 38.10791, 23.88972),
            ("Στενή", 38.58142, 23.83555),
            ("Θήβα", 38.30713, 23.32108),
            # ("Αράχωβα", 38.48516, 22.58592),
            ("Ρεούζι", 38.17428, 24.24589),
            ("Θησείο", 37.97200, 23.71700),
            ("Βίλια", 38.16700, 23.33300),
            ("Κάστρο", 38.49400, 23.16100),
            ("Δερβενάκια", 37.78900, 22.72500),
            ("Περιγιάλι", 37.93800, 22.83600),
            ("Ζερίκι", 38.365508, 22.840188),
        ],
        "remote_keep": 48,
        "time_window_min": 45,
        "grid_n": 300,
        "idw": {
            "power": 2,
            "k": 8,
            "max_distance_m": 120_000,
            "distance_mask_m": 170_000,
        },
        "snow": {
            "min_sep_m": 4_500,
            "max_snowflakes": 5000,
            "fontsize": 6,
            "stroke_w": 1.2,
            "seed": 123,
        },
        "labels": {
            "every_n": 3,
            "min_sep_m": 18_000,
            "y_offset_m": 3_000,
            "fontsize": 6,
        },
        "footer_version": "v4.2-egsa2100",
    },
    "crete": {
        "name": "Crete",
        "bbox": (23.37, 26.4, 34.7, 35.78),
        "prefix": "rain_intensity_crete_",
        "latest_name": "latestcrete.png",
        "remote_keep": 48,
        "time_window_min": 45,
        "grid_n": 300,
        "idw": {
            "power": 2,
            "k": 8,
            "max_distance_m": 120_000,
            "distance_mask_m": 170_000,
        },
        "snow": {
            "min_sep_m": 4_500,
            "max_snowflakes": 5000,
            "fontsize": 6,
            "stroke_w": 1.2,
            "seed": 123,
        },
        "labels": {
            "every_n": 3,
            "min_sep_m": 18_000,
            "y_offset_m": 3_000,
            "fontsize": 6,
        },
        "footer_version": "v4.2-egsa2100",
    },
    "negreece": {
        "name": "NE Greece",
        "bbox": (22.84, 26.6, 39.7, 41.8),
        "prefix": "rain_intensity_negreece_",
        "latest_name": "latestnegreece.png",
        "remote_keep": 48,
        "time_window_min": 45,
        "grid_n": 300,
        "idw": {
            "power": 2,
            "k": 8,
            "max_distance_m": 120_000,
            "distance_mask_m": 170_000,
        },
        "snow": {
            "min_sep_m": 4_500,
            "max_snowflakes": 5000,
            "fontsize": 6,
            "stroke_w": 1.2,
            "seed": 123,
        },
        "labels": {
            "every_n": 3,
            "min_sep_m": 18_000,
            "y_offset_m": 3_000,
            "fontsize": 6,
        },
        "footer_version": "v4.2-egsa2100",
    },

    "swgreece": {
        "name": "SW Greece",
        "bbox": (21.06, 23.6, 36.0, 38.45),
        "prefix": "rain_intensity_swgreece_",
        "latest_name": "latestswgreece.png",
        "remote_keep": 48,
        "time_window_min": 45,
        "grid_n": 300,
        "idw": {
            "power": 2,
            "k": 8,
            "max_distance_m": 120_000,
            "distance_mask_m": 170_000,
        },
        "snow": {
            "min_sep_m": 4_500,
            "max_snowflakes": 5000,
            "fontsize": 6,
            "stroke_w": 1.2,
            "seed": 123,
        },
        "labels": {
            "every_n": 3,
            "min_sep_m": 18_000,
            "y_offset_m": 3_000,
            "fontsize": 6,
        },
        "footer_version": "v4.2-egsa2100",
    },

    "nwgreece": {
        "name": "NW Greece",
        "bbox": (19.36, 21.71, 38.76, 40.55),
        "prefix": "rain_intensity_nwgreece_",
        "latest_name": "latestnwgreece.png",
        "remote_keep": 48,
        "time_window_min": 45,
        "grid_n": 300,
        "idw": {
            "power": 2,
            "k": 8,
            "max_distance_m": 120_000,
            "distance_mask_m": 170_000,
        },
        "snow": {
            "min_sep_m": 4_500,
            "max_snowflakes": 5000,
            "fontsize": 6,
            "stroke_w": 1.2,
            "seed": 123,
        },
        "labels": {
            "every_n": 3,
            "min_sep_m": 18_000,
            "y_offset_m": 3_000,
            "fontsize": 6,
        },
        "footer_version": "v4.2-egsa2100",
    },

    "thessaly": {
        "name": "Thessaly",
        "bbox": (21.0, 24.0, 38.9, 40.2),
        "prefix": "rain_intensity_thessaly_",
        "latest_name": "latestthessaly.png",
        "places": [
            ("Θαυμακό", 39.148658, 22.282815),
            ("Πετρίλο", 39.27134, 21.597199),
            ("Νεραϊδοχώρι", 39.529325, 21.43793),
            ("Ραψάνη", 39.90214, 22.54781),
            ("Μηλιές", 39.32876, 23.15125),
            ("Π. Παντελεήμονας", 39.99194, 22.57167),
            ("Παλαμάς", 39.46000, 22.08000),
            ("Τύρναβος", 39.73778, 22.28917),
            ("Δεσκάτη", 39.91645, 21.83499),
            ("Στόμιο", 39.86544, 22.72935),
            ("Καλλιφώνι", 39.27000, 21.96000),
            ("Χαλίκι", 39.682725, 21.190348),
        ],
        "remote_keep": 48,
        "time_window_min": 45,
        "grid_n": 300,
        "idw": {
            "power": 2,
            "k": 8,
            "max_distance_m": 120_000,
            "distance_mask_m": 170_000,
        },
        "snow": {
            "min_sep_m": 4_500,
            "max_snowflakes": 5000,
            "fontsize": 6,
            "stroke_w": 1.2,
            "seed": 123,
        },
        "labels": {
            "every_n": 3,
            "min_sep_m": 18_000,
            "y_offset_m": 3_000,
            "fontsize": 6,
        },
        "footer_version": "v4.2-egsa2100",
    },

    "wcmacedonia": {
        "name": "W-C Macedonia",
        "bbox": (20.72, 23.46, 39.8, 41.36),
        "prefix": "rain_intensity_wcmacedonia_",
        "latest_name": "latestwcmacedonia.png",
        "remote_keep": 48,
        "time_window_min": 45,
        "grid_n": 300,
        "idw": {
            "power": 2,
            "k": 8,
            "max_distance_m": 120_000,
            "distance_mask_m": 170_000,
        },
        "snow": {
            "min_sep_m": 4_500,
            "max_snowflakes": 5000,
            "fontsize": 6,
            "stroke_w": 1.2,
            "seed": 123,
        },
        "labels": {
            "every_n": 3,
            "min_sep_m": 18_000,
            "y_offset_m": 3_000,
            "fontsize": 6,
        },
        "footer_version": "v4.2-egsa2100",
    },
}

# =============================================================================
# MAIN CLI
# =============================================================================
def main():
    egsa_keys = ["attica", "crete", "nwgreece", "thessaly", "wcmacedonia", "negreece", "swgreece"]

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--region",
        default="all",
        choices=["all", "greece"] + egsa_keys + ["cyprus"],
        help="Which region to run (default: all)."
    )
    args = parser.parse_args()

    failed = []

    def safe_run(label, fn, *fn_args):
        # One region failing must not stop the others from being produced/uploaded.
        try:
            fn(*fn_args)
        except Exception as e:
            failed.append(label)
            print(f"❌ {label} failed: {type(e).__name__}: {e}")

    if args.region in ("all", "greece"):
        safe_run("greece", run_greece)

    for key in egsa_keys:
        if args.region in ("all", key):
            safe_run(key, run_egsa_region, EGSA_REGIONS[key])

    if args.region in ("all", "cyprus"):
        safe_run("cyprus", run_cyprus)

    if failed:
        # Still exit non-zero so the GitHub Actions run shows as failed.
        sys.exit("Regions failed: " + ", ".join(failed))

# Shared inputs are scoped to this Python process, never a cross-run stale cache.
_SHARED_FEED = None
_FEED_FAILED = False
_GREECE_GEOMETRY = None

def shared_weather_feed(url, cache_txt, timeout=60, tries=6):
    global _SHARED_FEED, _FEED_FAILED
    if _FEED_FAILED:
        raise RuntimeError("Weather feed already failed in this run; skipping.")
    if _SHARED_FEED is None:
        started = time.perf_counter()
        try:
            text, source = robust_fetch_text(url, cache_txt, timeout, tries)
            expected = "Datetime TNow TMax TMin RHNow WindDirNow WindSpeedNow RainIntensity TodayRain Latitude Longitude Country webcode citygr Type Altitude Weblink".split()
            header = text.lstrip("\ufeff").splitlines()[0].split("\t") if text.strip() else []
            if header != expected:
                raise RuntimeError("Weather feed has an unexpected header; HTML is not weather data.")
        except Exception:
            _FEED_FAILED = True
            raise
        _SHARED_FEED = (text, source)
        print(f"[TIMING] weather feed: {time.perf_counter()-started:.2f}s", flush=True)
    else:
        print("[feed] reusing the same validated snapshot", flush=True)
    return _SHARED_FEED

def shared_greece_geometry():
    global _GREECE_GEOMETRY
    if _GREECE_GEOMETRY is None:
        _GREECE_GEOMETRY = gpd.read_file(GREECE_GEOJSON_PATH)
    return _GREECE_GEOMETRY.copy()

def ftp_publish_map(files, prefix, latest_name, keep):
    if not ftp_enabled():
        print("ℹ️ FTP disabled (missing env). Skipping upload/prune.")
        return
    ftps = ftps_connect_with_retries(FTP_HOST, FTP_USER, FTP_PASS,
                                     attempts=6, base_sleep=5, timeout=60)
    try:
        for filename in files:
            ftp_upload_file(filename, ftps=ftps)
        ftp_prune_timestamped(prefix, latest_name, keep, ftps=ftps)
    finally:
        try:
            ftps.quit()
        except Exception:
            ftps.close()

def timed_stage(function):
    def measured(*args, **kwargs):
        started = time.perf_counter()
        try:
            return function(*args, **kwargs)
        finally:
            print(f"[TIMING] {function.__name__}: {time.perf_counter()-started:.2f}s", flush=True)
    return measured


shared_greece_geometry = timed_stage(shared_greece_geometry)
sample_altitude_vrt_m = timed_stage(sample_altitude_vrt_m)
sample_altitude_raster_m = timed_stage(sample_altitude_raster_m)
idw_any_neighbor = timed_stage(idw_any_neighbor)
build_temperature_grid_local_lr_wgs = timed_stage(build_temperature_grid_local_lr_wgs)
build_temperature_grid_local_lr_projected = timed_stage(build_temperature_grid_local_lr_projected)
ftp_publish_map = timed_stage(ftp_publish_map)
run_greece = timed_stage(run_greece)
run_egsa_region = timed_stage(run_egsa_region)
run_cyprus = timed_stage(run_cyprus)
# Measure PNG rendering separately from calculations.
plt.savefig = timed_stage(plt.savefig)

if __name__ == "__main__":
    main()
