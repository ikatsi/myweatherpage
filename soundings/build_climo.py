#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_climo.py — thunderstorm and snow climatology for the e-kairos.gr sounding pages.

Reads the month files (build_soundings.py) and qc.json (build_pct.py) of one station and
writes OUT/STATION/climo.json for /radiovoliseis/kataigides-xioni/.

Rates (percentages) use one time of day at a time (00 or 12 UTC, launches within ±1 h
count), so changes in how often soundings were launched do not distort them; a month,
decade or winter is shown only with enough soundings of that time. Record lists
(top episodes, coldest sounding of each winter) use every sounding.

Definitions
  unstable           MLCAPE >= 500 J/kg
  very unstable      MLCAPE >= 1000 J/kg
  organised storms   MLCAPE >= 500 J/kg and 0–6 km shear >= 25 kt
  snow, low levels   0 °C wet-bulb <= 300 m above ground, no layer warmer than +0.5 °C
                     between the first sub-zero level and 500 hPa, T850 <= -4 °C
  ... with moisture  the above and a layer at least 50 hPa deep between the ground and
                     700 hPa with dew-point depression <= 3 °C
  snow, mid levels   0 °C wet-bulb 301–800 m, no warm layer as above
  winter             1 November – 15 April (labelled by its two years, e.g. 2021–22)
  episode            soundings no more than 3 days apart belong to the same episode
  CAPE check         CAPE is treated as wrong data and left out when the lowest layer fails the
                     hydrostatic check, a layer of 300 m or more below 500 hPa cools faster than
                     12 °C/km, MLCAPE > 4000, MUCAPE > 5500, MUCAPE > MLCAPE + 3000 J/kg, or the
                     moisture of the lowest 100 hPa is far outside its season (robust z > 5);
                     MUCAPE alone is dropped when it is negative or below MLCAPE − 100 J/kg

Usage: python3 build_climo.py OUT STATION
"""
import gzip, json, math, os, sys, datetime as dt
from collections import defaultdict
import numpy as np

HOUR_CLASSES = {"00": (23, 0, 1), "12": (11, 12, 13)}
MIN_N_CELL = 100     # month × decade cell
MIN_N_MONTH = 200    # annual-cycle bar (all years)
MIN_N_WINTER = 60    # one winter, one time of day
EPISODE_GAP_DAYS = 3
TOP = 20


def moist_layer(s):
    """True if a layer >= 50 hPa deep between the ground and 700 hPa has T - Td <= 3 °C;
    None if dew points are missing there."""
    lv = [l for l in s["lv"] if l[0] is not None and l[2] is not None and l[0] >= 700]
    if len(lv) < 2:
        return None
    P = np.array([l[0] for l in lv], float)
    D = np.array([(l[2] - l[3]) if l[3] is not None else np.nan for l in lv], float)
    ok = ~np.isnan(D)
    if ok.sum() < 2:
        return None
    P, D = P[ok], D[ok]
    grid = np.arange(int(P[0]), max(700, int(P[-1])) - 1, -5)
    if len(grid) < 2:
        return None
    dd = np.interp(-np.log(grid), -np.log(P), D)
    run = best = 0
    for v in dd:
        run = run + 5 if v <= 3 else 0
        best = max(best, run)
    return best >= 50


def ml_mixing_ratio(s):
    """Mean mixing ratio (g/kg) of the lowest 100 hPa, from the reported dew points."""
    lv = [l for l in s["lv"] if l[0] is not None and l[3] is not None]
    if not lv:
        return None
    p0 = lv[0][0]
    w = []
    for l in lv:
        if l[0] < p0 - 100:
            break
        e = 6.112 * math.exp(17.67 * l[3] / (l[3] + 243.5))
        w.append(622.0 * e / (l[0] - e))
    return float(np.mean(w)) if w else None


def superadiabatic_aloft(s):
    """A layer at least 300 m deep, above the ground level and below 500 hPa, cooling
    faster than 12 °C/km: physically impossible, so one of its temperatures is wrong."""
    lv = [l for l in s["lv"] if l[0] is not None and l[1] is not None and l[2] is not None]
    if len(lv) < 3:
        return False
    for a, b in zip(lv[1:], lv[2:]):          # from the first level above the ground
        if b[0] < 500:
            continue
        dz = b[1] - a[1]
        if dz >= 300 and (a[2] - b[2]) / (dz / 1000.0) > 12:
            return True
    return False


def hour_class(h):
    for k, hs in HOUR_CLASSES.items():
        if h in hs:
            return k
    return None


def winter_of(d):
    """'2021-22' for 1 Nov 2021 … 15 Apr 2022; None outside the season."""
    if d.month >= 11:
        return "%d-%02d" % (d.year, (d.year + 1) % 100)
    if d.month <= 3 or (d.month == 4 and d.day <= 15):
        return "%d-%02d" % (d.year - 1, d.year % 100)
    return None


def episodes(items, keyfn, better):
    """items: list of (datetime, record). Keep the best record of each episode."""
    items = sorted(items, key=lambda r: r[0])
    out, cur = [], None
    for t, rec in items:
        if cur and (t - cur[-1][0]).days <= EPISODE_GAP_DAYS:
            cur.append((t, rec))
        else:
            if cur:
                out.append(cur)
            cur = [(t, rec)]
    if cur:
        out.append(cur)
    best = [max(ep, key=lambda r: better(keyfn(r[1])))[1] for ep in out]
    return best


def main():
    out, st = sys.argv[1], sys.argv[2]
    sdir = os.path.join(out, st)
    qc = json.load(open(os.path.join(sdir, "qc.json")))
    S = []
    for fn in sorted(os.listdir(sdir)):
        if fn.endswith(".json.gz") and len(fn) == 15:
            S.extend(json.load(gzip.open(os.path.join(sdir, fn), "rt", encoding="utf-8")))
    print(st, "soundings:", len(S))

    rows = []
    for s in S:
        k = s["t"]; x = s["x"]; bad = set(qc.get(k, []))
        t = dt.datetime(int(k[:4]), int(k[4:6]), int(k[6:8]), int(k[8:10]))
        day = (t + dt.timedelta(hours=2)).date() if t.hour == 23 else t.date()   # 23 UTC launch = next day's 00 UTC
        r = {"k": k, "t": t, "day": day, "hc": hour_class(t.hour),
             "ml": x.get("mlcape"), "mu": x.get("mucape"), "sh6": x.get("sh6"), "dc": x.get("dcape"),
             "ml_raw": x.get("mlcape"), "mu_raw": x.get("mucape"),
             "pw": x.get("pw") if "pw" not in bad else None,
             "t850": x.get("t850") if "t850" not in bad else None,
             "th5": x.get("th5") if "th5" not in bad else None,
             "wbz": x.get("wbz"), "wn": x.get("wnose")}
        # implausible CAPE (almost always a wrong dew point): MLCAPE > 4000 J/kg, MUCAPE > 5500 J/kg,
        # or MUCAPE more than 3000 J/kg above MLCAPE (an isolated "moist" level aloft)
        if ("th8" in bad or "t850" in bad) and (r["ml"] is not None or r["mu"] is not None):
            r["ml"] = None; r["mu"] = None; r["capeqc"] = True     # lowest layer failed the hydrostatic check
        if r["mu"] is not None and (r["mu"] < 0 or (r["ml"] is not None and r["mu"] < r["ml"] - 100)):
            r["mu"] = None                                          # most-unstable parcel not usable here
        if superadiabatic_aloft(s) and (r["ml"] is not None or r["mu"] is not None):
            r["ml"] = None; r["mu"] = None; r["capeqc"] = True     # a wrong temperature in the lower levels
        if r["ml"] is not None and r["ml"] > 4000:
            r["ml"] = None; r["mu"] = None; r["capeqc"] = True
        if r["mu"] is not None and (r["mu"] > 5500 or (r["ml"] is not None and r["mu"] - r["ml"] > 3000)):
            r["mu"] = None; r["capeqc"] = True
        # snow categories (need wet-bulb zero and T850)
        r["snow_low"] = r["snow_moist"] = r["snow_mid"] = None
        if r["wbz"] is not None and r["t850"] is not None:
            warm = r["wn"] is not None and r["wn"] > 0.5
            r["snow_low"] = (r["wbz"] <= 300 and not warm and r["t850"] <= -4)
            r["snow_mid"] = (300 < r["wbz"] <= 800 and not warm)
            m = moist_layer(s) if r["snow_low"] else False
            r["snow_moist"] = bool(r["snow_low"] and m)
        r["q"] = ml_mixing_ratio(s)
        rows.append(r)

    # low-level moisture far outside its season (robust z > 5 within ±15 days): CAPE not trusted
    doy = np.array([(dt.date(2000, r["day"].month, r["day"].day) - dt.date(2000, 1, 1)).days for r in rows])
    qv = np.array([np.nan if r["q"] is None else r["q"] for r in rows])
    for d in range(366):
        here = np.where(doy == d)[0]
        if not len(here):
            continue
        dist = np.minimum(np.abs(doy - d), 366 - np.abs(doy - d))
        win = (dist <= 15) & ~np.isnan(qv)
        if win.sum() < 50:
            continue
        m = np.median(qv[win]); mad = np.median(np.abs(qv[win] - m)) * 1.4826
        for i in here:
            if mad > 0 and not np.isnan(qv[i]) and (qv[i] - m) / mad > 5:
                r = rows[i]
                if r["ml"] is not None or r["mu"] is not None:
                    r["ml"] = None; r["mu"] = None; r["capeqc"] = True

    res = {"station": st, "y0": min(r["t"].year for r in rows), "y1": max(r["t"].year for r in rows), "hours": {}}

    for hc in HOUR_CLASSES:
        R = [r for r in rows if r["hc"] == hc]
        # one sounding per day and time (the first)
        seen = set(); RR = []
        for r in sorted(R, key=lambda r: r["k"]):
            if (r["day"], hc) in seen:
                continue
            seen.add((r["day"], hc)); RR.append(r)
        R = RR
        H = {}
        # --- thunderstorms: annual cycle and month × decade (only soundings with MLCAPE)
        mon = [[0, 0, 0, 0] for _ in range(12)]
        grid = defaultdict(lambda: [[0, 0] for _ in range(12)])
        for r in R:
            if r["ml"] is None:
                continue
            m = r["day"].month - 1
            u5 = r["ml"] >= 500; u10 = r["ml"] >= 1000
            org = u5 and r["sh6"] is not None and r["sh6"] >= 25
            mon[m][0] += 1; mon[m][1] += u5; mon[m][2] += u10; mon[m][3] += org
            dec = "%d" % (r["day"].year // 10 * 10)
            grid[dec][m][0] += 1; grid[dec][m][1] += u5
        H["storm_month"] = [c if c[0] >= MIN_N_MONTH else [c[0], None, None, None] for c in mon]
        H["storm_grid"] = {d: [c if c[0] >= MIN_N_CELL else [c[0], None] for c in grid[d]] for d in sorted(grid)}
        # --- snow: by month of the season and by winter
        smon = {m: [0, 0, 0, 0] for m in (11, 12, 1, 2, 3, 4)}
        swin = defaultdict(lambda: [0, 0, 0, 0])
        for r in R:
            w = winter_of(r["day"])
            if w is None or r["snow_low"] is None:
                continue
            for c in (smon[r["day"].month], swin[w]):
                c[0] += 1; c[1] += r["snow_low"]; c[2] += r["snow_moist"]; c[3] += r["snow_mid"]
        H["snow_month"] = {str(m): (c if c[0] >= MIN_N_MONTH else [c[0], None, None, None]) for m, c in smon.items()}
        H["snow_winter"] = {w: (c if c[0] >= MIN_N_WINTER else [c[0], None, None, None]) for w, c in sorted(swin.items())}
        res["hours"][hc] = H

    # --- record lists (every sounding)
    cape = [(r["t"], r) for r in rows if r["ml"] is not None and r["ml"] >= 500 and r["mu"] is not None]
    best = episodes(cape, lambda r: r["ml"], lambda v: v)
    best.sort(key=lambda r: -r["ml"])
    res["top_cape"] = [[r["k"], r["ml"], r["mu"], r["sh6"], r["pw"]] for r in best[:TOP]]

    dcp = [(r["t"], r) for r in rows if r["dc"] is not None and r["mu"] is not None and r["mu"] >= 250]
    best = episodes(dcp, lambda r: r["dc"], lambda v: v)
    best.sort(key=lambda r: -r["dc"])
    res["top_dcape"] = [[r["k"], r["dc"], r["ml"], r["mu"]] for r in best[:TOP]]
    res["cape_excluded"] = sorted(r["k"] for r in rows if r.get("capeqc"))

    cold = [(r["t"], r) for r in rows if r["t850"] is not None]
    # coldest episodes: lowest T850, episodes from soundings colder than the 2nd percentile
    thr = float(np.percentile([r["t850"] for _, r in cold], 2))
    best = episodes([c for c in cold if c[1]["t850"] <= thr], lambda r: r["t850"], lambda v: -v)
    best.sort(key=lambda r: r["t850"])
    res["top_cold"] = [[r["k"], r["t850"], r["th5"], r["wbz"]] for r in best[:TOP]]

    # --- each winter: coldest sounding, first and last sounding with low-level snow conditions
    W = defaultdict(list)
    for r in rows:
        w = winter_of(r["day"])
        if w:
            W[w].append(r)
    wins = {}
    for w, L in sorted(W.items()):
        c = [r for r in L if r["t850"] is not None]
        mn = min(c, key=lambda r: r["t850"]) if c else None
        sn = sorted(r["k"] for r in L if r["snow_low"])
        wins[w] = {"n": len(L),
                   "min": [mn["k"], mn["t850"], mn["th5"], mn["wbz"]] if mn else None,
                   "first": sn[0] if sn else None, "last": sn[-1] if sn else None, "nsnow": len(sn)}
    res["winters"] = wins

    with open(os.path.join(sdir, "climo.json"), "w") as f:
        json.dump(res, f, separators=(",", ":"))
    print("  climo.json written; winters:", len(wins), "· top_cape", len(res["top_cape"]), "· top_cold", len(res["top_cold"]))


if __name__ == "__main__":
    main()
