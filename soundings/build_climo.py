#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_climo.py — thunderstorm and snow climatology for the e-kairos.gr sounding pages.

Reads the month files (build_soundings.py) and qc.json (build_pct.py) of one station and
writes OUT/STATION/climo.json for /radiovoliseis/kataigides-xioni/ and
OUT/STATION/cycle.json for /radiovoliseis/etisios-kyklos/ (annual cycle and monthly records), and
OUT/STATION/heat_t850.json (checked 12 UTC T850 of each day) for cronjobs/build_heat.php.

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

ERA5 reconstructions ("src":"era5") count like every other sounding. For the pages'
asterisks: "era5_n" (how many), and beside each count table a table of the same shape
("…_e5") with how many of its soundings are ERA5 reconstructions (written only when the
station has any). Which single soundings are ERA5 the pages read from era5.txt.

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


CYCLE_VARS = ("t850", "frz", "pw", "ml")
CYCLE_WINDOW = 7      # ± days, as for the percentiles
CYCLE_MIN_N = 150
SPIKE_LIMITS = (("t850", 8.0, None), ("t500", 8.0, None), ("th5", 120.0, None), ("frz", 1500.0, None), ("pw", 12.0, None))


def build_cycle(rows, sdir, st, y0, y1):
    """cycle.json for /radiovoliseis/etisios-kyklos/: the annual cycle of each value (per time of
    day, ±7 days, all years), the records of each month (every sounding) and two more episode
    lists (warmest T850, highest PW)."""
    # records and extremes need confirmation: a value is dropped when it differs from every
    # sounding within 36 h by more than the limit (a spike that the neighbours do not show),
    # or when there is no other sounding within 36 h to confirm it.
    # Note: this pass runs before the lapse-rate check, so a T500 dropped here also
    # removes a high freezing level from the same sounding (see below).
    # CAPE is left out of this test: it changes too fast between soundings.
    import copy
    rows = sorted((copy.copy(r) for r in rows), key=lambda r: r["t"])
    times = [r["t"] for r in rows]
    import bisect
    spikes = {}; n_lone = {}
    for v, lim, ratio in SPIKE_LIMITS:
        n_drop = 0
        for i, r in enumerate(rows):
            if r[v] is None:
                continue
            lo = bisect.bisect_left(times, r["t"] - dt.timedelta(hours=36))
            hi = bisect.bisect_right(times, r["t"] + dt.timedelta(hours=36))
            nb = [rows[j][v] for j in range(lo, hi) if j != i and rows[j][v] is not None]
            if not nb:
                r[v] = None; n_lone[v] = n_lone.get(v, 0) + 1     # nothing to confirm it: not used here
            elif all(abs(r[v] - x) > lim for x in nb):
                r[v] = None; n_drop += 1
        spikes[v] = n_drop
    # physically impossible: 850–700 hPa layer cooling faster than 10 °C/km -> T850 wrong;
    # the freezing level is not trusted when T500 failed (a warm T500 lifts it by kilometres)
    n_lapse = 0
    for r in rows:
        if None not in (r["t850"], r["t700"], r["z850"], r["z700"]) and r["z700"] > r["z850"]:
            if (r["t850"] - r["t700"]) / ((r["z700"] - r["z850"]) / 1000.0) > 10.0:
                r["t850"] = None; n_lapse += 1
        if r["t500"] is None:
            r["frz"] = None if (r["frz"] is not None and r["frz"] > 3000) else r["frz"]
        # a freezing level far above what T700 allows (6.5 °C/km above 700 hPa) means a wrong
        # temperature higher up
        if r["frz"] is not None and None not in (r["t700"], r["z700"]) and r["t700"] > 0:
            zsfc = r["z850"] - 1450 if r["z850"] is not None else 0
            est = r["z700"] + r["t700"] / 6.5 * 1000.0 - max(0, zsfc)
            if r["frz"] - est > 1000:
                r["frz"] = None; spikes["frz_t700"] = spikes.get("frz_t700", 0) + 1
    spikes["t850_lapse"] = n_lapse
    print("  spikes dropped:", spikes, "· without neighbours:", n_lone)

    # heat_t850.json: one checked 12 UTC T850 per day, for cronjobs/build_heat.php (Καύσωνες page)
    seen = {}
    for r in rows:
        if r["hc"] == "12" and r["t850"] is not None and r["day"] not in seen:
            seen[r["day"]] = [r["t850"], r["k"]]
    with open(os.path.join(sdir, "heat_t850.json"), "w") as f:
        json.dump({"station": st, "upto": max(r["k"] for r in rows),
                   "days": {d.isoformat(): v for d, v in sorted(seen.items())}}, f, separators=(",", ":"))

    res = {"station": st, "y0": y0, "y1": y1, "hours": {}, "spikes": spikes,
           "era5_n": sum(1 for r in rows if r["e5"])}
    for hc in HOUR_CLASSES:
        seen = set(); R = []
        for r in sorted((r for r in rows if r["hc"] == hc), key=lambda r: r["k"]):
            if r["day"] not in seen:
                seen.add(r["day"]); R.append(r)
        doy = np.array([(dt.date(2000, r["day"].month, r["day"].day) - dt.date(2000, 1, 1)).days for r in R])
        H = {}
        for v in CYCLE_VARS:
            vals = np.array([np.nan if r[v] is None else float(r[v]) for r in R])
            keys = [r["k"] for r in R]
            ok = ~np.isnan(vals)
            out = []
            for d in range(366):
                dist = np.minimum(np.abs(doy - d), 366 - np.abs(doy - d))
                m = ok & (dist <= CYCLE_WINDOW)
                n = int(m.sum())
                if n < CYCLE_MIN_N:
                    out.append(None)
                    continue
                vv = vals[m]; idx = np.where(m)[0]
                p10, p50, p90, p99 = np.percentile(vv, [10, 50, 90, 99])
                i0 = idx[int(np.argmin(vv))]; i1 = idx[int(np.argmax(vv))]
                dec = 1 if v in ("t850", "pw") else 0
                out.append([n, round(float(p10), dec), round(float(p50), dec), round(float(p90), dec),
                            round(float(p99), dec), round(float(vals[i0]), dec), keys[i0],
                            round(float(vals[i1]), dec), keys[i1]])
            H[v] = out
        res["hours"][hc] = H

    # records of each month, every sounding
    def rec(L, v, lo):
        c = [r for r in L if r[v] is not None]
        if not c:
            return None
        if v == "frz" and lo:      # lowest freezing level: ties at the ground broken by the coldest T850
            r = min(c, key=lambda r: (r["frz"], r["t850"] if r["t850"] is not None else 99))
        else:
            r = (min if lo else max)(c, key=lambda r: r[v])
        return [r[v], r["k"]]
    months = {}
    for m in range(1, 13):
        L = [r for r in rows if r["t"].month == m]
        months[str(m)] = {"n": len(L), "n5": sum(1 for r in L if r["e5"]),
                          "t850_lo": rec(L, "t850", True), "t850_hi": rec(L, "t850", False),
                          "th5_lo": rec(L, "th5", True), "th5_hi": rec(L, "th5", False),
                          "frz_lo": rec(L, "frz", True), "frz_hi": rec(L, "frz", False),
                          "pw_hi": rec(L, "pw", False), "ml_hi": rec(L, "ml", False)}
    res["months"] = months

    warm = [(r["t"], r) for r in rows if r["t850"] is not None]
    thr = float(np.percentile([r["t850"] for _, r in warm], 98))
    best = episodes([c for c in warm if c[1]["t850"] >= thr], lambda r: r["t850"], lambda v: v)
    best.sort(key=lambda r: -r["t850"])
    res["top_warm"] = [[r["k"], r["t850"], r["th5"], r["frz"]] for r in best[:TOP]]
    wet = [(r["t"], r) for r in rows if r["pw"] is not None]
    thr = float(np.percentile([r["pw"] for _, r in wet], 98))
    best = episodes([c for c in wet if c[1]["pw"] >= thr], lambda r: r["pw"], lambda v: v)
    best.sort(key=lambda r: -r["pw"])
    res["top_pw"] = [[r["k"], r["pw"], r["t850"], r["ml"]] for r in best[:TOP]]

    with open(os.path.join(sdir, "cycle.json"), "w") as f:
        json.dump(res, f, separators=(",", ":"))
    print("  cycle.json written")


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
        r = {"k": k, "t": t, "day": day, "hc": hour_class(t.hour), "e5": s.get("src") == "era5",
             "ml": x.get("mlcape"), "mu": x.get("mucape"), "sh6": x.get("sh6"), "dc": x.get("dcape"),
             "ml_raw": x.get("mlcape"), "mu_raw": x.get("mucape"),
             "pw": x.get("pw") if "pw" not in bad else None,
             "t850": x.get("t850") if "t850" not in bad else None,
             "th5": x.get("th5") if "th5" not in bad else None,
             "wbz": x.get("wbz"), "wn": x.get("wnose"),
             "frz": x.get("frz") if x.get("frz") is not None and 0 <= x["frz"] <= 6500 else None,
             "t700": x.get("t700") if "t700" not in bad else None,
             "t500": x.get("t500") if "t500" not in bad else None,
             "z850": x.get("z850"), "z700": x.get("z700")}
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
    n5 = sum(1 for r in rows if r["e5"])
    res["era5_n"] = n5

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
        mon5 = [[0, 0, 0, 0] for _ in range(12)]                  # the ERA5 part of the same counts
        grid5 = defaultdict(lambda: [[0, 0] for _ in range(12)])
        for r in R:
            if r["ml"] is None:
                continue
            m = r["day"].month - 1
            u5 = r["ml"] >= 500; u10 = r["ml"] >= 1000
            org = u5 and r["sh6"] is not None and r["sh6"] >= 25
            dec = "%d" % (r["day"].year // 10 * 10)
            for M, G in ((mon, grid), (mon5, grid5)) if r["e5"] else ((mon, grid),):
                M[m][0] += 1; M[m][1] += u5; M[m][2] += u10; M[m][3] += org
                G[dec][m][0] += 1; G[dec][m][1] += u5
        H["storm_month"] = [c if c[0] >= MIN_N_MONTH else [c[0], None, None, None] for c in mon]
        H["storm_grid"] = {d: [c if c[0] >= MIN_N_CELL else [c[0], None] for c in grid[d]] for d in sorted(grid)}
        if n5:
            H["storm_month_e5"] = mon5
            H["storm_grid_e5"] = {d: grid5[d] for d in sorted(grid5)}
        # --- snow: by month of the season and by winter
        smon = {m: [0, 0, 0, 0] for m in (11, 12, 1, 2, 3, 4)}
        swin = defaultdict(lambda: [0, 0, 0, 0])
        smon5 = {m: [0, 0, 0, 0] for m in (11, 12, 1, 2, 3, 4)}
        swin5 = defaultdict(lambda: [0, 0, 0, 0])
        for r in R:
            w = winter_of(r["day"])
            if w is None or r["snow_low"] is None:
                continue
            cells = [smon[r["day"].month], swin[w]]
            if r["e5"]:
                cells += [smon5[r["day"].month], swin5[w]]
            for c in cells:
                c[0] += 1; c[1] += r["snow_low"]; c[2] += r["snow_moist"]; c[3] += r["snow_mid"]
        H["snow_month"] = {str(m): (c if c[0] >= MIN_N_MONTH else [c[0], None, None, None]) for m, c in smon.items()}
        H["snow_winter"] = {w: (c if c[0] >= MIN_N_WINTER else [c[0], None, None, None]) for w, c in sorted(swin.items())}
        if n5:
            H["snow_month_e5"] = {str(m): c for m, c in smon5.items()}
            H["snow_winter_e5"] = {w: c for w, c in sorted(swin5.items())}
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
        wins[w] = {"n": len(L), "n5": sum(1 for r in L if r["e5"]),
                   "min": [mn["k"], mn["t850"], mn["th5"], mn["wbz"]] if mn else None,
                   "first": sn[0] if sn else None, "last": sn[-1] if sn else None, "nsnow": len(sn)}
    res["winters"] = wins

    with open(os.path.join(sdir, "climo.json"), "w") as f:
        json.dump(res, f, separators=(",", ":"))
    build_cycle(rows, sdir, st, res["y0"], res["y1"])
    print("  climo.json written; winters:", len(wins), "· top_cape", len(res["top_cape"]), "· top_cold", len(res["top_cold"]))


if __name__ == "__main__":
    main()
