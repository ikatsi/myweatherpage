#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_pct.py — "how unusual was this sounding?" for the e-kairos.gr sounding page.

Reads the month files written by build_soundings.py for one station and writes,
for every day of the year, the distribution of each value over all soundings
of that station within ±7 days of that date, in all years (like Άσπρη μύγα).

  OUT/STATION/pct/DDD.json   DDD = 001…366 (day of a leap year)
      {"y0":1949,"y1":2026,
       "t850":[n,p5,p10,p25,p50,p75,p90,p95,min,max,"minkey","maxkey"], ...}
      written only for values with at least MIN_N soundings in the window
  OUT/STATION/qc_flagged.csv  values excluded as implausible (for review)
  OUT/STATION/qc.json         {"YYYYMMDDHH": ["t850", ...]} so the page can mark them

Usage: python3 build_pct.py OUT STATION
"""
import gzip, json, math, os, sys, datetime as dt
from collections import defaultdict
import numpy as np

VARS = ("t850", "t700", "t500", "th5", "th8", "th87", "pw")
WINDOW = 7          # ± days, as in Άσπρη μύγα
MIN_N = 150         # minimum sample for a percentile
QC_WINDOW = 15      # ± days for the plausibility check
QC_Z = 6.0          # robust z-score above which a value is excluded
BOUNDS = {          # physical limits; anything outside is excluded outright
    "t850": (-35, 40), "t700": (-45, 25), "t500": (-65, 5),
    "th5": (4800, 6000), "th8": (1000, 1700), "th87": (1300, 1800), "pw": (0, 80),
}


def doy(m, d):
    return (dt.date(2000, m, d) - dt.date(2000, 1, 1)).days  # 0…365 (leap calendar)


def hydro_check(s):
    """Compare each layer's thickness with the mean temperature measured inside it
    (hypsometric equation). Returns the values to exclude. A temperature error at a
    level shifts both neighbouring layers the same way; a height error shifts them
    in opposite ways."""
    x = s["x"]; lv = [l for l in s["lv"] if l[0] is not None and l[2] is not None]
    if len(lv) < 4:
        return set()
    P = np.array([l[0] for l in lv], float); T = np.array([l[2] for l in lv], float)
    z = {lev: x.get("z%d" % lev) for lev in (850, 700, 500)}
    if x.get("th8") is not None and z[850] is not None:
        z[1000] = z[850] - x["th8"]
    levs = [L for L in (1000, 850, 700, 500) if z.get(L) is not None and P[0] >= L >= P[-1]]
    dev = {}
    for lo, hi in zip(levs, levs[1:]):
        m = (P <= lo) & (P >= hi)
        pp = np.concatenate(([lo], P[m], [hi])); tt = np.concatenate(([np.interp(-math.log(lo), -np.log(P), T)], T[m], [np.interp(-math.log(hi), -np.log(P), T)]))
        o = np.argsort(-pp); pp, tt = pp[o], tt[o]
        lnp = np.log(pp)
        tmean = float(np.sum((tt[1:] + tt[:-1]) / 2 * (lnp[:-1] - lnp[1:])) / (lnp[0] - lnp[-1]))
        thyd = (z[hi] - z[lo]) * 9.80665 / (287.04 * math.log(lo / hi)) - 273.15
        dev[(lo, hi)] = tmean + 0.8 - thyd          # +0.8 K: typical virtual-temperature effect
    bad = {k for k, d in dev.items() if abs(d) > 6}
    out = set()
    thick = {(1000, 850): ["th8", "th5"], (850, 700): ["th87", "th5"], (700, 500): ["th5"]}
    for k in bad:
        out.update(thick[k])
    for L in (850, 700):
        below = [k for k in dev if k[1] == L]; above = [k for k in dev if k[0] == L]
        if below and above and below[0] in bad and above[0] in bad and dev[below[0]] * dev[above[0]] > 0:
            out.add("t%d" % L)          # same sign on both sides: the temperature at L is wrong
    return out


def main():
    out, st = sys.argv[1], sys.argv[2]
    sdir = os.path.join(out, st)
    rows = []  # (key, doy, year, {var: value})
    pre_flag = defaultdict(set)   # key -> vars excluded by the hydrostatic / spike checks
    prof = {}                     # key -> {lev: T} for the neighbour checks
    hydro_t = defaultdict(set)    # temperatures the hydrostatic check doubts
    for fn in sorted(os.listdir(sdir)):
        if not (fn.endswith(".json.gz") and len(fn) == 15):
            continue
        for s in json.load(gzip.open(os.path.join(sdir, fn), "rt", encoding="utf-8")):
            k = s["t"]; x = s["x"]
            v = {}
            for var in ("t850", "t700", "t500", "th5", "th8", "pw"):
                if x.get(var) is not None:
                    v[var] = float(x[var])
            if x.get("z700") is not None and x.get("z850") is not None:
                v["th87"] = float(x["z700"] - x["z850"])
            if v:
                rows.append((k, doy(int(k[4:6]), int(k[6:8])), int(k[:4]), v))
                for var in hydro_check(s):
                    if var.startswith("t") and not var.startswith("th"):
                        hydro_t[k].add(var)       # confirmed below against neighbouring soundings
                    else:
                        pre_flag[k].add(var)
                prof[k] = {lev: x.get("t%d" % lev) for lev in (850, 700, 500)}
    print(st, "soundings:", len(rows))

    # spike test: a temperature far from both the previous and the next sounding (within 30 h),
    # while those two agree with each other
    keys = sorted(prof)
    ts = {k: dt.datetime(int(k[:4]), int(k[4:6]), int(k[6:8]), int(k[8:10])) for k in keys}
    for i in range(1, len(keys) - 1):
        a, b, c = keys[i - 1], keys[i], keys[i + 1]
        if (ts[b] - ts[a]).total_seconds() > 30 * 3600 or (ts[c] - ts[b]).total_seconds() > 30 * 3600:
            continue
        for lev in (850, 700, 500):
            ta, tb, tc = prof[a][lev], prof[b][lev], prof[c][lev]
            if None in (ta, tb, tc):
                continue
            if abs(ta - tc) < 6 and abs(tb - ta) > 10 and abs(tb - tc) > 10 and (tb - ta) * (tb - tc) > 0:
                pre_flag[b].add("t%d" % lev)
    # a temperature doubted by the hydrostatic check is excluded only if it also differs by more
    # than 8 °C from the median of the soundings within 36 h (otherwise the heights were wrong)
    for i, k in enumerate(keys):
        if k not in hydro_t:
            continue
        nb = []
        for j in range(max(0, i - 4), min(len(keys), i + 5)):
            if j != i and abs((ts[keys[j]] - ts[k]).total_seconds()) <= 36 * 3600:
                nb.append(keys[j])
        for var in hydro_t[k]:
            lev = int(var[1:]); vals_ = [prof[n][lev] for n in nb if prof[n][lev] is not None]
            if len(vals_) >= 2 and abs(prof[k][lev] - float(np.median(vals_))) > 8:
                pre_flag[k].add(var)
    n_pre = sum(len(v) for v in pre_flag.values())
    print("  excluded by hydrostatic/spike checks:", n_pre)

    # values per variable, with day of year
    per = {var: [] for var in VARS}
    pre_lines = []
    for k, d, y, v in rows:
        for var, val in v.items():
            if var in pre_flag.get(k, ()):
                pre_lines.append("%s,%s,%.1f,,,consistency" % (k, var, val))
                continue
            per[var].append((k, d, y, val))

    # ---- plausibility check: physical limits, then robust z within ±15 days
    flagged = defaultdict(list)
    lines = ["key,var,value,median,robust_z,reason"]
    for var in VARS:
        arr = per[var]
        if not arr:
            continue
        ds = np.array([a[1] for a in arr]); vals = np.array([a[3] for a in arr])
        lo, hi = BOUNDS[var]
        bad = (vals < lo) | (vals > hi)
        med = np.full(len(arr), np.nan); rz = np.zeros(len(arr))
        for d in range(366):
            dist = np.minimum(np.abs(ds - d), 366 - np.abs(ds - d))
            win = (dist <= QC_WINDOW) & ~bad
            here = ds == d
            if not here.any() or win.sum() < 30:
                continue
            m = np.median(vals[win]); mad = np.median(np.abs(vals[win] - m)) * 1.4826
            med[here] = m
            if mad > 0:
                rz[here] = (vals[here] - m) / mad
        for i, a in enumerate(arr):
            zbad = abs(rz[i]) > QC_Z and not var.startswith("th")
            reason = "limits" if bad[i] else ("robust_z" if zbad else None)
            if reason:
                flagged[a[0]].append(var)
                lines.append("%s,%s,%.1f,%.1f,%.1f,%s" % (a[0], var, a[3], med[i] if not np.isnan(med[i]) else -999, rz[i], reason))
        per[var] = [a for i, a in enumerate(arr) if not (bad[i] or (abs(rz[i]) > QC_Z and not var.startswith("th")))]
    for ln in pre_lines:
        k_, var_ = ln.split(",")[:2]
        flagged[k_].append(var_)
    lines += pre_lines
    with open(os.path.join(sdir, "qc_flagged.csv"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(sdir, "qc.json"), "w") as f:
        json.dump(flagged, f, separators=(",", ":"))
    print("  excluded values:", len(lines) - 1)

    # ---- percentiles per day of year
    pdir = os.path.join(sdir, "pct")
    os.makedirs(pdir, exist_ok=True)
    arrs = {}
    for var in VARS:
        a = per[var]
        arrs[var] = (np.array([x[1] for x in a]), np.array([x[2] for x in a]),
                     np.array([x[3] for x in a]), [x[0] for x in a])
    for d in range(366):
        outd = {}
        y0 = y1 = None
        for var in VARS:
            ds, ys, vals, keys = arrs[var]
            if len(vals) == 0:
                continue
            dist = np.minimum(np.abs(ds - d), 366 - np.abs(ds - d))
            w = np.where(dist <= WINDOW)[0]
            if len(w) < MIN_N:
                continue
            vv = vals[w]
            q = np.percentile(vv, [5, 10, 25, 50, 75, 90, 95])
            imin = w[int(np.argmin(vv))]; imax = w[int(np.argmax(vv))]
            nd = 0 if var.startswith("th") else 1
            rnd = (lambda z: int(round(z))) if nd == 0 else (lambda z: round(float(z), 1))
            outd[var] = [int(len(w))] + [rnd(z) for z in q] + [rnd(vals[imin]), rnd(vals[imax]), keys[imin], keys[imax]]
            yw = ys[w]
            y0 = int(yw.min()) if y0 is None else min(y0, int(yw.min()))
            y1 = int(yw.max()) if y1 is None else max(y1, int(yw.max()))
        outd["y0"], outd["y1"] = y0, y1
        with open(os.path.join(pdir, "%03d.json" % (d + 1)), "w") as f:
            json.dump(outd, f, separators=(",", ":"))
    print("  pct files written:", 366)


if __name__ == "__main__":
    main()
