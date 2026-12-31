#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_soundings.py — offline builder for the e-kairos.gr sounding page.

Reads the NOAA IGRA v2 file of one station (e.g. GRM00016716-data.txt),
cleans every sounding that has temperature, calculates the thunderstorm /
instability / snowfall parameters, and writes:

  OUT/STATION/YYYY-MM.json.gz  all soundings of that month (levels + parameters), gzip
  OUT/STATION/index.txt      one line per sounding, fixed width, sorted:
                             "YYYYMMDDHH\n"  (11 bytes per line; read with fseek)
  OUT/skewt_bg.json          moist adiabats and mixing-ratio lines for the chart

The PHP page only reads these files (no database). Upload OUT to
/home/ek354734/private_data/soundings/ (outside public_html).

Usage:
  python3 build_soundings.py GRM00016716-data.txt 16716 OUT [--years 2020-2026] [--workers 4]

Needs: numpy, metpy  (pip3 install metpy)
"""
import argparse, gzip, json, math, os, sys, warnings
from collections import defaultdict
from multiprocessing import Pool

import numpy as np

warnings.filterwarnings("ignore")

MISSING = (-9999, -8888)


# ---------------------------------------------------------------- reading IGRA
def read_igra(path, y0=None, y1=None):
    """Yield (header dict, list of raw level tuples) for every sounding."""
    head, rows = None, []
    with open(path, encoding="ascii", errors="replace") as f:
        for line in f:
            if line.startswith("#"):
                if head is not None:
                    yield head, rows
                y = int(line[13:17])
                if (y0 and y < y0) or (y1 and y > y1):
                    head, rows = None, []
                    continue
                head = {
                    "y": y, "m": int(line[18:20]), "d": int(line[21:23]), "h": int(line[24:26]),
                    "rel": line[27:31].strip(),
                }
                rows = []
            elif head is not None:
                rows.append(line)
    if head is not None:
        yield head, rows


def parse_levels(rows):
    """Return arrays sorted by decreasing pressure (hPa), with NaN for missing."""
    P, Z, T, TD, WD, WS, SFC = [], [], [], [], [], [], []
    for line in rows:
        try:
            p = int(line[9:15])
        except ValueError:
            continue
        if p <= 0:
            continue
        z = int(line[16:21]); t = int(line[22:27]); rh = int(line[28:33])
        dpd = int(line[34:39]); wd = int(line[40:45]); ws = int(line[46:51])
        tc = np.nan if t in MISSING else t / 10.0
        if dpd not in MISSING and not np.isnan(tc):
            td = tc - dpd / 10.0
        elif rh not in MISSING and rh > 0 and not np.isnan(tc):
            # Magnus formula, over water
            e = rh / 1000.0 * 6.112 * math.exp(17.67 * tc / (tc + 243.5))
            td = 243.5 * math.log(e / 6.112) / (17.67 - math.log(e / 6.112))
        else:
            td = np.nan
        P.append(p / 100.0)
        Z.append(np.nan if z in MISSING else float(z))
        T.append(tc)
        TD.append(td)
        WD.append(np.nan if wd in MISSING else float(wd))
        WS.append(np.nan if ws in MISSING else ws / 10.0)
        SFC.append(line[1] == "1")
    if not P:
        return None
    a = np.array([P, Z, T, TD, WD, WS, SFC], dtype=float)
    o = np.argsort(-a[0], kind="stable")
    a = a[:, o]
    # drop duplicate pressures (keep the first, i.e. the surface level if flagged)
    keep = np.ones(a.shape[1], bool)
    keep[1:] = np.diff(a[0]) != 0
    a = a[:, keep]
    # the surface level must be the highest pressure; drop anything below it
    s = np.where(a[6] == 1)[0]
    if len(s):
        a = a[:, s[0]:]
    return a


# ---------------------------------------------------------------- helpers
def r1(x):
    return None if x is None or (isinstance(x, float) and (np.isnan(x) or np.isinf(x))) else round(float(x), 1)


def r0(x):
    return None if x is None or (isinstance(x, float) and (np.isnan(x) or np.isinf(x))) else int(round(float(x)))


def logp_interp(p_target, p, v):
    """Interpolate v (on decreasing p) at p_target, in ln p. NaN outside the range."""
    ok = ~np.isnan(v)
    if ok.sum() < 2:
        return np.nan
    pp, vv = p[ok], v[ok]
    if p_target > pp[0] or p_target < pp[-1]:
        return np.nan
    return float(np.interp(-math.log(p_target), -np.log(pp), vv))


def fill_heights(p, z, t, z_sfc):
    """Fill missing geopotential heights: log-p interpolation between known
    heights; hypsometric integration where needed."""
    z = z.copy()
    if np.isnan(z[0]):
        z[0] = z_sfc
    known = ~np.isnan(z)
    if known.sum() >= 2:
        inside = (p <= p[known][0]) & (p >= p[known][-1]) & ~known
        z[inside] = np.interp(-np.log(p[inside]), -np.log(p[known]), z[known])
    # hypsometric for whatever is still missing above the last known height
    Rd_g = 287.04 / 9.80665
    for i in range(1, len(p)):
        if np.isnan(z[i]) and not np.isnan(z[i - 1]):
            tv = np.nanmean([t[i - 1], t[i]]) if not (np.isnan(t[i - 1]) and np.isnan(t[i])) else -20.0
            z[i] = z[i - 1] + Rd_g * (tv + 273.15) * math.log(p[i - 1] / p[i])
    return z


def first_crossing_height(p, z, v, z_sfc):
    """Height above ground where v first becomes <= 0 going up (0 if already <=0 at the ground)."""
    ok = ~np.isnan(v) & ~np.isnan(z)
    pv, zv, vv = p[ok], z[ok], v[ok]
    if len(vv) == 0:
        return None
    if vv[0] <= 0:
        return 0.0
    for i in range(1, len(vv)):
        if vv[i - 1] > 0 >= vv[i]:
            zz = zv[i - 1] + (zv[i] - zv[i - 1]) * (vv[i - 1] / (vv[i - 1] - vv[i]))
            return max(0.0, zz - z_sfc)
    return None


def height_of_temp(p, z, t, target, z_sfc):
    ok = ~np.isnan(t) & ~np.isnan(z)
    zv, tv = z[ok], t[ok]
    for i in range(1, len(tv)):
        if (tv[i - 1] - target) > 0 >= (tv[i] - target):
            zz = zv[i - 1] + (zv[i] - zv[i - 1]) * ((tv[i - 1] - target) / (tv[i - 1] - tv[i]))
            return zz - z_sfc
    return None


# ---------------------------------------------------------------- one sounding
def process(item):
    import metpy.calc as mc
    from metpy.units import units

    head, rows, z_station = item
    a = parse_levels(rows)
    if a is None:
        return None
    p, z, t, td, wd, ws = a[0], a[1], a[2], a[3], a[4], a[5]

    # Nominal time = IGRA date/hour; the actual release time (HH:MM UTC) is kept separately.
    y, m, d, hh = head["y"], head["m"], head["d"], head["h"]
    rel = None
    if head["rel"].isdigit() and head["rel"] != "9999":
        rh, rm = int(head["rel"][:2]), int(head["rel"][2:])
        if rh < 24 and rm < 60:
            rel = "%02d:%02d" % (rh, rm)

    tmask = ~np.isnan(t)
    if tmask.sum() < 4:
        return None  # wind-only or almost empty: not a temperature sounding
    p_sfc = float(p[0])
    if p_sfc < 900 or np.isnan(t[0]):
        # use the lowest level with temperature as "surface"
        i0 = int(np.argmax(tmask))
        p, z, t, td, wd, ws = p[i0:], z[i0:], t[i0:], td[i0:], wd[i0:], ws[i0:]
        p_sfc = float(p[0])
        if p_sfc < 850:
            return None
    z_sfc = z_station if np.isnan(z[0]) else float(z[0])
    z = fill_heights(p, z, t, z_sfc)

    # temperature/dew point levels for the chart and the calculations
    tm = ~np.isnan(t)
    P, Z, Tt, TD = p[tm], z[tm], t[tm], td[tm]
    top_p = float(P[-1])

    out = {
        "t": "%04d%02d%02d%02d" % (y, m, d, hh),
        "rel": rel,
        "top": r0(top_p),
        "lv": [], "w": [], "g": [], "x": {},
    }
    for i in range(len(P)):
        out["lv"].append([r1(P[i]), r0(Z[i]), r1(Tt[i]), r1(TD[i])])

    # winds (knots), with height above ground
    wm = ~np.isnan(wd) & ~np.isnan(ws)
    for i in np.where(wm)[0]:
        out["w"].append([r1(p[i]), r0(ws[i] * 1.943844), r0(wd[i]), r0(z[i] - z_sfc) if not np.isnan(z[i]) else None])

    return compute_indices(out, z_sfc, p_sfc)


# ---------------------------------------------------------------- parcels (virtual temperature)
RD = 287.04


def mixr(td_c, p_hpa):
    """Mixing ratio (kg/kg) from dew point (°C) and pressure (hPa)."""
    e = 6.112 * np.exp(17.67 * td_c / (td_c + 243.5))
    return 0.622 * e / (p_hpa - e)


def tvirt(t_c, w):
    """Virtual temperature (K)."""
    return (t_c + 273.15) * (1.0 + w / 0.622) / (1.0 + w)

# Moist adiabat as in SHARPpy / thundeR (Wobus function): slightly warmer parcels
# than MetPy's exact pseudo-adiabat, so CAPE matches the published thresholds.
ROCP = 0.28571426


def _wobf(t):
    t = t - 20.0
    if t <= 0:
        npol = 1 + t * (-8.8416605e-3 + t * (1.4714143e-4 + t * (-9.671989e-7 + t * (-3.2607217e-8 + t * (-3.8598073e-10)))))
        return 15.13 / (npol ** 4)
    ppol = t * (4.9618922e-07 + t * (-6.1059365e-09 + t * (3.9401551e-11 + t * (-1.2588129e-13 + t * (1.6688280e-16)))))
    ppol = 1 + t * (3.6182989e-03 + t * (-1.3603273e-05 + ppol))
    return (29.93 / ppol ** 4) + (0.96 * t) - 14.8


def _satlift(p, thetam):
    if abs(p - 1000.0) < 1e-6:
        return thetam
    pwrp = (p / 1000.0) ** ROCP
    t1 = (thetam + 273.15) * pwrp - 273.15
    e1 = _wobf(t1) - _wobf(thetam)
    rate = 1.0
    eor = 999.0
    t2 = t1
    for _ in range(50):
        if abs(eor) <= 0.1:
            break
        t2 = t1 - e1 * rate
        e2 = (t2 + 273.15) / pwrp - 273.15
        e2 += _wobf(t2) - _wobf(e2) - thetam
        eor = e2 * rate
        rate = (t2 - t1) / (e2 - e1) if e2 != e1 else 1.0
        t1, e1 = t2, e2
    return t2 - eor


def sharp_parcel(p0, t0, d0, pres):
    """Parcel temperature (°C) at the pressures pres, and the LCL pressure, the SHARPpy way."""
    s = t0 - d0
    tlcl = t0 - s * (1.2185 + 0.001278 * t0 + s * (-0.00219 + 1.173e-5 * s - 0.0000052 * t0))
    th = (t0 + 273.15) * (1000.0 / p0) ** ROCP
    plcl = 1000.0 / ((th / (tlcl + 273.15)) ** (1.0 / ROCP))
    thm = (th - 273.15) - _wobf(th - 273.15) + _wobf(tlcl)
    out = np.empty(len(pres))
    for i, p in enumerate(pres):
        out[i] = th * (p / 1000.0) ** ROCP - 273.15 if p >= plcl else _satlift(p, thm)
    return out, plcl


def parcel_v(Pd, Td, Tdd, Zd, z_sfc, p0, t0, d0):
    """CAPE/CIN (J/kg) with the virtual-temperature correction, and LCL/LFC/EL
    (pressure and height above ground) for a parcel lifted from p0 (hPa) with
    temperature t0 and dew point d0 (°C). Same definitions as thundeR / SHARPpy:
    CAPE = positive area between LFC and EL, CIN = negative area below the LFC."""
    import metpy.calc as mc
    from metpy.units import units
    res = {}
    ptop = max(100.0, float(Pd[-1]))
    if p0 <= ptop + 50:
        return res
    # parcel on a coarse ln-p grid (MetPy), then on a fine grid (linear in ln p)
    coarse = np.exp(np.linspace(math.log(p0), math.log(ptop), 90))
    tpc, lclp = sharp_parcel(p0, t0, d0, coarse)
    fine = np.exp(np.linspace(math.log(p0), math.log(ptop), 700))
    lnf = -np.log(fine)
    tp = np.interp(lnf, -np.log(coarse), tpc)
    w0 = float(mixr(np.array(d0), np.array(p0)))
    wp = np.where(fine >= lclp, w0, mixr(tp, fine))
    ok = ~np.isnan(Tdd)
    te = np.interp(lnf, -np.log(Pd), Td)
    de = np.interp(lnf, -np.log(Pd[ok]), Tdd[ok])
    we = mixr(de, fine)
    we[fine < Pd[ok][-1]] = 0.0          # no dew point reported aloft: treated as dry (negligible there)
    b = tvirt(tp, wp) - tvirt(te, we)    # buoyancy (K)
    dl = np.diff(np.log(fine)) * -1.0                     # > 0 going up
    bm = 0.5 * (b[1:] + b[:-1])
    pos = b > 0
    # LFC: lowest level at or above the LCL where the parcel becomes (and is) warmer
    above = np.where((fine <= lclp) & pos)[0]
    lfc_i = int(above[0]) if len(above) else None
    res["lclp"] = lclp
    if lfc_i is None:
        res.update(cape=0.0, cin=0.0)
        return res
    # EL: top of the last positive layer
    el_i = int(np.where(pos)[0][-1])
    seg = slice(lfc_i, el_i)
    cape = RD * float(np.sum(np.clip(bm[seg], 0, None) * dl[seg]))
    cin = RD * float(np.sum(np.clip(bm[:lfc_i], None, 0) * dl[:lfc_i]))
    res.update(cape=cape, cin=cin, lfcp=float(fine[lfc_i]),
               elp=float(fine[el_i]) if el_i < len(fine) - 1 else None)
    return res


def dcape_sharp(P, Tt, TD):
    """DCAPE (J/kg) the SHARPpy / thundeR way: the 100-hPa layer with the lowest mean
    theta-e within the lowest 400 hPa; its mean air, at wet-bulb temperature, descends
    moist-adiabatically to the ground."""
    import metpy.calc as mc
    from metpy.units import units
    ok = ~np.isnan(TD)
    Pd, Td, Dd = P[ok], Tt[ok], TD[ok]
    ps = float(P[0])
    if len(Pd) < 5 or Pd[-1] > ps - 400:
        return None
    best = None
    for ptop in np.arange(ps - 100, ps - 401, -10):
        g = np.linspace(ptop + 100, ptop, 11)
        tt = np.interp(-np.log(g), -np.log(Pd), Td)
        dd = np.interp(-np.log(g), -np.log(Pd), Dd)
        te = float(np.mean(mc.equivalent_potential_temperature(g * units.hPa, tt * units.degC, dd * units.degC).m))
        if best is None or te < best[0]:
            best = (te, ptop + 50, float(np.mean(tt)), float(np.mean(dd)))
    _, pm, tm, dm = best
    tw = float(mc.wet_bulb_temperature(pm * units.hPa, tm * units.degC, dm * units.degC).to("degC").m)
    th = (tw + 273.15) * (1000.0 / pm) ** ROCP - 273.15
    thm = th - _wobf(th) + _wobf(tw)
    g = np.exp(np.linspace(math.log(pm), math.log(ps), 60))
    tp = np.array([_satlift(p, thm) for p in g])
    b = np.interp(-np.log(g), -np.log(P), Tt) - tp
    bm = 0.5 * (b[1:] + b[:-1])
    return RD * float(np.sum(np.clip(bm, 0, None) * np.diff(np.log(g))))


def ml_parcel(Pd, Td, Tdd, Zd, z_sfc, depth_m=500.0):
    """Mixed-layer parcel of the lowest depth_m metres (mean potential temperature and mixing ratio)."""
    import metpy.calc as mc
    from metpy.units import units
    ptop = float(np.exp(np.interp(z_sfc + depth_m, Zd, np.log(Pd))))
    depth = max(1.0, float(Pd[0]) - ptop)
    p0, t0, d0 = mc.mixed_parcel(Pd * units.hPa, Td * units.degC, Tdd * units.degC, depth=depth * units.hPa)
    return float(p0.m), float(t0.to("degC").m), float(d0.to("degC").m)


def compute_indices(out, z_sfc, p_sfc):
    """All parameters of out["x"] (and the parcel curve out["g"]) from out["lv"] and out["w"].
    Used for new soundings and to recalculate stored ones."""
    import metpy.calc as mc
    from metpy.units import units
    lv = out["lv"]
    P = np.array([l[0] for l in lv], float)
    Z = np.array([l[1] for l in lv], float)
    Tt = np.array([l[2] for l in lv], float)
    TD = np.array([np.nan if l[3] is None else l[3] for l in lv], float)
    out["x"] = {}
    out["g"] = []
    out.pop("tw", None)
    # --- thermodynamics (needs dew point)
    dm = ~np.isnan(TD)
    x = out["x"]
    x["zsfc"] = r0(z_sfc)
    x["psfc"] = r1(p_sfc)
    for lev in (925, 850, 700, 500, 300):
        x["t%d" % lev] = r1(logp_interp(lev, P, Tt))
        x["z%d" % lev] = r0(logp_interp(lev, P, Z))
    x["frz"] = r0(first_crossing_height(P, Z, Tt, z_sfc))
    x["m10"] = r0(height_of_temp(P, Z, Tt, -10.0, z_sfc))
    x["m20"] = r0(height_of_temp(P, Z, Tt, -20.0, z_sfc))
    z1000 = logp_interp(1000, P, Z) if p_sfc >= 1000 else np.nan
    if not np.isnan(z1000):
        x["th5"] = r0(logp_interp(500, P, Z) - z1000)
        x["th8"] = r0(logp_interp(850, P, Z) - z1000)
    z7, z5 = logp_interp(700, P, Z), logp_interp(500, P, Z)
    t7, t5 = logp_interp(700, P, Tt), logp_interp(500, P, Tt)
    if not any(np.isnan(v) for v in (z7, z5, t7, t5)):
        x["lr75"] = r1((t7 - t5) / ((z5 - z7) / 1000.0))

    if dm.sum() >= 4 and dm[0]:
        Pd, Td, Tdd, Zd = P[dm], Tt[dm], TD[dm], Z[dm]
        pq, tq, dq = Pd * units.hPa, Td * units.degC, Tdd * units.degC
        try:
            tw = mc.wet_bulb_temperature(pq, tq, dq).to("degC").m
            x["wbz"] = r0(first_crossing_height(Pd, Zd, tw, z_sfc))
            x["twsfc"] = r1(tw[0])
            out["tw"] = [[r1(Pd[i]), r1(tw[i])] for i in range(len(Pd))]
        except Exception:
            pass
        # warm layer aloft: warmest T above the first sub-zero level, below 500 hPa
        below0 = np.where(Td <= 0)[0]
        if len(below0):
            i0 = below0[0]
            seg = (Pd > 500) & (np.arange(len(Pd)) > i0)
            if seg.any():
                wn = float(np.max(Td[seg]))
                x["wnose"] = r1(wn) if wn > 0 else None
        try:
            x["pw"] = r1(mc.precipitable_water(pq, dq).to("mm").m)
        except Exception:
            pass
        if Pd[-1] <= 500 and Pd[0] >= 850:
            try:
                x["ki"] = r0(mc.k_index(pq, tq, dq).m)
                x["tt"] = r0(mc.total_totals_index(pq, tq, dq).m)
            except Exception:
                pass
        # parcels need the profile to reach at least 500 hPa.
        # CAPE/CIN with the virtual-temperature correction; mixed layer = lowest 500 m
        # (as in thundeR and the European studies the thresholds come from)
        if Pd[-1] <= 500:
            def put(pref, r):
                if "cape" in r:
                    x[pref + "cape"] = r0(r["cape"])
                    if pref != "mu":
                        x[pref + "cin"] = r0(r["cin"])
                return r
            try:
                put("sb", parcel_v(P, Tt, TD, Z, z_sfc, float(Pd[0]), float(Td[0]), float(Tdd[0])))
            except Exception:
                pass
            try:
                mp, mt, md, _ = mc.most_unstable_parcel(pq, tq, dq, depth=300 * units.hPa)
                put("mu", parcel_v(P, Tt, TD, Z, z_sfc, float(mp.m), float(mt.to("degC").m), float(md.to("degC").m)))
            except Exception:
                pass
            try:
                p0, t0, d0 = ml_parcel(Pd, Td, Tdd, Zd, z_sfc)
                r = put("ml", parcel_v(P, Tt, TD, Z, z_sfc, p0, t0, d0))
                # ML parcel on a regular ln-p grid, plus the environment there (chart)
                grid = np.exp(np.linspace(math.log(p_sfc), math.log(max(100.0, float(P[-1]))), 70))
                prof = sharp_parcel(p0, t0, d0, grid)[0]
                env = np.array([logp_interp(g, P, Tt) for g in grid])
                out["g"] = [[r1(grid[i]), r1(env[i]), r1(prof[i])] for i in range(len(grid))]
                lclp = r["lclp"]
                x["lcl"] = r0(logp_interp(lclp, P, Z) - z_sfc) if lclp <= p_sfc else 0
                x["lclp"] = r0(lclp)
                if r.get("lfcp"):
                    x["lfc"] = r0(logp_interp(r["lfcp"], P, Z) - z_sfc)
                    x["lfcp"] = r0(r["lfcp"])
                if r.get("elp"):
                    x["el"] = r0(logp_interp(r["elp"], P, Z) - z_sfc)
                    x["elp"] = r0(r["elp"])
                # lifted index: virtual temperatures at 500 hPa, ML parcel (as thundeR)
                e5 = logp_interp(500, P, Tt)
                d5 = logp_interp(500, Pd, Tdd)
                if not np.isnan(e5):
                    tp5 = sharp_parcel(p0, t0, d0, np.array([500.0]))[0][0]
                    we5 = 0.0 if np.isnan(d5) else float(mixr(np.array(d5), np.array(500.0)))
                    x["li"] = r1(tvirt(e5, we5) - tvirt(tp5, float(mixr(np.array(tp5), np.array(500.0)))))
            except Exception:
                pass
            if Pd[-1] <= 400:
                try:
                    x["dcape"] = r0(dcape_sharp(P, Tt, TD))
                except Exception:
                    pass

    # --- wind shear (knots), needs winds with heights
    W = [w for w in out["w"] if w[3] is not None]
    if len(W) >= 4:
        hz = np.array([w[3] for w in W], float)
        sp = np.array([w[1] for w in W], float)
        dr = np.radians(np.array([w[2] for w in W], float))
        u, v = -sp * np.sin(dr), -sp * np.cos(dr)
        o = np.argsort(hz); hz, u, v = hz[o], u[o], v[o]

        def at(hm):
            if hm < hz[0] - 50 or hm > hz[-1]:
                return None
            return np.interp(hm, hz, u), np.interp(hm, hz, v)
        a0 = at(max(0, hz[0]))
        for top, key in ((1000, "sh1"), (6000, "sh6")):
            b = at(top)
            if a0 is not None and b is not None and hz[0] < 500:
                x[key] = r0(math.hypot(b[0] - a0[0], b[1] - a0[1]))

    # drop empty values
    out["x"] = {k: v for k, v in x.items() if v is not None}
    return out


# ---------------------------------------------------------------- chart background
def background():
    import metpy.calc as mc
    from metpy.units import units
    plev = np.array([1050, 1000, 950, 900, 850, 800, 750, 700, 650, 600, 550, 500, 450, 400,
                     350, 300, 250, 200, 175, 150, 125, 100], float)
    moist = []
    for t0 in range(-20, 41, 4):
        tt = mc.moist_lapse(plev * units.hPa, t0 * units.degC, 1000 * units.hPa).to("degC").m
        moist.append([[float(plev[i]), round(float(tt[i]), 2)] for i in range(len(plev))])
    mix = []
    pm = np.array([1050, 1000, 950, 900, 850, 800, 750, 700, 650, 600], float)
    for w in (1, 2, 4, 7, 10, 16, 24):
        e = mc.vapor_pressure(pm * units.hPa, w / 1000.0 * units("kg/kg"))
        td = mc.dewpoint(e).to("degC").m
        mix.append({"w": w, "pts": [[float(pm[i]), round(float(td[i]), 2)] for i in range(len(pm))]})
    return {"moist": moist, "mix": mix}


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("igra")
    ap.add_argument("station")
    ap.add_argument("out")
    ap.add_argument("--years", default="")
    ap.add_argument("--z-station", type=float, default=43.0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()
    y0 = y1 = None
    if args.years:
        a_, _, b_ = args.years.partition("-")
        y0, y1 = int(a_), int(b_ or a_)

    out_dir = os.path.join(args.out, args.station)
    os.makedirs(out_dir, exist_ok=True)

    items = [(h, r, args.z_station) for h, r in read_igra(args.igra, y0, y1)]
    print("soundings read:", len(items), flush=True)

    months = defaultdict(list)
    done = 0
    with Pool(args.workers) as pool:
        for res in pool.imap(process, items, chunksize=20):
            done += 1
            if res:
                months[res["t"][:6]].append(res)
            if done % 2000 == 0:
                print("  processed", done, flush=True)

    # write month files (rewrite only the months built in this run)
    for ym, lst in months.items():
        best = {}
        for s_ in lst:  # one sounding per nominal time: keep the one with most levels
            if s_["t"] not in best or len(s_["lv"]) > len(best[s_["t"]]["lv"]):
                best[s_["t"]] = s_
        lst = [best[k] for k in sorted(best)]
        with gzip.open(os.path.join(out_dir, "%s-%s.json.gz" % (ym[:4], ym[4:])), "wt", encoding="utf-8", compresslevel=9) as f:
            json.dump(lst, f, ensure_ascii=False, separators=(",", ":"))

    # rebuild the index from all month files present
    keys = []
    for fn in sorted(os.listdir(out_dir)):
        if fn.endswith(".json.gz") and len(fn) == 15:
            for s in json.load(gzip.open(os.path.join(out_dir, fn), "rt", encoding="utf-8")):
                keys.append(s["t"])
    keys = sorted(set(keys))
    with open(os.path.join(out_dir, "index.txt"), "w", encoding="ascii", newline="\n") as f:
        for k in keys:
            f.write(k + "\n")
    with open(os.path.join(args.out, "skewt_bg.json"), "w") as f:
        json.dump(background(), f, separators=(",", ":"))
    print("months written:", len(months), "· soundings in index:", len(keys))


if __name__ == "__main__":
    main()
