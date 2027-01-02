#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
update_soundings.py — keeps the e-kairos.gr sounding corpus up to date.

Four modes, all working on the server folder private_data/soundings/ over FTPS
(or on a local copy with --local, for testing):

  wyoming   Fetches the 00 and 12 UTC soundings that are missing since --since
            (default: yesterday) from the University of Wyoming, processes them
            exactly like build_soundings.py and adds them, marked "src":"wyo".
            Runs twice a day (GitHub Actions). 06 UTC is never fetched.
            A time that holds only an ERA5 reconstruction is fetched too; a real sounding
            found for it replaces the reconstruction.

  igra      Monthly. Downloads NOAA IGRA v2 "year-to-date" file of each station.
            Every IGRA sounding replaces the stored one of the same time (a Wyoming
            copy within 2 hours included). Stored soundings that IGRA does not have,
            Wyoming ones included, are kept as they are. ERA5 reconstructions of the same time
            are replaced too. Then rebuilds climo.json, cycle.json and heat_t850.json (build_climo.py).

  era5      By hand, after new ERA5 data: reads the files written by "era5_build.py --export"
            and uploaded to era5/<station>/YYYY-MM.json.gz, and adds each ERA5 sounding, marked
            "src":"era5", only where the station has no real sounding within 2 hours
            (11 or 13 UTC counts as the real 12 UTC, 23 UTC as the real 00 UTC). A real
            sounding is never replaced. ERA5 soundings already stored are updated. The list of
            ERA5 times is kept in <station>/era5.txt for the pages. Then rebuilds climo.json,
            cycle.json and heat_t850.json.

  recompute One-off, after a change in how the parameters are calculated: recalculates
            every stored sounding (Wyoming ones included) from its stored levels,
            then rebuilds climo.json, cycle.json and heat_t850.json.

New soundings get the checks that need no neighbouring soundings: physical
bounds, the hydrostatic layer check (build_pct.py), and a robust z-score against
the day's percentiles (pct/DDD.json). Flagged values go to qc.json, so the page
greys them out in «Σύγκριση με το παρελθόν».

FTPS settings come from environment variables (GitHub secrets):
  SND_FTP_HOST, SND_FTP_USER, SND_FTP_PASS
  SND_FTP_CERT_NAME  name on the server's TLS certificate, if it differs from SND_FTP_HOST
  SND_FTP_DIR   path of private_data/soundings as seen after the FTP login

Usage:
  python3 update_soundings.py wyoming [--since YYYY-MM-DD] [--until YYYY-MM-DD] [--hours 00,12]
                                      [--stations 16716,16622,16754] [--max-minutes 80] [--local DIR]
  python3 update_soundings.py igra [--stations ...] [--local DIR]
  python3 update_soundings.py recompute [--stations ...] [--local DIR]
  python3 update_soundings.py era5 [--stations ...] [--local DIR]
"""
import argparse, datetime as dt, ftplib, gzip, html, io, json, math, os, re, ssl, subprocess
import sys, tempfile, time, urllib.error, urllib.request, zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from build_soundings import process, read_igra, compute_indices          # same processing as the archive
from build_pct import BOUNDS, hydro_check, VARS

STATIONS = {"16716": 43.0, "16622": 4.0, "16754": 39.0}   # WMO id: station height (m), used only if missing
ERA5_DIR = "era5"        # era5/<station>/YYYY-MM.json.gz: ERA5 reconstructions waiting to be added (era5_build.py --export)
HOURS = (0, 12)
WYO_URL = "https://weather.uwyo.edu/wsgi/sounding"
IGRA_Y2D = "https://www.ncei.noaa.gov/data/integrated-global-radiosonde-archive/access/data-y2d/"
UA = "e-kairos.gr sounding updater (non-commercial; a few requests a day)"
WYO_DELAY = 10          # seconds between Wyoming requests
WYO_READY_MIN = 100     # do not ask for a sounding earlier than this many minutes after its nominal time


# ---------------------------------------------------------------- storage (FTPS or local folder)
class Store:
    def __init__(self, local=None):
        self.local = local
        self.cache = tempfile.mkdtemp(prefix="snd_")
        self.changed = set()
        self.ftp = None
        self.root = ""
        if not local:
            self._connect()

    def _connect(self):
        ctx = ssl.create_default_context()
        self.ftp = ftplib.FTP_TLS(context=ctx, timeout=60)
        self.ftp.connect(os.environ["SND_FTP_HOST"], 21)
        # the server's certificate is issued for the hosting server's name, not ftp.e-kairos.gr:
        # connect to SND_FTP_HOST, check the certificate against SND_FTP_CERT_NAME (as publish_aither.py does)
        if os.environ.get("SND_FTP_CERT_NAME"):
            self.ftp.host = os.environ["SND_FTP_CERT_NAME"]
        self.ftp.login(os.environ["SND_FTP_USER"], os.environ["SND_FTP_PASS"])
        self.ftp.prot_p()
        self.ftp.set_pasv(True)
        self.root = os.environ.get("SND_FTP_DIR", "").rstrip("/")

    def alive(self):
        """Reconnect if the server dropped the connection during a long calculation."""
        if self.local:
            return
        try:
            self.ftp.voidcmd("NOOP")
        except Exception:
            try:
                self.ftp.close()
            except Exception:
                pass
            self._connect()

    def _remote(self, rel):
        return (self.root + "/" + rel) if self.root else rel

    def path(self, rel):
        return os.path.join(self.cache, rel)

    def get(self, rel):
        """Local path of the file (downloaded once), or None if it does not exist."""
        p = self.path(rel)
        if os.path.exists(p):
            return p
        os.makedirs(os.path.dirname(p), exist_ok=True)
        if self.local:
            src = os.path.join(self.local, rel)
            if not os.path.exists(src):
                return None
            with open(src, "rb") as a, open(p, "wb") as b:
                b.write(a.read())
            return p
        buf = io.BytesIO()
        try:
            self.ftp.retrbinary("RETR " + self._remote(rel), buf.write)
        except ftplib.error_perm:
            return None
        with open(p, "wb") as f:
            f.write(buf.getvalue())
        return p

    def listdir(self, rel):
        if self.local:
            d = os.path.join(self.local, rel)
            return sorted(os.listdir(d)) if os.path.isdir(d) else []
        try:
            return sorted(os.path.basename(n) for n in self.ftp.nlst(self._remote(rel)))
        except ftplib.error_perm:
            return []

    def write(self, rel, data):
        p = self.path(rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as f:
            f.write(data)
        self.changed.add(rel)

    def commit(self):
        """Upload changed files; month files and qc.json first, index.txt last (the page reads it first)."""
        order = sorted(self.changed, key=lambda r: (r.endswith("index.txt"), r))
        self.alive()
        for rel in order:
            p = self.path(rel)
            if self.local:
                dst = os.path.join(self.local, rel)
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                tmp = dst + ".tmp"
                with open(p, "rb") as a, open(tmp, "wb") as b:
                    b.write(a.read())
                os.replace(tmp, dst)
            else:
                tmp = self._remote(rel) + ".tmp"
                with open(p, "rb") as f:
                    self.ftp.storbinary("STOR " + tmp, f)
                try:
                    self.ftp.delete(self._remote(rel))
                except ftplib.error_perm:
                    pass
                self.ftp.rename(tmp, self._remote(rel))
            print("  uploaded", rel)
        if self.ftp:
            self.ftp.quit()


# ---------------------------------------------------------------- corpus helpers
def month_rel(st, key):
    return "%s/%s-%s.json.gz" % (st, key[:4], key[4:6])


def load_month(store, st, key, keys=None):
    p = store.get(month_rel(st, key))
    if not p:
        # index.txt lists soundings of this month but the file did not come down:
        # stop rather than write a month file without them
        if keys and any(k[:6] == key[:6] for k in keys):
            raise RuntimeError("%s: %s listed in index.txt but not downloaded; nothing written"
                               % (st, month_rel(st, key)))
        return {}
    return {s["t"]: s for s in json.load(gzip.open(p, "rt", encoding="utf-8"))}


def save_month(store, st, ym_key, recs):
    lst = [recs[k] for k in sorted(recs)]
    data = gzip.compress(json.dumps(lst, ensure_ascii=False, separators=(",", ":")).encode("utf-8"), 9)
    store.write(month_rel(st, ym_key), data)


def load_index(store, st):
    p = store.get(st + "/index.txt")
    if not p:
        return set()
    with open(p, encoding="ascii") as f:
        return {l.strip() for l in f if len(l.strip()) == 10}


def save_index(store, st, keys):
    store.write(st + "/index.txt", "".join(k + "\n" for k in sorted(keys)).encode("ascii"))


def load_qc(store, st):
    p = store.get(st + "/qc.json")
    return json.load(open(p, encoding="utf-8")) if p else {}


def save_qc(store, st, qc):
    store.write(st + "/qc.json", json.dumps(qc, separators=(",", ":"), sort_keys=True).encode("utf-8"))


def load_era5_keys(store, st):
    """Times of the station that hold an ERA5 reconstruction, not a real sounding."""
    p = store.get(st + "/era5.txt")
    if not p:
        return set()
    with open(p, encoding="ascii") as f:
        return {l.strip() for l in f if len(l.strip()) == 10}


def save_era5_keys(store, st, keys):
    store.write(st + "/era5.txt", "".join(k + "\n" for k in sorted(keys)).encode("ascii"))


def same_time(a, b):
    """Within 2 hours: the same launch under two nominal hours."""
    ta = dt.datetime.strptime(a, "%Y%m%d%H"); tb = dt.datetime.strptime(b, "%Y%m%d%H")
    return abs((ta - tb).total_seconds()) <= 7200


def near_keys(key):
    """The key and the keys up to 2 hours before and after it."""
    t = dt.datetime.strptime(key, "%Y%m%d%H")
    return [(t + dt.timedelta(hours=h)).strftime("%Y%m%d%H") for h in (-2, -1, 0, 1, 2)]


def drop_era5_near(store, st, key, months, keys, e5, qc):
    """A real sounding for KEY arrived: remove every ERA5 reconstruction within 2 hours of it
    (the one at KEY itself is then overwritten by the caller). Returns how many."""
    n = 0
    for nk in near_keys(key):
        if nk not in e5:
            continue
        ym = nk[:6]
        if ym not in months:
            months[ym] = load_month(store, st, nk, keys)
        if nk != key and months[ym].get(nk, {}).get("src") == "era5":
            del months[ym][nk]
            keys.discard(nk)
        e5.discard(nk)
        qc.pop(nk, None)
        n += 1
    return n


def day_of_leap_year(key):
    return (dt.date(2000, int(key[4:6]), int(key[6:8])) - dt.date(2000, 1, 1)).days + 1


def light_qc(store, st, s):
    """Checks that need no neighbouring soundings. Returns the list of excluded values."""
    x = dict(s["x"])
    if x.get("z700") is not None and x.get("z850") is not None:
        x["th87"] = x["z700"] - x["z850"]
    bad = set(hydro_check(s))
    for v in VARS:
        if x.get(v) is not None and not (BOUNDS[v][0] <= x[v] <= BOUNDS[v][1]):
            bad.add(v)
    p = store.get("%s/pct/%03d.json" % (st, day_of_leap_year(s["t"])))
    if p:
        pct = json.load(open(p, encoding="utf-8"))
        for v in ("t850", "t700", "t500", "pw"):
            q = pct.get(v)
            if x.get(v) is None or not q:
                continue
            sig = (q[5] - q[3]) / 1.349                       # IQR -> sigma
            if sig > 0 and abs(x[v] - q[4]) / sig > 6:
                bad.add(v)
    return sorted(bad)


# ---------------------------------------------------------------- Wyoming
def wyo_url(st, d, hh):
    from urllib.parse import urlencode, quote
    q = {"datetime": "%s %02d:00:00" % (d.isoformat(), hh), "id": st, "src": "UNKNOWN", "type": "TEXT:LIST"}
    return WYO_URL + "?" + urlencode(q, quote_via=quote)


def wyo_fetch(url):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read().decode(r.headers.get_content_charset() or "utf-8", errors="replace")


def wyo_levels(page, want):
    """IGRA-style level lines from a Wyoming TEXT:LIST page, or None if there is no sounding
    for the requested time `want` (datetime)."""
    text = html.unescape(re.sub(r"<[^>]+>", "\n", page))
    # Wyoming says which sounding it shows ("... 12Z 29 Dec 2026"); refuse any other one
    m = re.search(r"(\d{2})Z\s+(\d{1,2})\s+([A-Z][a-z]{2})\s+(\d{4})", text)
    if m:
        got = dt.datetime.strptime("%s %s %s %s" % (m.group(4), m.group(3), m.group(2), m.group(1)), "%Y %b %d %H")
        if got != want:
            return None
    lines = text.splitlines()
    hi = next((i for i, l in enumerate(lines) if re.search(r"\bPRES\b", l) and re.search(r"\bHGHT\b", l)), None)
    if hi is None:
        return None
    head = lines[hi]
    cols = ("PRES", "HGHT", "TEMP", "DWPT", "RELH", "MIXR", "DRCT", "SKNT", "SPED")
    # right edge of each column = end of its name in the header (Wyoming right-aligns numbers)
    ends = {}
    for c in cols:
        mm = re.search(r"\b%s\b" % c, head)
        if mm:
            ends[c] = mm.end()
    if "PRES" not in ends or "TEMP" not in ends:
        return None
    order = sorted(ends.items(), key=lambda kv: kv[1])
    out = []
    first = True
    for l in lines[hi + 1:]:
        if not re.match(r"^\s*\d", l):
            if out and l.strip() and not set(l.strip()) <= set("-"):
                break                       # end of table
            continue
        vals = {}
        start = 0
        for c, e in order:
            frag = l[start:e].strip() if len(l) >= start else ""
            start = e
            try:
                vals[c] = float(frag) if frag else None
            except ValueError:
                vals[c] = None
        p = vals.get("PRES")
        if p is None or p <= 0:
            continue
        def iv(v, scale, missing=-9999):
            return missing if v is None else int(round(v * scale))
        t = vals.get("TEMP"); td = vals.get("DWPT")
        dpd = -9999 if (t is None or td is None) else int(round((t - td) * 10))
        ws = vals.get("SPED")                                   # m/s (current Wyoming pages)
        if ws is None and vals.get("SKNT") is not None:         # knots (older pages)
            ws = vals["SKNT"] / 1.943844
        line = "%s%s%s%6d %5d %5d %5d %5d %5d %5d" % (
            "2", "1" if first else "0", " " * 7,
            int(round(p * 100)), iv(vals.get("HGHT"), 1), iv(t, 10), iv(vals.get("RELH"), 10),
            dpd, iv(vals.get("DRCT"), 1), -9999 if ws is None else int(round(ws * 10)))
        out.append(line)
        first = False
    return out or None


def run_wyoming(store, stations, since, until=None, hours=HOURS, max_minutes=80):
    now = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
    t_end = time.time() + max_minutes * 60          # stop asking in time to upload what was found
    days = []
    d = since
    last = min(until, now.date()) if until else now.date()
    while d <= last:
        days.append(d)
        d += dt.timedelta(days=1)
    stop = False
    for st in stations:
        if stop:
            break
        keys = load_index(store, st)
        qc = load_qc(store, st)
        e5 = load_era5_keys(store, st)
        e5_before = set(e5)
        months, added = {}, []
        for day in days:
            if time.time() > t_end:
                print("  time limit reached: stopping; run again to continue")
                stop = True
                break
            for hh in hours:
                want = dt.datetime(day.year, day.month, day.day, hh)
                key = want.strftime("%Y%m%d%H")
                # skip when a real sounding exists within 2 hours (IGRA stores some 12 UTC launches as 11 UTC);
                # a time that holds only an ERA5 reconstruction is asked for
                if any(nk in keys and nk not in e5 for nk in near_keys(key)) or now < want + dt.timedelta(minutes=WYO_READY_MIN):
                    continue
                url = wyo_url(st, day, hh)
                try:
                    page = wyo_fetch(url)
                except urllib.error.HTTPError as e:
                    if e.code in (429, 503):
                        print("  Wyoming busy (%d): stopping; the next run retries" % e.code)
                        stop = True
                        break
                    print("  %s %s: HTTP %d (no sounding)" % (st, key, e.code))
                    time.sleep(WYO_DELAY)
                    continue
                except Exception as e:
                    print("  %s %s: %s" % (st, key, e))
                    time.sleep(WYO_DELAY)
                    continue
                time.sleep(WYO_DELAY)
                rows = wyo_levels(page, want)
                if not rows:
                    print("  %s %s: no sounding" % (st, key))
                    continue
                head = {"y": want.year, "m": want.month, "d": want.day, "h": hh, "rel": "9999"}
                rec = process((head, rows, STATIONS[st]))
                if not rec or rec["t"] != key:
                    print("  %s %s: not usable" % (st, key))
                    continue
                rec["src"] = "wyo"
                ym = key[:6]
                if ym not in months:
                    months[ym] = load_month(store, st, key, keys)
                n5 = drop_era5_near(store, st, key, months, keys, e5, qc)
                if n5:
                    print("  %s %s: replaces %d ERA5 reconstruction(s)" % (st, key, n5))
                months[ym][key] = rec
                keys.add(key)
                bad = light_qc(store, st, rec)
                qc.pop(key, None)
                if bad:
                    qc[key] = bad
                added.append(key)
                print("  %s %s: added (%d levels)%s" % (st, key, len(rec["lv"]), (" · excluded: " + ",".join(bad)) if bad else ""))
            if stop:
                break
        for ym, recs in months.items():
            save_month(store, st, ym, recs)
        if added:
            save_index(store, st, keys)
            save_qc(store, st, qc)
        if e5 != e5_before:
            save_era5_keys(store, st, e5)
        print("%s: %d new" % (st, len(added)))


# ---------------------------------------------------------------- IGRA year-to-date
def igra_y2d_file(st, workdir):
    req = urllib.request.Request(IGRA_Y2D, headers={"User-Agent": UA})
    listing = urllib.request.urlopen(req, timeout=120).read().decode("utf-8", "replace")
    names = sorted(set(re.findall(r"GRM000%s-data-beg\d{4}\.txt\.zip" % st, listing)))
    if not names:
        raise RuntimeError("no IGRA year-to-date file for " + st)
    req = urllib.request.Request(IGRA_Y2D + names[-1], headers={"User-Agent": UA})
    data = urllib.request.urlopen(req, timeout=300).read()
    z = zipfile.ZipFile(io.BytesIO(data))
    inner = z.namelist()[0]
    path = os.path.join(workdir, inner)
    with open(path, "wb") as f:
        f.write(z.read(inner))
    return path


def run_igra(store, stations):
    from multiprocessing import Pool
    for st in stations:
        work = tempfile.mkdtemp(prefix="igra_")
        path = igra_y2d_file(st, work)
        items = [(h, r, STATIONS[st]) for h, r in read_igra(path)]
        new = {}
        with Pool(max(1, (os.cpu_count() or 2))) as pool:
            for res in pool.imap(process, items, chunksize=20):
                if res and res["t"][8:] in ("00", "12"):          # 06 UTC is not kept
                    if res["t"] not in new or len(res["lv"]) > len(new[res["t"]]["lv"]):
                        new[res["t"]] = res
        if not new:
            print("%s: IGRA file empty" % st)
            continue
        k0, k1 = min(new), max(new)
        keys = load_index(store, st)
        if not keys and store.listdir(st):
            raise RuntimeError("%s: index.txt missing or empty but the station folder is not; nothing written" % st)
        qc = load_qc(store, st)
        e5 = load_era5_keys(store, st)
        e5_before = set(e5)

        # IGRA's soundings replace the stored ones with the same time (Wyoming copies and ERA5
        # reconstructions included); stored soundings IGRA does not have are kept as they are
        # (Wyoming ones stay marked "wyo", ERA5 ones "era5")
        months_new = {}
        for k in new:
            months_new.setdefault(k[:6], []).append(k)
        replaced = kept_wyo = replaced_e5 = 0
        for ym in sorted(months_new):
            key = ym + "0100"
            recs = load_month(store, st, key, keys)
            for k in months_new[ym]:
                for ok in [ok for ok in recs if ok != k and recs[ok].get("src") in ("wyo", "era5") and same_time(ok, k)]:
                    if recs[ok].get("src") == "era5":
                        replaced_e5 += 1
                    del recs[ok]; keys.discard(ok); e5.discard(ok); qc.pop(ok, None); replaced += 1
                if k in recs:
                    replaced += 1
                    if recs[k].get("src") == "era5":
                        replaced_e5 += 1
                e5.discard(k)
                recs[k] = new[k]
                keys.add(k)
                qc.pop(k, None)
                bad = light_qc(store, st, new[k])
                if bad:
                    qc[k] = bad
            kept_wyo += sum(1 for s in recs.values() if s.get("src") == "wyo")
            save_month(store, st, key, recs)
        save_index(store, st, keys)
        save_qc(store, st, qc)
        if e5 != e5_before:
            save_era5_keys(store, st, e5)
        print("%s: IGRA %s–%s · %d soundings (replaced %d, of them ERA5 reconstructions %d; Wyoming soundings IGRA lacks, kept: %d)"
              % (st, k0, k1, len(new), replaced, replaced_e5, kept_wyo))

        rebuild_climo(store, st)


def rebuild_climo(store, st):
    """climo.json, cycle.json and heat_t850.json from every month file of the station."""
    store.alive()
    store.get(st + "/qc.json")
    for fn in store.listdir(st):
        if fn.endswith(".json.gz"):
            store.get(st + "/" + fn)
    subprocess.run([sys.executable, os.path.join(HERE, "build_climo.py"), store.cache, st], check=True)
    for fn in ("climo.json", "cycle.json", "heat_t850.json"):
        with open(store.path(st + "/" + fn), "rb") as f:
            store.write(st + "/" + fn, f.read())


def _recompute_one(s):
    x = s.get("x", {})
    z_sfc = x.get("zsfc", s["lv"][0][1])
    p_sfc = x.get("psfc", s["lv"][0][0])
    try:
        return compute_indices(s, z_sfc, p_sfc)
    except Exception:
        return s


def run_recompute(store, stations):
    """One-off: recalculates the parameters of every stored sounding (IGRA and Wyoming)
    from its stored levels, with the current definitions, then rebuilds the climatology."""
    from multiprocessing import Pool
    for st in stations:
        files = [fn for fn in store.listdir(st) if fn.endswith(".json.gz") and len(fn) == 15]
        print("%s: downloading %d month files…" % (st, len(files)), flush=True)
        for i, fn in enumerate(files, 1):
            store.get(st + "/" + fn)
            if i % 100 == 0:
                print("  %d/%d" % (i, len(files)), flush=True)
        print("%s: %d month files downloaded" % (st, len(files)), flush=True)
        n = 0
        t0 = time.time()
        with Pool(max(1, (os.cpu_count() or 2))) as pool:
            for fn in files:
                rel = st + "/" + fn
                recs = json.load(gzip.open(store.path(rel), "rt", encoding="utf-8"))
                new = pool.map(_recompute_one, recs, chunksize=10)
                data = gzip.compress(json.dumps(new, ensure_ascii=False, separators=(",", ":")).encode("utf-8"), 9)
                store.write(rel, data)
                n += len(new)
        print("%s: %d soundings recalculated in %d min" % (st, n, (time.time() - t0) / 60), flush=True)
        rebuild_climo(store, st)


# ---------------------------------------------------------------- ERA5 reconstructions
def run_era5(store, stations):
    """Adds the ERA5 reconstructions waiting in era5/<station>/ where there is no real sounding."""
    for st in stations:
        files = [fn for fn in store.listdir(ERA5_DIR + "/" + st) if re.match(r"\d{4}-\d{2}\.json\.gz$", fn)]
        if not files:
            print("%s: no ERA5 files waiting" % st)
            continue
        keys = load_index(store, st)
        if not keys and store.listdir(st):
            raise RuntimeError("%s: index.txt missing or empty but the station folder is not; nothing written" % st)
        qc = load_qc(store, st)
        e5 = load_era5_keys(store, st)
        months, changed = {}, set()
        added = updated = real_there = 0
        for fn in files:
            p = store.get(ERA5_DIR + "/" + st + "/" + fn)
            if not p:
                raise RuntimeError("%s: %s/%s/%s listed but not downloaded; nothing written" % (st, ERA5_DIR, st, fn))
            for r in json.load(gzip.open(p, "rt", encoding="utf-8")):
                k = r.get("t", "")
                if len(k) != 10 or k[8:] not in ("00", "12") or r.get("src") != "era5":
                    continue
                # a real sounding within 2 hours (11 or 13 UTC for 12 UTC, 23 UTC for 00 UTC) always wins
                if any(nk in keys and nk not in e5 for nk in near_keys(k)):
                    real_there += 1
                    continue
                ym = k[:6]
                if ym not in months:
                    months[ym] = load_month(store, st, k, keys)
                if k in months[ym] and months[ym][k].get("src") != "era5":     # real, though index.txt missed it
                    real_there += 1
                    continue
                if k in e5:
                    updated += 1
                else:
                    added += 1
                months[ym][k] = r
                changed.add(ym)
                keys.add(k); e5.add(k)
                qc.pop(k, None)
                bad = light_qc(store, st, r)
                if bad:
                    qc[k] = bad
        for ym in sorted(changed):
            save_month(store, st, ym + "0100", months[ym])
        print("%s: ERA5 %d added, %d updated, %d left out (a real sounding exists) · ERA5 times now: %d"
              % (st, added, updated, real_there, len(e5)))
        if changed:
            save_index(store, st, keys)
            save_qc(store, st, qc)
            save_era5_keys(store, st, e5)
            rebuild_climo(store, st)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("wyoming", "igra", "recompute", "era5"))
    ap.add_argument("--since", default="")
    ap.add_argument("--stations", default=",".join(STATIONS))
    ap.add_argument("--local", default="")
    ap.add_argument("--until", default="", help="wyoming: last date to check (YYYY-MM-DD)")
    ap.add_argument("--hours", default="00,12", help="wyoming: 00, 12 or 00,12")
    ap.add_argument("--max-minutes", type=int, default=80, help="wyoming: stop requesting after this long")
    ap.add_argument("--delay", type=float, default=10.0, help="wyoming: seconds between requests (default 10)")
    a = ap.parse_args()
    globals()["WYO_DELAY"] = a.delay
    stations = [s for s in a.stations.split(",") if s in STATIONS]
    store = Store(a.local or None)
    try:
        if a.mode == "wyoming":
            since = dt.date.fromisoformat(a.since) if a.since else dt.datetime.now(dt.timezone.utc).replace(tzinfo=None).date() - dt.timedelta(days=1)
            until = dt.date.fromisoformat(a.until) if a.until else None
            hours = tuple(h for h in (0, 12) if "%02d" % h in a.hours.split(","))
            run_wyoming(store, stations, since, until, hours or HOURS, a.max_minutes)
        elif a.mode == "recompute":
            run_recompute(store, stations)
        elif a.mode == "era5":
            run_era5(store, stations)
        else:
            run_igra(store, stations)
    except BaseException:
        # any error: upload nothing, so the server never gets a half-finished set of files
        print("ERROR: run stopped; nothing was uploaded", flush=True)
        raise
    store.commit()


if __name__ == "__main__":
    main()
