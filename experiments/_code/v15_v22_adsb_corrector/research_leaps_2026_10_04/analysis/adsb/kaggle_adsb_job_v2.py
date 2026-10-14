"""Kaggle CPU job: download adsb.lol globe_history days, keep points near the 10 PRC airports, delete raw.

Own implementation for PRC 2026 taxi-out.  Source: adsblol/globe_history_YYYY GitHub releases
(readsb trace_full files, ODbL 1.0, attribution "adsb.lol contributors").

Per day: parallel range download of the split tar parts to local scratch -> stream-parse with all CPUs ->
/kaggle/working/adsb/adsb_YYYY-MM-DD.parquet (zstd) -> raw deleted.  The next day downloads while the
current one parses.  Days already written are skipped, and the job stops cleanly before the time budget.

Kept points: inside a box of +-0.10 deg lat / +-0.15 deg lon around each airport and below 4,000 ft
(ground movement, takeoff and landing).  Columns: hex reg type callsign ts lat lon alt gs track flags src airport
(alt = -1 means on ground).

v2 (5 Oct 2026) fixes days that v1 silently dropped or truncated: 2025-05-28..06-12 live under the `staging-0tmp` tag
(v1 only tried `prod-0` / `staging-0`), and 2025-12-31 sits in the globe_history_2026 repo.  Replicas are tried in the order
named by the repo's PREFERRED_RELEASES.txt, then every tag kind in this and the neighbouring years' repos.  A day whose
archive ends early or has more than 0.5% unreadable trace files is re-fetched from the next replica; the most complete
result is kept.
"""
import gzip, io, json, os, re, shutil, sys, tarfile, threading, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
import numpy as np
import pandas as pd

SET = os.environ.get("ADSB_SET", "2026")        # "2026" = test days, "2025" = labelled Jan+Jul 2025
BUDGET_H = float(os.environ.get("ADSB_BUDGET_H", "10.5"))
STREAMS = 16
OUT = os.environ.get("ADSB_OUT", "/kaggle/working/adsb" if os.path.exists("/kaggle/working") else "adsb_out")
RAW = os.environ.get("ADSB_RAW", "/tmp/adsb_raw")
UA = {"User-Agent": "prc-adsb-job"}


def days_for(set_name):
    y = int(set_name)
    ds = list(pd.date_range(f"{y}-01-01", f"{y}-01-31")) + list(pd.date_range(f"{y}-07-01", f"{y}-07-31"))
    # previous evening for overnight inbound aircraft
    ds = [pd.Timestamp(f"{y-1}-12-31"), pd.Timestamp(f"{y}-06-30")] + ds
    return [d.strftime("%Y-%m-%d") for d in sorted(ds)]


ARP = {
    "EDDF": (50.0333, 8.5706), "EDDM": (48.3538, 11.7861), "EGLL": (51.4700, -0.4543),
    "EHAM": (52.3086, 4.7639), "LEBL": (41.2971, 2.0785), "LEMD": (40.4719, -3.5626),
    "LFPG": (49.0097, 2.5479), "LIRF": (41.8003, 12.2389), "LTFM": (41.2753, 28.7519),
    "LSZH": (47.4647, 8.5492),
}
APTS = list(ARP)
LAT0 = np.array([ARP[a][0] for a in APTS]); LON0 = np.array([ARP[a][1] for a in APTS])
DLAT, DLON, MAXALT = 0.10, 0.15, 4000


# ---------------------------------------------------------------- download
def api(url):
    for k in range(5):
        try:
            return json.load(urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60))
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            time.sleep(5 * (k + 1))
        except Exception:
            time.sleep(5 * (k + 1))
    return None


def head_size(url):
    for k in range(3):
        try:
            req = urllib.request.Request(url, headers=UA, method="HEAD")
            with urllib.request.urlopen(req, timeout=60) as r:
                return int(r.headers["Content-Length"])
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            time.sleep(3 * (k + 1))
        except Exception:
            time.sleep(3 * (k + 1))
    return None


KINDS = ("prod-0", "staging-0", "prod-0tmp", "staging-0tmp")
SUFFIXES = ("aa", "ab", "ac", "ad", "ae", "af", "ag", "ah")
_PREF = {}


def preferred(year):
    """PREFERRED_RELEASES.txt in the repo root names the replica to use for each day."""
    if year not in _PREF:
        out = {}
        try:
            req = urllib.request.Request(
                f"https://raw.githubusercontent.com/adsblol/globe_history_{year}/main/PREFERRED_RELEASES.txt", headers=UA)
            txt = urllib.request.urlopen(req, timeout=60).read().decode()
            for m in re.finditer(r"/releases/download/v(\d{4})\.(\d\d)\.(\d\d)-planes-readsb-([a-z0-9-]+)/", txt):
                out[f"{m.group(1)}-{m.group(2)}-{m.group(3)}"] = m.group(4)
        except Exception as e:
            print(f"PREFERRED_RELEASES.txt for {year} unavailable: {e}", flush=True)
        _PREF[year] = out
    return _PREF[year]


def candidates(day):
    y = int(day[:4])
    cands = []
    p = preferred(y).get(day)
    if p:
        cands.append((y, p))
    for yy in (y, y + 1, y - 1):          # Dec 31 sometimes sits in the next year's repo
        for k in KINDS:
            if (yy, k) not in cands:
                cands.append((yy, k))
    return cands


def parts_for(repo_year, kind, day):
    repo = f"adsblol/globe_history_{repo_year}"
    tag = f"v{day.replace('-', '.')}-planes-readsb-{kind}"
    parts = []
    for suf in SUFFIXES:
        url = f"https://github.com/{repo}/releases/download/{tag}/{tag}.tar.{suf}"
        size = head_size(url)
        if size is None:
            break
        parts.append((f"{tag}.tar.{suf}", url, size))
    return parts


def assets_for(day, nth=0):
    """The nth available replica of this day, in preference order -> (label, parts) or (None, [])."""
    seen = 0
    for yy, kind in candidates(day):
        parts = parts_for(yy, kind, day)
        if parts:
            if seen == nth:
                return f"{yy}/{kind}", parts
            seen += 1
    return None, []


def get_range(url, path, start, end):
    for k in range(6):
        try:
            req = urllib.request.Request(url, headers={**UA, "Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=120) as r, open(path, "r+b") as f:
                f.seek(start); pos = start
                while True:
                    b = r.read(4 << 20)
                    if not b:
                        break
                    f.write(b); pos += len(b)
            if pos == end + 1:
                return
        except Exception:
            pass
        time.sleep(3 * (k + 1))
    raise RuntimeError(f"range {start}-{end} failed for {url}")


def download_day(day, nth=0):
    kind, parts = assets_for(day, nth)
    if not parts:
        return None, None
    d = os.path.join(RAW, day); os.makedirs(d, exist_ok=True)
    paths = []
    for name, url, size in parts:
        p = os.path.join(d, name)
        with open(p, "wb") as f:
            f.truncate(size)
        chunk = -(-size // STREAMS)
        rngs = [(s, min(s + chunk, size) - 1) for s in range(0, size, chunk)]
        with ThreadPoolExecutor(STREAMS) as ex:
            list(ex.map(lambda r: get_range(url, p, *r), rngs))
        paths.append(p)
    return kind, paths


# ---------------------------------------------------------------- parse
class Chain(io.RawIOBase):
    def __init__(self, paths):
        self.paths = list(paths); self.f = None
    def readable(self): return True
    def readinto(self, b):
        while True:
            if self.f is None:
                if not self.paths: return 0
                self.f = open(self.paths.pop(0), "rb")
            n = self.f.readinto(b)
            if n: return n
            self.f.close(); self.f = None


def decode(blob):
    try:
        if blob[:2] == b"\x1f\x8b":
            blob = gzip.decompress(blob)
        d = json.loads(blob)
    except Exception:
        return "FAIL"
    tr = d.get("trace")
    if not tr:
        return None
    n = len(tr)
    lat = np.fromiter((p[1] for p in tr), float, n)
    lon = np.fromiter((p[2] for p in tr), float, n)
    inbox = (np.abs(lat[:, None] - LAT0[None, :]) <= DLAT) & (np.abs(lon[:, None] - LON0[None, :]) <= DLON)
    anyb = inbox.any(1)
    if not anyb.any():
        return None
    ap = inbox.argmax(1)
    base = float(d.get("timestamp", 0.0))
    hexid = str(d.get("icao", "")); reg = d.get("r"); typ = d.get("t")
    rows = []; callsign = None
    for i, p in enumerate(tr):
        det = p[8] if len(p) > 8 else None
        if isinstance(det, dict) and det.get("flight"):
            callsign = det["flight"].strip()
        if not anyb[i]:
            continue
        alt = p[3]
        ground = (alt == "ground")
        altv = -1.0 if ground else (float(alt) if alt is not None else np.nan)
        if (not ground) and (altv == altv) and altv > MAXALT:
            continue
        gs = p[4]; trk = p[5]
        rows.append((hexid, reg, typ, callsign, base + float(p[0]), lat[i], lon[i], altv,
                     np.nan if gs is None else float(gs), np.nan if trk is None else float(trk),
                     int(p[6]) if len(p) > 6 and p[6] is not None else 0,
                     (p[9] if len(p) > 9 and isinstance(p[9], str) else None), int(ap[i])))
    return rows or None


def run_batch(buf):
    out = []; nfail = 0
    for blob in buf:
        r = decode(blob)
        if isinstance(r, str):
            nfail += 1
        elif r:
            out.extend(r)
    return out, len(buf), nfail


STAT = {"trunc": False, "readfail": 0}


def batches(paths, size=400):
    stream = io.BufferedReader(Chain(paths), buffer_size=8 << 20)
    buf = []
    try:
        with tarfile.open(fileobj=stream, mode="r|") as tar:
            for m in tar:
                if not (m.isfile() and "trace_full_" in m.name):
                    continue
                try:
                    buf.append(tar.extractfile(m).read())
                except Exception:
                    STAT["readfail"] += 1
                    continue
                if len(buf) >= size:
                    yield buf; buf = []
    except Exception as e:      # truncated or corrupt archive: keep what was read, flag it for a retry on another replica
        STAT["trunc"] = True
        print("  tar stream ended early:", repr(e)[:120], flush=True)
    if buf:
        yield buf


COLS = ["hex", "reg", "type", "callsign", "ts", "lat", "lon", "alt", "gs", "track", "flags", "src", "ap"]


def parse_day(paths, pool):
    """-> (DataFrame, stats).  Does not write; main() keeps the most complete replica."""
    allrows = []; nfiles = 0; nfail = 0
    STAT["trunc"] = False; STAT["readfail"] = 0
    for rows, nf, nb in pool.imap_unordered(run_batch, batches(paths), chunksize=1):
        allrows.extend(rows); nfiles += nf; nfail += nb
    st = dict(files=nfiles, fail=nfail + STAT["readfail"], trunc=STAT["trunc"])
    df = pd.DataFrame(allrows, columns=COLS)
    df["airport"] = pd.Categorical(np.array(APTS)[df.ap.values.astype(int)] if len(df) else [], categories=APTS)
    df = df.drop(columns="ap")
    for c in ["lat", "lon", "alt", "gs", "track"]:
        df[c] = df[c].astype("float32")
    df["flags"] = df["flags"].astype("int16")
    for c in ["hex", "reg", "type", "callsign", "src"]:
        df[c] = df[c].astype("category")
    df = df.sort_values(["hex", "ts"]).reset_index(drop=True)
    return df, st


def write_day(df, out):
    df.to_parquet(out + ".tmp", compression="zstd", index=False)
    os.replace(out + ".tmp", out)


def bad_day(st):
    return st["trunc"] or st["fail"] > 0.005 * max(1, st["files"])


# ---------------------------------------------------------------- main
def main():
    t0 = time.time()
    # only date-like arguments count (Jupyter passes its own -f ... arguments)
    days = [a for a in sys.argv[1:] if len(a) == 10 and a[4] == "-" and a[7] == "-"] or days_for(SET)
    os.makedirs(OUT, exist_ok=True); os.makedirs(RAW, exist_ok=True)
    print(f"set {SET}: {len(days)} days | CPUs {os.cpu_count()} | out {OUT} | raw {RAW} "
          f"| free raw {shutil.disk_usage(RAW).free/1e9:.1f} GB | free out {shutil.disk_usage(OUT).free/1e9:.1f} GB", flush=True)
    todo = [d for d in days if not os.path.exists(os.path.join(OUT, f"adsb_{d}.parquet"))]
    log = []
    nxt = {}

    def fetch(day):
        try:
            nxt[day] = download_day(day)
        except Exception as e:
            nxt[day] = ("error", str(e))

    th = None
    if todo:
        th = threading.Thread(target=fetch, args=(todo[0],)); th.start()
    with Pool(os.cpu_count()) as pool:
        for i, day in enumerate(todo):
            td = time.time()
            th.join()
            kind, paths = nxt.pop(day)
            t_dl = time.time() - td
            # start next download while parsing this one
            if i + 1 < len(todo) and time.time() - t0 < BUDGET_H * 3600:
                th = threading.Thread(target=fetch, args=(todo[i + 1],)); th.start()
            if kind == "error" or not paths:
                print(f"{day}: SKIPPED ({paths if kind == 'error' else 'no release'})", flush=True)
                log.append(dict(day=day, status="missing" if not paths else "error"))
                continue
            raw_gb = sum(os.path.getsize(p) for p in paths) / 1e9
            tp = time.time()
            out = os.path.join(OUT, f"adsb_{day}.parquet")
            df, st = parse_day(paths, pool)
            shutil.rmtree(os.path.dirname(paths[0]), ignore_errors=True)
            tried = [(kind, len(df), st)]
            nth = 0
            while bad_day(st) and nth < 3:          # truncated or corrupt: try the next replica, keep the most complete
                nth += 1
                print(f"  {day}: replica {kind} looks incomplete ({st}); trying replica #{nth}", flush=True)
                k2, p2 = download_day(day, nth)
                if not p2:
                    break
                d2, s2 = parse_day(p2, pool)
                shutil.rmtree(os.path.dirname(p2[0]), ignore_errors=True)
                tried.append((k2, len(d2), s2))
                if len(d2) > len(df) or (bad_day(st) and not bad_day(s2)):
                    df, st, kind = d2, s2, k2
            write_day(df, out)
            mb = os.path.getsize(out) / 1e6
            used = sum(os.path.getsize(os.path.join(OUT, f)) for f in os.listdir(OUT) if f.endswith(".parquet")) / 1e9
            rec = dict(day=day, status="ok", release=kind, raw_gb=round(raw_gb, 2), out_mb=round(mb, 1),
                       points=len(df), aircraft=int(df.hex.nunique()), ground_pts=int((df.alt == -1).sum()),
                       files=st["files"], failed_files=st["fail"], truncated=st["trunc"], replicas_tried=len(tried),
                       wait_dl_s=round(t_dl), parse_s=round(time.time() - tp))
            log.append(rec)
            print(f"{day} [{kind}] raw {raw_gb:.2f} GB -> {mb:.1f} MB | {len(df):,} pts | files {st['files']:,} "
                  f"(unreadable {st['fail']}, truncated {st['trunc']}) | replicas tried {[(t[0], t[1]) for t in tried]} | "
                  f"waited {t_dl:.0f}s for download, parse {rec['parse_s']}s | output total {used:.2f} GB | "
                  f"elapsed {(time.time()-t0)/3600:.2f} h", flush=True)
            pd.DataFrame(log).to_csv(os.path.join(OUT, f"log_{SET}.csv"), index=False)
            if used > 18.5:
                print("STOP: output near Kaggle's 20 GB limit"); break
            if time.time() - t0 > BUDGET_H * 3600:
                print("STOP: time budget reached"); break
    if th is not None:
        th.join()
    shutil.rmtree(RAW, ignore_errors=True)
    done = sum(1 for r in log if r.get("status") == "ok")
    print(f"\nFINISHED {done}/{len(todo)} days in {(time.time()-t0)/3600:.2f} h", flush=True)
    print('Data: adsb.lol contributors, ODbL 1.0 (https://www.adsb.lol/docs/open-data/historical/)')


if __name__ == "__main__":
    main()
