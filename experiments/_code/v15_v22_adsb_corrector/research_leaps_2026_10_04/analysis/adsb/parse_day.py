"""Stream one adsb.lol globe_history day (split tar parts) and keep points near the 10 PRC airports.

Own implementation for the PRC taxi-out research pilot.  Source: adsblol/globe_history_YYYY releases
(readsb trace_full files, ODbL 1.0, attribution "adsb.lol contributors").

usage: python parse_day.py <out.parquet> <part1> [<part2> ...]
"""
import sys, io, gzip, json, tarfile, time, os
import numpy as np
import pandas as pd
from multiprocessing import Pool

ARP = {
    "EDDF": (50.0333, 8.5706), "EDDM": (48.3538, 11.7861), "EGLL": (51.4700, -0.4543),
    "EHAM": (52.3086, 4.7639), "LEBL": (41.2971, 2.0785), "LEMD": (40.4719, -3.5626),
    "LFPG": (49.0097, 2.5479), "LIRF": (41.8003, 12.2389), "LTFM": (41.2753, 28.7519),
    "LSZH": (47.4647, 8.5492),
}
APTS = list(ARP)
LAT0 = np.array([ARP[a][0] for a in APTS]); LON0 = np.array([ARP[a][1] for a in APTS])
DLAT, DLON = 0.10, 0.15
MAXALT = 4000  # keep ground + low airborne points only


class Chain(io.RawIOBase):
    """Read several files back to back as one stream."""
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


def decode(item):
    name, blob = item
    try:
        if blob[:2] == b"\x1f\x8b":
            blob = gzip.decompress(blob)
        d = json.loads(blob)
    except Exception:
        return None
    tr = d.get("trace")
    if not tr:
        return None
    n = len(tr)
    lat = np.fromiter((p[1] for p in tr), float, n)
    lon = np.fromiter((p[2] for p in tr), float, n)
    # fast box test
    inbox = (np.abs(lat[:, None] - LAT0[None, :]) <= DLAT) & (np.abs(lon[:, None] - LON0[None, :]) <= DLON)
    anyb = inbox.any(1)
    if not anyb.any():
        return None
    ap = inbox.argmax(1)
    base = float(d.get("timestamp", 0.0))
    hexid = str(d.get("icao", ""))
    reg = d.get("r"); typ = d.get("t")
    rows = []
    callsign = None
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


def batches(paths, size=400):
    raw = Chain(paths)
    stream = io.BufferedReader(raw, buffer_size=8 << 20)
    buf = []
    n = 0
    with tarfile.open(fileobj=stream, mode="r|") as tar:
        for m in tar:
            if not (m.isfile() and "trace_full_" in m.name):
                continue
            try:
                blob = tar.extractfile(m).read()
            except Exception:
                continue
            buf.append((m.name, blob)); n += 1
            if len(buf) >= size:
                yield buf; buf = []
    if buf:
        yield buf


def run_batch(buf):
    out = []
    for it in buf:
        r = decode(it)
        if r:
            out.extend(r)
    return out


if __name__ == "__main__":
    out = sys.argv[1]; parts = sys.argv[2:]
    t0 = time.time()
    allrows = []; nb = 0
    with Pool(int(os.environ.get("NPROC", "8"))) as pool:
        for rows in pool.imap_unordered(run_batch, batches(parts), chunksize=1):
            allrows.extend(rows); nb += 1
            if nb % 50 == 0:
                print(f"{nb*400:,} traces, {len(allrows):,} pts, {time.time()-t0:.0f}s", flush=True)
    cols = ["hex", "reg", "type", "callsign", "ts", "lat", "lon", "alt", "gs", "track", "flags", "src", "ap"]
    df = pd.DataFrame(allrows, columns=cols)
    df["airport"] = np.array(APTS)[df.ap.values]
    df = df.drop(columns="ap").sort_values(["hex", "ts"]).reset_index(drop=True)
    df.to_parquet(out)
    print(f"done: {len(df):,} points, {df.hex.nunique():,} aircraft, {time.time()-t0:.0f}s -> {out}")
    print(df.groupby("airport").agg(n=("ts", "size"), aircraft=("hex", "nunique"), ground=("alt", lambda s: int((s == -1).sum()))))
