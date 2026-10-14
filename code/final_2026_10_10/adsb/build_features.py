"""ADS-B evidence for every departure on every extracted day (labelled 2025 and ranking 2026).

usage: [STANDS=stands.parquet] python build_features.py <adsb_dir> <out.parquet>
One row per departure (MVT_ID) with the columns documented in adsb_match.py, plus day and split.
"""
import glob, os, sys, time
from multiprocessing import Pool
import pandas as pd
import adsb_match as m

CACHE = os.environ["PRC_MOVEMENTS"]
COLS = ["MVT_ID", "FLIGHT", "CALLSIGN_f", "ADEP", "MVT_TIME_UTC", "STAND", "split"]
ADSB_DIR = sys.argv[1]
STANDS_PATH = os.environ.get("STANDS")
DEP = None
STANDS = None


def init():
    global DEP, STANDS
    if STANDS_PATH:
        t = pd.read_parquet(STANDS_PATH)
        STANDS = t[(t.n >= 3) & (t.spread_m <= 30)]
    A = pd.read_parquet(CACHE, columns=COLS + ["PHASE"])
    DEP = A[A.PHASE == "DEP"].drop(columns="PHASE")
    DEP = DEP.assign(day=DEP.MVT_TIME_UTC.dt.strftime("%Y-%m-%d"))


def one(day):
    d = DEP[DEP.day == day]
    if d.empty:
        return None
    F = m.day_features(day, d, ADSB_DIR, STANDS)
    if F is None:
        return None
    return F.assign(day=day, split=d.split.values)


if __name__ == "__main__":
    out = sys.argv[2]
    days = sorted(os.path.basename(f)[5:15] for f in glob.glob(os.path.join(ADSB_DIR, "adsb_*.parquet")))
    if os.environ.get("MONTHS", "0107") == "0107":
        days = [d for d in days if d[5:7] in ("01", "07")]
    t0 = time.time()
    with Pool(int(os.environ.get("NPROC", "8")), initializer=init) as pool:
        parts = [p for p in pool.imap_unordered(one, days) if p is not None]
    X = pd.concat(parts, ignore_index=True)
    X.to_parquet(out)
    mt = X.t_takeoff.notna()
    print(f"{len(days)} days, {len(X):,} departures, matched {mt.mean() * 100:.1f}% in {time.time() - t0:.0f}s -> {out}")
    print(X.groupby("split").apply(lambda g: pd.Series(dict(n=len(g), matched=g.t_takeoff.notna().mean(),
          inbound=(g.stand_src == "inbound").mean()))).round(3).to_string())
