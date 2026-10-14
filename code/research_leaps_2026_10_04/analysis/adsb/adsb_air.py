"""Airborne-only inbound link (works where ground coverage is poor).  Own implementation.

Per (aircraft, airport): split low airborne points into passes (gap > PASS_GAP).  A pass that climbs is a
departure (its first point is just after takeoff); a pass that descends is an arrival (its last point is just
before touchdown).  Each PRC departure is matched to a departure pass by callsign (and time), which identifies
the aircraft; the aircraft's previous arrival pass at the same airport gives an approximate landing time.

Output per departure (NaN where not linked):
  air_dt        first point of the departure pass - MVT (s)   (match quality)
  air_land      previous landing of that aircraft at this airport (unix s, last point of its arrival pass)
  air_since     MVT - air_land (s): time available for taxi-in + turnaround + taxi-out
"""
import numpy as np
import pandas as pd

PASS_GAP = 600.0
CLIMB = 300.0        # ft change across a pass to call it climbing / descending
WIN_LO, WIN_HI = -120.0, 600.0   # departure pass first point relative to MVT
MAX_SINCE = 12 * 3600.0


def passes(pts):
    air = pts[~pts.surf & pts.alt.notna() & (pts.alt > 0)]
    rows = []
    for (hexid, ap), g in air.groupby(["hex", "airport"], sort=False):
        ts = g.ts.to_numpy(); alt = g.alt.to_numpy(float); cs = g.callsign.to_numpy()
        cut = np.flatnonzero(np.diff(ts) > PASS_GAP) + 1
        for a, b in zip(np.r_[0, cut], np.r_[cut, len(ts)]):
            if b - a < 2:
                continue
            d = alt[b - 1] - alt[a]
            kind = "dep" if d >= CLIMB else "arr" if d <= -CLIMB else None
            if kind is None:
                continue
            c = next((x for x in cs[a:b] if isinstance(x, str) and x not in ("", "None", "nan")), None)
            rows.append((hexid, ap, kind, ts[a], ts[b - 1], alt[a], alt[b - 1],
                         None if c is None else "".join(ch for ch in c.upper() if ch.isalnum())))
    return pd.DataFrame(rows, columns=["hex", "airport", "kind", "t0", "t1", "alt0", "alt1", "cs"])


def link(dep, P):
    """dep: departures with MVT_ID, ADEP, mvt_ts, cs1, cs2 (normalised callsigns)."""
    D = P[P.kind == "dep"]; A = P[P.kind == "arr"].sort_values("t1")
    out = {}
    for ap, d in dep.groupby("ADEP", observed=True):
        dd = D[D.airport == str(ap)]
        if dd.empty:
            continue
        by_cs = {k: g for k, g in dd.groupby("cs")}
        arr_ap = A[A.airport == str(ap)]
        arr_by_hex = {k: g.t1.to_numpy() for k, g in arr_ap.groupby("hex")}
        for idx, mv, c1, c2 in zip(d.index, d.mvt_ts.values, d.cs1.values, d.cs2.values):
            best = None
            for c in (c1, c2):
                g = by_cs.get(c)
                if g is None:
                    continue
                dt = g.t0.to_numpy() - mv
                ok = (dt >= WIN_LO) & (dt <= WIN_HI)
                if ok.any():
                    k = np.argmin(np.where(ok, np.abs(dt), np.inf))
                    best = (g.hex.iat[k], dt[k]); break
            if best is None:
                continue
            hexid, dt = best
            land = np.nan
            t1s = arr_by_hex.get(hexid)
            if t1s is not None:
                prev = t1s[(t1s < mv - 600) & (t1s > mv - MAX_SINCE)]
                if len(prev):
                    land = prev[-1]
            out[idx] = (dt, land, mv - land if land == land else np.nan)
    return pd.DataFrame.from_dict(out, orient="index", columns=["air_dt", "air_land", "air_since"])
