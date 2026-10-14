"""Match PRC departures to adsb.lol tracks and derive off-block evidence.  Own implementation.

Input : per-day extracts from kaggle_adsb_job.py (adsb_YYYY-MM-DD.parquet; alt = -1 means on ground)
        departures from the PRC feature cache (DEP rows of one day).
Output: one row per departure with ADS-B evidence (NaN where nothing usable):

  match_cs        True if the ADS-B callsign equals FLIGHT or the NM callsign, False if matched on time only
  dt_takeoff      ADS-B takeoff - MVT_TIME_UTC (s)  (match quality)
  hex, reg, actype
  t_first         first ground sample of the departure ground session (unix s)
  gs_first        ground speed at t_first (kt)
  stand_src       'inbound'  : parked episode preceded by this aircraft's landing at this airport
                  'static'   : parked episode found, no landing seen before it
                  'none'     : no rest >= PARK_MIN before takeoff (only a bound: off-block <= t_first)
  rest_dur        length of the parked episode (s); < PARK_LONG means it may be a queue/de-icing hold
  t_at_stand      last sample within R_STAND of the parked position before it left (unix s)
  t_left          next sample after that (moving or beyond R_STAND); off-block lies in (t_at_stand, t_left]
  prev_landing    same aircraft's previous landing at this airport (unix s)
  prev_inblock    when it came to rest after that landing (unix s)
  n_pts, max_gap  ground samples in the departure session, largest gap between them (s)

Derived taxi estimates (seconds, relative to MVT): taxi_left = MVT - t_left, taxi_at_stand = MVT - t_at_stand,
taxi_first = MVT - t_first, turn_min = MVT - prev_inblock (upper bound on taxi when the aircraft had to turn).
Lags per airport are calibrated later on labelled 2025 days.
"""
import numpy as np
import pandas as pd

R_STAND = 30.0       # m: leaving the parked position
STOP_KT = 1.5        # kt: stationary
PARK_MIN = 300.0     # s: a rest at least this long counts (silence included)
PARK_LONG = 1200.0   # s: rests this long are preferred as the stand (shorter ones can be runway/de-icing holds)
TO_GAP = 120.0       # s: max gap ground -> airborne for a takeoff
LD_GAP = 300.0       # s: max gap airborne -> ground for a landing
MATCH_WIN = 180.0    # s: |ADS-B takeoff - MVT| for a match

M_LAT = 111_320.0


def _dist(lat1, lon1, lat2, lon2):
    return np.hypot((lat1 - lat2) * M_LAT, (lon1 - lon2) * M_LAT * np.cos(np.radians(lat2)))


def norm_cs(s):
    return s.astype(object).fillna("").astype(str).str.upper().str.replace(r"[^A-Z0-9]", "", regex=True)


def load_points(day_files):
    pts = pd.concat([pd.read_parquet(f) for f in day_files], ignore_index=True)
    for c in ["hex", "reg", "type", "callsign", "airport"]:
        pts[c] = pts[c].astype(str)
    pts = pts.drop_duplicates(["hex", "ts"]).sort_values(["hex", "airport", "ts"]).reset_index(drop=True)
    gs = pts.gs.to_numpy(float)
    pts["surf"] = (pts.alt.to_numpy() == -1) | (np.nan_to_num(gs, nan=99.0) < 40)
    return pts


def _sessions(g):
    """Takeoffs in one (hex, airport) track, with the departure ground session and the inbound before it."""
    ts = g.ts.to_numpy(); surf = g.surf.to_numpy(); gs = np.nan_to_num(g.gs.to_numpy(float), nan=np.nan)
    lat = g.lat.to_numpy(float); lon = g.lon.to_numpy(float); cs = g.callsign.to_numpy()
    n = len(ts)
    out = []
    # landings: airborne -> surface within LD_GAP
    land = [i for i in range(1, n) if surf[i] and not surf[i - 1] and ts[i] - ts[i - 1] <= LD_GAP]
    i = 0
    while i < n:
        if not surf[i]:
            i += 1; continue
        j = i
        while j + 1 < n and surf[j + 1]:
            j += 1
        # surface block i..j (may contain long silent gaps = parked with transponder off)
        takeoff = (j + 1 < n and ts[j + 1] - ts[j] <= TO_GAP) or (gs[j] >= 40 if gs[j] == gs[j] else False)
        if takeoff:
            out.append(_departure(ts, gs, lat, lon, cs, i, j, land))
        i = j + 1
    return out


def _rests(ts, gs, lat, lon, i, j):
    """Rest episodes in samples i..j: consecutive samples within R_STAND of the episode's first sample and
    not moving (gs <= STOP_KT or unknown).  Silence inside an episode counts as rest.  Returns (start, end) indices."""
    eps = []; q = i
    while q <= j:
        if gs[q] == gs[q] and gs[q] > STOP_KT:
            q += 1; continue
        r = q
        while r + 1 <= j and not (gs[r + 1] == gs[r + 1] and gs[r + 1] > STOP_KT) \
                and _dist(lat[r + 1], lon[r + 1], lat[q], lon[q]) <= R_STAND:
            r += 1
        eps.append((q, r)); q = r + 1
    return eps


def _departure(ts, gs, lat, lon, cs, i, j, land):
    t_to = ts[j + 1] if j + 1 < len(ts) else ts[j]
    # rest length includes the silence after its last sample (parked with the transponder off, then seen moving)
    dur = lambda a, b: ts[min(b + 1, j)] - ts[a]
    eps = [(a, b) for a, b in _rests(ts, gs, lat, lon, i, j) if dur(a, b) >= PARK_MIN]
    # parked episode = last long rest before takeoff (>= PARK_LONG preferred; shorter ones may be queue holds)
    long_eps = [e for e in eps if dur(*e) >= PARK_LONG]
    ep = long_eps[-1] if long_eps else (eps[-1] if eps else None)
    t_at = t_left = rest_dur = stand_lat = stand_lon = np.nan
    prev_landing = prev_inblock = np.nan
    if ep is not None:
        a, b = ep
        t_at = ts[b]; t_left = ts[b + 1] if b + 1 <= j else np.nan
        rest_dur = dur(a, b); stand_lat, stand_lon = lat[a], lon[a]
        li = [k for k in land if i <= k <= a]
        if li:
            prev_landing = ts[li[-1]]; prev_inblock = ts[a]
        s0 = b
    else:
        s0 = i
    # first sample after the last silence >= PARK_MIN (transponder switched on before pushback/taxi)
    seg = ts[s0:j + 1]; gaps = np.diff(seg)
    big = np.flatnonzero(gaps >= PARK_MIN)
    f = s0 + (big[-1] + 1 if len(big) else 0)
    stand_src = "none" if ep is None else ("inbound" if prev_inblock == prev_inblock else "static")
    callsign = next((c for c in cs[s0:j + 2][::-1] if isinstance(c, str) and c not in ("", "None", "nan")), None)
    # where the aircraft was first seen, and the path still ahead of it (m), relative to the takeoff point
    path_left = float(np.sum(_dist(lat[f + 1:j + 1], lon[f + 1:j + 1], lat[f:j], lon[f:j]))) if j > f else 0.0
    first_to_takeoff = float(_dist(lat[f], lon[f], lat[j], lon[j]))
    return dict(_ts=ts[i:j + 1], _lat=lat[i:j + 1], _lon=lon[i:j + 1], _gs=gs[i:j + 1],
                t_takeoff=t_to, t_first=ts[f], gs_first=gs[f], stand_src=stand_src, rest_dur=rest_dur,
                first_lat=lat[f], first_lon=lon[f], path_left=path_left, first_to_takeoff=first_to_takeoff,
                stand_lat=stand_lat, stand_lon=stand_lon, t_at_stand=t_at, t_left=t_left,
                prev_landing=prev_landing, prev_inblock=prev_inblock, n_pts=j + 1 - s0,
                max_gap=float(gaps.max()) if len(gaps) else np.nan,
                cs=None if callsign is None else "".join(ch for ch in callsign.upper() if ch.isalnum()))


def takeoffs(pts):
    rows = []
    for (hexid, ap), g in pts.groupby(["hex", "airport"], sort=False):
        if not g.surf.any():
            continue
        for r in _sessions(g):
            r.update(hex=hexid, airport=ap, reg=g.reg.iat[0], actype=g.type.iat[0])
            rows.append(r)
    return pd.DataFrame(rows)


def match(dep, T):
    """Greedy 1:1 by (callsign match first, then |takeoff - MVT|) within MATCH_WIN."""
    dep = dep.copy()
    dep["mvt_ts"] = (dep.MVT_TIME_UTC - pd.Timestamp("1970-01-01")).dt.total_seconds()
    dep["cs1"] = norm_cs(dep.FLIGHT); dep["cs2"] = norm_cs(dep.CALLSIGN_f)
    pairs = []
    for ap, d in dep.groupby("ADEP", observed=True):
        t = T[T.airport == str(ap)]
        if t.empty:
            continue
        o = np.argsort(t.t_takeoff.values); tt = t.t_takeoff.values[o]; ti = t.index.values[o]; tcs = t.cs.values[o]
        for k, mv, c1, c2 in zip(d.index, d.mvt_ts.values, d.cs1.values, d.cs2.values):
            a, b = np.searchsorted(tt, [mv - MATCH_WIN, mv + MATCH_WIN])
            for q in range(a, b):
                csm = tcs[q] is not None and tcs[q] in (c1, c2)
                pairs.append((not csm, abs(tt[q] - mv), k, ti[q]))
    pairs.sort(key=lambda p: (p[0], p[1]))
    used_d, used_t, m = set(), set(), []
    for nocs, dt, k, ti in pairs:
        if k in used_d or ti in used_t:
            continue
        used_d.add(k); used_t.add(ti); m.append((k, ti, not nocs))
    if not m:
        return pd.DataFrame(index=dep.index)
    M = pd.DataFrame(m, columns=["dep_idx", "t_idx", "match_cs"]).set_index("dep_idx")
    F = M.join(T, on="t_idx").drop(columns=["t_idx", "airport", "cs"])
    out = dep[["MVT_ID", "mvt_ts"]].join(F, how="left")
    out["dt_takeoff"] = out.t_takeoff - out.mvt_ts
    for c in ["t_left", "t_at_stand", "t_first", "prev_inblock"]:
        out[{"t_left": "taxi_left", "t_at_stand": "taxi_at_stand", "t_first": "taxi_first",
             "prev_inblock": "turn_min"}[c]] = out.mvt_ts - out[c]
    return out


R_ST = 35.0          # m: "at its stand" (stand map spread is 2-6 m; antenna offset varies with type)


def stand_features(F, dep, stands):
    """Stand-aware evidence for matched departures whose STAND has a reliable location in `stands`
    (columns apt, STAND, st_lat, st_lon).  Uses the takeoff's surface-block arrays (_ts, _lat, _lon, _gs)."""
    key = dep.ADEP.astype(str) + "|" + dep.STAND.astype(str)
    st = stands.assign(key=stands.apt + "|" + stands.STAND).set_index("key")[["st_lat", "st_lon"]]
    F = F.join(key.rename("st_key")).join(st, on="st_key")
    cols = dict(st_known=[], st_dist_min=[], d_first_st=[], d_rest_st=[], t_at_st=[], t_left_st=[])
    for ts, la, lo, slat, slon, tf, rla, rlo in zip(F._ts, F._lat, F._lon, F.st_lat, F.st_lon, F.t_first,
                                                   F.stand_lat, F.stand_lon):
        ok = isinstance(ts, np.ndarray) and slat == slat
        if not ok:
            for k in cols:
                cols[k].append(np.nan if k != "st_known" else 0.0)
            continue
        d = _dist(la, lo, slat, slon)
        near = np.flatnonzero(d <= R_ST)
        fi = np.searchsorted(ts, tf) if tf == tf else 0
        cols["st_known"].append(1.0)
        cols["st_dist_min"].append(float(d.min()))
        cols["d_first_st"].append(float(d[min(fi, len(d) - 1)]))
        cols["d_rest_st"].append(float(_dist(rla, rlo, slat, slon)) if rla == rla else np.nan)
        if len(near):
            k = near[-1]
            cols["t_at_st"].append(ts[k]); cols["t_left_st"].append(ts[k + 1] if k + 1 < len(ts) else np.nan)
        else:
            cols["t_at_st"].append(np.nan); cols["t_left_st"].append(np.nan)
    for k, v in cols.items():
        F[k] = v
    F["taxi_at_st"] = F.mvt_ts - F.t_at_st
    F["taxi_left_st"] = F.mvt_ts - F.t_left_st
    F["unc_st"] = F.t_left_st - F.t_at_st
    return F.drop(columns=["st_key", "st_lat", "st_lon"])


PARTIAL_MAX_GAP = 3 * 3600.0   # s: last ground sample at most this long before takeoff


def partial(F, dep, pts):
    """Departures without a detected takeoff: identify the aircraft by callsign (climb-out pass or ground
    samples), then read its last surface block before MVT with the same rest-episode logic.  Fills the same
    evidence columns, marks partial = 1 and gap_end = MVT - last ground sample (s)."""
    import adsb_air as aa
    F = F.copy()
    F["partial"] = 0.0
    F["gap_end"] = np.where(F.t_takeoff.notna(), F.t_takeoff - F.mvt_ts, np.nan)
    un = F.t_takeoff.isna()
    if not un.any():
        return F
    P = aa.passes(pts)
    D = P[P.kind == "dep"]
    # indexed lookups: departure passes and surface samples by (airport, normalised callsign)
    dep_by = {k: (g.t0.to_numpy(), g.hex.to_numpy()) for k, g in D.groupby(["airport", "cs"])}
    surf = pts[pts.surf]
    scs = surf.callsign.astype(str).str.upper().str.replace(r"[^A-Z0-9]", "", regex=True)
    surf_by = {k: (g.ts.to_numpy(), g.hex.to_numpy()) for k, g in surf.assign(csn=scs).groupby(["airport", "csn"])}
    groups = {k: g for k, g in pts.groupby(["hex", "airport"], sort=False)}
    d = dep.loc[F.index[un]]
    cs1 = norm_cs(d.FLIGHT); cs2 = norm_cs(d.CALLSIGN_f)
    mvt = F.loc[un, "mvt_ts"]
    out = {}
    for idx, ap, c1, c2, mv in zip(d.index, d.ADEP.astype(str), cs1, cs2, mvt):
        hx = None
        for cc in (c1, c2):
            t0h = dep_by.get((ap, cc))
            if t0h is not None:
                ok = np.flatnonzero((t0h[0] - mv >= -120) & (t0h[0] - mv <= 600))
                if len(ok):
                    hx = t0h[1][ok[0]]; break
        if hx is None:
            hs = []
            for cc in (c1, c2):
                tsh = surf_by.get((ap, cc))
                if tsh is not None:
                    ok = (tsh[0] >= mv - PARTIAL_MAX_GAP) & (tsh[0] <= mv + 120)
                    hs.extend(tsh[1][ok].tolist())
            if hs:
                hx = pd.Series(hs).value_counts().index[0]
        if hx is None or (hx, ap) not in groups:
            continue
        tr = groups[(hx, ap)]
        ts = tr.ts.to_numpy(); sf = tr.surf.to_numpy(); gs = tr.gs.to_numpy(float)
        la = tr.lat.to_numpy(float); lo = tr.lon.to_numpy(float); cs = tr.callsign.to_numpy()
        js = np.flatnonzero(sf & (ts <= mv + 120) & (ts >= mv - PARTIAL_MAX_GAP))
        if not len(js):
            continue
        j = js[-1]; i = j
        while i - 1 >= 0 and sf[i - 1]:
            i -= 1
        land = [k for k in range(max(i, 1), j + 1) if sf[k] and not sf[k - 1] and ts[k] - ts[k - 1] <= LD_GAP]
        r = _departure(ts, gs, la, lo, cs, i, j, land)
        r.update(hex=hx, reg=tr.reg.iat[0], actype=tr.type.iat[0], t_takeoff=np.nan, match_cs=True,
                 partial=1.0, gap_end=mv - ts[j])
        out[idx] = r
    if out:
        Pf = pd.DataFrame.from_dict(out, orient="index").drop(columns=["cs"], errors="ignore")
        Pf = F.loc[Pf.index, ["MVT_ID", "mvt_ts"]].join(Pf)
        Pf["dt_takeoff"] = np.nan
        for col, t in {"taxi_left": "t_left", "taxi_at_stand": "t_at_stand", "taxi_first": "t_first",
                       "turn_min": "prev_inblock"}.items():
            Pf[col] = Pf.mvt_ts - Pf[t].astype(float)
        F = pd.concat([F.drop(index=Pf.index), Pf], axis=0, sort=False).loc[F.index]
    return F


def day_features(day, dep_day, adsb_dir, stands=None):
    """All departures of `day` (rows of the feature cache) -> ADS-B evidence frame indexed like dep_day."""
    import os
    d0 = pd.Timestamp(day)
    files = [os.path.join(adsb_dir, f"adsb_{x:%Y-%m-%d}.parquet") for x in (d0 - pd.Timedelta("1D"), d0, d0 + pd.Timedelta("1D"))]
    files = [f for f in files if os.path.exists(f)]
    if not files:
        return None
    pts = load_points(files)
    lo = d0.timestamp() - 86400; hi = d0.timestamp() + 86400 + 7200
    pts = pts[(pts.ts >= lo) & (pts.ts < hi)]
    T = takeoffs(pts)
    T = T[(T.t_takeoff >= d0.timestamp() - 3600) & (T.t_takeoff < d0.timestamp() + 86400 + 3600)].reset_index(drop=True)
    F = match(dep_day, T)
    F = partial(F, dep_day, pts)
    if stands is not None and "STAND" in dep_day.columns:
        F = stand_features(F, dep_day, stands)
    return F.drop(columns=[c for c in F.columns if c.startswith("_")])
