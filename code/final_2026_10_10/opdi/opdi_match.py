"""Link challenge departures to OPDI flight events (EUROCONTROL / OpenSky, open data) and derive ground-time features.

usage: python opdi_match.py <ev_dir> <features_425.parquet> <out.parquet>
A departure (airport A, callsign CS, takeoff T) is linked to the OPDI flight with the same callsign at A whose runway
event (entry-runway / exit-runway / take-off) is closest to T within +-300 s; failing that, the same ICAO24 (hex from
the adsb.lol match) under the same rule.  From that OPDI flight's events at A before T:
  o_t_park   last exit-parking_position before T (the stand exit)        -> o_taxi_park = T - o_t_park
  o_t_first  first event of the flight at A (first_seen or first ground event) -> o_taxi_first
  o_t_rwy    last entry-runway before T (line-up)                         -> o_rwy_wait = T - o_t_rwy
  o_deice    seconds spent at a de-icing pad (entry -> exit) before T, o_n_deice
  o_n_rwy    runway entries before T (crossings + line-up), o_n_twy taxiway segments
  o_ref_eq   OSM stand ref of the stand exit equals the challenge STAND
No labels are used.
"""
import os, sys, glob
import numpy as np, pandas as pd

ev_dir, feat_path, out_path = sys.argv[1:4]
CACHE = os.environ["PRC_MOVEMENTS"]

E = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(ev_dir + "/flight_events_*.parquet"))], ignore_index=True)
E = E.drop_duplicates(["flight_id", "type", "t", "apt"])
E["ts"] = (E.t - pd.Timestamp("1970-01-01")).dt.total_seconds()
E["cs"] = E.callsign.astype("string").str.upper().str.strip()
# callsign / icao24 per OPDI flight (ground events carry them; level/xing events do not)
fl = E.dropna(subset=["cs"]).groupby("flight_id").agg(cs=("cs", "first"), icao24=("icao24", "first"))
E = E.drop(columns=["cs", "icao24"]).merge(fl, left_on="flight_id", right_index=True, how="left")
rwy = E[E.type.isin(["entry-runway", "exit-runway", "take-off"])][["flight_id", "apt", "ts", "cs", "icao24"]]
print(f"OPDI events {len(E):,}; runway events {len(rwy):,}; flights with callsign {fl.shape[0]:,}", flush=True)

A = pd.read_parquet(CACHE, columns=["MVT_ID", "PHASE", "ADEP", "MVT_TIME_UTC", "CALLSIGN_f", "FLIGHT", "STAND", "split"])
A = A[A.PHASE == "DEP"].drop(columns="PHASE")
A["T"] = (A.MVT_TIME_UTC - pd.Timestamp("1970-01-01")).dt.total_seconds()
t0, t1 = E.ts.min() - 3600, E.ts.max() + 3600
A = A[(A["T"] >= t0) & (A["T"] <= t1)].copy()
A = A[A.MVT_TIME_UTC.dt.normalize().isin(set(E.t.dt.normalize()))].copy()   # only days with OPDI events
A["cs"] = A.CALLSIGN_f.astype("string").str.upper().str.strip()
X = pd.read_parquet(feat_path, columns=["MVT_ID", "hex"])
A = A.merge(X, on="MVT_ID", how="left")
A["apt"] = A.ADEP.astype(str)
print(f"departures in the OPDI window: {len(A):,}", flush=True)


def link(A, rwy, key_a, key_r):
    L = A.dropna(subset=[key_a])[["MVT_ID", "apt", "T", key_a]].rename(columns={key_a: "k"})
    R = rwy.dropna(subset=[key_r])[["flight_id", "apt", "ts", key_r]].rename(columns={key_r: "k"})
    M = L.merge(R, on=["apt", "k"], how="inner")
    M["dt"] = M.ts - M["T"]
    M = M[M.dt.abs() <= 300]
    M = M.loc[M.groupby("MVT_ID").dt.apply(lambda s: s.abs().idxmin())] if len(M) else M
    return M[["MVT_ID", "flight_id", "dt"]]


m1 = link(A, rwy, "cs", "cs"); m1["how"] = "cs"
rest = A[~A.MVT_ID.isin(m1.MVT_ID)]
m2 = link(rest, rwy, "hex", "icao24"); m2["how"] = "hex"
M = pd.concat([m1, m2], ignore_index=True)
# one OPDI flight -> one departure (keep the closest)
M = M.loc[M.groupby("flight_id").dt.apply(lambda s: s.abs().idxmin())]
print(f"linked: by callsign {len(m1):,}, by hex {len(m2):,}; unique after de-dup {len(M):,}", flush=True)

A = A.merge(M, on="MVT_ID", how="left")
G = E[E.flight_id.isin(M.flight_id)][["flight_id", "apt", "type", "ts", "osm_ref", "t_use", "altitude"]]
G = G.merge(A[["flight_id", "apt", "T", "STAND"]].dropna(subset=["flight_id"]), on=["flight_id", "apt"])
G = G[(G.ts <= G["T"] + 60) & (G.ts >= G["T"] - 4 * 3600)]

def agg(g):
    T = g["T"].iloc[0]
    g = g.sort_values("ts")
    gr = g[g.type != "last_seen"]
    park = gr[gr.type == "exit-parking_position"]
    park_long = park[park.t_use.fillna(0) >= 60]
    twy = gr[gr.type == "entry-taxiway"]
    rw = gr[(gr.type == "entry-runway") & (gr.ts <= T + 30)]
    di = gr[gr.type == "entry-deicing_pad"]; do = gr[gr.type == "exit-deicing_pad"]
    grd = gr[gr.type.isin(["entry-taxiway", "exit-taxiway", "entry-parking_position", "exit-parking_position", "entry-apron",
                           "exit-apron", "entry-runway", "exit-runway"])]
    first_grd = grd.iloc[0] if len(grd) else None
    out = dict(o_t_first=gr.ts.min() if len(gr) else np.nan, o_n_ev=len(gr),
               o_first_alt=gr.altitude.iloc[0] if len(gr) else np.nan,
               o_first_seen=float((g.type == "first_seen").any()),
               o_t_grd1=first_grd.ts if first_grd is not None else np.nan,
               o_grd1_type=first_grd.type if first_grd is not None else None,
               o_grd1_use=first_grd.t_use if first_grd is not None else np.nan,
               o_t_twy1=twy.ts.min() if len(twy) else np.nan,
               o_t_park=park_long.ts.iloc[0] if len(park_long) else np.nan,
               o_park_use=park_long.t_use.iloc[0] if len(park_long) else np.nan,
               o_park_ref=park_long.osm_ref.iloc[0] if len(park_long) else None,
               o_n_park=len(park),
               o_t_rwy=rw.ts.max() if len(rw) else np.nan, o_n_rwy=len(rw),
               o_n_twy=len(twy),
               o_n_deice=len(di),
               o_deice=(do.ts.max() - di.ts.min()) if len(di) and len(do) else (0.0 if not len(di) else np.nan))
    return pd.Series(out)

F = G.groupby("flight_id").apply(agg).reset_index()
A = A.merge(F, on="flight_id", how="left")
for c in ["first", "grd1", "twy1", "park", "rwy"]:
    A[f"o_taxi_{c}"] = A["T"] - A[f"o_t_{c}"]
A["o_ref_eq"] = (A.o_park_ref.astype("string").str.upper() == A.STAND.astype("string").str.upper()).astype(float).where(A.o_park_ref.notna())
A["o_grd1_park"] = A.o_grd1_type.isin(["entry-parking_position", "exit-parking_position"]).astype(float).where(A.o_grd1_type.notna())
A["o_linked"] = A.flight_id.notna().astype(np.int8)
keep = ["MVT_ID", "split", "apt", "how", "dt", "o_linked", "o_n_ev", "o_first_seen", "o_first_alt", "o_taxi_first", "o_taxi_grd1", "o_grd1_park", "o_grd1_use",
        "o_taxi_twy1", "o_taxi_park", "o_park_use", "o_ref_eq", "o_n_park", "o_taxi_rwy", "o_n_rwy", "o_n_twy", "o_n_deice", "o_deice"]
A[keep].to_parquet(out_path, index=False)
s = A.groupby(["split", "apt"]).agg(n=("MVT_ID", "size"), linked=("o_linked", "mean"), park=("o_taxi_park", lambda v: v.notna().mean()),
                                     twy=("o_taxi_twy1", lambda v: v.notna().mean()), first_med=("o_taxi_first", "median"),
                                     first_gnd=("o_first_alt", lambda v: (v < 1000).mean()),
                                     twy_med=("o_taxi_twy1", "median"), deice=("o_n_deice", lambda v: (v > 0).mean()))
print(s.round(3).to_string())
