"""Keep OPDI flight_events near the 10 challenge airports; parse the info JSON.
usage: python extract.py <raw_dir> <out_dir>   (processes every raw file without an output yet)
OPDI flight events: EUROCONTROL / OpenSky Network, open data with attribution (https://www.opdi.aero)."""
import os, sys, json, glob
import numpy as np, pandas as pd, pyarrow.parquet as pq
ARP = {"EDDF": (50.0333, 8.5706), "EDDM": (48.3538, 11.7861), "EGLL": (51.4700, -0.4543), "EHAM": (52.3086, 4.7639),
       "LEBL": (41.2971, 2.0785), "LEMD": (40.4719, -3.5626), "LFPG": (49.0097, 2.5479), "LIRF": (41.8003, 12.2389),
       "LTFM": (41.2753, 28.7519), "LSZH": (47.4647, 8.5492)}
DLAT, DLON = 0.07, 0.11
SKIP = {"level-start", "level-end", "top-of-climb", "top-of-descent"}
raw, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
for f in sorted(glob.glob(os.path.join(raw, "flight_events_*.parquet"))):
    dst = os.path.join(out, os.path.basename(f))
    if os.path.exists(dst):
        continue
    pf = pq.ParquetFile(f); keep = []
    for i in range(pf.num_row_groups):
        T = pf.read_row_group(i, columns=["flight_id", "type", "event_time", "longitude", "latitude", "altitude", "info"]).to_pandas()
        lat = T.latitude.to_numpy(); lon = T.longitude.to_numpy(); apt = np.full(len(T), "", object)
        for a, (la, lo) in ARP.items():
            m = (np.abs(lat - la) < DLAT) & (np.abs(lon - lo) < DLON)
            apt[m] = a
        T["apt"] = apt
        T = T[(T.apt != "") & ~T.type.isin(SKIP)]
        keep.append(T)
    D = pd.concat(keep, ignore_index=True)
    info = [json.loads(s) if s else {} for s in D["info"].to_numpy()]
    D["osm_aeroway"] = [d.get("osm_aeroway") for d in info]
    D["osm_ref"] = [str(d.get("osm_ref")) if d.get("osm_ref") is not None else None for d in info]
    D["osm_airport"] = [d.get("osm_airport") for d in info]
    D["icao24"] = [d.get("osn_icao24") for d in info]
    D["callsign"] = [(d.get("osn_flight_id") or "").strip() or None for d in info]
    D["t_use"] = [d.get("opdi_time_in_use_s") for d in info]
    D["t"] = pd.to_datetime(D.event_time)
    D = D.drop(columns=["info", "event_time"])
    D.to_parquet(dst, index=False)
    print(os.path.basename(f), len(D), "rows kept", flush=True)
