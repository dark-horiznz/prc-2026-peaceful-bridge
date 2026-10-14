"""Export per-departure ADS-B evidence (no labels, no absolute timestamps) for the base notebook.

usage: python export_adsb_dataset.py <features_425.parquet> <out_dir>
Columns: MVT_ID + ab_* (float32).  Times are seconds relative to the departure's own takeoff record (MVT);
distances in metres.  Coverage-density columns (n_pts, max_gap) are left out on purpose: receiver coverage
differs between 2025 and 2026.  Source data: adsb.lol contributors, ODbL 1.0.
"""
import json, os, sys
import numpy as np
import pandas as pd
from corrector_cfg import ARP

X = pd.read_parquet(sys.argv[1])
A = pd.read_parquet(os.environ["PRC_MOVEMENTS"], columns=["MVT_ID", "ADEP"])
X = X.merge(A, on="MVT_ID", how="left")
a = X.ADEP.astype(str)
lat0 = a.map(lambda k: ARP.get(k, (np.nan, np.nan))[0]).astype(float); lon0 = a.map(lambda k: ARP.get(k, (np.nan, np.nan))[1]).astype(float)
ev = X.t_takeoff.notna() | (X.partial == 1)
O = pd.DataFrame({"MVT_ID": X.MVT_ID.astype("int64")})
O["ab_matched"] = X.t_takeoff.notna().astype("float32")
O["ab_partial"] = (X.partial == 1).astype("float32")
for c in ["taxi_left", "taxi_at_stand", "taxi_first", "turn_min", "taxi_left_st", "taxi_at_st", "rest_dur", "gs_first",
          "dt_takeoff", "path_left", "first_to_takeoff", "d_first_st", "d_rest_st", "st_dist_min", "st_known", "gap_end"]:
    O["ab_" + c] = X[c].astype("float32")
O["ab_unc"] = (X.t_left - X.t_at_stand).astype("float32")
O["ab_unc_st"] = (X.t_left_st - X.t_at_st).astype("float32")
O["ab_src"] = X.stand_src.map({"inbound": 2, "static": 1, "none": 0}).astype("float32")
O["ab_match_cs"] = X.match_cs.map({True: 1.0, False: 0.0}).astype("float32")
O["ab_first_dy"] = ((X.first_lat - lat0) * 111320).astype("float32")
O["ab_first_dx"] = ((X.first_lon - lon0) * 111320 * np.cos(np.radians(lat0))).astype("float32")
# rows without any ADS-B evidence: every ab_* column NaN except the two flags (0)
cols = [c for c in O.columns if c.startswith("ab_") and c not in ("ab_matched", "ab_partial")]
O.loc[~ev.to_numpy(), cols] = np.nan
assert O.MVT_ID.is_unique
O.to_parquet(sys.argv[2] + "/adsb_features.parquet", index=False, compression="zstd")
print(f"rows {len(O):,} | with evidence {ev.mean() * 100:.1f}% | columns {len(O.columns) - 1}")
print(O.describe().T[["count", "mean", "50%"]].round(1).to_string())
json.dump({"title": "PRC ADS-B features", "id": "sorcererbi/prc-adsb-features",
           "licenses": [{"name": "ODbL-1.0"}],
           "description": "Per-departure ADS-B evidence for the PRC 2026 taxi-out challenge (team peaceful-bridge), derived from adsb.lol globe_history (adsb.lol contributors, ODbL 1.0). No labels."},
          open(sys.argv[2] + "/dataset-metadata.json", "w"), indent=1)
