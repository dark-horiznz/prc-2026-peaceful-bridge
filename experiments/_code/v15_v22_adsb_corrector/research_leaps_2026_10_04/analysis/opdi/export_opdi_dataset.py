"""Export per-departure OPDI ground-event evidence (no labels, no absolute timestamps) for a base-model retrain (v20).

usage: python export_opdi_dataset.py <match_all2025.parquet> <match_2026.parquet> <out_dir>
Columns: MVT_ID + op_* (float32).  Times are seconds before the departure's own takeoff record (MVT).
Source: OPDI flight events v0.0.2, EUROCONTROL / OpenSky Network (https://www.opdi.aero), open data with attribution.
Coverage gaps in the source: 2-12 Oct 2025 and 2-9 Jan 2026 (no events).  The dataset is written locally only;
creating a Kaggle dataset from it is a separate, explicit step.
"""
import json, sys
import numpy as np, pandas as pd

M = pd.concat([pd.read_parquet(sys.argv[1]), pd.read_parquet(sys.argv[2])], ignore_index=True)
M = M.sort_values("o_n_ev", na_position="first").drop_duplicates("MVT_ID", keep="last")   # one row per departure
O = pd.DataFrame({"MVT_ID": M.MVT_ID.astype("int64").to_numpy()})
O["op_linked"] = M.o_linked.fillna(0).astype("float32").to_numpy()
for c in ["o_taxi_first", "o_taxi_grd1", "o_taxi_twy1", "o_taxi_park", "o_taxi_rwy", "o_park_use", "o_grd1_park", "o_grd1_use",
          "o_n_twy", "o_n_rwy", "o_n_park", "o_ref_eq", "o_n_ev"]:
    O["op_" + c[2:]] = M[c].astype("float32").to_numpy()
assert O.MVT_ID.is_unique
O.to_parquet(sys.argv[3] + "/opdi_features.parquet", index=False, compression="zstd")
print(f"rows {len(O):,} | linked {O.op_linked.mean() * 100:.1f}% | taxiway evidence {O.op_taxi_twy1.notna().mean() * 100:.1f}%")
json.dump({"title": "PRC OPDI ground features", "id": "sorcererbi/prc-opdi-features", "licenses": [{"name": "other"}],
           "description": "Per-departure ground-event evidence for the PRC 2026 taxi-out challenge (team peaceful-bridge), derived from "
                          "OPDI flight events v0.0.2 (EUROCONTROL / OpenSky Network, https://www.opdi.aero, open data with attribution). No labels."},
          open(sys.argv[3] + "/dataset-metadata.json", "w"), indent=1)
