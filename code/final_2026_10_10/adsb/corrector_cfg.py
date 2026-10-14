"""Chosen v15 corrector configuration (shared by final_cv.py and build_v15.py)."""
import numpy as np
import pandas as pd
import corrector as c

ARP = {"EDDF": (50.0333, 8.5706), "EDDM": (48.3538, 11.7861), "EGLL": (51.4700, -0.4543), "EHAM": (52.3086, 4.7639),
       "LEBL": (41.2971, 2.0785), "LEMD": (40.4719, -3.5626), "LFPG": (49.0097, 2.5479), "LIRF": (41.8003, 12.2389),
       "LTFM": (41.2753, 28.7519), "LSZH": (47.4647, 8.5492)}
# no airport id and no coverage-density features (n_pts, max_gap): 2026 receiver coverage differs from 2025
FEATS = ["pred", "p", "d_n", "g_AOBT", "aobt_missing",
         "d_taxi_left", "d_taxi_at_stand", "d_taxi_first", "d_turn_min", "unc", "rest_dur", "src", "gs_first",
         "dt_takeoff", "match_cs",
         "first_dx", "first_dy", "path_left", "first_to_takeoff"]
# stand-aware evidence (needs features built with a stand map, see build_stand_table.py)
FEATS_ST = FEATS + ["d_taxi_left_st", "d_taxi_at_st", "unc_st", "d_first_st", "d_rest_st", "st_dist_min", "st_known"]
# + partial tracks (takeoff not seen; aircraft identified by callsign; see adsb_match.partial)
FEATS_STP = FEATS_ST + ["partial", "gap_end"]
PARAMS = dict(c.PARAMS, objective="regression"); PARAMS.pop("alpha")


def eligible(D):
    """Rows the corrector may change: ADS-B evidence (takeoff matched, or a partial track) and no hard override."""
    ev = D.t_takeoff.notna()
    if "partial" in D.columns:
        ev = ev | (D.partial == 1)
    return (ev & ~D.override).to_numpy()


def add_stand(D):
    if "taxi_left_st" in D.columns:
        D["d_taxi_left_st"] = D.taxi_left_st - D.pred
        D["d_taxi_at_st"] = D.taxi_at_st - D.pred
    return D


def first_xy(D):
    a = D.apt.astype(str)
    lat0 = a.map(lambda k: ARP[k][0]).astype(float); lon0 = a.map(lambda k: ARP[k][1]).astype(float)
    D["first_dy"] = (D.first_lat - lat0) * 111320
    D["first_dx"] = (D.first_lon - lon0) * 111320 * np.cos(np.radians(lat0))
    return D


def prep_validation(feat_path, oof_path=None, kumo_w=0.3):
    """Validation frame on the base model's Jan+Jul OOF (default: the v12 model behind v13-v17), Kumo blended in
    the normal branch with weight kumo_w, assembled with the same rules as the submissions."""
    V = pd.read_parquet(oof_path or (c.R + "kaggle_v11/validation_oof.parquet"))
    K = pd.read_parquet(c.R + "kumo_blend/kumo_holdout.parquet").set_index("MVT_ID").loc[V.MVT_ID]
    V["n"] = (1 - kumo_w) * V.n.to_numpy() + kumo_w * K.n_kumo.to_numpy()
    V["pred"], V["override"] = c.assemble(V, V.n.to_numpy())
    X = pd.read_parquet(feat_path); X = X[X.split == "train"].drop(columns=["split"])
    D = add_stand(first_xy(c.add_features(V.merge(X, on="MVT_ID", how="left")))); D["r"] = D.y - D.pred
    elig = eligible(D)
    return D, D[elig].reset_index(drop=True), elig
