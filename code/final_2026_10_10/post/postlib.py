"""Post-processing of a base system (copy detector p + normal-taxi model n) into final taxi-out predictions.

One implementation of the production chain that produced v24-v28 (research_jump_2026_10_05/post_v23.py, stage3.py,
Kumo / AutoGluon / rule post-steps), rewritten so the same code serves any ranking file (Jan + Feb + Jun + Jul 2026).
Every model used here is fitted on 2025 out-of-fold rows only; ranking rows are only scored.

Chain (rank rows):
  0  p = detector, n = normal branch: (1 - RW) * direct + RW * (AOBT gap + residual) when 0 < AOBT gap <= 3600, RW = 0.4
  1  Rome (LIRF, no override): p <- sigmoid(0.5 * (logit p + stage-2) + 0.5 * logit p_head)
  2  assemble: p * schedule gap + (1 - p) * n; Rome no-NM gap > 14,000 s -> gap; landed-before-takeoff rule
  3  schedule-copy term removed where the LOBT window makes a copy impossible
  4  ADS-B / OPDI residual corrector (LightGBM, rows with evidence, not LFPG / LTFM)
  5  LOBT window projection (|BLOCK - LOBT| <= 3606 s holds for every 2025 departure with an NM LOBT)
  6  stage 3: context residual model (runway order / queue, same-stand arrivals) at LTFM, EGLL, LFPG
  7  Kumo in-context normal-taxi head:  + 0.4 * (1 - p) * (k - n), k = Kumo direct (0.7 direct + 0.3 residual head where gated)
  8  AutoGluon LightGBM-XT normal-taxi head: + 0.15 * (1 - p) * (n_ag - n)
     final file (run_post.py --head-gate 3000, Rome only): at LIRF, where n or the prediction before steps 7-8 exceeds
     3000 s, the two heads may raise the prediction but not lower it. Rome's long predictions come from the schedule-copy
     term (labels = schedule gap), which the normal-taxi heads should not pull down. 2025, heads held out: Feb 226.30 ->
     225.69, Jun 291.10 -> 290.28, Jul 263.03 -> 262.13, Jan 322.81 -> 322.81. The same guard at every airport (v31) was
     driven by two Istanbul snow days in February 2025 and made the public January / July score worse (234.51 -> 234.72).
Final rules (Rome hedge, Rome tail patch, LIRF arrival rule, level calibration) are in final_rules.py.
"""
import os
import numpy as np, pandas as pd, lightgbm as lgb

W = 3606.0
RW = 0.4
EXC_CORR = {"LFPG", "LTFM"}
OPDI_ONLY_EXC = {"LIRF"}
S3_APTS = {"LTFM", "EGLL", "LFPG"}
KUMO_W, KUMO_RESID_MIX, AG_W = float(os.environ.get("KUMO_W", "0.4")), 0.3, 0.15   # KUMO_W: B15 "strong" run uses 0.6
CLIP = 1800.0
APTS10 = ["EDDF", "EDDM", "EGLL", "EHAM", "LEBL", "LEMD", "LFPG", "LIRF", "LSZH", "LTFM"]
lg = lambda p: np.log(np.clip(p, 1e-5, 1 - 1e-5) / (1 - np.clip(p, 1e-5, 1 - 1e-5)))
sig = lambda z: 1 / (1 + np.exp(-z))

# corrector (research_leaps_2026_10_04/analysis/adsb/corrector_cfg.py FEATS_STP + post_v23 OPDI block; v17_lib.BIG params)
FEATS = ["pred", "p", "d_n", "g_AOBT", "aobt_missing", "d_taxi_left", "d_taxi_at_stand", "d_taxi_first", "d_turn_min", "unc",
         "rest_dur", "src", "gs_first", "dt_takeoff", "match_cs", "first_dx", "first_dy", "path_left", "first_to_takeoff",
         "d_taxi_left_st", "d_taxi_at_st", "unc_st", "d_first_st", "d_rest_st", "st_dist_min", "st_known", "partial", "gap_end"]
OF = ["o_linked", "d_o_first", "d_o_grd1", "d_o_twy1", "d_o_park", "d_o_rwy", "o_park_use", "o_grd1_park", "o_grd1_use",
      "o_n_twy", "o_n_rwy", "o_n_park", "o_ref_eq", "o_n_ev"]
FE = FEATS + OF
BIG = dict(n_estimators=1500, learning_rate=0.02, num_leaves=63, min_child_samples=200, subsample=0.8, subsample_freq=1,
           colsample_bytree=0.8, reg_lambda=5.0, objective="regression", verbose=-1)
S3P = dict(n_estimators=800, learning_rate=0.03, num_leaves=63, min_child_samples=300, subsample=0.8, subsample_freq=1,
           colsample_bytree=0.7, reg_lambda=10, verbose=-1, n_jobs=6)
RP = dict(objective="regression", learning_rate=0.05, num_leaves=7, min_data_in_leaf=80, feature_fraction=0.9, lambda_l2=10,
          verbose=-1, num_threads=8)
RF = ["lp", "g", "n", "gn", "nm", "gL", "hour", "ades_code"]
AB_RAW = {"taxi_left": "ab_taxi_left", "taxi_at_stand": "ab_taxi_at_stand", "taxi_first": "ab_taxi_first", "turn_min": "ab_turn_min",
          "unc": "ab_unc", "rest_dur": "ab_rest_dur", "src": "ab_src", "gs_first": "ab_gs_first", "dt_takeoff": "ab_dt_takeoff",
          "match_cs": "ab_match_cs", "first_dx": "ab_first_dx", "first_dy": "ab_first_dy", "path_left": "ab_path_left",
          "first_to_takeoff": "ab_first_to_takeoff", "taxi_left_st": "ab_taxi_left_st", "taxi_at_st": "ab_taxi_at_st",
          "unc_st": "ab_unc_st", "d_first_st": "ab_d_first_st", "d_rest_st": "ab_d_rest_st", "st_dist_min": "ab_st_dist_min",
          "st_known": "ab_st_known", "partial": "ab_partial", "gap_end": "ab_gap_end", "matched": "ab_matched"}
OP_RAW = {"o_linked": "op_linked", "o_taxi_first": "op_taxi_first", "o_taxi_grd1": "op_taxi_grd1", "o_taxi_twy1": "op_taxi_twy1",
          "o_taxi_park": "op_taxi_park", "o_taxi_rwy": "op_taxi_rwy", "o_park_use": "op_park_use", "o_grd1_park": "op_grd1_park",
          "o_grd1_use": "op_grd1_use", "o_n_twy": "op_n_twy", "o_n_rwy": "op_n_rwy", "o_n_park": "op_n_park",
          "o_ref_eq": "op_ref_eq", "o_n_ev": "op_n_ev"}


def normal_branch(direct, resid, g_aobt, aobt_missing, rw=RW):
    ga = np.asarray(g_aobt, float); fin = np.asarray(aobt_missing) == 0
    gate = fin & (ga > 0) & (ga <= 3600)
    return np.where(gate, (1 - rw) * np.asarray(direct, float) + rw * (ga + np.asarray(resid, float)), np.asarray(direct, float))


def assemble(F, normal):
    """research_leaps_2026_10_04/analysis/adsb/corrector.py assemble()"""
    prob = F.p.to_numpy(float); gs = F.g_SCHED.to_numpy(float); ga = F.g_AOBT.to_numpy(float)
    pred = prob * gs + (1 - prob) * normal
    rome = (F.apt.astype(str) == "LIRF").to_numpy() & (F.aobt_missing.to_numpy() == 1) & (gs > 14000)
    tl = (F.arv3_minus_T.to_numpy(float) < 0) & (ga > 3000)
    ev = prob * gs + (1 - prob) * normal
    pred[rome] = gs[rome]; pred[tl] = .75 * ga[tl] + .25 * ev[tl]
    return np.maximum(pred, 0), rome | tl


def add_window(F, M):
    """gL = T - LOBT, s_out = |SCHED - LOBT| > W, gA3 = T - AOBT_3 (movement table M: MVT_ID, MVT_TIME_UTC, LOBT_f, SCHED_TIME_UTC, AOBT_3_f)"""
    m = F[["MVT_ID"]].merge(M[["MVT_ID", "MVT_TIME_UTC", "LOBT_f", "SCHED_TIME_UTC", "AOBT_3_f"]], on="MVT_ID", how="left")
    F["gL"] = (m.MVT_TIME_UTC - m.LOBT_f).dt.total_seconds().to_numpy()
    F["s_out"] = ((m.SCHED_TIME_UTC - m.LOBT_f).dt.total_seconds().abs() > W).to_numpy()
    F["gA3"] = (m.MVT_TIME_UTC - m.AOBT_3_f).dt.total_seconds().to_numpy()
    return F


def nocopy(F):
    m = (F.s_out & ~F.override & (F.p > 0)).to_numpy()
    pred = F.pred.to_numpy().copy(); pred[m] = np.maximum(F.n.to_numpy()[m], 0)
    return pred, m


def clip2(pred, gL, gA):
    out = np.where(np.isnan(gL), pred, np.clip(pred, np.maximum(gL - W, 0), gL + W))
    deep = (np.nan_to_num(gL - W, nan=-1e18) - pred > W) & (gA - 51 >= gL - W) & (gA - 51 <= gL + W)
    out[deep] = gA[deep] - 51
    return out, deep


def attach_evidence(F, AB, OP):
    """ADS-B (ab_*) and OPDI (op_*) per-departure evidence -> the raw names the corrector was written for."""
    a = F[["MVT_ID"]].merge(AB, on="MVT_ID", how="left"); o = F[["MVT_ID"]].merge(OP, on="MVT_ID", how="left")
    for k, c in AB_RAW.items():
        F[k] = a[c].to_numpy(float)
    for k, c in OP_RAW.items():
        F[k] = o[c].to_numpy(float)
    return F


def corr_features(F, pred):
    F = F.copy(); F["pred"] = pred
    for k in ["taxi_left", "taxi_at_stand", "taxi_first", "turn_min"]:
        F["d_" + k] = F[k] - F.pred
    F["d_taxi_left_st"] = F.taxi_left_st - F.pred; F["d_taxi_at_st"] = F.taxi_at_st - F.pred; F["d_n"] = F.n - F.pred
    for k in ["first", "grd1", "twy1", "park", "rwy"]:
        F[f"d_o_{k}"] = F[f"o_taxi_{k}"] - F.pred
    return F


def eligible(F):
    ev_ab = ((F.matched == 1) | (F.partial == 1)).to_numpy() & ~F.override.to_numpy()
    op_ev = (F.o_taxi_grd1.notna() | F.o_taxi_twy1.notna()).to_numpy()
    return ev_ab | (op_ev & ~F.override.to_numpy() & ~F.apt.astype(str).isin(OPDI_ONLY_EXC).to_numpy())


def rome_frame(F, M):
    """stage-2 Rome features (post_v23.py rfeat)"""
    B = M[["MVT_ID", "MVT_TIME_UTC", "LOBT_f", "SCHED_TIME_UTC", "ADES"]].copy()
    B["gL_"] = (B.MVT_TIME_UTC - B.LOBT_f).dt.total_seconds()
    B["hour"] = B.SCHED_TIME_UTC.dt.tz_localize("UTC").dt.tz_convert("Europe/Rome").dt.hour
    B["ades_code"] = B.ADES.astype("object").fillna("??").astype(str).str[:2].map(lambda s: ord(s[0]) * 32 + ord(s[1]) if len(s) >= 2 else 0)
    cols = ["MVT_ID", "p", "n", "g_SCHED", "aobt_missing"] + [c for c in ("y", "fold") if c in F.columns]
    d = F[cols].merge(B[["MVT_ID", "gL_", "hour", "ades_code"]].rename(columns={"gL_": "gL"}), on="MVT_ID", how="left")
    d["lp"] = lg(d.p.values); d["g"] = d.g_SCHED; d["gn"] = d.g - d.n; d["nm"] = 1 - d.aobt_missing
    return d


def s2fit(a, rounds=60):
    ga, na, ya, lpa = a.g.values, a.n.values, a.y.values, a.lp.values
    def obj(pred, ds):
        p = sig(lpa + pred); r = p * ga + (1 - p) * na - ya; d = ga - na
        return 2 * r * d * p * (1 - p) / 1e4, np.maximum(2 * (d * p * (1 - p)) ** 2, 1e3) / 1e4
    return lgb.train({**RP, "objective": obj}, lgb.Dataset(a[RF], np.zeros(len(a))), rounds)


def kumo_step(before, p, n, override, k_direct, k_resid):
    """before + 0.4 (1-p) (k - n), k = 0.7 direct + 0.3 residual head where the residual head exists, else direct;
    floor 0; override rows and rows without a Kumo prediction unchanged (coefficients traced in
    research_goal220_2026_10_07/integration/kumo_transform_trace.json)."""
    kd = np.asarray(k_direct, float); kr = np.asarray(k_resid, float)
    k = np.where(np.isfinite(kr), (1 - KUMO_RESID_MIX) * kd + KUMO_RESID_MIX * kr, kd)
    out = np.asarray(before, float).copy()
    act = ~np.asarray(override, bool) & np.isfinite(k) & np.isfinite(n)
    out[act] = np.maximum(out[act] + KUMO_W * (1 - p[act]) * (k[act] - n[act]), 0)
    return out


def ag_step(before, p, n, override, n_ag):
    """research_goal220_2026_10_07/integration/downstream_components.py apply() without the stacker"""
    out = np.asarray(before, float).copy(); n_ag = np.asarray(n_ag, float)
    act = np.isfinite(n_ag) & ~np.asarray(override, bool) & np.isfinite(n)
    out[act] = np.maximum(out[act] + AG_W * (1 - p[act]) * (n_ag[act] - n[act]), 0)
    return out
