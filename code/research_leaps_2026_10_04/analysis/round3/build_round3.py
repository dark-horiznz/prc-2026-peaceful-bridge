"""Round-3 candidates on top of the v17 system: LOBT window + OPDI ground events.

usage: python build_round3.py <features_425.parquet> <opdi_match_2025.parquet> <opdi_match_2026.parquet> <out_dir>
Writes <out_dir>/cand_lobt.parquet  (v17 file + LOBT-window projection; nothing refitted)
       <out_dir>/cand_full.parquet  (v14 + corrector refit with OPDI features on adsb.lol-or-OPDI rows, on a base whose
                                     schedule-copy term is removed where the copy is impossible, then the LOBT window)
Validation (Jan+Jul 2025, day-grouped corrector OOF) is printed for each step.  No ranking labels exist or are used.

LOBT window: every 2025 departure with an NM LOBT has |BLOCK - LOBT| <= 3606 s (2,062,577 of 2,062,577), a property of how
the NM record is joined to the movement.  Hence label in [T - LOBT - 3606, T - LOBT + 3606], and BLOCK = SCHED is impossible
when |SCHED - LOBT| > 3606.
OPDI flight events: EUROCONTROL / OpenSky Network open data (https://www.opdi.aero), attribution required.
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "adsb"))
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupKFold
import corrector as c
from corrector_cfg import FEATS_STP, add_stand, eligible, first_xy, prep_validation
from v17_lib import BIG

feat_path, op25, op26, out_dir = sys.argv[1:5]
os.makedirs(out_dir, exist_ok=True)
W = 3606.0
CACHE = "<scratch>"
EXC = {"LFPG", "LTFM"}
OF = ["o_linked", "d_o_first", "d_o_grd1", "d_o_twy1", "d_o_park", "d_o_rwy", "o_park_use", "o_grd1_park", "o_grd1_use",
      "o_n_twy", "o_n_rwy", "o_n_park", "o_ref_eq", "o_n_ev"]
FE = FEATS_STP + OF
A = pd.read_parquet(CACHE, columns=["MVT_ID", "MVT_TIME_UTC", "LOBT_f", "SCHED_TIME_UTC", "AOBT_3_f"])


def window(F):
    F = F.merge(A, on="MVT_ID", how="left")
    F["gL"] = (F.MVT_TIME_UTC - F.LOBT_f).dt.total_seconds()
    F["s_out"] = (F.SCHED_TIME_UTC - F.LOBT_f).dt.total_seconds().abs() > W
    F["gA3"] = (F.MVT_TIME_UTC - F.AOBT_3_f).dt.total_seconds()
    return F.drop(columns=["MVT_TIME_UTC", "LOBT_f", "SCHED_TIME_UTC", "AOBT_3_f"])


def clip(pred, gL):
    return np.where(np.isnan(gL), pred, np.clip(pred, np.maximum(gL - W, 0), gL + W))


def clip2(pred, gL, gA):
    """Window projection; where the model sits more than an hour below the window, take NM AOBT_3 (median BLOCK - AOBT_3
    is 51 s) when it lies inside the window."""
    out = clip(pred, gL)
    deep = (np.nan_to_num(gL - W, nan=-1e18) - pred > W) & (gA - 51 >= gL - W) & (gA - 51 <= gL + W)
    out[deep] = gA[deep] - 51
    return out, deep


def refresh(F, pred):
    """Recompute every prediction-relative feature after the base prediction changes."""
    F = F.copy(); F["pred"] = pred
    for k in ["taxi_left", "taxi_at_stand", "taxi_first", "turn_min"]:
        F["d_" + k] = F[k] - F.pred
    F["d_taxi_left_st"] = F.taxi_left_st - F.pred; F["d_taxi_at_st"] = F.taxi_at_st - F.pred; F["d_n"] = F.n - F.pred
    for k in ["first", "grd1", "twy1", "park", "rwy"]:
        F[f"d_o_{k}"] = F[f"o_taxi_{k}"] - F.pred
    return F


def nocopy(F):
    m = (F.s_out & ~F.override & (F.p > 0)).to_numpy()
    pred = F.pred.to_numpy().copy(); pred[m] = np.maximum(F.n.to_numpy()[m], 0)
    return pred, m


# ---------------- validation
D, _, elig0 = prep_validation(feat_path)
D = window(D.merge(pd.read_parquet(op25).drop(columns=["split", "apt"]), on="MVT_ID", how="left"))
y = D.y.to_numpy(); N = len(D); jan = D.mo.to_numpy() == 1; apt = D.apt.astype(str).to_numpy(); gL = D.gL.to_numpy()
op_ev = (D.o_taxi_grd1.notna() | D.o_taxi_twy1.notna()).to_numpy()
OPDI_ONLY_EXC = {"LIRF"}   # OPDI-only rows at Rome got worse on validation (285.5 -> 290.7)
elig1 = elig0 | (op_ev & ~D.override.to_numpy() & ~np.isin(apt, list(OPDI_ONLY_EXC)))


def cv(F, elig, feats):
    G = F[elig].reset_index(drop=True); r = (G.y - G.pred).clip(-c.CLIP, c.CLIP)
    oof = np.zeros(len(G))
    for tr, te in GroupKFold(10).split(G, groups=G.day):
        oof[te] = lgb.LGBMRegressor(**BIG).fit(G.iloc[tr][feats], r.iloc[tr]).predict(G.iloc[te][feats])
    new = F.pred.to_numpy().copy(); ok = ~np.isin(apt[elig], list(EXC)); idx = np.flatnonzero(elig)[ok]
    new[idx] = np.maximum(G.pred.to_numpy()[ok] + oof[ok], 0)
    return new


def show(pred, tag):
    e = (pred - y) ** 2
    print(f"{tag:60s} all {np.sqrt(e.mean()):.2f} | Jan {np.sqrt(e[jan].mean()):.2f} | Jul {np.sqrt(e[~jan].mean()):.2f}", flush=True)


D0 = refresh(D, D.pred.to_numpy())
v17 = cv(D0, elig0, FEATS_STP); show(v17, "v17 config")
show(clip(v17, gL), "v17 + LOBT window")
pnc, m = nocopy(D0); D1 = refresh(D0, pnc)
print(f"copy term impossible on {m.sum():,} validation rows")
full = cv(D1, elig1, FE); show(full, "no-copy base + OPDI corrector (adsb.lol or OPDI rows)")
show(clip(full, gL), "  + LOBT window")
cf, deep = clip2(full, gL, D.gA3.to_numpy())
show(cf, "  + LOBT window, AOBT_3 where the window overrules by > 1 h  (= cand_full)")
print("   rows using AOBT_3:", int(deep.sum()), "labels:", y[deep].round(0).tolist(), "preds:", cf[deep].round(0).tolist())

# ---------------- ranking rows
X = pd.read_parquet(feat_path)
C = pd.read_parquet(c.R + "blend_v13/rank_components_v13.parquet")
pred_chk, C["override"] = c.assemble(C, C.n.to_numpy()); assert np.allclose(pred_chk, C.pred, atol=1e-4)
T = C.merge(X[X.split == "rank"].drop(columns="split"), on="MVT_ID", how="left")
T = T.merge(pd.read_parquet(op26).drop(columns=["split", "apt"]), on="MVT_ID", how="left")
T = window(add_stand(first_xy(c.add_features(T)))); assert len(T) == 344841
v13 = pd.read_parquet("<downloads>/peaceful-bridge_v13.parquet"); v14 = pd.read_parquet("<downloads>/peaceful-bridge_v14.parquet")
v17f = pd.read_parquet("<downloads>/peaceful-bridge_v17.parquet")
ids = v14.MVT_ID_mvt.astype("int64")
hedge = set(ids[v13.TAXITIME_SEC_mvt != v14.TAXITIME_SEC_mvt]); assert len(hedge) == 22
Tg = T.set_index(T.MVT_ID.astype("int64")).loc[ids]   # template order
gLt = Tg.gL.to_numpy()


def write(vals, name):
    out = v14.copy(); out["TAXITIME_SEC_mvt"] = np.maximum(np.round(vals), 0).astype("int32")
    assert out.MVT_ID_mvt.equals(v14.MVT_ID_mvt) and out.dtypes.equals(v14.dtypes) and out.notna().all().all() and len(out) == 344841
    out.to_parquet(os.path.join(out_dir, name), index=False)
    d = out.TAXITIME_SEC_mvt.to_numpy().astype(float) - v17f.TAXITIME_SEC_mvt.to_numpy()
    print(f"wrote {name}: rows changed vs v17 {(d != 0).sum():,}; RMS diff {np.sqrt((d ** 2).mean()):.1f} s; mean {d.mean():+.2f} s", flush=True)
    return out


# (A) v17 file + LOBT window only
a = clip(v17f.TAXITIME_SEC_mvt.to_numpy().astype(float), gLt)
sh = a - v17f.TAXITIME_SEC_mvt.to_numpy()
print(f"cand_lobt: {(sh != 0).sum()} rows projected; guaranteed SSE cut if the window holds in 2026 >= {(sh ** 2).sum() / 1e9:.3f} bn "
      f"(public 251.20 -> <= {np.sqrt(251.2023 ** 2 - (sh ** 2).sum() / 344841):.2f})")
write(a, "cand_lobt.parquet")

# (B) full rebuild
Tg = refresh(Tg.reset_index(drop=True), Tg.pred.to_numpy())
ptn, mt = nocopy(Tg); Tg = refresh(Tg, ptn)
print(f"ranking rows with the copy term removed: {mt.sum():,} (mean p {Tg.p.to_numpy()[mt].mean():.4f}, mean shift {(ptn - T.set_index(T.MVT_ID.astype('int64')).loc[ids].pred.to_numpy())[mt].mean():.1f} s)")
Dfit = D1[elig1].reset_index(drop=True)
mdl = lgb.LGBMRegressor(**BIG).fit(Dfit[FE], (Dfit.y - Dfit.pred).clip(-c.CLIP, c.CLIP))
ev_t = eligible(Tg) | ((Tg.o_taxi_grd1.notna() | Tg.o_taxi_twy1.notna()) & ~Tg.override & ~Tg.apt.astype(str).isin(OPDI_ONLY_EXC)).to_numpy()
apply = ev_t & ~ids.isin(hedge).to_numpy() & ~Tg.apt.astype(str).isin(EXC).to_numpy()
fin = Tg.pred.to_numpy().copy()
fin[apply] = np.maximum(fin[apply] + mdl.predict(Tg.loc[apply, FE]), 0)
hv = ids.isin(hedge).to_numpy(); fin[hv] = v14.TAXITIME_SEC_mvt.to_numpy()[hv]
print(f"corrected ranking rows {apply.sum():,} (v17 had ~215k); OPDI-only rows {(apply & ~eligible(Tg)).sum():,}")
fin, deep_t = clip2(fin, gLt, Tg.gA3.to_numpy())
print("ranking rows using AOBT_3 inside the window:", int(deep_t.sum()), Tg.loc[deep_t, ["MVT_ID", "apt"]].values.tolist(), fin[deep_t].round(0).tolist())
write(fin, "cand_full.parquet")
