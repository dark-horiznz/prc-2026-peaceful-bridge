"""Round-3 build on a NEW base run (e.g. v19 = base retrained with ADS-B features), validated end to end.

usage: python build_round3_base.py <features_425.parquet> <opdi_match_2025.parquet> <opdi_match_2026.parquet> <run_dir> <out.parquet>
run_dir holds the notebook outputs validation_oof.parquet and rank_components.parquet.
Steps:
 (1) Kumo weight for the normal branch, chosen on Jan+Jul validation (grid 0..0.5);
 (2) schedule-copy term removed where the LOBT window makes a copy impossible;
 (3) ADS-B + OPDI corrector (FEATS_STP + OPDI features, BIG LightGBM) refitted on the new base, rows with adsb.lol or
     OPDI ground evidence (OPDI-only rows not at LIRF), LFPG/LTFM left uncorrected;
 (4) LOBT window projection (AOBT_3 inside the window where the model sits > 1 h below it);
 (5) ranking rows built the same way; v14's 22 Rome hedge values kept.  Output in the template order of v14.
Validation (day-grouped corrector OOF on Jan+Jul 2025) is printed for each step; references: v17 config 301.35, v18 297.26.
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "adsb"))
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupKFold
import corrector as c
from corrector_cfg import FEATS_STP, add_stand, eligible, first_xy, prep_validation
from v17_lib import BIG

feat_path, op25, op26, run_dir, out_path = sys.argv[1:6]
OOF = run_dir + "/validation_oof.parquet"; RANK = run_dir + "/rank_components.parquet"
W = 3606.0
CACHE = "<scratch>"
EXC = {"LFPG", "LTFM"}; OPDI_ONLY_EXC = {"LIRF"}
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


def clip2(pred, gL, gA):
    out = np.where(np.isnan(gL), pred, np.clip(pred, np.maximum(gL - W, 0), gL + W))
    deep = (np.nan_to_num(gL - W, nan=-1e18) - pred > W) & (gA - 51 >= gL - W) & (gA - 51 <= gL + W)
    out[deep] = gA[deep] - 51
    return out, deep


def refresh(F, pred):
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


# ---- (1) Kumo weight
V = pd.read_parquet(OOF)
K = pd.read_parquet(c.R + "kumo_blend/kumo_holdout.parquet").set_index("MVT_ID").loc[V.MVT_ID]
yv = V.y.to_numpy(float); jv = (V.mo == 1).to_numpy(); scores = {}
for w in np.round(np.arange(0, 0.55, 0.05), 2):
    pr, _ = c.assemble(V, (1 - w) * V.n.to_numpy() + w * K.n_kumo.to_numpy())
    e = (pr - yv) ** 2; scores[w] = (np.sqrt(e.mean()), np.sqrt(e[jv].mean()), np.sqrt(e[~jv].mean()))
KW = float(min(scores, key=lambda w: scores[w][0]))
print("base OOF as delivered:", round(float(np.sqrt(((V.pred - yv) ** 2).mean())), 2), "| Kumo grid (all/Jan/Jul):",
      {float(w): tuple(round(x, 1) for x in s) for w, s in scores.items()}, "| chosen", KW, flush=True)

# ---- (2)-(4) validation
D, _, elig0 = prep_validation(feat_path, OOF, KW)
D = window(D.merge(pd.read_parquet(op25).drop(columns=["split", "apt"]), on="MVT_ID", how="left"))
y = D.y.to_numpy(); jan = D.mo.to_numpy() == 1; apt = D.apt.astype(str).to_numpy(); gL = D.gL.to_numpy()
op_ev = (D.o_taxi_grd1.notna() | D.o_taxi_twy1.notna()).to_numpy()
elig1 = elig0 | (op_ev & ~D.override.to_numpy() & ~np.isin(apt, list(OPDI_ONLY_EXC)))


def show(pred, tag):
    e = (pred - y) ** 2
    print(f"{tag:58s} all {np.sqrt(e.mean()):.2f} | Jan {np.sqrt(e[jan].mean()):.2f} | Jul {np.sqrt(e[~jan].mean()):.2f}", flush=True)


def cv(F, elig, feats):
    G = F[elig].reset_index(drop=True); r = (G.y - G.pred).clip(-c.CLIP, c.CLIP); oof = np.zeros(len(G))
    for tr, te in GroupKFold(10).split(G, groups=G.day):
        oof[te] = lgb.LGBMRegressor(**BIG).fit(G.iloc[tr][feats], r.iloc[tr]).predict(G.iloc[te][feats])
    new = F.pred.to_numpy().copy(); ok = ~np.isin(apt[elig], list(EXC)); idx = np.flatnonzero(elig)[ok]
    new[idx] = np.maximum(G.pred.to_numpy()[ok] + oof[ok], 0)
    return new


D0 = refresh(D, D.pred.to_numpy())
show(D0.pred.to_numpy(), f"new base + Kumo {KW} (assembled)")
show(cv(D0, elig0, FEATS_STP), "  + v17-style ADS-B corrector")
pnc, m = nocopy(D0); D1 = refresh(D0, pnc)
full = cv(D1, elig1, FE)
show(full, "  no-copy base + ADS-B/OPDI corrector")
fv, _ = clip2(full, gL, D.gA3.to_numpy())
show(fv, "  + LOBT window (= this build)")
pd.DataFrame({"MVT_ID": D.MVT_ID.to_numpy(), "day": D.day.to_numpy(), "apt": apt, "y": y, "base": D0.pred.to_numpy(), "nocopy": pnc,
              "corr_oof": full, "final": fv, "gL": gL, "p": D.p.to_numpy(), "n": D.n.to_numpy(), "override": D.override.to_numpy(),
              "elig": elig1, "is_fill": D.is_fill.to_numpy()}).to_parquet(out_path.replace(".parquet", "_val.parquet"), index=False)

# ---- (5) ranking rows
X = pd.read_parquet(feat_path)
C = pd.read_parquet(RANK)
KR = pd.read_parquet(c.R + "kumo_blend/kumo_rank.parquet").set_index("MVT_ID").loc[C.MVT_ID]
C["n"] = (1 - KW) * C.n.to_numpy() + KW * KR.n_kumo.to_numpy()
C["pred"], C["override"] = c.assemble(C, C.n.to_numpy())
T = C.merge(X[X.split == "rank"].drop(columns="split"), on="MVT_ID", how="left")
T = T.merge(pd.read_parquet(op26).drop(columns=["split", "apt"]), on="MVT_ID", how="left")
T = window(add_stand(first_xy(c.add_features(T)))); assert len(T) == 344841
v13 = pd.read_parquet("<downloads>/peaceful-bridge_v13.parquet"); v14 = pd.read_parquet("<downloads>/peaceful-bridge_v14.parquet")
ids = v14.MVT_ID_mvt.astype("int64"); hedge = set(ids[v13.TAXITIME_SEC_mvt != v14.TAXITIME_SEC_mvt]); assert len(hedge) == 22
Tg = T.set_index(T.MVT_ID.astype("int64")).loc[ids].reset_index(drop=True)
Tg = refresh(Tg, Tg.pred.to_numpy()); ptn, mt = nocopy(Tg); Tg = refresh(Tg, ptn)
Dfit = D1[elig1].reset_index(drop=True)
mdl = lgb.LGBMRegressor(**BIG).fit(Dfit[FE], (Dfit.y - Dfit.pred).clip(-c.CLIP, c.CLIP))
ev_t = eligible(Tg) | ((Tg.o_taxi_grd1.notna() | Tg.o_taxi_twy1.notna()) & ~Tg.override & ~Tg.apt.astype(str).isin(OPDI_ONLY_EXC)).to_numpy()
apply = ev_t & ~ids.isin(hedge).to_numpy() & ~Tg.apt.astype(str).isin(EXC).to_numpy()
fin = Tg.pred.to_numpy().copy()
fin[apply] = np.maximum(fin[apply] + mdl.predict(Tg.loc[apply, FE]), 0)
hv = ids.isin(hedge).to_numpy(); fin[hv] = v14.TAXITIME_SEC_mvt.to_numpy()[hv]
fin, deep = clip2(fin, Tg.gL.to_numpy(), Tg.gA3.to_numpy())
out = v14.copy(); out["TAXITIME_SEC_mvt"] = np.maximum(np.round(fin), 0).astype("int32")
assert out.MVT_ID_mvt.equals(v14.MVT_ID_mvt) and out.dtypes.equals(v14.dtypes) and out.notna().all().all() and len(out) == 344841
out.to_parquet(out_path, index=False)
for ref in ["v17", "v18"]:
    f = f"<downloads>/peaceful-bridge_{ref}.parquet"
    if os.path.exists(f):
        d = out.TAXITIME_SEC_mvt.to_numpy().astype(float) - pd.read_parquet(f).TAXITIME_SEC_mvt.to_numpy()
        print(f"vs {ref}: rows changed {(d != 0).sum():,}; RMS diff {np.sqrt((d ** 2).mean()):.1f} s; mean {d.mean():+.2f} s")
print(f"wrote {out_path}: corrected {int(apply.sum()):,} rows, copy term removed on {int(mt.sum()):,}, AOBT_3-in-window rows {int(deep.sum())}")
