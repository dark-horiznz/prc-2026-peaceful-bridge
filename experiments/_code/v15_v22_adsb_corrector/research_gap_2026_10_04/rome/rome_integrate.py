"""Replace the Rome copy probability in a base run (validation_oof.parquet + rank_components.parquet) by
   p_new = sigmoid(0.5*logit(stage2(p_prod)) + 0.5*logit(p_head))
   stage2 = small squared-error-trained recalibration of the production p (day-grouped 10-fold OOF on validation; fit on all validation rows for ranking)
   p_head = SSE-trained Rome head (12 months; OOF for Jan+Jul from exp13, full fit for ranking from rome_head.py)
usage: python rome_integrate.py <run_dir> <out_run_dir> [w_stage2=0.5 w_head=0.5]"""
import sys, os, shutil, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupKFold
run, out = sys.argv[1:3]
ws, wh = (float(sys.argv[3]), float(sys.argv[4])) if len(sys.argv) > 4 else (0.5, 0.5)
MONTHCV = len(sys.argv) > 5 and sys.argv[5] == "month"
os.makedirs(out, exist_ok=True)
for f in os.listdir(run):
    if f not in ("validation_oof.parquet", "rank_components.parquet") and os.path.isfile(os.path.join(run, f)) and not f.endswith(".zip"):
        shutil.copy(os.path.join(run, f), out)
CACHE = "<scratch>"
A = pd.read_parquet(CACHE, columns=["MVT_ID", "MVT_TIME_UTC", "LOBT_f", "SCHED_TIME_UTC", "ADES"])
A["gL"] = (A.MVT_TIME_UTC - A.LOBT_f).dt.total_seconds()
loc = A.SCHED_TIME_UTC.dt.tz_localize("UTC").dt.tz_convert("Europe/Rome"); A["hour"] = loc.dt.hour
A["ades_code"] = A.ADES.astype("object").fillna("??").astype(str).str[:2].map(lambda s: ord(s[0]) * 32 + ord(s[1]) if len(s) >= 2 else 0)
A = A[["MVT_ID", "gL", "hour", "ades_code"]]
lg = lambda p: np.log(np.clip(p, 1e-5, 1 - 1e-5) / (1 - np.clip(p, 1e-5, 1 - 1e-5)))
sig = lambda z: 1 / (1 + np.exp(-z))
V = pd.read_parquet(os.path.join(run, "validation_oof.parquet")); C = pd.read_parquet(os.path.join(run, "rank_components.parquet"))
def feat(df):
    d = df.merge(A, on="MVT_ID", how="left")
    d["lp"] = lg(d.p.values); d["g"] = d.g_SCHED; d["gn"] = d.g - d.n; d["nm"] = 1 - d.aobt_missing
    return d
F = ["lp", "g", "n", "gn", "nm", "gL", "hour", "ades_code"]
VL = V[V.apt == "LIRF"].copy(); VL = feat(VL).reset_index(drop=True)
CL = C[C.apt == "LIRF"].copy(); CL = feat(CL).reset_index(drop=True)
override_v = VL.rule.isin(["rome_gap", "tl"]).values if "rule" in VL else np.zeros(len(VL), bool)
use = (~override_v) & (VL.y.values < 85000)
w = VL[use].reset_index(drop=True)
P = dict(objective="regression", learning_rate=0.05, num_leaves=7, min_data_in_leaf=80, feature_fraction=0.9, lambda_l2=10, verbose=-1, num_threads=8)
def fit(a, rounds=60):
    ga, na, ya, lpa = a.g.values, a.n.values, a.y.values, a.lp.values
    def obj(pred, ds):
        p = sig(lpa + pred); r = p * ga + (1 - p) * na - ya; d = ga - na
        return 2 * r * d * p * (1 - p) / 1e4, np.maximum(2 * (d * p * (1 - p)) ** 2, 1e3) / 1e4
    return lgb.train({**P, "objective": obj}, lgb.Dataset(a[F], np.zeros(len(a))), rounds)
z = np.zeros(len(w)); day = V.set_index("MVT_ID").loc[w.MVT_ID].index
dayv = pd.to_datetime(pd.read_parquet("<scratch>", columns=["MVT_ID", "MVT_TIME_UTC"]).set_index("MVT_ID").loc[w.MVT_ID].MVT_TIME_UTC).dt.date.values
if MONTHCV:                                   # honest cross-month transfer: Jan rows scored by a Jul-trained model and vice versa
    mo_v = np.array([d.month for d in dayv])
    for mth in (1, 7):
        te = np.flatnonzero(mo_v == mth); tr = np.flatnonzero(mo_v != mth)
        z[te] = fit(w.iloc[tr]).predict(w.iloc[te][F], raw_score=True)
else:
    for tr, te in GroupKFold(10).split(w, groups=dayv):
        z[te] = fit(w.iloc[tr]).predict(w.iloc[te][F], raw_score=True)
p_s2_val = sig(w.lp.values + z)
m_full = fit(w)
# head probabilities
Hv = pd.read_parquet("exp13_oof.parquet"); Hv = Hv[Hv.fold == "(1, 7)"][["MVT_ID", "p_sse"]]
Ht = pd.read_parquet("rome_head_test.parquet")[["MVT_ID", "p_head"]]
wv = w.merge(Hv, on="MVT_ID", how="left"); assert wv.p_sse.notna().all()
p_new_val = sig(ws * lg(p_s2_val) + wh * lg(wv.p_sse.values))
# apply to validation: only 'use' rows change
Vp = V.set_index("MVT_ID").p.copy()
Vp.loc[w.MVT_ID.values] = p_new_val
V["p"] = Vp.loc[V.MVT_ID].values
# ranking rows
ov_t = CL.rule.isin(["rome_gap", "tl"]).values
CLn = CL.merge(Ht, on="MVT_ID", how="left")
zt = m_full.predict(CL[F], raw_score=True)
p_s2_t = sig(CL.lp.values + zt)
p_new_t = sig(ws * lg(p_s2_t) + wh * lg(CLn.p_head.values))
p_new_t = np.where(ov_t, CL.p.values, p_new_t)
Cp = C.set_index("MVT_ID").p.copy(); Cp.loc[CL.MVT_ID.values] = p_new_t
C["p"] = Cp.loc[C.MVT_ID].values
V.to_parquet(os.path.join(out, "validation_oof.parquet")); C.to_parquet(os.path.join(out, "rank_components.parquet"))
print("val rows changed %d, mean p %.4f -> %.4f ; rank rows changed %d, mean p %.4f -> %.4f" % (len(w), w.p.mean(), p_new_val.mean(), (~ov_t).sum(), CL.p[~ov_t].mean(), p_new_t[~ov_t].mean()))
