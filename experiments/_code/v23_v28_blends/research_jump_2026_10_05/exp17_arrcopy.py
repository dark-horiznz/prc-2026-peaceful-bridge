"""Exp 17 (5 Oct evening): does the airline's ARRIVAL copy rate at Rome (same month / week / day) improve the
departure copy probability?  Arrival in-block times are given for the 2026 ranking months, so these features are
label-free at test time.  Same protocol as exp13 (6 month-pair folds, SSE of p*g+(1-p)*n, shift rows excluded)."""
import os, sys, numpy as np, pandas as pd, lightgbm as lgb
ROME = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "research_gap_2026_10_04", "rome")
os.chdir(ROME)
exec(open("exp3_classifier.py").read().split("res = {}")[0])
AL = "<scratch>"
R = pd.read_parquet(AL, columns=["MVT_ID", "PHASE", "ADES", "FLIGHT", "BLOCK_TIME_UTC", "SCHED_TIME_UTC", "MVT_TIME_UTC", "STAND"])
R = R[(R.PHASE == "ARR") & (R.ADES == "LIRF") & R.BLOCK_TIME_UTC.notna()].copy()
R["acp"] = ((R.BLOCK_TIME_UTC - R.SCHED_TIME_UTC).dt.total_seconds().abs() <= 6).astype(float)
R["pre"] = R.FLIGHT.astype(str).str.extract(r"^([A-Z]+)", expand=False).fillna("NA")
loc = R.SCHED_TIME_UTC.dt.tz_localize("UTC").dt.tz_convert("Europe/Rome")
R["ym"] = R.MVT_TIME_UTC.dt.strftime("%Y%m"); R["d"] = loc.dt.strftime("%Y%m%d"); R["wk"] = loc.dt.strftime("%G%V")
R["nightA"] = loc.dt.hour.isin([0, 1, 2, 3, 4, 5])
X["pre"] = X.Fl.str.extract(r"^([A-Z]+)", expand=False).fillna("NA")
locd = X.SCHED_TIME_UTC.dt.tz_localize("UTC").dt.tz_convert("Europe/Rome")
X["ym"] = X.MVT_TIME_UTC.dt.strftime("%Y%m"); X["d"] = locd.dt.strftime("%Y%m%d"); X["wk"] = locd.dt.strftime("%G%V")
yr = R.ym.str[:4] == "2025"
base_rate = R[yr].groupby("pre").acp.agg(["sum", "count"])
G = R.acp.mean()
def rate(keys, prior_k=20):
    s = R.groupby(keys).acp.agg(["sum", "count"])
    return s
new = pd.DataFrame(index=X.index)
pr = X.pre.map((base_rate["sum"] + 5 * G) / (base_rate["count"] + 5)).fillna(G)
new["a_op_all"] = pr.values
for k, nm, kp in [(["pre", "ym"], "a_op_m", 10), (["pre", "wk"], "a_op_w", 10), (["pre", "d"], "a_op_d", 5)]:
    s = rate(k); idx = pd.MultiIndex.from_frame(X[k])
    sm = s["sum"].reindex(idx).fillna(0).values; ct = s["count"].reindex(idx).fillna(0).values
    new[nm] = (sm + kp * pr.values) / (ct + kp)          # shrink toward the airline's 2025 average
    new[nm + "_n"] = ct
    new[nm + "_dev"] = new[nm] - pr.values
for k, nm in [(["d"], "a_apt_d"), (["ym"], "a_apt_m")]:
    s = R.groupby(k).acp.mean(); new[nm] = X[k[0]].map(s).values
for c in new.columns: X[c] = new[c].astype(float)
ARRF = list(new.columns)
print("rows", len(X), "labelled", X.lbl.sum(), "new feats", ARRF, flush=True)
Xl = X[X.lbl & (X.y < 85000)].reset_index(drop=True)
RP = dict(objective="regression", learning_rate=0.05, num_leaves=63, min_data_in_leaf=40, feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5, verbose=-1, num_threads=8)
sig = lambda z: 1 / (1 + np.exp(-z))
from sklearn.metrics import roc_auc_score
out = []
for fold in FOLDS:
    trm = [m for m in range(1, 13) if m not in fold]
    te_ = pd.concat([add_te(Xl, trm, "Fl", "f"), add_te(Xl, trm, "Op", "o")], axis=1)
    D = pd.concat([Xl, te_], axis=1); f0 = base + list(te_.columns)
    tr = D[D.mo.isin(trm)].copy(); te = D[D.mo.isin(fold)].copy()
    def fit_n(df, feats, rounds): s = df[df.cp == 0]; return lgb.train(RP, lgb.Dataset(s[feats], s.y.clip(upper=7200)), rounds)
    n_oof = np.zeros(len(tr)); mos = tr.mo.values
    for grp in [trm[0::3], trm[1::3], trm[2::3]]:
        msk = np.isin(mos, grp); n_oof[msk] = fit_n(tr[~msk], f0, 150).predict(tr.loc[msk, f0])
    tr["n"] = n_oof; te["n"] = fit_n(tr, f0, 250).predict(te[f0])
    gtr, ntr, ytr = tr.g_SCHED.values, tr.n.values, tr.y.values
    g, n, y = te.g_SCHED.values, te.n.values, te.y.values
    row = {"fold": fold, "n only": ((n - y) ** 2).sum() / 1e9, "oracle": ((np.where(te.cp == 1, g, n) - y) ** 2).sum() / 1e9}
    for tag, feats in [("base", f0), ("+arr", f0 + ARRF)]:
        ma = lgb.train({**P, "seed": 1}, lgb.Dataset(tr[feats], tr.cp), 220)
        za = ma.predict(tr[feats], raw_score=True); zte = ma.predict(te[feats], raw_score=True)
        def obj(preds, ds):
            p = sig(preds); r = p * gtr + (1 - p) * ntr - ytr; d = gtr - ntr
            return 2 * r * d * p * (1 - p) / 1e4, np.maximum(2 * (d * p * (1 - p)) ** 2, 1e3) / 1e4
        mb = lgb.train({**P, "objective": obj, "learning_rate": 0.03, "min_data_in_leaf": 60, "num_leaves": 15, "seed": 2}, lgb.Dataset(tr[feats], tr.cp, init_score=za), 150)
        zb = zte + mb.predict(te[feats], raw_score=True)
        row[tag + " auc"] = roc_auc_score(te.cp, zte)
        row[tag + " ll"] = ((sig(zte) * g + (1 - sig(zte)) * n - y) ** 2).sum() / 1e9
        row[tag + " sse"] = ((sig(zb) * g + (1 - sig(zb)) * n - y) ** 2).sum() / 1e9
        if tag == "+arr":
            imp = pd.Series(ma.feature_importance("gain"), index=feats); row["arr_gain_share"] = imp[ARRF].sum() / imp.sum()
    out.append(row); print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
Rr = pd.DataFrame(out); print(Rr.round(4).to_string()); print(Rr.drop(columns="fold").sum().round(3).to_dict())
