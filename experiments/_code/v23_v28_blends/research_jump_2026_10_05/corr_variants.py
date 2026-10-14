"""Corrector variants on a frame dumped by post_v23.py --dump <stem>.
usage: python corr_variants.py <stem> [variant ...]   (no variant names = run all)
Each variant: which rows train the corrector, CV grouping, model size, LFPG inclusion, extra features.
Reports RMSE after the LOBT window on Jan+Jul, on every OOF month, and the 2026-mix ordinary estimate."""
import sys, os, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupKFold
ROOT = "<project_root>"
sys.path.insert(0, ROOT + "/research_leaps_2026_10_04/analysis/adsb"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from corrector_cfg import FEATS_STP
from v17_lib import BIG
from testmix import score as tm
stem = sys.argv[1]; want = sys.argv[2:]
D = pd.read_parquet(stem + "_val.parquet")
OF = ["o_linked", "d_o_first", "d_o_grd1", "d_o_twy1", "d_o_park", "d_o_rwy", "o_park_use", "o_grd1_park", "o_grd1_use", "o_n_twy", "o_n_rwy", "o_n_park", "o_ref_eq", "o_n_ev"]
FE = FEATS_STP + OF
W = 3606.0; CLIP = 1800.0
y = D.y.to_numpy(); apt = D.apt.astype(str).to_numpy(); mo = D.mo.to_numpy(); jj = np.isin(mo, [1, 7])
ev_adsb = (D.t_takeoff.notna() | (D.partial == 1)).to_numpy()
op_ev = (D.o_taxi_grd1.notna() | D.o_taxi_twy1.notna()).to_numpy()
ov = D.override.to_numpy().astype(bool)
ev = (ev_adsb & ~ov) | (op_ev & ~ov & (apt != "LIRF"))
r = np.clip(y - D.pred.to_numpy(), -CLIP, CLIP)
D["is_winter"] = np.isin(mo, [11, 12, 1, 2, 3]).astype(float)
D["apt_code"] = pd.Categorical(apt).codes.astype(float)

def clip2(pred, gL, gA):
    out = np.where(np.isnan(gL), pred, np.clip(pred, np.maximum(gL - W, 0), gL + W))
    deep = (np.nan_to_num(gL - W, nan=-1e18) - pred > W) & (gA - 51 >= gL - W) & (gA - 51 <= gL + W)
    out[deep] = gA[deep] - 51
    return out

def run(name, train_mask=None, cv="fold", params=None, exc=("LFPG", "LTFM"), feats=FE, seeds=1, weight=None):
    params = params or BIG
    tm_ = ev if train_mask is None else (ev & train_mask)
    groups = D.fold.to_numpy() if cv == "fold" else D.day.to_numpy()
    k = len(np.unique(D.fold)) if cv == "fold" else 10
    idx = np.flatnonzero(ev); corr = np.zeros(len(D))
    for tr, te in GroupKFold(k).split(idx, groups=groups[idx]):
        tri = idx[tr]; tri = tri[tm_[tri]]; tei = idx[te]
        sw = None if weight is None else weight[tri]
        for s in range(seeds):
            corr[tei] += lgb.LGBMRegressor(**{**params, "random_state": s}).fit(D.iloc[tri][feats], r[tri], sample_weight=sw).predict(D.iloc[tei][feats]) / seeds
    app = ev & ~np.isin(apt, list(exc))
    full = D.pred.to_numpy().copy(); full[app] = np.maximum(full[app] + corr[app], 0)
    fin = clip2(full, D.gL.to_numpy(), D.gA3.to_numpy())
    e = (fin - y) ** 2
    t_all = tm(pd.DataFrame({"MVT_ID": D.MVT_ID, "y": y, "mo": mo, "f": fin}), "f")
    t_jj = tm(pd.DataFrame({"MVT_ID": D.MVT_ID, "y": y, "mo": mo, "f": fin}), "f", months=[1, 7]) if jj.any() else {"est_rmse": float("nan")}
    print(f"{name:40s} Jan+Jul {np.sqrt(e[jj].mean()):7.2f} | all {np.sqrt(e.mean()):7.2f} | 2026-mix ord est (all mo) {t_all['est_rmse']:.2f} (Jan+Jul {t_jj['est_rmse']:.2f})", flush=True)
    return fin

V = {
    "base_nocorr": lambda: print(f"{'no corrector':40s} Jan+Jul {np.sqrt(((clip2(D.pred.to_numpy(), D.gL.to_numpy(), D.gA3.to_numpy()) - y) ** 2)[jj].mean()):7.2f}"),
    "jj_only": lambda: run("train on Jan+Jul rows only (day CV)", train_mask=jj, cv="day"),
    "all": lambda: run("train on all months"),
    "all_day": lambda: run("all months, day-grouped CV", cv="day"),
    "all_lfpg": lambda: run("all months, LFPG corrected too", exc=("LTFM",)),
    "all_big2": lambda: run("all months, 3000 trees 127 leaves", params={**BIG, "n_estimators": 3000, "num_leaves": 127, "learning_rate": 0.02}),
    "all_winter": lambda: run("all months + is_winter", feats=FE + ["is_winter"]),
    "all_apt": lambda: run("all months + airport code", feats=FE + ["apt_code"]),
    "all_seeds3": lambda: run("all months, 3 seeds", seeds=3),
    "all_wjj2": lambda: run("all months, Jan/Jul weight 2", weight=np.where(jj, 2.0, 1.0)),
}
for k, f in V.items():
    if not want or k in want:
        f()
