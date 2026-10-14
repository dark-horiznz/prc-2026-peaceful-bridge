"""Where does the remaining error live (v17 config, day-grouped OOF), and what would it look like with test coverage?"""
import sys, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupKFold
import corrector as c
from corrector_cfg import FEATS_STP, prep_validation, eligible
from v17_lib import BIG
S = sys.argv[1]
D, E, elig = prep_validation(S + "/adsb_full/features_425.parquet")
oof = np.zeros(len(E))
for tr, te in GroupKFold(10).split(E, groups=E.day):
    oof[te] = lgb.LGBMRegressor(**BIG).fit(E.iloc[tr][FEATS_STP], E.r.iloc[tr].clip(-c.CLIP, c.CLIP)).predict(E.iloc[te][FEATS_STP])
y = D.y.to_numpy(); new = D.pred.to_numpy().copy()
ok = elig & ~D.apt.astype(str).isin(["LFPG", "LTFM"]).to_numpy()
corr = np.zeros(len(D)); corr[elig] = oof; new[ok] = np.maximum(new[ok] + corr[ok], 0)
D["new"] = new; D["e2"] = (new - y) ** 2; D["corr"] = corr
D[["MVT_ID", "day", "apt", "y", "pred", "p", "g_SCHED", "g_AOBT", "aobt_missing", "is_fill", "override", "corr", "new", "e2"]].assign(elig=elig).to_parquet(S + "/adsb_full/v17cfg_val.parquet")
N = len(D); tot = D.e2.sum()
print(f"v17-config validation RMSE {np.sqrt(tot / N):.2f}")
D["cell"] = np.where(D.override, "override", np.where(ok, "corrected", "uncorrected"))
D["apt"] = D.apt.astype(str)
D["big"] = D.y > 7200
g = D.groupby(["apt", "cell"]).agg(n=("e2", "size"), rmse=("e2", lambda s: np.sqrt(s.mean())), sse_share=("e2", lambda s: s.sum() / tot * 100),
                                   copy_share_of_sse=("e2", lambda s: D.loc[s.index][D.loc[s.index].is_fill == 1].e2.sum() / max(s.sum(), 1) * 100),
                                   gt2h_share_of_sse=("e2", lambda s: D.loc[s.index][D.loc[s.index].big].e2.sum() / max(s.sum(), 1) * 100))
# test coverage: rows per (airport, cell) on the ranking set
X = pd.read_parquet(S + "/adsb_full/features_425.parquet", columns=["MVT_ID", "split", "t_takeoff", "partial"])
C = pd.read_parquet(c.R + "blend_v13/rank_components_v13.parquet")
_, C["override"] = c.assemble(C, C.n.to_numpy())
T = C.merge(X[X.split == "rank"], on="MVT_ID", how="left")
okt = eligible(T) & ~T.apt.astype(str).isin(["LFPG", "LTFM"]).to_numpy()
T["cell"] = np.where(T.override, "override", np.where(okt, "corrected", "uncorrected")); T["apt"] = T.apt.astype(str)
g["n_test"] = T.groupby(["apt", "cell"]).size().reindex(g.index).fillna(0).astype(int)
# test-weighted MSE contribution excluding >2h labels (tails are lottery) : n_test * mean e2 on label<=2h rows
ord_mse = D[~D.big].groupby(["apt", "cell"]).e2.mean()
g["ordinary_rmse"] = np.sqrt(ord_mse.reindex(g.index))
g["test_ordinary_share"] = (g.n_test * ord_mse.reindex(g.index).fillna(0))
g["test_ordinary_share"] = g.test_ordinary_share / g.test_ordinary_share.sum() * 100
print(g.round(1).to_string())
print("\nby cell (test-weighted ordinary error share):")
print(g.groupby(level=1)[["n", "n_test", "sse_share", "test_ordinary_share"]].sum().round(1).to_string())
