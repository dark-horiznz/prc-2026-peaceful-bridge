"""E3: what can a published airport-day delay total do, and how much does the allocation rule matter?

Every arm starts from the same month-held-out 2025 prediction (the chain up to the rule steps) and uses the same rows.
  simple arms  : spread the day's mismatch equally / in proportion to predicted delay / by residual variance
  solver       : the discrete Bayesian posterior (post/daily_layer.py), with published, shuffled and label-computed totals
usage: python reconciliation.py <arm> <out dir> <months>      arm in {published, shuffled, oracle, simple}
"""
import os, sys, numpy as np, pandas as pd

R = os.environ["PRC_CODE"]
sys.path.insert(0, f"{R}/final_2026_10_10/post")
import daily_layer as DL

PW = os.environ["PRC_WORK"]
C = os.environ["PRC_CHAIN"]
arm, out, months = sys.argv[1], sys.argv[2], [int(m) for m in sys.argv[3].split(",")]
os.makedirs(out, exist_ok=True)

S = pd.read_parquet(f"{C}/sys_rules.parquet")
V = pd.read_parquet(f"{PW}/F_val_prestack.parquet", columns=["MVT_ID", "y"])
M = pd.read_parquet(f"{PW}/final/movements.parquet", columns=["MVT_ID", "ADEP", "MVT_TIME_UTC", "SCHED_TIME_UTC", "LOBT_f", "FLIGHT_RULE", "AOBT_3_f"])
M = M[M.MVT_ID.isin(S.MVT_ID)]
f = DL.frame(M, S.MVT_ID, S.sys)
f["y"] = V.set_index("MVT_ID").y.reindex(f.MVT_ID).to_numpy()
f["mo"] = pd.to_datetime(f.day).dt.month
T = DL.daily_targets(f"{PW}/pru/all_pre_departure_delays_2025.csv", f.apt.unique())
T["day"] = T.day.astype(str).str[:10]


def variant(T):
    if arm == "shuffled":      # same airport and month, totals assigned to the wrong days (count shuffled with them)
        rng = np.random.default_rng(2025)
        T = T.copy()
        key = T.apt + T.day.str[:7]
        for _, idx in T.groupby(key).groups.items():
            idx = np.asarray(idx)
            perm = rng.permutation(idx)
            T.loc[idx, ["K", "n_euro"]] = T.loc[perm, ["K", "n_euro"]].to_numpy()
        return T
    if arm == "oracle":        # the total recomputed from the labels of exactly our rows: an upper bound, not usable in practice
        g = f[f.ifr].assign(c=np.maximum(0, f.d - f.y)).groupby(["apt", "day"]).agg(K=("c", "sum"), n_euro=("c", "size")).reset_index()
        return g
    return T


if arm == "simple":
    for m in months:
        tr, te = f[(f.mo != m)], f[f.mo == m].reset_index(drop=True)
        var = tr.assign(e2=(tr.y - tr.pred).clip(-3600, 3600) ** 2, lg=tr.d > 3600).groupby(["apt", "lg"]).e2.mean()
        v = var.reindex(pd.MultiIndex.from_arrays([te.apt, te.d > 3600])).to_numpy()
        K = T.set_index(["apt", "day"]).K
        res = {"MVT_ID": te.MVT_ID.to_numpy(), "y": te.y.to_numpy(), "before": te.pred.to_numpy()}
        contrib = np.maximum(0, te.d - te.pred).to_numpy()
        arms = {"equal": np.where(contrib > 0, 1.0, 0.0), "proportional": contrib, "wls": np.where(te.d > 0, v, 0.0)}
        for name, w in arms.items():
            new = te.pred.to_numpy().copy()
            for key, g in te[te.ifr].groupby(["apt", "day"]):
                if key not in K.index or not np.isfinite(K.loc[key]):
                    continue
                i = g.index.to_numpy()
                wi = w[i]
                if wi.sum() <= 0:
                    continue
                gapK = K.loc[key] - contrib[i].sum()
                new[i] = te.pred.to_numpy()[i] - gapK * wi / wi.sum()
            lo, hi = te.lo.to_numpy(), te.hi.to_numpy()
            fin = np.isfinite(lo)
            new[fin] = np.clip(new[fin], lo[fin], hi[fin])
            res[name] = np.maximum(new, 0)
        pd.DataFrame(res).to_parquet(f"{out}/simple_m{m}.parquet", index=False)
        print("simple", m, {k: round(float(np.sqrt(np.mean((res[k] - res["y"]) ** 2))), 2) for k in ["before", "equal", "proportional", "wls"]}, flush=True)
else:
    TT = variant(T)
    for m in months:
        tr = f[f.mo != m]
        te = f[f.mo == m].reset_index(drop=True)
        P = DL.fit(tr.drop(columns="y"), tr.y, TT)
        trs = tr[tr.mo.isin([x for x in range(1, 13) if x != m][::3])].reset_index(drop=True)
        _, Es_tr = DL.apply(trs.drop(columns="y"), TT, P, B=None)
        B = DL.fit_loadings(trs.drop(columns="y"), trs.y, Es_tr, P)
        new, _ = DL.apply(te.drop(columns="y"), TT, P, B=B)
        pd.DataFrame({"MVT_ID": te.MVT_ID, "y": te.y, "before": te.pred, "after": new}).to_parquet(f"{out}/{arm}_m{m}.parquet", index=False)
        print(arm, m, round(float(np.sqrt(np.mean((te.pred - te.y) ** 2))), 2), "->", round(float(np.sqrt(np.mean((new - te.y) ** 2))), 2), flush=True)
