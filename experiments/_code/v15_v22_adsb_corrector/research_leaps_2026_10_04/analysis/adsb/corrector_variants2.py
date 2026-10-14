"""Robustness variants: loss (Huber vs L2), dropping coverage-density / airport features, leave-one-airport-out.

usage: python corrector_variants2.py <features_all.parquet>
Day-grouped CV numbers are comparable to corrector.py.  Leave-one-airport-out (LOAO) trains on nine airports and
scores the tenth: a stand-in for airports whose 2026 coverage looks nothing like their 2025 coverage.
"""
import sys
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import GroupKFold
import corrector as c

ARP = {"EDDF": (50.0333, 8.5706), "EDDM": (48.3538, 11.7861), "EGLL": (51.4700, -0.4543), "EHAM": (52.3086, 4.7639),
       "LEBL": (41.2971, 2.0785), "LEMD": (40.4719, -3.5626), "LFPG": (49.0097, 2.5479), "LIRF": (41.8003, 12.2389),
       "LTFM": (41.2753, 28.7519), "LSZH": (47.4647, 8.5492)}

V = pd.read_parquet(c.R + "kaggle_v11/validation_oof.parquet")
K = pd.read_parquet(c.R + "kumo_blend/kumo_holdout.parquet").set_index("MVT_ID").loc[V.MVT_ID]
V["n"] = 0.7 * V.n.to_numpy() + 0.3 * K.n_kumo.to_numpy()
V["pred"], V["override"] = c.assemble(V, V.n.to_numpy())
X = pd.read_parquet(sys.argv[1]); X = X[X.split == "train"].drop(columns=["split"])
D = c.add_features(V.merge(X, on="MVT_ID", how="left")); D["r"] = D.y - D.pred
a = D.apt.astype(str); lat0 = a.map(lambda k: ARP[k][0]).astype(float); lon0 = a.map(lambda k: ARP[k][1]).astype(float)
D["first_dy"] = (D.first_lat - lat0) * 111320
D["first_dx"] = (D.first_lon - lon0) * 111320 * np.cos(np.radians(lat0))
elig = (D.t_takeoff.notna() & ~D.override).to_numpy()
E = D[elig].reset_index(drop=True)
base_sse = ((D.pred - D.y) ** 2).sum(); n = len(D)
ordm = ((D.y <= 7200) & (D.is_fill == 0)).to_numpy()

NODEN = [f for f in c.ADSB_F if f not in ("n_pts", "max_gap")]
FIRST = ["first_dx", "first_dy", "path_left", "first_to_takeoff"]
GENERIC_BASE = ["pred", "p", "d_n", "g_AOBT", "aobt_missing"]          # no airport id
L2 = dict(c.PARAMS, objective="regression"); L2.pop("alpha")


def score(oof, tag):
    new = D.pred.to_numpy().copy(); new[elig] = np.maximum(E.pred + oof, 0)
    e = (new - D.y.to_numpy()) ** 2
    print(f"{tag:58s} all {np.sqrt(e.mean()):.2f} | ordinary {np.sqrt(e[ordm].mean()):.2f} | SSE {(e.sum() / base_sse - 1) * 100:+.2f}%", flush=True)
    return e


def run(feats, params, groups, tag):
    oof = np.zeros(len(E))
    splits = GroupKFold(10).split(E, groups=groups) if groups is not None else \
        [(np.flatnonzero(E.apt.astype(str) != ap), np.flatnonzero(E.apt.astype(str) == ap)) for ap in sorted(E.apt.astype(str).unique())]
    for tr, te in splits:
        if len(te) == 0 or len(tr) == 0:
            continue
        mdl = lgb.LGBMRegressor(**params).fit(E.iloc[tr][feats], E.r.iloc[tr].clip(-c.CLIP, c.CLIP))
        oof[te] = mdl.predict(E.iloc[te][feats])
    return oof, score(oof, tag)


print(f"base all {np.sqrt(((D.pred - D.y) ** 2).mean()):.2f}, ordinary {np.sqrt(((D.pred - D.y) ** 2)[ordm].mean()):.2f}")
res = {}
for name, feats in [("airport-aware: base+adsb", c.BASE_F + c.ADSB_F),
                    ("airport-aware: base+adsb-density+first", c.BASE_F + NODEN + FIRST),
                    ("generic: no airport, no density, +first", GENERIC_BASE + NODEN + FIRST)]:
    for lname, params in [("huber", c.PARAMS), ("L2", L2)]:
        res[(name, lname, "day")] = run(feats, params, E.day, f"{name} | {lname} | day-CV")

print("\nleave-one-airport-out (generic features only; airport id cannot be used for an unseen airport):")
for lname, params in [("huber", c.PARAMS), ("L2", L2)]:
    oof, e = run(GENERIC_BASE + NODEN + FIRST, params, None, f"generic | {lname} | LOAO")
    res[("generic", lname, "loao")] = (oof, e)

# per-airport comparison: day-CV airport-aware vs LOAO generic (both L2)
ea = res[("airport-aware: base+adsb-density+first", "L2", "day")][1]
eg = res[("generic", "L2", "loao")][1]
e0 = (D.pred.to_numpy() - D.y.to_numpy()) ** 2
tab = pd.DataFrame({"apt": D.apt.astype(str), "e0": e0, "ea": ea, "eg": eg, "elig": elig})
print("\nper airport RMSE on eligible rows: base | airport-aware day-CV (L2) | generic leave-airport-out (L2)")
print(tab[tab.elig].groupby("apt").agg(n=("e0", "size"), base=("e0", lambda s: np.sqrt(s.mean())),
      aware=("ea", lambda s: np.sqrt(s.mean())), generic_loao=("eg", lambda s: np.sqrt(s.mean()))).round(1).to_string())
