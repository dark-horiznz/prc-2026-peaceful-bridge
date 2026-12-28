"""Controlled experiments on the 2025 departures with one learner (LightGBM) and fixed settings.

E1  feature groups added one at a time, direct regression of the recorded taxi-out time
E2  the two-branch mixture (schedule copy / ordinary taxi) against direct regression, same inputs

Folds are the six month pairs of the competition base models (January and July held out together, and so on).
usage: python ablation_models.py <train_X.parquet> <F_val_prestack.parquet> <out dir>
"""
import json, os, sys, time
import numpy as np, pandas as pd, lightgbm as lgb

X_path, fold_path, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
meta = json.load(open(X_path + ".json"))
X = pd.read_parquet(X_path)
F = pd.read_parquet(fold_path, columns=["MVT_ID", "fold"]).set_index("MVT_ID")
fold = F.fold.reindex(X.MVT_ID).to_numpy()
assert pd.notna(fold).all()
for c in meta["cats"]:
    X[c] = X[c].astype("category")
y = X.y.to_numpy(float)
d = X.g_SCHED.to_numpy(float)          # take-off minus schedule, seconds
FEATS = meta["feats"]


def group(f):
    if f.startswith("cx_") or f.startswith("win_"):
        return "G_queue"
    if f.startswith("op_"):
        return "F_opdi"
    if f.startswith("ab_"):
        return "E_adsb"
    if f.startswith(("wx_", "r3_", "r1_", "d_")):
        return "D_weather"
    if f in ("g_LOBT", "g_IOBT", "g_EOBT", "g_AOBT", "g_ARVT", "a_minus_s", "a_minus_l", "a_minus_e", "l_minus_s", "e_minus_i",
             "arv3_minus_arv1", "flt_dur3", "flt_dur1", "arv3_minus_T", "aobt_sec_nonzero", "aobt_missing", "ades_changed",
             "actype_mismatch", "flight_id_missing"):
        return "B_nm"
    if f.startswith("c_") or f in ("g_SCHED", "T_sec", "hour_utc", "mod_utc", "dow", "doy", "month", "local_hour", "fn_num", "cs_eq_flight"):
        return "A_flight"
    return "C_traffic"


GROUPS = {f: group(f) for f in FEATS}
ORDER = ["A_flight", "B_nm", "C_traffic", "D_weather", "E_adsb", "F_opdi", "G_queue"]
json.dump({g: [f for f in FEATS if GROUPS[f] == g] for g in ORDER}, open(f"{out}/groups.json", "w"), indent=1)
BASE = dict(learning_rate=0.12, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
            lambda_l2=5.0, max_bin=127, num_threads=7, verbosity=-1, seed=7)
ROUNDS = 300


def fit_oof(feats, target, train_mask=None, weight=None, objective="regression"):
    pred = np.zeros(len(X))
    for k in np.unique(fold):
        tr = fold != k
        if train_mask is not None:
            tr &= train_mask
        te = fold == k
        ds = lgb.Dataset(X.loc[tr, feats], target[tr], weight=None if weight is None else weight[tr], free_raw_data=True)
        m = lgb.train(dict(BASE, objective=objective), ds, ROUNDS)
        pred[te] = m.predict(X.loc[te, feats])
    return pred


res = pd.DataFrame({"MVT_ID": X.MVT_ID, "y": y, "d": d, "fold": fold})


def save(name, p, t0):
    res[name] = p.astype("float32")
    res.to_parquet(f"{out}/ablation_oof.parquet", index=False)
    print(f"{name:28s} rmse {np.sqrt(np.mean((p - y) ** 2)):8.2f}  mae {np.mean(np.abs(p - y)):7.2f}  ({time.time() - t0:.0f}s)", flush=True)


# E2 first (the headline comparison), on all 227 features
ALL = FEATS
is_copy = (np.abs(y - d) <= 10)                              # label equals take-off minus schedule
ordinary = ~is_copy & (y >= 0) & (y <= 7200)
t = time.time(); save("direct_all", np.maximum(fit_oof(ALL, y), 0), t)
t = time.time(); n = np.maximum(fit_oof(ALL, y, train_mask=ordinary), 0); save("ordinary_branch", n, t)
t = time.time(); p = fit_oof(ALL, is_copy.astype(float), objective="binary"); res["p_clf"] = p.astype("float32")
save("mix_hard", np.where(p > 0.5, np.maximum(d, 0), n), t)
save("mix_soft", np.maximum(p * d + (1 - p) * n, 0), t)
# mixture weight fitted on squared error: minimise (y - n - q (d - n))^2 = (d - n)^2 (q - (y - n)/(d - n))^2
t = time.time()
gap = d - n
ok = np.isfinite(gap) & (np.abs(gap) > 60)
ratio = np.where(ok, np.clip((y - n) / np.where(ok, gap, 1.0), -0.5, 1.5), 0.0)
w = np.where(ok, np.minimum(gap ** 2, 3600.0 ** 2) / 3600.0 ** 2, 0.0)
q = np.clip(fit_oof(ALL, ratio, train_mask=ok, weight=w), 0, 1); res["p_sse"] = q.astype("float32")
save("mix_sse", np.maximum(q * d + (1 - q) * n, 0), t)

# E1: cumulative feature groups
for i, g in enumerate(ORDER[:-1]):
    feats = [f for f in FEATS if GROUPS[f] in ORDER[: i + 1]]
    t = time.time(); save(f"cum_{g}", np.maximum(fit_oof(feats, y), 0), t)
res["cum_G_queue"] = res["direct_all"]
res.to_parquet(f"{out}/ablation_oof.parquet", index=False)
print("done")
