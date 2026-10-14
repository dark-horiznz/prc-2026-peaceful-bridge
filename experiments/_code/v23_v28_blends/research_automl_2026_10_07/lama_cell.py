# ===================== LIGHTAUTOML: normal-branch model (v24 features) =====================
# Same task and row sets as the AutoGluon kernels. Cross-validation folds are month pairs (1,7) (2,8) ... (6,12),
# so LightAutoML's out-of-fold blend weights are chosen across months, like our own pipeline.
# LAMA_MODE 'holdout': fit on the 10 non-Jan/Jul months -> predict Jan+Jul 2025 + the 2026 rows; 'full': 12 months -> 2026 rows.
# Expects from the feature cells: X, FEATS, CATS, TR, RK, NORMAL_CAP, OUT, GPU, N_CPU, SMOKE, log.
from lightautoml.automl.presets.tabular_presets import TabularAutoML
from lightautoml.tasks import Task
import torch
T_LA = time.time()
y_all = X.y.to_numpy(dtype="float64")
ORD = TR & (X.is_fill.to_numpy() == 0) & (y_all <= NORMAL_CAP)
JJ = X.mo.isin([1, 7]).to_numpy()
if LAMA_MODE == "holdout":
    fit = ORD & ~JJ
    qsets = {"holdout": TR & JJ, "rank": RK}
else:
    fit = ORD
    qsets = {"rank": RK}
fit_idx = np.flatnonzero(fit)
rng = np.random.default_rng(0)
if SMOKE:
    fit_idx = np.sort(rng.choice(fit_idx, min(len(fit_idx), 60000), replace=False))
    qsets = {k: v & (rng.random(len(v)) < 0.02) for k, v in qsets.items()}
pair = {m: i for i, p in enumerate([(1, 7), (2, 8), (3, 9), (4, 10), (5, 11), (6, 12)]) for m in p}
def lframe(idx):                                       # LightAutoML wants plain object columns, not pandas categoricals
    d = X.iloc[idx][FEATS].copy()
    for c in CATS:
        d[c] = d[c].astype(str).astype(object)
    return d
train = lframe(fit_idx)
train["target"] = np.clip(y_all[fit_idx], 0, NORMAL_CAP).astype("float32")
fo = pd.Series(X.mo.to_numpy()[fit_idx]).map(pair)
train["fold"] = fo.map({v: i for i, v in enumerate(sorted(fo.unique()))}).to_numpy()
log(f"LightAutoML {LAMA_MODE}: train {len(train):,}  folds {sorted(train.fold.unique())}  features {len(FEATS)}")
roles = {"target": "target", "folds": "fold", "category": CATS}
gpu = "0" if (GPU and torch.cuda.is_available()) else None
automl = TabularAutoML(task=Task("reg", loss="mse", metric="mse"), timeout=int(LAMA_TIME_MIN * 60 * (0.05 if SMOKE else 1)),
                       cpu_limit=N_CPU, gpu_ids=gpu,
                       general_params={"use_algos": LAMA_ALGOS},
                       reader_params={"n_jobs": N_CPU, "random_state": 42, "advanced_roles": False},
                       tuning_params={"max_tuning_time": int(LAMA_TUNE_MIN * 60 * (0.05 if SMOKE else 1))})
oof = automl.fit_predict(train, roles=roles, verbose=2)
oo = oof.data[:, 0]
okk = ~np.isnan(oo)
log(f"OOF RMSE (month-pair folds) {np.sqrt(np.mean((oo[okk] - train.target.to_numpy()[okk]) ** 2)):.2f}")
REPORT = {"mode": LAMA_MODE, "smoke": SMOKE, "n_train": len(train), "oof_rmse": float(np.sqrt(np.mean((oo[okk] - train.target.to_numpy()[okk]) ** 2)))}
try:
    REPORT["structure"] = automl.create_model_str_desc()
    print(REPORT["structure"])
except Exception as e:
    log("no model description:", repr(e))
pd.DataFrame({"MVT_ID": X.MVT_ID.to_numpy()[fit_idx], "oof_lama": oo.astype("float32")}).to_parquet(OUT / f"lama_oof_{LAMA_MODE}.parquet", index=False)
del train; gc.collect()
for name, q in qsets.items():
    qi = np.flatnonzero(q)
    preds = []
    for s in range(0, len(qi), 100000):
        preds.append(automl.predict(lframe(qi[s:s + 100000])).data[:, 0])
    o = pd.DataFrame({"MVT_ID": X.MVT_ID.to_numpy()[qi], "n_lama": np.concatenate(preds).astype("float32")})
    o.to_parquet(OUT / f"lama_{name}.parquet", index=False)
    log(f"wrote lama_{name}.parquet {o.shape}")
    if name == "holdout":
        h = o.assign(y=y_all[qi], apt=X.apt.to_numpy()[qi], is_fill=X.is_fill.to_numpy()[qi])
        ok = (h.is_fill == 0) & (h.y <= NORMAL_CAP)
        e = np.clip(h.y[ok], 0, NORMAL_CAP) - h.n_lama[ok]
        REPORT["holdout_ordinary_rmse"] = float(np.sqrt(np.mean(e ** 2)))
        REPORT["holdout_by_airport"] = (e ** 2).groupby(h.apt[ok]).mean().pow(.5).round(1).to_dict()
        log("holdout ordinary RMSE", round(REPORT["holdout_ordinary_rmse"], 2), REPORT["holdout_by_airport"])
REPORT["minutes"] = round((time.time() - T_LA) / 60, 1)
json.dump(REPORT, open(OUT / f"lama_report_{LAMA_MODE}.json", "w"), indent=1, default=str)
log("done; files:", sorted(p.name for p in OUT.glob("*")))
