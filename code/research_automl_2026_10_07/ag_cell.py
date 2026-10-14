# ===================== AUTOGLUON: normal-branch model (v24 features) =====================
# Same task as Kumo v2 / TabM: target clip(y, 0, NORMAL_CAP) on ordinary train rows (no schedule copy, y <= cap).
# AG_MODE 'holdout': fit on the 10 non-Jan/Jul months of 2025 -> predict every Jan+Jul 2025 departure (gate test) + the 2026 rows
# AG_MODE 'full'   : fit on all 12 months -> predict the 2026 ranking rows
# No bagging/stacking: models early-stop on a day-grouped 4 % tuning split; WeightedEnsemble_L2 is fitted on that split.
# Expects from the feature cells: X, FEATS, CATS, TR, RK, NORMAL_CAP, OUT, GPU, N_GPU, N_CPU, SMOKE, log.
import re
from autogluon.tabular import TabularPredictor
T_AG = time.time()
AG_DIR = Path(os.environ.get("PRC_AG_DIR", "/tmp/ag_models"))
shutil.rmtree(AG_DIR, ignore_errors=True)

y_all = X.y.to_numpy(dtype="float64")
ORD = TR & (X.is_fill.to_numpy() == 0) & (y_all <= NORMAL_CAP)
JJ = X.mo.isin([1, 7]).to_numpy()
if AG_MODE == "holdout":
    fit = ORD & ~JJ
    qsets = {"holdout": TR & JJ, "rank": RK}
else:
    fit = ORD
    qsets = {"rank": RK}
fit_idx = np.flatnonzero(fit)
rng = np.random.default_rng(AG_SEED)
if SMOKE:
    fit_idx = np.sort(rng.choice(fit_idx, min(len(fit_idx), 60000), replace=False))
    qsets = {k: v & (rng.random(len(v)) < 0.02) for k, v in qsets.items()}
day = X.period.to_numpy()[fit_idx].astype("int64") * 1000 + X.doy.to_numpy()[fit_idx].astype("int64")
grp = np.unique(day)
es = np.isin(day, rng.choice(grp, max(2, int(0.04 * len(grp))), replace=False))
def frame(idx):
    d = X.iloc[idx][FEATS].copy()
    d["target"] = np.clip(y_all[idx], 0, NORMAL_CAP).astype("float32")
    return d
train, tune = frame(fit_idx[~es]), frame(fit_idx[es])
log(f"AutoGluon {AG_MODE}: train {len(train):,}  tuning {len(tune):,}  features {len(FEATS)}  queries " +
    ", ".join(f"{k} {v.sum():,}" for k, v in qsets.items()))

G = 1 if GPU else 0
SCALE = 0.02 if SMOKE else 1.0
def cap(minutes, **kw):
    return {"max_time_limit": max(30, int(minutes * 60 * SCALE)), **kw}
HP = {
    "GBM": [
        {"ag_args_fit": cap(AG_CAPS["GBM"])},
        {"extra_trees": True, "ag_args": {"name_suffix": "XT"}, "ag_args_fit": cap(AG_CAPS["GBMXT"])},
        {"learning_rate": 0.03, "num_leaves": 128, "feature_fraction": 0.9, "min_data_in_leaf": 5,
         "ag_args": {"name_suffix": "Large", "priority": 0}, "ag_args_fit": cap(AG_CAPS["GBMLarge"])},
    ],
    "CAT": {"ag_args_fit": cap(AG_CAPS["CAT"], num_gpus=G)},
    "XGB": {"ag_args_fit": cap(AG_CAPS["XGB"], num_gpus=G)},
    "NN_TORCH": {"ag_args_fit": cap(AG_CAPS["NN_TORCH"], num_gpus=G)},
    "FASTAI": {"ag_args_fit": cap(AG_CAPS["FASTAI"], num_gpus=G)},
    "XT": {"max_features": 0.5, "ag_args_fit": cap(AG_CAPS["XT"])},
    "RF": {"max_features": 0.33, "ag_args_fit": cap(AG_CAPS["RF"])},
}
predictor = TabularPredictor(label="target", problem_type="regression", eval_metric="root_mean_squared_error",
                             path=str(AG_DIR), verbosity=2)
predictor.fit(train, tuning_data=tune, hyperparameters=HP, time_limit=int(AG_TIME_MIN * 60 * SCALE) + (120 if SMOKE else 0),
              num_bag_folds=0, num_stack_levels=0, keep_only_best=False, save_space=True,
              num_cpus=N_CPU, num_gpus=N_GPU if GPU else 0)
del train; gc.collect()
lb = predictor.leaderboard(tune, silent=True)
lb.to_csv(OUT / f"ag_leaderboard_{AG_MODE}.csv", index=False)
print(lb[["model", "score_test", "score_val", "fit_time", "pred_time_test"]].to_string())
REPORT = {"mode": AG_MODE, "smoke": SMOKE, "n_train": int((~es).sum()), "n_tune": int(es.sum()),
          "leaderboard": lb[["model", "score_val", "fit_time"]].to_dict("records")}
try:
    ens = predictor._trainer.load_model(predictor.model_best)
    REPORT["ensemble_weights"] = {k: float(v) for k, v in ens._get_model_weights().items()}
    log("ensemble weights", REPORT["ensemble_weights"])
except Exception as e:
    log("could not read ensemble weights:", repr(e))
models = predictor.model_names()
safe = lambda m: re.sub(r"[^A-Za-z0-9]+", "_", m)
for name, q in qsets.items():
    qi = np.flatnonzero(q)
    o = pd.DataFrame({"MVT_ID": X.MVT_ID.to_numpy()[qi]})
    for s in range(0, len(qi), 100000):                 # chunks keep memory flat
        part = X.iloc[qi[s:s + 100000]][FEATS]
        pm = predictor.predict_multi(part, models=models)
        for m, v in pm.items():
            o.loc[o.index[s:s + 100000], "n_" + safe(m)] = np.asarray(v, dtype="float32")
    o["n_ag"] = o["n_" + safe(predictor.model_best)]
    o.to_parquet(OUT / f"ag_{name}.parquet", index=False)
    log(f"wrote ag_{name}.parquet {o.shape}")
    if name == "holdout":
        h = o.assign(y=y_all[qi], apt=X.apt.to_numpy()[qi], is_fill=X.is_fill.to_numpy()[qi])
        ok = (h.is_fill == 0) & (h.y <= NORMAL_CAP)
        yc = np.clip(h.y[ok], 0, NORMAL_CAP)
        REPORT["holdout_ordinary_rmse"] = {c: float(np.sqrt(np.mean((yc - h[c][ok]) ** 2))) for c in o.columns if c.startswith("n_")}
        REPORT["holdout_by_airport_n_ag"] = h[ok].assign(e=(yc - h.n_ag[ok]) ** 2).groupby("apt").e.mean().pow(.5).round(1).to_dict()
        log("holdout ordinary RMSE", {k: round(v, 2) for k, v in REPORT["holdout_ordinary_rmse"].items()})
        log("by airport (ensemble)", REPORT["holdout_by_airport_n_ag"])
REPORT["minutes"] = round((time.time() - T_AG) / 60, 1)
json.dump(REPORT, open(OUT / f"ag_report_{AG_MODE}.json", "w"), indent=1, default=float)
log("done; files:", sorted(p.name for p in OUT.glob("*")))
