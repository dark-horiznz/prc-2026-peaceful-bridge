"""Build the final-phase Kaggle notebooks (train once on 2025, predict any ranking file later).

usage: python build_final_nbs.py

Source notebook: research_jump_2026_10_05/kaggle_v26/sorc_v26f (= v24 features: base + METAR + rotation + ADS-B + OPDI +
LOBT window + context; CatBoost mixture: copy detector / direct normal model / residual-on-AOBT model).

Changes against v26f, all needed to serve four months (Jan, Feb, Jun, Jul 2026) with one fixed model:
  * MODE = "train": the 12-month 2025 fit is run once and every booster is SAVED (models/<engine>_<kind>_s<seed>.*),
    together with feature_spec.json (feature order, categorical columns, exact category lists).
  * Rare categories (< RARE_MIN_COUNT) are decided on TRAINING rows only (v26f counted train + ranking rows), and every
    value outside the kept set becomes "RARE"; categories are then fixed to the saved list, so XGBoost category codes
    and CatBoost hashes are identical when another ranking file is scored.
  * MODE = "predict": the same feature code runs on final_ranking.parquet, the saved category lists are applied, the
    saved boosters are loaded (training kernel attached as a kernel source) and rank_components.parquet is written
    for every departure of the ranking file.  No refit, no labels of the ranking months.
Systems: F = CatBoost only, iterations 2600/9000/9000 (v26f); E = XGBoost + CatBoost with the v24a final iterations
(mean best iteration of folds 1-7, 2-8, 3-9 x 1.1, exactly as the v24a notebook computed them).
"""
import copy, json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
SRC = os.path.join(ROOT, "research_jump_2026_10_05", "kaggle_v26", "sorc_v26f", "prc-2026-taxi-out-v26f.ipynb")
nb0 = json.load(open(SRC))
OWNER = "kaggle-account-b"
DATASETS_TRAIN = [f"{OWNER}/prc-2026-datasets", f"{OWNER}/prc-metar-2025-2026", f"{OWNER}/prc-adsb-features-v2",
                  f"{OWNER}/prc-opdi-features", f"{OWNER}/prc-context-features"]

V24A_BEST = {"xgboost": {"detector": [81, 121, 110], "direct": [762, 757, 759], "resid": [759, 777, 759]},
             "catboost": {"detector": [1676, 1736, 1148], "direct": [4996, 4731, 4999], "resid": [4996, 4995, 4998]}}
E_ITERS = {e: {k: int(np.ceil(np.mean(v) * 1.1)) for k, v in d.items()} for e, d in V24A_BEST.items()}
SYSTEMS = {
    "f": dict(engines=["catboost"], iters={"catboost": {"detector": 2600, "direct": 9000, "resid": 9000}},
              maxit='{"catboost": {"reg": 10000, "clf": 4000}'),
    "e": dict(engines=["xgboost", "catboost"], iters=E_ITERS, maxit='{"catboost": {"reg": 5000, "clf": 2500}'),
    # second build of system F with two more seeds; predictions average all four seeds (PRC_SEEDS=0,1,2,3)
    "f2": dict(engines=["catboost"], iters={"catboost": {"detector": 2600, "direct": 9000, "resid": 9000}},
               maxit='{"catboost": {"reg": 10000, "clf": 4000}', seeds="2,3"),
}

RARE_OLD = '''CATS = [c for c in X.columns if c.startswith("c_")]
for c in CATS:
    vc = X[c].value_counts()
    rare = vc.index[vc < RARE_MIN_COUNT]
    if len(rare):
        X.loc[X[c].isin(rare), c] = "RARE"
    X[c] = X[c].astype("category")
'''
RARE_NEW = '''CATS = [c for c in X.columns if c.startswith("c_")]
# final phase: rare levels decided on TRAINING rows only; every other value -> "RARE"; category lists fixed and saved
if MODE != "predict":                     # train and aux modes: decided on training rows (identical in both)
    CAT_LEVELS = {}
    for c in CATS:
        vc = X.loc[X.split == "train", c].value_counts()
        keep = set(vc.index[vc >= RARE_MIN_COUNT].astype(str))
        CAT_LEVELS[c] = sorted(keep | {"RARE"})
else:
    SPEC = json.load(open(find_model_file("feature_spec.json")))
    CAT_LEVELS = SPEC["cat_levels"]
    assert sorted(CAT_LEVELS) == sorted(CATS), "categorical columns differ from the training run"
for c in CATS:
    v = X[c].astype(str)
    v = v.where(v.isin(set(CAT_LEVELS[c])), "RARE")
    X[c] = pd.Categorical(v, categories=CAT_LEVELS[c])
    assert X[c].notna().all(), c
'''
SPEC_SAVE = '''
FEATURE_SPEC = {"FEATS": FEATS, "CATS": CATS, "NUMS": NUMS, "cat_levels": CAT_LEVELS,
                "rare_min_count": RARE_MIN_COUNT, "rank_file": RANK_FILE.name, "mode": MODE}
if MODE == "train":
    json.dump(FEATURE_SPEC, open(MODELS / "feature_spec.json", "w"))
elif MODE == "predict":
    assert SPEC["FEATS"] == FEATS, "feature order differs from the training run"
    assert SPEC["CATS"] == CATS
'''
FIND = '''
def find_model_file(name):
    """Saved artefacts of the training kernel (attached as a kernel source) or a local models directory (PRC_MODELS)."""
    roots = [Path(os.environ["PRC_MODELS"])] if os.environ.get("PRC_MODELS") else []
    roots += [KAGGLE_INPUT] if IN_KAGGLE else []
    for r in roots:
        hits = sorted(r.rglob(name))
        if hits:
            return hits[0]
    raise FileNotFoundError(name)
'''
FINAL_OLD = '''        acc = np.zeros(len(Xrk))
        for s in seeds:
            idx = subsample_idx(mask_t, seed=100 + s)
            t0 = time.time()
            _, (pr,), m = FIT[e](kind, Xtr_all.iloc[idx][FEATS], yt[idx], None, None, [Xrk[FEATS]], s, iters)
            acc += pr / len(seeds)
            log(f"final      {e:9s} {kind_name:8s} seed {s} iters {iters:5d}  ({time.time()-t0:.0f}s)")
            del m; gc.collect()
'''
FINAL_NEW = '''        acc = np.zeros(len(Xrk))
        for s in seeds:
            t0 = time.time()
            ext = "cbm" if e == "catboost" else "ubj"
            fname = f"{e}_{kind_name}_s{s}.{ext}"
            if MODE == "train":
                idx = subsample_idx(mask_t, seed=100 + s)
                _, (pr,), m = FIT[e](kind, Xtr_all.iloc[idx][FEATS], yt[idx], None, None, [Xrk[FEATS]], s, iters)
                m.save_model(str(MODELS / fname))
            else:
                pr = predict_saved(e, kind, find_model_file(fname), Xrk[FEATS])
                m = None
            acc += pr / len(seeds)
            log(f"final      {e:9s} {kind_name:8s} seed {s} iters {iters:5d} {MODE} ({time.time()-t0:.0f}s)")
            del m; gc.collect()
'''
PREDICT_FN = '''
def predict_saved(e, kind, path, Z):
    if e == "catboost":
        from catboost import CatBoostRegressor, CatBoostClassifier, Pool
        m = (CatBoostRegressor() if kind == "reg" else CatBoostClassifier()).load_model(str(path))
        pool = Pool(Z, cat_features=CATS)
        return m.predict(pool) if kind == "reg" else m.predict_proba(pool)[:, 1]
    b = xgb.Booster(); b.load_model(str(path))
    return b.predict(xgb.DMatrix(Z, enable_categorical=True))

'''


def make(tag, cfg):
    nb = copy.deepcopy(nb0)
    cells = nb["cells"]
    code = [i for i, c in enumerate(cells) if c["cell_type"] == "code"]
    src = lambda i: "".join(cells[i]["source"])
    def sub(i, old, new):
        s = src(i); assert s.count(old) == 1, (i, old[:60]); cells[i]["source"] = s.replace(old, new)
    # config
    c0 = src(code[0])
    c0 += (f'\nMODE = os.environ.get("PRC_MODE", "train")   # "train" (fit + save) or "predict" (load + score)\n'
           f'ENGINES = {cfg["engines"]!r}\nFINAL_ITERS = {cfg["iters"]!r}\nKERNEL_TAG = "final-{tag}"\nVERSION = 29\n'
           f'FINAL_SEEDS = tuple(int(x) for x in os.environ.get("PRC_SEEDS", "{cfg.get("seeds", "0,1")}").split(","))\n'
           'if SMOKE:\n    FINAL_ITERS = {e: {k: 20 for k in v} for e, v in FINAL_ITERS.items()}\n')
    cells[code[0]]["source"] = c0
    # setup: optional CPU thread cap for local runs (PRC_NCPU); Kaggle unchanged
    isetup = [i for i in code if "N_CPU = os.cpu_count() or 2" in src(i)][0]
    sub(isetup, "N_CPU = os.cpu_count() or 2", 'N_CPU = int(os.environ.get("PRC_NCPU", 0)) or os.cpu_count() or 2')
    # data: predict mode scores the final ranking file
    idata = [i for i in code if 'RANK_FILE = one("ranking.parquet")[0]' in src(i)][0]
    sub(idata, 'RANK_FILE = one("ranking.parquet")[0]\nTEMPLATE_FILE = one("submitting.parquet")[0]',
        'RANK_FILE = one("ranking.parquet" if MODE == "train" else "final_ranking.parquet")[0]\n'
        'TEMPLATE_FILE = one("submitting.parquet" if MODE == "train" else "final_submitting.parquet")[0]')
    sub(idata, 'if IN_KAGGLE and sorted(KAGGLE_INPUT.rglob("ranking.parquet")):',
        'if IN_KAGGLE and sorted(KAGGLE_INPUT.rglob("ranking.parquet" if MODE == "train" else "final_ranking.parquet")):')
    cells[idata]["source"] = src(idata) + FIND
    # engines cell: iteration caps of the system
    ieng = [i for i in code if "MAXIT = {" in src(i) and "def fit_catboost" in src(i)][0]
    sub(ieng, 'MAXIT = {"catboost": {"reg": 10000, "clf": 4000}', 'MAXIT = ' + cfg["maxit"])
    cells[ieng]["source"] = src(ieng) + PREDICT_FN
    # features: training-row rare map + fixed category lists + saved spec
    ifeat = [i for i in code if RARE_OLD in src(i)][0]
    sub(ifeat, RARE_OLD, RARE_NEW)
    sub(ifeat, "assert RK.sum() == 344841, RK.sum()",
        "assert RK.sum() == len(pd.read_parquet(TEMPLATE_FILE)), RK.sum()   # every departure of the ranking template")
    cells[ifeat]["source"] = src(ifeat) + SPEC_SAVE
    # pipeline: save boosters / load them
    ipipe = [i for i in code if FINAL_OLD in src(i)][0]
    sub(ipipe, "len(sub) == len(template) == 344841", "len(sub) == len(template)")
    sub(ipipe, "len(back) == 344841", "len(back) == len(template)")
    sub(ipipe, FINAL_OLD, FINAL_NEW)
    for c in cells:
        if c["cell_type"] == "code":
            c["outputs"] = []; c["execution_count"] = None
    cells.insert(0, {"cell_type": "markdown", "metadata": {}, "source": [
        f"# PRC 2026 taxi-out · final phase · system {tag.upper()}\n",
        "Train once on the twelve 2025 months and save every model (`MODE=train`), then score any ranking file with the same "
        "feature code and the saved models (`MODE=predict`, training kernel attached). See final_2026_10_10/README.md.\n"]})
    for mode in ("train", "predict"):
        nbm = copy.deepcopy(nb)
        ccells = [c for c in nbm["cells"] if c["cell_type"] == "code"]
        ccells[0]["source"] = "".join(ccells[0]["source"]).replace('MODE = os.environ.get("PRC_MODE", "train")',
                                                                     f'MODE = os.environ.get("PRC_MODE", "{mode}")')
        name = f"prc-2026-final-{mode}-{tag}"
        d = os.path.join(HERE, name); os.makedirs(d, exist_ok=True)
        json.dump(nbm, open(os.path.join(d, name + ".ipynb"), "w"), indent=1)
        meta = {"id": f"{OWNER}/{name}", "title": name, "code_file": name + ".ipynb", "language": "python",
                "kernel_type": "notebook", "is_private": True, "enable_gpu": mode == "train", "enable_internet": True,
                "dataset_sources": DATASETS_TRAIN, "competition_sources": [],
                "kernel_sources": [f"{OWNER}/prc-2026-final-train-{tag}"] if mode == "predict" else []}
        if mode == "train":
            meta["machine_shape"] = "NvidiaTeslaT4"
        json.dump(meta, open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)
        print("wrote", d)


for tag, cfg in SYSTEMS.items():
    make(tag, cfg)
print("E final iterations:", E_ITERS)
