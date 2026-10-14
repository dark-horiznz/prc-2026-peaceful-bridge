"""AutoML notebooks on the v24 feature set (base + weather/rotation + ADS-B v2 + OPDI + LOBT window + context features).
Same normal-branch task and row protocol as Kumo v2 and TabM (target clip(y,0,7200), copies and y>7200 excluded):
  holdout kernels: fit on the 10 non-Jan/Jul months of 2025 -> predict all Jan+Jul 2025 rows (+ 2026 rows)
  full kernels   : fit on all 12 months -> predict the 2026 ranking rows
Feature cells are copied verbatim from the v24a base notebook (everything before MODEL ENGINES).
  ag-h / ag-f   : AutoGluon 1.6.3 (LightGBM x3, CatBoost, XGBoost, NN torch, FastAI, ExtraTrees, RandomForest + weighted ensemble)
  lama-h/lama-f : LightAutoML 0.4.2 (linear, LightGBM, CatBoost, tuned LightGBM; month-pair CV folds)"""
import json, copy, os
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..")
V24 = json.load(open(os.path.join(ROOT, "research_jump_2026_10_05", "kaggle_v24", "v24a", "prc-2026-taxi-out-v24a.ipynb")))
src = lambda c: "".join(c["source"])
keep = []
for c in [c for c in V24["cells"] if c["cell_type"] == "code"]:
    s = src(c)
    if "MODEL ENGINES" in s: break
    keep.append(s)
assert "FEATURES" in keep[-1] and "add_context_features(X)" in keep[-1]
assert keep[0].startswith("# ===================== CONFIG")

INSTALL_AG = '''# ===================== INSTALL (before any boosting library is imported) =====================
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "autogluon.tabular[lightgbm,catboost,fastai]==1.6.3",
                "xgboost>=2.1.1,<3.4"], check=True)   # GPU-enabled PyPI xgboost inside AutoGluon's supported range
'''
INSTALL_LAMA = '''# ===================== INSTALL (before any boosting library is imported) =====================
# lightautoml 0.4.2 pins statsmodels<=0.14.0 (no Python 3.13 wheel); install it without pins and keep the image's torch/statsmodels
import subprocess, sys
import torch as _t
_tv = _t.__version__.split("+")[0]; del _t
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "lightautoml==0.4.2", "autowoe"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "optuna", "holidays", "cmaes", "json2html", "tabicl",
                f"torch=={_tv}"], check=True)
'''
AG_CELL = open(os.path.join(HERE, "ag_cell.py")).read()
LAMA_CELL = open(os.path.join(HERE, "lama_cell.py")).read()
AG_CAPS = {"GBM": 70, "GBMXT": 55, "GBMLarge": 80, "CAT": 90, "XGB": 60, "NN_TORCH": 60, "FASTAI": 60, "XT": 40, "RF": 40}   # CPU kernels (GPU quota used up)

def make(tag, kind, mode, owner, gpu):
    cells = list(keep)
    cells[0] = cells[0] + (f'''
# ---- AutoML settings ----
AG_MODE = "{mode}"; AG_SEED = 0
AG_TIME_MIN = 600                  # AutoGluon fit budget (Kaggle session limit 12 h)
AG_CAPS = {AG_CAPS!r}   # per-model minute caps
''' if kind == "ag" else f'''
# ---- AutoML settings ----
LAMA_MODE = "{mode}"
LAMA_TIME_MIN = 600; LAMA_TUNE_MIN = 75
LAMA_ALGOS = [["linear_l2", "lgb", "cb", "lgb_tuned"]]
''')
    cells.insert(0, INSTALL_AG if kind == "ag" else INSTALL_LAMA)
    cells.append(AG_CELL if kind == "ag" else LAMA_CELL)
    nb = copy.deepcopy(V24)
    nb["cells"] = [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s} for s in cells]
    name = f"prc-2026-automl-{tag}"
    d = os.path.join(HERE, "kaggle", tag); os.makedirs(d, exist_ok=True)
    json.dump(nb, open(os.path.join(d, name + ".ipynb"), "w"), indent=1)
    meta = {"id": f"{owner}/{name}", "title": name, "code_file": name + ".ipynb", "language": "python", "kernel_type": "notebook",
            "is_private": True, "enable_gpu": gpu, "enable_internet": True,
            "dataset_sources": [f"{owner}/prc-2026-datasets", f"{owner}/prc-metar-2025-2026", f"{owner}/prc-adsb-features-v2",
                                f"{owner}/prc-opdi-features", f"{owner}/prc-context-features"], "competition_sources": [], "kernel_sources": []}
    if gpu:
        meta["machine_shape"] = "NvidiaTeslaT4"
    json.dump(meta, open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)
    print("wrote", d)

if __name__ == "__main__":
    make("ag-h", "ag", "holdout", "kaggle-account-b", False)
    make("ag-f", "ag", "full", "kaggle-account-b", False)
    make("lama-h", "lama", "holdout", "kaggle-account-b", False)
    make("lama-f", "lama", "full", "kaggle-account-b", False)
