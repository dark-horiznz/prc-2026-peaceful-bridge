"""Build the final-phase auxiliary-head notebooks on the final ranking file (Jan + Feb + Jun + Jul 2026):

  prc-2026-final-kumo-d{a,b} : Kumo Tabular (NVIDIA sdm, KumoTabular large) in-context normal-taxi head, per airport,
                               context 30,000 ordinary 2025 rows season-weighted to the query month, 3 estimators
                               (recipe of research_jump_2026_10_05/kaggle_kumo2)  -> kumo_rank.parquet (MVT_ID, n_kumo)
  prc-2026-final-kumo-r{a,b} : same model on the residual target clip(y,0,7200) - (T - AOBT_3) for gated rows
                               (0 < T - AOBT_3 <= 3600) (recipe of research_jump_2026_10_05/kaggle_kumo3, mode resid)
                               -> kumo_rank.parquet (MVT_ID, n_kumo = AOBT gap + predicted residual)
  prc-2026-final-ag          : AutoGluon 1.6.3 LightGBM-XT (extra trees) normal-taxi head fitted on all 2025 ordinary rows
                               (recipe of research_automl_2026_10_07/ag_cell.py, only the model the blend uses)
                               -> ag_rank.parquet (MVT_ID, n_LightGBMXT)
Feature cells: the final notebook in MODE "aux" (= training-row rare-category map, final ranking file), so every head
sees exactly the base model's feature values.  The only change to the Kumo cell: ranking queries cover every month of
the ranking file instead of the two validation months.
"""
import copy, json, os, re
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
BASE = json.load(open(os.path.join(HERE, "prc-2026-final-train-f", "prc-2026-final-train-f.ipynb")))
OWNER = os.environ.get("PRC_KAGGLE_OWNER", "kaggle-account-b")
FINAL_DATASETS = [f"{OWNER}/prc-2026-final-data", f"{OWNER}/prc-metar-2025-2026", f"{OWNER}/prc-adsb-features-final",
                  f"{OWNER}/prc-opdi-features-final", f"{OWNER}/prc-context-features-final"]
src = lambda c: "".join(c["source"])
code = [src(c) for c in BASE["cells"] if c["cell_type"] == "code"]
keep = []
for s in code:
    if "MODEL ENGINES" in s:
        break
    keep.append(s)
assert "add_context_features(X)" in keep[-1] and keep[0].startswith("# ===================== CONFIG")
keep[0] = keep[0].replace('MODE = os.environ.get("PRC_MODE", "train")', 'MODE = os.environ.get("PRC_MODE", "aux")')
assert 'MODE = os.environ.get("PRC_MODE", "aux")' in keep[0]

# Kumo pieces from the original generators (unchanged code, imported by exec as kaggle_kumo3 does)
ns = {"__file__": os.path.join(ROOT, "research_jump_2026_10_05", "kaggle_kumo2", "build_kumo2.py")}
exec(open(ns["__file__"]).read().split("def make(tag, airports):")[0], ns)
kumo_setup, old_kumo = ns["kumo_setup"], ns["old_kumo"]
k = old_kumo.replace("_model = None", "WORK = OUT\n_model = None", 1)
a = "airports = [a for a in AIRPORT_ORDER if a in set(X.apt.unique())] + sorted(set(X.apt.unique()) - set(AIRPORT_ORDER))"
assert a in k; k = k.replace(a, "airports = [a for a in AIRPORT_ORDER if a in set(X.apt.unique())]   # this kernel's share only")
a = "        for tm in HOLDOUT_MONTHS:"
assert a in k; k = k.replace(a, "        for tm in (HOLDOUT_MONTHS if phase == \"holdout\" else RANK_MONTHS):   # final phase: every ranking month")
KUMO_DIRECT = k
r = k
a1 = "ORD = (X.is_fill == 0) & (X.y <= NORMAL_CAP) & (X.split == \"train\")"
assert a1 in r; r = r.replace(a1, a1 + "\nGATE = (X.aobt_missing == 0) & (X.g_AOBT > 0) & (X.g_AOBT <= 3600)\nORD = ORD & GATE")
a2 = 'df["target"] = np.r_[np.clip(ctx.y.to_numpy(), 0, NORMAL_CAP), np.full(len(qry), np.nan)]'
assert a2 in r; r = r.replace(a2, 'df["target"] = np.r_[np.clip(np.clip(ctx.y.to_numpy(), 0, NORMAL_CAP) - ctx.g_AOBT.to_numpy(), -3000, 3000), np.full(len(qry), np.nan)]')
a3 = 'qry = X[(X.split == "rank") & (X.apt == apt) & (X.mo == tm)]'
assert a3 in r; r = r.replace(a3, 'qry = X[(X.split == "rank") & (X.apt == apt) & (X.mo == tm) & GATE]')
a4 = 'o["n_kumo"] = mean;'
assert a4 in r; r = r.replace(a4, 'o["n_kumo"] = qry.g_AOBT.to_numpy() + mean;')   # residual head reported on the taxi scale
assert "seed=1000 * tm + len(apt)" in r
r = r.replace("seed=1000 * tm + len(apt)", "seed=1000 * tm + len(apt) + 11")      # seed offset of kumo3ra / kumo3rb
KUMO_RESID = r
AG_CELL = open(os.path.join(ROOT, "research_automl_2026_10_07", "ag_cell.py")).read()
a5 = AG_CELL[AG_CELL.index("HP = {"):AG_CELL.index("predictor = TabularPredictor(")]
AG_CELL = AG_CELL.replace(a5, 'HP = {"GBM": [{"extra_trees": True, "ag_args": {"name_suffix": "XT"}, "ag_args_fit": cap(AG_CAPS["GBMXT"])}]}\n')
INSTALL_AG = '''# ===================== INSTALL (before any boosting library is imported) =====================
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "autogluon.tabular[lightgbm,catboost,fastai]==1.6.3",
                "xgboost>=2.1.1,<3.4"], check=True)   # install line of the 7 Oct AutoGluon kernels (worked on Kaggle)
'''


def strip_boosters(s):
    for line in ['cb = ensure("catboost", "catboost")\n', 'xgb = ensure("xgboost", "xgboost>=2.0")\n', 'lgb = ensure("lightgbm", "lightgbm")\n']:
        assert line in s, line
        s = s.replace(line, "")
    return s.replace('log(f"python {platform.python_version()} | pandas {pd.__version__} | catboost {cb.__version__} | xgboost {xgb.__version__} | lightgbm {lgb.__version__}")',
                     'log(f"python {platform.python_version()} | pandas {pd.__version__}")')


def write(name, cells, gpu):
    nb = copy.deepcopy(BASE)
    nb["cells"] = [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s} for s in cells]
    d = os.path.join(HERE, name); os.makedirs(d, exist_ok=True)
    json.dump(nb, open(os.path.join(d, name + ".ipynb"), "w"), indent=1)
    meta = {"id": f"{OWNER}/{name}", "title": name, "code_file": name + ".ipynb", "language": "python", "kernel_type": "notebook",
            "is_private": True, "enable_gpu": gpu, "enable_internet": True, "dataset_sources": FINAL_DATASETS,
            "competition_sources": [], "kernel_sources": []}
    if gpu:
        meta["machine_shape"] = "NvidiaTeslaT4"
    json.dump(meta, open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)
    print("wrote", d)


SPLIT = {"a": ["LIRF", "LTFM", "EGLL", "LFPG", "LEBL"], "b": ["EDDF", "LEMD", "EHAM", "EDDM", "LSZH"]}
for kind, cell in (("d", KUMO_DIRECT), ("r", KUMO_RESID)):
    for part, apts in SPLIT.items():
        cells = list(keep)
        cells[0] += f'''
# ---- Kumo final-phase settings ----
KUMO_SIZE = "large"; CTX = 30000; N_EST = 3; QUERY_BATCH = 8192; SEASON_TAU = 2.0
TIME_BUDGET_MIN = 690
AIRPORT_ORDER = {apts!r}
RUN_VALIDATION = False; RUN_TEST = True
if SMOKE:
    KUMO_SIZE, CTX, N_EST, QUERY_BATCH = "small", 1500, 1, 512
'''
        cells[1] = strip_boosters(cells[1])
        cells.append(kumo_setup)
        cells.append("RANK_MONTHS = sorted(int(m) for m in X.loc[X.split == 'rank', 'mo'].unique())\nlog('ranking months', RANK_MONTHS)\n" + cell)
        cells.append("log('done; files:', sorted(p.name for p in OUT.glob('*')))\n")
        write(f"prc-2026-final-kumo-{kind}{part}", cells, True)
cells = list(keep)
cells[0] += '''
# ---- AutoGluon final-phase settings ----
AG_MODE = "full"; AG_SEED = 0
AG_TIME_MIN = 600
AG_CAPS = {"GBMXT": 180}
'''
cells.insert(0, INSTALL_AG)
cells[2] = strip_boosters(cells[2])
cells.append(AG_CELL)
write("prc-2026-final-ag", cells, False)

# ---- Kumo LIRF schedule-copy classifier (research_jump_2026_10_05/kaggle_kumo3 mode 'clf'), ranking rows only ----
# The out-of-fold part is not rerun (its only use was choosing the 0.3 logit-mixing weight, which stays fixed); ranking
# queries are scored per ranking month with the context season-weighted to that month.
ns3 = {"__file__": os.path.join(ROOT, "research_jump_2026_10_05", "kaggle_kumo3", "build_kumo3.py")}
src3 = open(ns3["__file__"]).read()
CLF = src3[src3.index("CLF = r'''") + len("CLF = r'''"):]
CLF = CLF[:CLF.index("'''")]
a6 = 'FOLDS = [(1, 7), (2, 8), (3, 9), (4, 10), (5, 11), (6, 12)]'
assert a6 in CLF; CLF = CLF.replace(a6, 'FOLDS = []   # final phase: ranking rows only')
a7 = '''qr = L[L.split == "rank"]
if SMOKE: qr = qr.iloc[:300]
q = run_clf(LTR, qr, (1, 7), 4242, "rank")
o = qr[["MVT_ID"]].copy(); o["q0"] = q[:, 0]; o["q1"] = q[:, 1]; o.to_parquet(WORK / "kumo_copy_rank.parquet", index=False)
oof = pd.concat(parts)
from sklearn.metrics import roc_auc_score
log("P(copy)=q1 AUC vs copy flag", round(roc_auc_score(oof.is_fill, oof.q1), 4), "| mean q1", round(oof.q1.mean(), 4), "vs copy rate", round(oof.is_fill.mean(), 4))'''
assert a7 in CLF, "clf rank block changed"
CLF = CLF.replace(a7, '''outs = []
for tm in RANK_MONTHS:
    qr = L[(L.split == "rank") & (L.mo == tm)]
    if SMOKE: qr = qr.iloc[:300]
    q = run_clf(LTR, qr, (tm,), 4242 + tm, f"rank m{tm:02d}")
    o = qr[["MVT_ID"]].copy(); o["q0"] = q[:, 0]; o["q1"] = q[:, 1]; outs.append(o)
    pd.concat(outs).to_parquet(WORK / "kumo_copy_rank.parquet", index=False)''')
cells = list(keep)
cells[0] += '''
# ---- Kumo copy-classifier final-phase settings ----
KUMO_SIZE = "large"; CTX = 40000; N_EST = 4; QUERY_BATCH = 8192; SEASON_TAU = 2.0
if SMOKE:
    KUMO_SIZE, CTX, N_EST, QUERY_BATCH = "small", 1500, 1, 512
'''
cells[1] = strip_boosters(cells[1])
cells.append(kumo_setup)
cells.append("RANK_MONTHS = sorted(int(m) for m in X.loc[X.split == 'rank', 'mo'].unique())\nlog('ranking months', RANK_MONTHS)\n" + CLF)
write("prc-2026-final-kumo-c", cells, True)

# ---- validation of the heads on February + June 2025 (held out from fit / context), public ranking file -------------
# Same cells; MODE "train" data path (12 training months + the public ranking file), holdout months (2, 6).
VAL_DATASETS = [f"{OWNER}/prc-2026-datasets", f"{OWNER}/prc-metar-2025-2026", f"{OWNER}/prc-adsb-features-v2",
                f"{OWNER}/prc-opdi-features", f"{OWNER}/prc-context-features"]
vkeep = list(keep); vkeep[0] = vkeep[0].replace('MODE = os.environ.get("PRC_MODE", "aux")', 'MODE = os.environ.get("PRC_MODE", "train")')
cells = list(vkeep)
cells[0] += '''
# ---- Kumo direct head, validation on Feb + Jun 2025 ----
KUMO_SIZE = "large"; CTX = 30000; N_EST = 3; QUERY_BATCH = 8192; SEASON_TAU = 2.0
TIME_BUDGET_MIN = 690
AIRPORT_ORDER = ["LIRF", "LTFM", "EGLL", "LFPG", "LEBL", "EDDF", "LEMD", "EHAM", "EDDM", "LSZH"]
HOLDOUT_MONTHS = (2, 6)
RUN_VALIDATION = True; RUN_TEST = False
if SMOKE:
    KUMO_SIZE, CTX, N_EST, QUERY_BATCH = "small", 1500, 1, 512
'''
cells[1] = strip_boosters(cells[1])
cells.append(kumo_setup)
cells.append("RANK_MONTHS = []\n" + KUMO_DIRECT)
cells.append("log('done; files:', sorted(p.name for p in OUT.glob('*')))\n")
FINAL_DATASETS_SAVED = FINAL_DATASETS; FINAL_DATASETS = VAL_DATASETS
write("prc-2026-valid-kumo-fj", cells, True)
cells = list(vkeep)
cells[0] += '''
# ---- AutoGluon LightGBM-XT, validation on Feb + Jun 2025 ----
AG_MODE = "holdout"; AG_SEED = 0
AG_TIME_MIN = 600
AG_CAPS = {"GBMXT": 180}
'''
cells.insert(0, INSTALL_AG)
cells[2] = strip_boosters(cells[2])
ag_val = AG_CELL.replace('JJ = X.mo.isin([1, 7]).to_numpy()', 'JJ = X.mo.isin([2, 6]).to_numpy()   # holdout months of this validation')
assert ag_val != AG_CELL
cells.append(ag_val)
write("prc-2026-valid-ag-fj", cells, False)
FINAL_DATASETS = FINAL_DATASETS_SAVED
