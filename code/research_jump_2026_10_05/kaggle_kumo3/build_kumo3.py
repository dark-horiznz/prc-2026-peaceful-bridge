"""Kumo v3 notebooks (built on kumo2's generator):
  mode 'reg' : regression ensemble member (N_EST, CTX, seed offset configurable) for a set of airports -> kumo_holdout / kumo_rank
  mode 'clf' : LIRF schedule-copy classifier, in-context, out-of-fold for all six month-pair folds + 2026 rows
               -> kumo_copy_oof.parquet (MVT_ID, fold, p_kumo) / kumo_copy_rank.parquet (MVT_ID, p_kumo)."""
import json, os, sys, importlib.util
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("k2", os.path.join(HERE, "..", "kaggle_kumo2", "build_kumo2.py"))
src2 = open(os.path.join(HERE, "..", "kaggle_kumo2", "build_kumo2.py")).read().split("def make(tag, airports):")[0]
ns = {"__file__": os.path.join(HERE, "..", "kaggle_kumo2", "build_kumo2.py")}
exec(src2, ns)                       # keep, kumo_setup, old_kumo, rep, V24 ...
keep, kumo_setup, old_kumo, rep, V24 = ns["keep"], ns["kumo_setup"], ns["old_kumo"], ns["rep"], ns["V24"]
import copy

CLF = r'''
# ===================== KUMO v3: LIRF schedule-copy classifier (in-context), out-of-fold by month pair =====================
WORK = OUT
DROP = set(META) | {"c_apt", "T_minus_stgap", "c_stand_rwy", "c_apt_op", "c_route", "hour_utc", "doy"}
KFEATS = [c for c in FEATS if c not in DROP]
KCATS = [c for c in KFEATS if c in CATS]
log(f"Kumo copy classifier uses {len(KFEATS)} columns")
_model = None
def get_model():
    global _model
    if _model is None:
        _model = sdm.models.KumoTabular(task="classification", size=KUMO_SIZE, device=DEVICE)
    return _model
def month_weights(months, target_month):
    d = np.abs(months - target_month); d = np.minimum(d, 12 - d)
    return np.exp(-d / SEASON_TAU)
def pick_context(pool, target_months, n, seed):
    if len(pool) <= n: return pool
    w = sum(month_weights(pool.mo.to_numpy(), tm) for tm in target_months); w = w / w.sum()
    idx = np.random.default_rng(seed).choice(len(pool), size=n, replace=False, p=w)
    return pool.iloc[np.sort(idx)]
def kumo_clf(ctx, qry0, seed, amp=True):
    # probe rows: copies of labelled context rows appended to the queries; used to identify which output column is P(copy)
    rng = np.random.default_rng(seed); pos = np.flatnonzero(ctx.is_fill.to_numpy() == 1); neg = np.flatnonzero(ctx.is_fill.to_numpy() == 0)
    probe = ctx.iloc[np.r_[rng.choice(pos, min(100, len(pos)), replace=False), rng.choice(neg, min(100, len(neg)), replace=False)]]
    qry = pd.concat([qry0, probe], ignore_index=True)
    df = pd.concat([ctx[KFEATS], qry[KFEATS]], ignore_index=True)
    lab = list(np.where(ctx.is_fill.to_numpy() == 1, "c1", "c0")) + [None] * len(qry)
    df["target"] = pd.Categorical(lab, categories=["c0", "c1"])        # fixed class order: column 1 = P(copy)
    for c in KCATS: df[c] = df[c].astype(str).astype("category")
    st = sdm.infer_stypes(df, overrides={"target": "categorical"})
    tab = sdm.TableTensor.from_pandas(df=df, stypes=st, device=DEVICE)
    nc = len(ctx); m = get_model(); gen = torch.Generator(device=DEVICE).manual_seed(seed); out = []
    with torch.inference_mode(), torch.amp.autocast(DEVICE, dtype=torch.float16, enabled=(DEVICE == "cuda" and amp)):
        m.fit(x=tab[:nc].drop_columns("target"), y=tab[:nc, "target"], num_estimators=N_EST, generator=gen)
        for s in range(nc, nc + len(qry), QUERY_BATCH):
            e = min(s + QUERY_BATCH, nc + len(qry))
            out.append(m.predict(tab[s:e].drop_columns("target")).numerical.float().cpu().numpy())
        m.clear()
    q = np.vstack(out); del tab; gc.collect()
    if DEVICE == "cuda": torch.cuda.empty_cache()
    qp = q[len(qry0):]; lp = probe.is_fill.to_numpy() == 1
    sep = [qp[lp, j].mean() - qp[~lp, j].mean() for j in range(qp.shape[1])]
    j1 = int(np.argmax(sep))                          # column that is higher on true copies = P(copy)
    log(f"probe separation by column {np.round(sep, 3).tolist()} -> P(copy) = column {j1}")
    q = q[:len(qry0)]
    return np.c_[1 - q[:, j1], q[:, j1]]              # [P(normal), P(copy)]
def run_clf(pool, qry, tms, seed, label):
    n = CTX
    while True:
        try:
            t0 = time.time(); ctx = pick_context(pool, tms, n, seed)
            q = kumo_clf(ctx, qry, seed)
            log(f"{label}: context {len(ctx):,} queries {len(qry):,} ({time.time()-t0:.0f}s) col means {q.mean(0).round(3).tolist()} ctx pos rate {ctx.is_fill.mean():.3f}")
            return q
        except torch.cuda.OutOfMemoryError:
            gc.collect(); torch.cuda.empty_cache(); n //= 2
            log(f"{label}: OOM, context {n:,}")
            if n < 2000: raise
L = X[X.apt == "LIRF"]
LTR = L[(L.split == "train") & (L.y.notna())]
FOLDS = [(1, 7), (2, 8), (3, 9), (4, 10), (5, 11), (6, 12)]
parts = []
for f in FOLDS:
    pool = LTR[~LTR.mo.isin(f)]; qry = LTR[LTR.mo.isin(f)]
    if SMOKE: qry = qry.iloc[:300]
    q = run_clf(pool, qry, f, 1000 + f[0], f"fold {f}")
    o = qry[["MVT_ID"]].copy(); o["fold"] = f"{f[0]}-{f[1]}"; o["q0"] = q[:, 0]; o["q1"] = q[:, 1]; o["is_fill"] = qry.is_fill.to_numpy()
    parts.append(o); pd.concat(parts).to_parquet(WORK / "kumo_copy_oof.parquet", index=False)
qr = L[L.split == "rank"]
if SMOKE: qr = qr.iloc[:300]
q = run_clf(LTR, qr, (1, 7), 4242, "rank")
o = qr[["MVT_ID"]].copy(); o["q0"] = q[:, 0]; o["q1"] = q[:, 1]; o.to_parquet(WORK / "kumo_copy_rank.parquet", index=False)
oof = pd.concat(parts)
from sklearn.metrics import roc_auc_score
log("P(copy)=q1 AUC vs copy flag", round(roc_auc_score(oof.is_fill, oof.q1), 4), "| mean q1", round(oof.q1.mean(), 4), "vs copy rate", round(oof.is_fill.mean(), 4))
json.dump({"mode": "clf", "ctx": CTX, "n_est": N_EST, "minutes": round(elapsed_min(), 1)}, open(WORK / "kumo_report.json", "w"))
log("done", sorted(p.name for p in WORK.glob("*")))
'''

def make(tag, mode, airports, n_est, ctx, seed_off, owner):
    cells = list(keep)
    c0 = cells[0]
    c0 += f'''
# ---- Kumo v3 settings ----
KUMO_SIZE = "large"; CTX = {ctx}; N_EST = {n_est}; QUERY_BATCH = 8192; SEASON_TAU = 2.0
TIME_BUDGET_MIN = 660
AIRPORT_ORDER = {airports!r}
RUN_VALIDATION = True; RUN_TEST = True
if SMOKE:
    KUMO_SIZE, CTX, N_EST, QUERY_BATCH = "small", 1500, 1, 512
'''
    cells[0] = c0
    su = cells[1]
    for line in ['cb = ensure("catboost", "catboost")\n', 'xgb = ensure("xgboost", "xgboost>=2.0")\n', 'lgb = ensure("lightgbm", "lightgbm")\n']:
        su = su.replace(line, "")
    su = su.replace('log(f"python {platform.python_version()} | pandas {pd.__version__} | catboost {cb.__version__} | xgboost {xgb.__version__} | lightgbm {lgb.__version__}")',
                    'log(f"python {platform.python_version()} | pandas {pd.__version__}")')
    cells[1] = su
    cells.append("# ===================== KUMO SETUP =====================\ndef elapsed_min():\n    return (time.time() - T_START) / 60\n" + kumo_setup.split("\n", 1)[1])
    if mode in ("reg", "resid"):
        k = old_kumo.replace("_model = None", "WORK = OUT\n_model = None", 1)
        if mode == "resid":                # Kumo residual head: target clip(y,0,7200) - (T - AOBT_3) on gated rows (0 < proxy <= 3600)
            a1 = "ORD = (X.is_fill == 0) & (X.y <= NORMAL_CAP) & (X.split == \"train\")"
            assert a1 in k; k = k.replace(a1, a1 + "\nGATE = (X.aobt_missing == 0) & (X.g_AOBT > 0) & (X.g_AOBT <= 3600)\nORD = ORD & GATE")
            a2 = 'df["target"] = np.r_[np.clip(ctx.y.to_numpy(), 0, NORMAL_CAP), np.full(len(qry), np.nan)]'
            assert a2 in k; k = k.replace(a2, 'df["target"] = np.r_[np.clip(np.clip(ctx.y.to_numpy(), 0, NORMAL_CAP) - ctx.g_AOBT.to_numpy(), -3000, 3000), np.full(len(qry), np.nan)]')
            a3 = 'qry = X[(X.split == "train") & (X.apt == apt) & (X.mo == tm)]'
            assert a3 in k; k = k.replace(a3, 'qry = X[(X.split == "train") & (X.apt == apt) & (X.mo == tm) & GATE]')
            a4 = 'qry = X[(X.split == "rank") & (X.apt == apt) & (X.mo == tm)]'
            assert a4 in k; k = k.replace(a4, 'qry = X[(X.split == "rank") & (X.apt == apt) & (X.mo == tm) & GATE]')
            a5 = 'o["n_kumo"] = mean;'
            assert a5 in k; k = k.replace(a5, 'o["n_kumo"] = mean + qry.g_AOBT.to_numpy();')
        k = k.replace("airports = [a for a in AIRPORT_ORDER if a in set(X.apt.unique())] + sorted(set(X.apt.unique()) - set(AIRPORT_ORDER))",
                      "airports = [a for a in AIRPORT_ORDER if a in set(X.apt.unique())]")
        assert "seed=1000 * tm + len(apt)" in k
        k = k.replace("seed=1000 * tm + len(apt)", f"seed=1000 * tm + len(apt) + {seed_off}")
        cells.append(k); cells.append(rep)
    else:
        cells.append(CLF)
    nb = copy.deepcopy(V24)
    nb["cells"] = [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s} for s in cells]
    d = os.path.join(HERE, f"kumo3{tag}"); os.makedirs(d, exist_ok=True)
    name = f"prc-2026-kumo3-{tag}"
    json.dump(nb, open(os.path.join(d, name + ".ipynb"), "w"), indent=1)
    meta = {"id": f"{owner}/{name}", "title": name, "code_file": name + ".ipynb", "language": "python", "kernel_type": "notebook",
            "is_private": True, "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
            "dataset_sources": [f"{owner}/prc-2026-datasets", f"{owner}/prc-metar-2025-2026", f"{owner}/prc-adsb-features-v2",
                                f"{owner}/prc-opdi-features", f"{owner}/prc-context-features"], "competition_sources": [], "kernel_sources": []}
    json.dump(meta, open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)
    print("wrote", d)

make("a", "reg", ["LIRF", "LTFM", "EGLL", "LFPG", "LEBL"], 6, 40000, 77, "kaggle-account-b")
make("b", "reg", ["EDDF", "LEMD", "EHAM", "EDDM", "LSZH"], 6, 40000, 77, "kaggle-account-b")
make("c", "clf", ["LIRF"], 4, 40000, 0, "sorcererbi")
make("ra", "resid", ["LIRF", "LTFM", "EGLL", "LFPG", "LEBL"], 3, 30000, 11, "sorcererbi")
make("rb", "resid", ["EDDF", "LEMD", "EHAM", "EDDM", "LSZH"], 3, 30000, 11, "sorcererbi")
