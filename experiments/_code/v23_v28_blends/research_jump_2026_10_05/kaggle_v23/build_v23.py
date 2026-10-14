"""Build the v23 Kaggle notebooks from the v21 notebook: 6 month-pair folds -> out-of-fold base predictions for all
twelve 2025 months, plus the final 12-month fit.  Split over two kernels (a: folds 1-3 + final, b: folds 4-6).
Changes vs v21: ADS-B features v2 (refetched 2025 days), CatBoost regression cap 3000 -> 5000 (v21 hit the cap)."""
import json, copy, os
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "..", "research_leaps_2026_10_04", "analysis", "adsb", "kaggle_jobs", "v21", "prc-2026-taxi-out-v21.ipynb")
nb0 = json.load(open(SRC))

PIPE = r'''# ===================== PIPELINE v23: month-pair folds (OOF for every 2025 month) + final fit =====================
def elapsed_min():
    return (time.time() - T_START) / 60

SUB_NAME = f"{TEAM}_v{VERSION}.parquet"
seeds = FINAL_SEEDS if not SMOKE else (0,)
Xtr_all = X[TR].reset_index(drop=True); Xrk = X[RK].reset_index(drop=True)
tt_all = train_targets(Xtr_all)
OOF_COLS = ["MVT_ID", "y", "apt", "mo", "aobt_missing", "g_AOBT", "g_SCHED", "arv3_minus_T", "is_fill"]
comp = Xrk[["MVT_ID", "apt", "aobt_missing", "g_AOBT", "g_SCHED", "arv3_minus_T"]].copy()
BEST_ITERS = {e: {} for e in ENGINES}
oof_parts = []
for fold in FOLD_SET:
    trm = ~Xtr_all.mo.isin(fold).to_numpy()
    Xt = Xtr_all[trm]; Xv = Xtr_all[~trm]
    tt = train_targets(Xt); tv = train_targets(Xv)
    o = Xv[OOF_COLS].copy().reset_index(drop=True); o["fold"] = f"{fold[0]}-{fold[1]}"
    log(f"fold {fold}: train {len(Xt):,} rows, hold out {len(Xv):,}")
    for e in ENGINES:
        for kind_name, (mask_t, yt, kind) in tt.items():
            mask_v, yv, _ = tv[kind_name]
            idx = subsample_idx(mask_t, seed=1)
            t0 = time.time()
            best, (pv,), m = FIT[e](kind, Xt.iloc[idx][FEATS], yt[idx], Xv[mask_v][FEATS], yv[mask_v], [Xv[FEATS]], 0, MAXIT[e][kind])
            BEST_ITERS[e].setdefault(kind_name, []).append(int(best))
            o[f"{e}_{kind_name}"] = pv
            log(f"fold {fold} {e:9s} {kind_name:8s} best_iter {best:5d}  ({time.time()-t0:.0f}s)")
            del m; gc.collect()
    o.to_parquet(OUT / f"oof_fold_{fold[0]}_{fold[1]}.parquet", index=False)
    oof_parts.append(o)
    json.dump(BEST_ITERS, open(OUT / "best_iters.json", "w"), indent=1)
    log(f"fold {fold} written; {elapsed_min():.0f} min elapsed")
oof = pd.concat(oof_parts, ignore_index=True)
HOLDOUT_MONTHS = tuple(sorted(set(m for f in FOLD_SET for m in f)))
W_DET, W_NORM, R_W, rep = fit_blend(ENGINES)
print_block(rep)
oof.to_parquet(OUT / "validation_oof.parquet", index=False)
json.dump(rep, open(OUT / "validation_report.json", "w"), indent=1, default=float)

def final_engine(e):
    for kind_name, (mask_t, yt, kind) in tt_all.items():
        iters = int(np.ceil(np.mean(BEST_ITERS[e][kind_name]) * 1.1))
        if FINAL_ITERS.get(e, {}).get(kind_name):
            iters = int(FINAL_ITERS[e][kind_name])
        acc = np.zeros(len(Xrk))
        for s in seeds:
            idx = subsample_idx(mask_t, seed=100 + s)
            t0 = time.time()
            _, (pr,), m = FIT[e](kind, Xtr_all.iloc[idx][FEATS], yt[idx], None, None, [Xrk[FEATS]], s, iters)
            acc += pr / len(seeds)
            log(f"final      {e:9s} {kind_name:8s} seed {s} iters {iters:5d}  ({time.time()-t0:.0f}s)")
            del m; gc.collect()
        comp[f"{e}_{kind_name}"] = acc
        comp.to_parquet(OUT / "rank_components_partial.parquet", index=False)

if DO_FINAL:
    for e in ENGINES:
        final_engine(e)
    write_submission(ENGINES, W_DET, W_NORM, R_W, rep)
    (OUT / "rank_components_partial.parquet").unlink(missing_ok=True)
log("pipeline done")
'''

PKG = r'''# ===================== PACKAGE =====================
import platform as _pf
cfg = dict(TEAM=TEAM, VERSION=VERSION, FOLD_SET=FOLD_SET, DO_FINAL=DO_FINAL, FINAL_SEEDS=FINAL_SEEDS, ENGINES=ENGINES, BEST_ITERS=BEST_ITERS,
           NORMAL_CAP=NORMAL_CAP, RESID_GATE=RESID_GATE, ROME_GS_THRESHOLD=ROME_GS_THRESHOLD, MAXIT=MAXIT,
           TIMELINE_PROXY_MIN=TIMELINE_PROXY_MIN, TIMELINE_WEIGHT=TIMELINE_WEIGHT, GPU=GPU, N_GPU=N_GPU, smoke=SMOKE,
           versions=dict(python=_pf.python_version(), pandas=pd.__version__, catboost=cb.__version__, xgboost=xgb.__version__),
           minutes=round(elapsed_min(), 1))
json.dump(cfg, open(OUT / "run_config.json", "w"), indent=1, default=str)
log("done", cfg["minutes"], "min")
'''

def make(tag, folds, do_final):
    nb = copy.deepcopy(nb0)
    cells = nb["cells"]
    code = [i for i, c in enumerate(cells) if c["cell_type"] == "code"]
    src = lambda i: "".join(cells[i]["source"])
    # config
    c0 = src(code[0])
    c0 = c0.replace("VERSION = 21                       # -> peaceful-bridge_v21.parquet", "VERSION = 23")
    c0 = c0.replace("HOLDOUT_MONTHS = (1, 7)            # held out together in ONE validation fold", "HOLDOUT_MONTHS = (1, 7)            # (unused in v23; see FOLD_SET)")
    assert "VERSION = 23" in c0
    c0 += f"\nFOLD_SET = {folds!r}   # month-pair folds handled by this kernel\nDO_FINAL = {do_final}\nFINAL_ITERS = {{}}\nKERNEL_TAG = {tag!r}\n"
    cells[code[0]]["source"] = c0
    # engines cell: raise catboost regression cap
    for i in code:
        s = src(i)
        if 'MAXIT = {"catboost": {"reg": 3000, "clf": 2000}' in s:
            s = s.replace('MAXIT = {"catboost": {"reg": 3000, "clf": 2000}', 'MAXIT = {"catboost": {"reg": 5000, "clf": 2500}')
            cells[i]["source"] = s
    # pipeline and package cells
    ip = [i for i in code if "PIPELINE: engine by engine" in src(i)]; assert len(ip) == 1
    v21p = src(ip[0])
    a = v21p.index("def fit_blend(engs):"); b = v21p.index("for e in list(ENGINES):")
    helpers = v21p[a:b]
    assert "def write_submission" in helpers and "def print_block" in helpers
    cells[ip[0]]["source"] = PIPE.replace("# ===================== PIPELINE v23", "# ---- helpers from v21 ----\n" + helpers + "\n# ===================== PIPELINE v23", 1)
    ik = [i for i in code if "===================== PACKAGE" in src(i)]; assert len(ik) == 1
    cells[ik[0]]["source"] = PKG
    for c in cells:
        if c["cell_type"] == "code":
            c["outputs"] = []; c["execution_count"] = None
    d = os.path.join(HERE, f"v23{tag}"); os.makedirs(d, exist_ok=True)
    name = f"prc-2026-taxi-out-v23{tag}"
    json.dump(nb, open(os.path.join(d, name + ".ipynb"), "w"), indent=1)
    meta = {"id": f"kaggle-account-b/{name}", "title": name, "code_file": name + ".ipynb", "language": "python", "kernel_type": "notebook",
            "is_private": True, "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
            "dataset_sources": ["kaggle-account-b/prc-2026-datasets", "kaggle-account-b/prc-metar-2025-2026", "kaggle-account-b/prc-adsb-features-v2",
                                "kaggle-account-b/prc-opdi-features"], "competition_sources": [], "kernel_sources": []}
    json.dump(meta, open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)
    print("wrote", d)

make("a", [(1, 7), (2, 8), (3, 9)], True)
make("b", [(4, 10), (5, 11), (6, 12)], False)
