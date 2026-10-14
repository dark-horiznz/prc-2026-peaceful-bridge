"""Builds PRC_2026_Taxi_Out_v10_Kaggle_fast.ipynb: a lighter, checkpointed variant of the v10 notebook.

Differences from the full notebook (build_colab_v10.py):
  * CatBoost: learning rate 0.15, at most 2,200 trees (full: 0.06 / 8,000, about 1 hour per fit on a T4)
  * XGBoost : learning rate 0.09, at most 3,500 rounds
  * one validation fold (Jan + Jul 2025 held out together, trained on the other 10 months), 1 final seed
  * engine by engine (xgboost first, it is fastest): validate -> final fit -> write peaceful-bridge_v10.parquet,
    then repeat with the next engine and re-blend. A usable file exists after the first engine.
  * everything is checkpointed to disk as it is produced.
Reuses the setup / data / load / feature / engine / assembly cells of the full notebook, so features are identical.
Run:  ../.venv/bin/python build_colab_v10.py && ../.venv/bin/python build_kaggle_fast.py
"""
import json, pathlib, sys

HERE = pathlib.Path(__file__).resolve().parent
COLAB = HERE.parent / "PRC_2026_Taxi_Out_v10_Colab.ipynb"
VARIANT = sys.argv[1] if len(sys.argv) > 1 else "fast"      # "fast" (v10) or "v11" (weather + rotation features, slower settings, 2 seeds)
assert VARIANT in ("fast", "v11")
NB_PATH = HERE.parent / ("PRC_2026_Taxi_Out_v10_Kaggle_fast.ipynb" if VARIANT == "fast" else "PRC_2026_Taxi_Out_v11_Kaggle.ipynb")
SMOKE_PATH = HERE / ("smoke_fast.py" if VARIANT == "fast" else "smoke_v11.py")

colab = json.loads(COLAB.read_text())
def colab_cell(marker):
    for c in colab["cells"]:
        s = "".join(c["source"])
        if c["cell_type"] == "code" and marker in s:
            return s
    raise KeyError(marker)

def patch(src, old, new):
    assert old in src, f"patch target not found: {old[:70]}"
    return src.replace(old, new)

SETUP = colab_cell("# ===================== SETUP")
DATA = colab_cell("# ===================== DATA")
LOAD = colab_cell("# ===================== LOAD")
FEAT = colab_cell("# ===================== FEATURES")
ENGINES_CELL = colab_cell("# ===================== MODEL ENGINES")
ASSEMBLY = colab_cell("# ===================== SYSTEM ASSEMBLY")

# faster settings
if VARIANT == "fast":
    CB_LR, CB_CAP, XGB_LR, XGB_CAP = 0.15, (2200, 1500), 0.09, (3500, 2000)
else:
    CB_LR, CB_CAP, XGB_LR, XGB_CAP = 0.11, (3000, 2000), 0.06, (5000, 3000)
ENGINES_CELL = patch(ENGINES_CELL,
    'MAXIT = {"catboost": {"reg": 8000, "clf": 4000}, "xgboost": {"reg": 8000, "clf": 4000}, "lightgbm": {"reg": 6000, "clf": 3000}}',
    'MAXIT = {"catboost": {"reg": %d, "clf": %d}, "xgboost": {"reg": %d, "clf": %d}, "lightgbm": {"reg": 3000, "clf": 1500}}' % (CB_CAP + XGB_CAP))
ENGINES_CELL = patch(ENGINES_CELL, "depth=8, learning_rate=0.06,", "depth=8, learning_rate=%s," % CB_LR)
ENGINES_CELL = patch(ENGINES_CELL, 'border_count=254 if GPU else 128', "border_count=128")
ENGINES_CELL = patch(ENGINES_CELL, 'learning_rate=0.04, max_depth=9', 'learning_rate=%s, max_depth=9' % XGB_LR)
ENGINES_CELL = patch(ENGINES_CELL, "EARLY = 30 if SMOKE else 200", "EARLY = 30 if SMOKE else 100")

WEATHER_SRC = (HERE / "weather.py").read_text()
ROT_SRC = (HERE / "rotation.py").read_text()
EXTRA_CELL = "# ===================== EXTRA FEATURES: public weather (METAR) + rotation matching =====================\n" + WEATHER_SRC + "\n" + ROT_SRC + """
def find_wx_dir():
    env = os.environ.get("PRC_WX_DIR")
    if env and (Path(env) / "EGLL.csv").exists():
        return Path(env)
    hits = sorted(Path("/kaggle/input").rglob("EGLL.csv")) if IN_KAGGLE else []
    if hits:
        return hits[0].parent
    raise FileNotFoundError("METAR files not found: attach the dataset sorcererbi/prc-metar-2025-2026 (or set PRC_WX_DIR)")

def add_extra_features(X, df):
    wx_dir = find_wx_dir()
    dep = df[df.PHASE == "DEP"].reset_index(drop=True)
    assert (dep.MVT_ID.to_numpy() == X.MVT_ID.to_numpy()).all()
    small = pd.DataFrame({"apt": dep.ADEP.astype(str).values, "MVT_TIME_UTC": dep.MVT_TIME_UTC.values, "RUNWAY": dep.RUNWAY.astype(str).values})
    W = build_weather(small, wx_dir)
    R = build_rotation(df)
    R["rot_minus_proxy"] = X["g_AOBT"].to_numpy("float32") - R["rot_gap"].to_numpy()
    for c in list(W.columns) + list(R.columns):
        assert c not in X.columns, c
    X = pd.concat([X.reset_index(drop=True), W, R], axis=1)
    log(f"extra features added: {W.shape[1]} weather + {R.shape[1]} rotation; weather coverage {W['wx_wind_kt'].notna().mean():.3f}, rotation coverage {R['rot_gap'].notna().mean():.3f}")
    return X
"""
if VARIANT == "v11":
    FEAT = patch(FEAT, "X = build_features(df)\ndel df; gc.collect()", "X = build_features(df)\nX = add_extra_features(X, df)\ndel df; gc.collect()")

cells = []
def md(s): cells.append(("markdown", s.strip("\n")))
def code(s): cells.append(("code", s.strip("\n")))

if VARIANT == "v11":
    md(r"""
# PRC 2026 taxi-out · v11 (Kaggle GPU): v10 structure + public weather + rotation matching

Same structure as the v10 fast notebook (copy detector · normal-taxi model · expected value · Rome and "landed before takeoff" rules; XGBoost first, then CatBoost; checkpointed; a usable `peaceful-bridge_v11.parquet` is written after each engine).

**New features** (tested locally on the Jan+Jul 2025 holdout with LightGBM: weather −0.66% and rotation −0.81% ordinary-row RMSE, together about −1.5%):
* **Weather** from public METAR reports (Iowa Environmental Mesonet) at the departure airport: temperature, dew-point spread, wind and gusts (head/cross-wind for the flight's runway), visibility, ceiling, storm / snow / freezing / fog flags, 1-3 hour summaries, a de-icing proxy.
* **Rotation matching**: the most recent inbound flight of the same operator parked at the same stand (in-block time, planned turnaround, how late it parked, aircraft type match, flight-number difference).

**Slower settings than the fast run** (CatBoost lr 0.11, up to 3,000 trees; XGBoost lr 0.06, up to 5,000 rounds) and **2 seeds**. Expected runtime on a T4: about 3 hours. Time guard: no new engine is started after 270 minutes.

**Attach three datasets**: `prc-2026-datasets`, `prc-metar-2025-2026` (weather files), and optionally nothing else. Reference points (Jan+Jul 2025, one fold trained on 10 months): v10 fast run 319.38, ex-worst-10 252.36, ordinary rows 220.22 (public 284.07).
The notebook never submits anything.
""")
else:
  md(r"""
# PRC 2026 taxi-out · v10 **fast** (Kaggle GPU)

A lighter version of the v10 notebook, built because the full one needs more than Kaggle's 12-hour limit.
Same features, same structure (copy detector `p` · normal-taxi model `n` · expected value `p·g + (1−p)·n` · Rome and "landed before takeoff" rules).

**What is lighter**: CatBoost learning rate 0.15 with at most 2,200 trees; XGBoost learning rate 0.09 with at most 3,500 rounds;
one validation fold (Jan+Jul 2025 held out together, so models see 10 months instead of 11 — slightly pessimistic vs. the per-month reference numbers); one final seed.

**What is safer**: engine by engine, XGBoost first (fast). After each engine finishes (validate → final fit) the notebook re-blends and writes
`peaceful-bridge_v10.parquet` to the top of the Output tab, so a usable file exists after roughly the first 40 minutes and gets better after CatBoost.
Everything is checkpointed under `prc2026/outputs/ckpt/`.

**Read before submitting**: the printed validation block. Reference points (Jan+Jul 2025, uncapped RMSE): V7 329.44; 1-Oct LightGBM version 322.51 (public 290.11), excluding-worst-10-rows 256.37.
Expected runtime on a T4: about 2 hours. The notebook never submits anything.
""")

CONFIG_SRC = r"""
# ===================== CONFIG =====================
import os
TEAM = "peaceful-bridge"
VERSION = __VERSION__                       # -> peaceful-bridge_v__VERSION__.parquet
HOLDOUT_MONTHS = (1, 7)            # held out together in ONE validation fold
FINAL_SEEDS = __SEEDS__                 # more seeds = slower
ENGINES = ["xgboost", "catboost"]  # order matters: fastest first
GUARD_MIN = __GUARD__                    # do not start another engine after this many minutes
RARE_MIN_COUNT = 30
NORMAL_CAP = 7200
RESID_CLIP = 3000
RESID_GATE = (0, 3600)
ROME_GS_THRESHOLD = 14000
TIMELINE_PROXY_MIN = 3000
TIMELINE_WEIGHT = 0.75
RUN_VALIDATION = True              # (kept for the shared setup cell; validation always runs here)
DOWNLOAD_MODELS = False
SAVE_TO_DRIVE = False
SMOKE = bool(int(os.environ.get("PRC_SMOKE", "0")))   # tiny CPU test; leave False on Kaggle
"""
code(CONFIG_SRC.replace("__VERSION__", "10" if VARIANT == "fast" else "11").replace("__SEEDS__", "(0,)" if VARIANT == "fast" else "(0, 1)").replace("__GUARD__", "200" if VARIANT == "fast" else "270"))

code(SETUP)
code(DATA)
code(LOAD)
if VARIANT == "v11":
    code(EXTRA_CELL)
code(FEAT)
code(ENGINES_CELL)
code(ASSEMBLY)

code(r"""
# ===================== PIPELINE: engine by engine, checkpointed =====================
def elapsed_min():
    return (time.time() - T_START) / 60

CK = OUT / "ckpt"; CK.mkdir(parents=True, exist_ok=True)
SUB_NAME = f"{TEAM}_v{VERSION}.parquet"
seeds = FINAL_SEEDS if not SMOKE else (0,)
Xtr_all = X[TR]; Xrk = X[RK].reset_index(drop=True)
trm = ~Xtr_all.mo.isin(HOLDOUT_MONTHS).to_numpy()
Xt = Xtr_all[trm]; Xv = Xtr_all[~trm]
tt_fold = train_targets(Xt); tv_fold = train_targets(Xv); tt_all = train_targets(Xtr_all)
oof = Xv[["MVT_ID", "y", "apt", "mo", "aobt_missing", "g_AOBT", "g_SCHED", "arv3_minus_T", "is_fill"]].copy().reset_index(drop=True)
comp = Xrk[["MVT_ID", "apt", "aobt_missing", "g_AOBT", "g_SCHED", "arv3_minus_T"]].copy()
BEST_ITERS = {}; DONE = []; SUB_INFO = {}
log(f"validation fold: train {len(Xt):,} rows, hold out {len(Xv):,} rows (months {HOLDOUT_MONTHS}); test {len(Xrk):,}")

def validate_engine(e):
    BEST_ITERS[e] = {}
    for kind_name, (mask_t, yt, kind) in tt_fold.items():
        mask_v, yv, _ = tv_fold[kind_name]
        idx = subsample_idx(mask_t, seed=1)
        t0 = time.time()
        best, (pv,), m = FIT[e](kind, Xt.iloc[idx][FEATS], yt[idx], Xv[mask_v][FEATS], yv[mask_v], [Xv[FEATS]], 0, MAXIT[e][kind])
        BEST_ITERS[e][kind_name] = int(best)
        oof[f"{e}_{kind_name}"] = pv
        oof.to_parquet(CK / "oof_partial.parquet", index=False)
        log(f"validation {e:9s} {kind_name:8s} best_iter {best:5d}  ({time.time()-t0:.0f}s)")
        del m; gc.collect()

def final_engine(e):
    for kind_name, (mask_t, yt, kind) in tt_all.items():
        iters = int(np.ceil(BEST_ITERS[e][kind_name] * 1.1))
        acc = np.zeros(len(Xrk))
        for s in seeds:
            idx = subsample_idx(mask_t, seed=100 + s)
            t0 = time.time()
            _, (pr,), m = FIT[e](kind, Xtr_all.iloc[idx][FEATS], yt[idx], None, None, [Xrk[FEATS]], s, iters)
            acc += pr / len(seeds)
            stem = MODELS / f"{e}_{kind_name}_seed{s}"
            try:
                if e == "catboost": m.save_model(str(stem) + ".cbm")
                elif e == "xgboost": m.save_model(str(stem) + ".json")
                else: m.save_model(str(stem) + ".txt")
            except Exception as ex:
                print("model save failed:", ex)
            log(f"final      {e:9s} {kind_name:8s} seed {s} iters {iters:5d}  ({time.time()-t0:.0f}s)")
            del m; gc.collect()
        comp[f"{e}_{kind_name}"] = acc
        np.save(CK / f"rank_{e}_{kind_name}.npy", acc)

def fit_blend(engs):
    yf = oof.is_fill.to_numpy(); yv = oof.y.to_numpy()
    best_w, best_ll = None, 9e9
    for w in simplex_grid(len(engs), 0.1):
        p = sum(wi * oof[f"{e}_detector"].to_numpy() for wi, e in zip(w, engs))
        ll = logloss(yf, p)
        if ll < best_ll: best_ll, best_w = ll, w
    W_DET = dict(zip(engs, map(float, best_w)))
    P = sum(W_DET[e] * oof[f"{e}_detector"].to_numpy() for e in engs)
    clean = (yf == 0) & (yv <= NORMAL_CAP)
    R_W, n_eng = {}, {}
    for e in engs:
        best = None
        for r in (0.0, 0.25, 0.4, 0.5, 0.6, 0.75):
            n = assemble(oof, P, oof[f"{e}_direct"].to_numpy(), oof[f"{e}_resid"].to_numpy(), r)["n"]
            sc = rmse(yv[clean], n[clean])
            if best is None or sc < best[0]: best = (sc, r, n)
        R_W[e] = best[1]; n_eng[e] = best[2]
    best_w, best_s = None, 9e9
    for w in simplex_grid(len(engs), 0.1):
        n = sum(wi * n_eng[e] for wi, e in zip(w, engs))
        sc = rmse(yv[clean], n[clean])
        if sc < best_s: best_s, best_w = sc, w
    W_NORM = dict(zip(engs, map(float, best_w)))
    n_mix = sum(W_NORM[e] * n_eng[e] for e in engs)
    res = assemble(oof, P, n_mix, np.zeros(len(oof)), 0.0)
    oof["p"] = P; oof["n"] = res["n"]; oof["ev"] = res["ev"]; oof["pred"] = res["pred"]; oof["rule"] = res["rule"]
    e2 = (yv - res["pred"]) ** 2; fin = oof.aobt_missing.to_numpy() == 0; srt = np.sort(e2)[::-1]
    rep = {"engines": list(engs), "weights_detector": W_DET, "weights_normal": W_NORM, "resid_weight": R_W,
           "detector_logloss": best_ll, "ordinary_rows_rmse": best_s,
           "all": float(np.sqrt(e2.mean())), "rows_with_eurocontrol_offblock": float(np.sqrt(e2[fin].mean())),
           "rows_without": float(np.sqrt(e2[~fin].mean())), "excluding_worst_10_rows": float(np.sqrt(srt[10:].sum() / len(e2))),
           "per_month": {int(h): float(np.sqrt(e2[oof.mo.to_numpy() == h].mean())) for h in HOLDOUT_MONTHS},
           "per_airport": oof.assign(e2=e2).groupby("apt").e2.mean().pow(0.5).round(1).to_dict(),
           "per_engine_alone": {}}
    for e in engs:
        one = assemble(oof, oof[f"{e}_detector"].to_numpy(), n_eng[e], np.zeros(len(oof)), 0.0)
        rep["per_engine_alone"][e] = rmse(yv, one["pred"])
    return W_DET, W_NORM, R_W, rep

def write_submission(engs, W_DET, W_NORM, R_W, rep):
    P_rk = sum(W_DET[e] * comp[f"{e}_detector"].to_numpy() for e in engs)
    n_rk = sum(W_NORM[e] * assemble(comp, P_rk, comp[f"{e}_direct"].to_numpy(), comp[f"{e}_resid"].to_numpy(), R_W[e])["n"] for e in engs)
    res = assemble(comp, P_rk, n_rk, np.zeros(len(comp)), 0.0)
    comp["p"] = P_rk; comp["n"] = res["n"]; comp["ev"] = res["ev"]; comp["pred"] = res["pred"]; comp["rule"] = res["rule"]
    comp.to_parquet(OUT / "rank_components.parquet", index=False)
    oof.to_parquet(OUT / "validation_oof.parquet", index=False)
    template = pd.read_parquet(TEMPLATE_FILE); ID, TGT = "MVT_ID_mvt", "TAXITIME_SEC_mvt"
    assert template.columns.tolist() == [ID, TGT]
    pm = pd.Series(comp.pred.to_numpy(), index=comp.MVT_ID.to_numpy()); assert pm.index.is_unique
    sub = template[[ID]].copy(); sub[TGT] = sub[ID].astype("int64").map(pm)
    assert len(sub) == len(template) == 344841 and sub[TGT].notna().all() and np.isfinite(sub[TGT]).all() and (sub[TGT] >= 0).all()
    sub[TGT] = np.rint(sub[TGT]).clip(0, np.iinfo(np.int32).max).astype("int32")
    sub.to_parquet(OUT / SUB_NAME, index=False)
    back = pd.read_parquet(OUT / SUB_NAME)
    assert back.columns.tolist() == [ID, TGT] and back[ID].equals(template[ID]) and len(back) == 344841
    if IN_KAGGLE:
        shutil.copy(OUT / SUB_NAME, BASE / SUB_NAME)
    rep["rules_on_test"] = {k: int(v) for k, v in comp.rule.value_counts().items()}
    rep["elapsed_min"] = round(elapsed_min(), 1)
    json.dump(rep, open(OUT / "validation_report.json", "w"), indent=1, default=float)
    log(f"WROTE {SUB_NAME} using engines {engs}: rows {len(back):,}, mean {back[TGT].mean():.1f}, max {back[TGT].max():,}; rules {rep['rules_on_test']}")

def print_block(rep):
    print("\n================ VALIDATION: Jan+Jul 2025 held out together (uncapped RMSE) ================")
    print(f"  engines in this blend           : {rep['engines']}")
    print(f"  all rows                        : {rep['all']:8.2f}")
    for h, v in rep["per_month"].items(): print(f"  month {h:02d}                        : {v:8.2f}")
    print(f"  rows with Eurocontrol off-block : {rep['rows_with_eurocontrol_offblock']:8.2f}")
    print(f"  excluding worst 10 rows         : {rep['excluding_worst_10_rows']:8.2f}")
    print(f"  ordinary rows (normal model)    : {rep['ordinary_rows_rmse']:8.2f}")
    for e, v in rep["per_engine_alone"].items(): print(f"  {e:9s} alone                 : {v:8.2f}")
    print("  weights detector", rep["weights_detector"], "| normal", rep["weights_normal"], "| residual weight", rep["resid_weight"])
    print("  per airport", rep["per_airport"])
    print("  reference: V7 329.44 | 1-Oct LightGBM version 322.51 (ex-top10 256.37) -> public 290.11")
    print("  note: one fold trained on 10 months, so slightly pessimistic vs the per-month reference numbers")

for e in list(ENGINES):
    if elapsed_min() > GUARD_MIN and DONE:
        log(f"time guard: {elapsed_min():.0f} min elapsed, skipping {e}")
        continue
    try:
        validate_engine(e)
        final_engine(e)
    except Exception as ex:
        print(f"!! engine {e} failed ({type(ex).__name__}: {ex}); dropping it")
        for df_ in (oof, comp):
            df_.drop(columns=[c for c in df_.columns if c.startswith(e + "_")], inplace=True)
        gc.collect()
        continue
    DONE.append(e)
    W_DET, W_NORM, R_W, rep = fit_blend(DONE)
    write_submission(DONE, W_DET, W_NORM, R_W, rep)
    print_block(rep)
    calib = pd.DataFrame({"bin": pd.cut(oof.p, [0, .02, .05, .1, .2, .3, .5, .7, .9, 1.0], include_lowest=True), "p": oof.p, "y": oof.is_fill}) \
              .groupby("bin", observed=True).agg(n=("y", "size"), predicted=("p", "mean"), actual=("y", "mean"))
    calib.to_csv(OUT / "detector_calibration.csv")
    SUB_INFO = {"engines": list(DONE), "iterations": BEST_ITERS}
    log(f"checkpoint complete for {e}; {elapsed_min():.0f} min elapsed")
if not DONE:
    raise RuntimeError("no engine completed")
""")

code(r"""
# ===================== PACKAGE =====================
import platform as _pf
cfg = dict(TEAM=TEAM, VERSION=VERSION, HOLDOUT_MONTHS=HOLDOUT_MONTHS, FINAL_SEEDS=FINAL_SEEDS, ENGINES_DONE=DONE, BEST_ITERS=BEST_ITERS,
           GUARD_MIN=GUARD_MIN, NORMAL_CAP=NORMAL_CAP, RESID_GATE=RESID_GATE, ROME_GS_THRESHOLD=ROME_GS_THRESHOLD,
           TIMELINE_PROXY_MIN=TIMELINE_PROXY_MIN, TIMELINE_WEIGHT=TIMELINE_WEIGHT, GPU=GPU, N_GPU=N_GPU, smoke=SMOKE,
           versions=dict(python=_pf.python_version(), pandas=pd.__version__, catboost=cb.__version__, xgboost=xgb.__version__),
           minutes=round(elapsed_min(), 1))
json.dump(cfg, open(OUT / "run_config.json", "w"), indent=1, default=str)
(CK / "oof_partial.parquet").unlink(missing_ok=True)
out_zip = WORK / f"prc_v{VERSION}_outputs.zip"
with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(OUT.glob("*")):
        if f.is_file(): z.write(f, f.name)
mod_zip = WORK / f"prc_v{VERSION}_models.zip"
with zipfile.ZipFile(mod_zip, "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(MODELS.glob("*")): z.write(f, f.name)
log(f"outputs zip {out_zip.stat().st_size/1e6:.1f} MB | models zip {mod_zip.stat().st_size/1e6:.1f} MB")
if IN_KAGGLE:
    shutil.rmtree(MODELS, ignore_errors=True)
    log("Kaggle outputs:", sorted(str(p.relative_to(BASE)) for p in BASE.rglob("*") if p.is_file()))
if IN_COLAB:
    from google.colab import files
    files.download(str(OUT / SUB_NAME)); files.download(str(out_zip))
log("done")
""")


def to_nb(cells):
    out = []
    for kind, src in cells:
        lines = [l + "\n" for l in src.split("\n")]
        lines[-1] = lines[-1].rstrip("\n")
        c = {"cell_type": kind, "metadata": {}, "source": lines}
        if kind == "code":
            c["execution_count"] = None; c["outputs"] = []
        out.append(c)
    return {"cells": out,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"},
                         "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True}},
            "nbformat": 4, "nbformat_minor": 4}


NB_PATH.write_text(json.dumps(to_nb(cells), indent=1))
SMOKE_PATH.write_text("\n\n".join(src for kind, src in cells if kind == "code"))
print("wrote", NB_PATH, "and", SMOKE_PATH)
