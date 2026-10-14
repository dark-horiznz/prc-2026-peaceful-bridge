"""Kumo v2: NVIDIA sdm KumoTabular in-context model on the v24 feature set (base + weather/rotation + ADS-B v2 + OPDI +
LOBT-window + context features).  Predicts the normal-taxi branch (label clipped at 7200 s, schedule copies excluded) per
airport: Jan+Jul 2025 holdout (examples from the other ten months, season-weighted) and the 2026 ranking rows.
Two kernels split the airports.  Outputs kumo_holdout.parquet / kumo_rank.parquet (MVT_ID, n_kumo, quantiles)."""
import json, copy, os
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..", "..")
V24 = json.load(open(os.path.join(HERE, "..", "kaggle_v24", "v24a", "prc-2026-taxi-out-v24a.ipynb")))
OLD = json.load(open(os.path.join(ROOT, "PRC_2026_Kumo_Tabular_Kaggle.ipynb")))
code = lambda nb: [c for c in nb["cells"] if c["cell_type"] == "code"]
src = lambda c: "".join(c["source"])
v24c = code(V24); oldc = code(OLD)
keep = []
for c in v24c:
    s = src(c)
    if "MODEL ENGINES" in s: break
    keep.append(s)
assert "FEATURES" in keep[-1] and "add_context_features(X)" in keep[-1]
old_setup = [src(c) for c in oldc if "===================== SETUP" in src(c)][0]
old_kumo = [src(c) for c in oldc if "KUMO: per-airport" in src(c)][0]
old_blend = [src(c) for c in oldc if "BLEND WITH v10" in src(c)][0]
kumo_setup = old_setup[old_setup.index("try:\n    import sdm"):]          # sdm install, torch, device, HF token
kumo_setup = "# ===================== KUMO SETUP =====================\ndef elapsed_min():\n    return (time.time() - T_START) / 60\n" + kumo_setup
# report part of the old blend cell: Kumo alone on ordinary holdout rows + json
rep = '''# ===================== REPORT =====================
def rmse(a, b): return float(np.sqrt(np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2)))
REPORT = {"kumo_size": KUMO_SIZE, "ctx": CTX, "n_est": N_EST, "airports": AIRPORT_ORDER, "smoke": SMOKE, "n_features": len(KFEATS)}
if "holdout" in results:
    h = results["holdout"].merge(X[["MVT_ID", "y", "apt", "is_fill"]], on="MVT_ID")
    ok = (h.is_fill == 0) & (h.y <= NORMAL_CAP) & h.n_kumo.notna()
    REPORT["kumo_alone_ordinary_rmse"] = rmse(h.y[ok], h.n_kumo[ok])
    REPORT["kumo_alone_by_airport"] = h[ok].assign(e=(h.y - h.n_kumo) ** 2).groupby("apt").e.mean().pow(.5).round(1).to_dict()
    log("Kumo alone, ordinary holdout rows:", round(REPORT["kumo_alone_ordinary_rmse"], 2), REPORT["kumo_alone_by_airport"])
REPORT["minutes"] = round(elapsed_min(), 1)
json.dump(REPORT, open(WORK / "kumo_report.json", "w"), indent=1, default=float)
log("done; files:", sorted(p.name for p in WORK.glob("*")))
'''
def make(tag, airports):
    cells = list(keep)
    c0 = cells[0]
    c0 = c0.replace('VERSION = 21                       # -> peaceful-bridge_v21.parquet', 'VERSION = 24') if "VERSION = 21" in c0 else c0
    c0 += f'''
# ---- Kumo v2 settings ----
KUMO_SIZE = "large"; CTX = 30000; N_EST = 3; QUERY_BATCH = 8192; SEASON_TAU = 2.0
TIME_BUDGET_MIN = 660
AIRPORT_ORDER = {airports!r}
RUN_VALIDATION = True; RUN_TEST = True
if SMOKE:
    KUMO_SIZE, CTX, N_EST, QUERY_BATCH = "small", 1500, 1, 512
'''
    cells[0] = c0
    su = cells[1]
    for line in ['cb = ensure("catboost", "catboost")\n', 'xgb = ensure("xgboost", "xgboost>=2.0")\n', 'lgb = ensure("lightgbm", "lightgbm")\n']:
        assert line in su, line
        su = su.replace(line, "")
    su = su.replace('log(f"python {platform.python_version()} | pandas {pd.__version__} | catboost {cb.__version__} | xgboost {xgb.__version__} | lightgbm {lgb.__version__}")',
                    'log(f"python {platform.python_version()} | pandas {pd.__version__}")')
    assert "cb.__version__" not in su
    cells[1] = su                                   # no boosting libraries in the Kumo kernels (torch + OpenMP clash)
    cells.append(kumo_setup)
    k = old_kumo.replace("_model = None", "WORK = OUT\n_model = None", 1)
    tgt = "airports = [a for a in AIRPORT_ORDER if a in set(X.apt.unique())] + sorted(set(X.apt.unique()) - set(AIRPORT_ORDER))"
    assert tgt in k
    k = k.replace(tgt, "airports = [a for a in AIRPORT_ORDER if a in set(X.apt.unique())]   # this kernel's share only")
    cells.append(k)
    cells.append(rep)
    nb = copy.deepcopy(V24)
    nb["cells"] = [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s} for s in cells]
    d = os.path.join(HERE, f"kumo2{tag}"); os.makedirs(d, exist_ok=True)
    name = f"prc-2026-kumo2-{tag}"
    json.dump(nb, open(os.path.join(d, name + ".ipynb"), "w"), indent=1)
    meta = {"id": f"kaggle-account-c/{name}", "title": name, "code_file": name + ".ipynb", "language": "python", "kernel_type": "notebook",
            "is_private": True, "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
            "dataset_sources": ["kaggle-account-c/prc-2026-datasets", "kaggle-account-c/prc-metar-2025-2026", "kaggle-account-c/prc-adsb-features-v2",
                                "kaggle-account-c/prc-opdi-features", "kaggle-account-c/prc-context-features"], "competition_sources": [], "kernel_sources": []}
    json.dump(meta, open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)
    print("wrote", d)
make("a", ["LIRF", "LTFM", "EGLL", "LFPG", "LEBL"])
make("b", ["EDDF", "LEMD", "EHAM", "EDDM", "LSZH"])
