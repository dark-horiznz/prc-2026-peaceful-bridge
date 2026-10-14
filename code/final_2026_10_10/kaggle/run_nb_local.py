"""Run a Kaggle notebook's code cells locally in one namespace (smoke / parity tests).
usage: python run_nb_local.py <notebook.ipynb>   (environment: PRC_SMOKE, PRC_KAGGLE_INPUT, PRC_WX_DIR, PRC_BASE, PRC_TMP, PRC_MODELS)"""
import json, sys, time
nb = json.load(open(sys.argv[1]))
g = {"__name__": "__main__"}
for i, c in enumerate(nb["cells"]):
    if c["cell_type"] != "code":
        continue
    src = "".join(c["source"])
    t0 = time.time()
    exec(compile(src, f"<cell {i}>", "exec"), g)
    print(f"--- cell {i} ok ({time.time() - t0:.0f}s)", flush=True)
