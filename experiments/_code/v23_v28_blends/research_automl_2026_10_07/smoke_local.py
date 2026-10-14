"""Local smoke test of an AutoML cell on the dumped v24 feature table (same columns as the Kaggle feature cells).
usage: smoke_local.py <cell.py> <out_dir> <MODE_VAR>=<mode> [PRC_SMOKE=0 for a real local run]"""
import os, sys, time, json, gc, shutil
from pathlib import Path
import numpy as np, pandas as pd
T_START = time.time()
def log(*a): print(f"[{(time.time()-T_START)/60:6.1f} min]", *a, flush=True)
D = os.environ.get("PRC_XDUMP", "<scratch>")
meta = json.load(open(D + ".json"))
FEATS, CATS, NUMS = meta["FEATS"], meta["CATS"], meta["NUMS"]
X = pd.read_parquet(D)
for c in CATS:
    X[c] = X[c].astype("category")
TR = (X.split == "train").to_numpy(); RK = (X.split == "rank").to_numpy()
NORMAL_CAP = 7200
OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
GPU, N_GPU, N_CPU = False, 0, os.cpu_count()
SMOKE = bool(int(os.environ.get("PRC_SMOKE", "1")))
k, v = sys.argv[3].split("=")
globals()[k] = v
AG_SEED = 0
AG_TIME_MIN = 570
AG_CAPS = {"GBM": 70, "GBMXT": 55, "GBMLarge": 75, "CAT": 60, "XGB": 45, "NN_TORCH": 100, "FASTAI": 75, "XT": 40, "RF": 40}
LAMA_TIME_MIN, LAMA_TUNE_MIN = 60, 10
LAMA_ALGOS = json.loads(os.environ.get("LAMA_ALGOS", "[[\"linear_l2\", \"lgb\", \"lgb_tuned\", \"cb\"]]"))
log("loaded", X.shape)
exec(open(sys.argv[1]).read())
