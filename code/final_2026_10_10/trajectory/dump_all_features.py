"""Dump the base model's 227 features of every departure (2025 training rows and ranking rows), same notebook code as the base
system (inputs of the meta-corrector's base-feature option). Like dump_rank_features.py, but keeps the training rows too.
usage: python dump_all_features.py <notebook.ipynb> <out.parquet>    (environment as for run_nb_local.py)"""
import json, sys, time
nb = json.load(open(sys.argv[1]))
g = {"__name__": "__main__"}
for i, c in enumerate(nb["cells"]):
    if c["cell_type"] != "code":
        continue
    src = "".join(c["source"])
    if "MODEL ENGINES" in src:
        break
    t0 = time.time(); exec(compile(src, f"<cell {i}>", "exec"), g); print(f"--- cell {i} ok ({time.time() - t0:.0f}s)", flush=True)
X, FEATS = g["X"], g["FEATS"]
R = X[["MVT_ID", "split"] + FEATS].reset_index(drop=True)
for c in g["CATS"]:
    R[c] = R[c].astype(str)
R.to_parquet(sys.argv[2], index=False)
print("wrote", sys.argv[2], R.shape, R.split.value_counts().to_dict())
