"""Rebuild the 227-feature table of the 2025 departures by executing the feature cells of the competition notebook.
usage: python dump_train_features.py <notebook.ipynb> <out.parquet>   (environment variables as in the notebook)"""
import json, sys, time
nb = json.load(open(sys.argv[1])); g = {"__name__": "__main__"}
for i, c in enumerate(nb["cells"]):
    if c["cell_type"] != "code": continue
    src = "".join(c["source"])
    if "MODEL ENGINES" in src: break
    t0 = time.time(); exec(compile(src, f"<cell {i}>", "exec"), g); print(f"cell {i} ok ({time.time()-t0:.0f}s)", flush=True)
X, FEATS = g["X"], g["FEATS"]
R = X.loc[X.split == "train"].reset_index(drop=True)
R = R[["MVT_ID"] + FEATS + [c for c in ["y", "mo"] if c in R and c not in FEATS]]
for c in g["CATS"]: R[c] = R[c].astype(str)
R.to_parquet(sys.argv[2], index=False); json.dump({"feats": FEATS, "cats": list(g["CATS"])}, open(sys.argv[2] + ".json", "w"))
print("wrote", R.shape)
