"""Does an AutoML normal-branch model add to the current best system (v26 system + Kumo, 'fkr' = the F half of v27)?
final = s3 + wk/0.4 * Kdelta + wt * (1-p) * (n_new - n)   (Kdelta = fkr - s3 = the Kumo move already in v27; no move on override rows)
Weights are chosen on Jan and scored on Jul and vice versa (cross-month), plus in-sample.  Same harness as the TabM test (eval_nn.py).
usage: eval_automl.py <holdout.parquet> [col ...]      (default: every n_* column)"""
import sys, numpy as np, pandas as pd
S = "<scratch>"
f = sys.argv[1]
N = pd.read_parquet(f)
cols = sys.argv[2:] or [c for c in N.columns if c.startswith("n_")]
B = pd.read_parquet(f"{S}/post_v26dk/val_v26dk.parquet")[["MVT_ID", "mo", "apt", "y", "p", "n", "override"]]
s3 = pd.read_parquet(f"{S}/post_v26dk/val_v26dks3.parquet")[["MVT_ID", "final"]].rename(columns={"final": "s3"})
fk = pd.read_parquet(f"{S}/post_k2/val_fkr.parquet")[["MVT_ID", "final"]].rename(columns={"final": "fkr"})
k = pd.concat([pd.read_parquet(f"<downloads>/kumo2{t}_out/prc2026/outputs/kumo_holdout.parquet")[["MVT_ID", "n_kumo"]] for t in "ab"])
X = B.merge(s3, on="MVT_ID").merge(fk, on="MVT_ID").merge(k, on="MVT_ID", how="left").merge(N[["MVT_ID"] + cols], on="MVT_ID", how="left")
X = X[X.mo.isin([1, 7])].copy()
ov = X.override.astype(bool)
X["Kd"] = X.fkr - X.s3
rm = lambda e: float(np.sqrt(np.mean(np.square(e))))
J, L = (X.mo == 1).to_numpy(), (X.mo == 7).to_numpy()
y = X.y.to_numpy(); s3v = X.s3.to_numpy(); Kd = X.Kd.to_numpy()
grid = [(wk, wt) for wk in np.arange(0, .81, .1) for wt in np.arange(0, .81, .1)]
o = ((~ov) & (X.y <= 7200) & (X.p < 0.05) & X.n_kumo.notna()).to_numpy()
yc = np.clip(X.y.to_numpy()[o], 0, 7200)
en, ek = yc - X.n.to_numpy()[o], yc - X.n_kumo.to_numpy()[o]
print(f"ordinary normal-branch rows {o.sum():,}: CatBoost(v26) n {rm(en):.2f}  Kumo {rm(ek):.2f}  cat+kumo mean {rm((en + ek) / 2):.2f}")
base_cm = None
rows = []
for col in cols:
    Td = np.where(ov | X[col].isna(), 0.0, (1 - X.p) * (X[col] - X.n)).astype(float)
    def sc(m, wk, wt):
        return rm((np.maximum(s3v + wk / 0.4 * Kd + wt * Td, 0) - y)[m])
    def cm(allow_t):
        gg = grid if allow_t else [w for w in grid if w[1] == 0]
        gj = min(gg, key=lambda w: sc(L, *w)); gl = min(gg, key=lambda w: sc(J, *w))
        pr = np.where(J, np.maximum(s3v + gj[0] / .4 * Kd + gj[1] * Td, 0), np.maximum(s3v + gl[0] / .4 * Kd + gl[1] * Td, 0))
        return rm(pr - y), gj, gl
    if base_cm is None:
        base_cm = cm(False)[0]
        print(f"v27-F half (wk .4, wt 0) Jan+Jul {sc(J | L, .4, 0):.3f};  cross-month Kumo-only {base_cm:.3f}\n")
    et = yc - X[col].to_numpy()[o]
    c_cat, c_k = np.corrcoef(en, et)[0, 1], np.corrcoef(ek, et)[0, 1]
    v, gj, gl = cm(True)
    gi = min(grid, key=lambda w: sc(J | L, *w))
    rows.append({"model": col, "alone": round(rm(et), 2), "corr_cat": round(c_cat, 3), "corr_kumo": round(c_k, 3),
                 "3way_mean": round(rm((en + ek + et) / 3), 2), "xmonth": round(v, 3), "gain": round(v - base_cm, 3),
                 "w_Jul->Jan": tuple(np.round(gj, 1)), "w_Jan->Jul": tuple(np.round(gl, 1)),
                 "insample": round(sc(J | L, *gi), 3), "w_in": tuple(np.round(gi, 1))})
R = pd.DataFrame(rows).sort_values("xmonth")
pd.set_option("display.width", 250)
print(R.to_string(index=False))
best = R.iloc[0].model
per = pd.DataFrame({"apt": X.apt.to_numpy()[o], "en": en, "ek": ek, "et": yc - X[best].to_numpy()[o]}).groupby("apt").apply(
    lambda d: pd.Series({"cat": rm(d.en), "kumo": rm(d.ek), best: rm(d.et), "corr_cat": np.corrcoef(d.en, d.et)[0, 1]}))
print(f"\nby airport, best column {best}:\n{per.round(2)}")
