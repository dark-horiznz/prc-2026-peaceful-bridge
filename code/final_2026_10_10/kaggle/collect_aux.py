"""Collect the outputs of the final-phase auxiliary kernels into the files run_final_models.sh expects.
usage: python collect_aux.py <download_root> <aux_dir> <final movements.parquet>
<download_root>/<kernel slug>/... as written by `kaggle kernels output`:
  prc-2026-final-kumo-da, -db -> kumo_direct_rank.parquet (MVT_ID, n_kumo)
  prc-2026-final-kumo-ra, -rb -> kumo_resid_rank.parquet  (MVT_ID, n_kumo on the taxi scale, gated rows only)
  prc-2026-final-kumo-c       -> kumo_copy_rank.parquet   (MVT_ID, q0, q1)
  prc-2026-final-ag           -> ag_rank.parquet          (MVT_ID, n_LightGBMXT)
Checks: unique IDs, finite values, every ranking departure covered by the direct Kumo and AG heads, coverage per month."""
import glob, os, sys
import numpy as np, pandas as pd
root, aux, mov = sys.argv[1:4]
os.makedirs(aux, exist_ok=True)
M = pd.read_parquet(mov, columns=["MVT_ID", "PHASE", "ADEP", "MVT_TIME_UTC", "split"])
R = M[(M.PHASE == "DEP") & (M.split == "rank")].copy(); R["ym"] = R.MVT_TIME_UTC.dt.strftime("%Y-%m")
def grab(slugs, name):
    fs = [f for s in slugs for f in glob.glob(os.path.join(root, s, "**", name), recursive=True)]
    assert len(fs) == len(slugs), (slugs, fs)
    d = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    assert d.MVT_ID.is_unique, slugs
    return d
out = {
    "kumo_direct_rank.parquet": grab(["prc-2026-final-kumo-da", "prc-2026-final-kumo-db"], "kumo_rank.parquet")[["MVT_ID", "n_kumo"]],
    "kumo_resid_rank.parquet": grab(["prc-2026-final-kumo-ra", "prc-2026-final-kumo-rb"], "kumo_rank.parquet")[["MVT_ID", "n_kumo"]],
    "kumo_copy_rank.parquet": grab(["prc-2026-final-kumo-c"], "kumo_copy_rank.parquet")[["MVT_ID", "q0", "q1"]],
    "ag_rank.parquet": grab(["prc-2026-final-ag"], "ag_rank.parquet")[["MVT_ID", "n_LightGBMXT"]],
}
for name, d in out.items():
    v = d.drop(columns="MVT_ID").to_numpy(float)
    assert np.isfinite(v).all(), name
    d.to_parquet(os.path.join(aux, name), index=False)
    cov = R.assign(hit=R.MVT_ID.isin(d.MVT_ID)).groupby("ym").hit.mean().round(3).to_dict()
    print(f"{name:28s} rows {len(d):8,d} | ranking coverage by month {cov}")
for name in ("kumo_direct_rank.parquet", "ag_rank.parquet"):
    assert R.MVT_ID.isin(out[name].MVT_ID).all(), f"{name} misses ranking departures"
lirf = R[R.ADEP.astype(str) == "LIRF"]
assert lirf.MVT_ID.isin(out["kumo_copy_rank.parquet"].MVT_ID).all(), "copy classifier misses LIRF departures"
print("AUX_OK")
