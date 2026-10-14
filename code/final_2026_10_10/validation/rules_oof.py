"""Apply final_rules.py steps 1-3 (Rome hedge, Rome tail patch, LIRF arrival rule) + LOBT window to the 2025 out-of-fold
prediction (system F + stacker + trajectory patch), month-out: every count is taken from the other eleven months.
The tail patch's Rome head (exp13, ranking rows only) is approximated by the pipeline's copy probability p and normal branch n.
Input of validation/daily_mo12.py (PRC_SYS_FILE), whose month-out outputs train the meta-corrector (post/meta_corrector.py).
The trajectory candidates are the month-pair held-out ones of trajectory/traj_fold.py (PRC_TRAJ_MAXROWS=1300000, six pairs).
usage: python rules_oof.py <prc_work dir> <out.parquet>"""
import glob, os, sys, numpy as np, pandas as pd
PW, OUT = sys.argv[1], sys.argv[2]; R = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
P = pd.read_parquet(f"{PW}/F_val_prestack.parquet"); C = pd.read_parquet(f"{PW}/stack_jj/cv_oof.parquet"); V = P.merge(C, on="MVT_ID")
pred = V.final.to_numpy(); mv = (V.apt != "LIRF").to_numpy() & (pred <= 3000)
s = pred.copy(); s[mv] = np.maximum(pred[mv] + 0.5 * V["corr"].to_numpy()[mv], 0); V["sys"] = s
H = pd.read_parquet(f"{R}/research_goal220_2026_10_07/data/frozen_validation/F_heads.parquet", columns=["MVT_ID", "p", "n", "override"])
Cd = pd.concat([pd.read_parquet(f) for f in glob.glob(f"{PW}/traj_fold/cand_*_r1300k.parquet")]).drop_duplicates("MVT_ID")
Z = V[["MVT_ID", "sys", "y"]].merge(H, on="MVT_ID", how="left").merge(Cd[["MVT_ID", "candidate"]], on="MVT_ID", how="left")
c, pp, nn, b = Z.candidate.to_numpy(), Z.p.to_numpy(), Z.n.to_numpy(), Z.sys.to_numpy().copy()
el = np.isfinite(c) & (pp <= 0.2) & (nn <= 3000) & (b <= 3000) & ~Z.override.fillna(True).astype(bool).to_numpy()
b[el] = np.maximum(b[el] + 0.3 * (1 - pp[el]) * np.clip(c[el] - nn[el], -900, 900), 0); Z["sys"] = b
A = pd.read_parquet(f"{PW}/final/movements.parquet", columns=["MVT_ID", "PHASE", "ADEP", "ADES", "FLIGHT", "MVT_TIME_UTC", "SCHED_TIME_UTC",
                                                              "LOBT_f", "AOBT_3_f", "BLOCK_TIME_UTC", "TAXITIME_SEC", "split"])
A = A[(A.split == "train")]
loc = lambda x: x.dt.tz_localize("UTC").dt.tz_convert("Europe/Rome")
d = A[(A.PHASE == "DEP") & (A.ADEP == "LIRF")].copy()
d["D"] = (d.MVT_TIME_UTC - d.SCHED_TIME_UTC).dt.total_seconds(); d["y"] = d.TAXITIME_SEC; d["mo"] = d.MVT_TIME_UTC.dt.month
est = d.MVT_TIME_UTC - pd.Timedelta(minutes=17)
d["cross"] = (loc(est).dt.normalize().dt.tz_localize(None) - loc(d.SCHED_TIME_UTC).dt.normalize().dt.tz_localize(None)).dt.days.clip(0, 1)
d["cls"] = np.select([(d.y - d.D).abs() <= 10, (d.y > 80000) & (d.y < 92000), d.y <= 7200], ["echo", "p24", "norm"], "other")
pos = pd.Series(np.arange(len(Z)), index=Z.MVT_ID.to_numpy()); vals = Z.sys.to_numpy().copy()
# 1 hedge, month-out counts
NORM, P24 = 1200.0, 86400 + 1150.0; bins = [14400, 20000, 30000, 50000, 1e9]
cell = d[d.AOBT_3_f.isna() & (d.D > 14400)].copy(); cell["b"] = pd.cut(cell.D, bins, labels=False)
n_h = 0
for r in cell[cell.b.isin([0, 3]) & cell.MVT_ID.isin(pos.index)].itertuples():
    g = cell[(cell.mo != r.mo) & (cell.b == r.b) & (cell.cross == r.cross)]; n = len(g)
    cnt = {k: (g.cls == k).sum() for k in ["echo", "p24", "norm"]}; pri = {"echo": 0.7, "p24": 0.1, "norm": 0.2}
    pe, pq, pn = [(cnt[k] + pri[k] * 3) / (n + 3) for k in ("echo", "p24", "norm")]
    vals[pos[r.MVT_ID]] = np.round((pe * r.D + pq * P24 + pn * NORM) / (pe + pq + pn)); n_h += 1
# 2 tail patch (head approximated by p, n)
dt = d[d.LOBT_f.isna()].copy(); dt["g"] = dt.D; dt["cp"] = ((dt.BLOCK_TIME_UTC - dt.SCHED_TIME_UTC).dt.total_seconds().abs() <= 6)
Hm = H.set_index("MVT_ID")
rows = dt[(dt.g > 10000) & (dt.g <= 25000) & dt.MVT_ID.isin(pos.index)]
n_t = 0
for r in rows.itertuples():
    def pbx(lo, hi):
        t = dt[(dt.mo != r.mo) & (dt.g > lo) & (dt.g <= hi) & (dt.cross == r.cross)]; return (t.cp.sum() + 0.7 * 3) / (len(t) + 3)
    cur = vals[pos[r.MVT_ID]]; pa = float(Hm.p.get(r.MVT_ID, 0.5)); n_own = float(Hm.n.get(r.MVT_ID, 1200))
    pb = pbx(14400, 20000) if r.g <= 20000 else pbx(20000, 25000)
    p = pa if r.g <= 14400 else 0.5 * pa + 0.5 * pb
    mix = p * r.g + (1 - p) * n_own
    vals[pos[r.MVT_ID]] = max(round(0.5 * cur + 0.5 * mix if r.g <= 14400 else mix), 0); n_t += 1
# 3 LIRF arrival rule
APT = {"EDDF", "EDDM", "EGLL", "EHAM", "LEBL", "LEMD", "LFPG", "LIRF", "LSZH", "LTFM"}
dep = A[A.PHASE == "DEP"]; arr = A[A.PHASE == "ARR"]
nm = dep[dep.LOBT_f.isna() & (dep.ADEP.astype(str) == "LIRF") & dep.ADES.astype(str).isin(APT)]
cand = arr[["FLIGHT", "ADEP", "ADES", "MVT_TIME_UTC", "LOBT_f", "AOBT_3_f"]].rename(columns={"MVT_TIME_UTC": "T_arr", "LOBT_f": "LOBT_a", "AOBT_3_f": "AOBT_a"})
m = nm.merge(cand, on=["FLIGHT", "ADEP", "ADES"], how="inner"); m["dt"] = (m.T_arr - m.MVT_TIME_UTC).dt.total_seconds()
m = m[(m.dt > 0) & (m.dt < 6 * 3600)].sort_values("dt").drop_duplicates("MVT_ID"); m = m[m.LOBT_a.notna() & m.AOBT_a.notna()].copy()
m["gL"] = (m.MVT_TIME_UTC - m.LOBT_a).dt.total_seconds(); m["gA"] = (m.MVT_TIME_UTC - m.AOBT_a).dt.total_seconds()
m["gS"] = (m.MVT_TIME_UTC - m.SCHED_TIME_UTC).dt.total_seconds()
m = m[((m.gS - m.gL).abs() <= 3606) & (m.gS >= 4400) & m.MVT_ID.isin(pos.index)]
vals[pos[m.MVT_ID].to_numpy()] = np.round(np.maximum(m.gA - 51 + 112.0, 0))
# window
D_all = A[A.PHASE == "DEP"].set_index("MVT_ID").reindex(Z.MVT_ID)
gL = (D_all.MVT_TIME_UTC - D_all.LOBT_f).dt.total_seconds().to_numpy()
vals = np.where(np.isnan(gL), vals, np.clip(vals, np.maximum(gL - 3606, 0), gL + 3606))
y = Z.y.to_numpy(); r_ = lambda a, mk: np.sqrt(np.mean((a[mk] - y[mk]) ** 2))
mo = A.set_index("MVT_ID").MVT_TIME_UTC.reindex(Z.MVT_ID).dt.month.to_numpy()
for name, ms in [("Jan+Jul", [1, 7]), ("Feb+Jun", [2, 6]), ("all", list(range(1, 13)))]:
    k = np.isin(mo, ms); print(f"{name}: traj-patched {r_(Z.sys.to_numpy(), k):.3f} -> with rules {r_(vals, k):.3f}")
print("hedge rows", n_h, "tail rows", n_t, "arrival rows", len(m))
pd.DataFrame({"MVT_ID": Z.MVT_ID, "sys": vals}).to_parquet(OUT, index=False)
