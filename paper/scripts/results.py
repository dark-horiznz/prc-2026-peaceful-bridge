"""Turn the experiment outputs into the numbers, tables and figures of the paper.

Intervals are 95 % percentile intervals of the paired RMSE difference under a bootstrap that resamples whole calendar days
(all airports together), 4000 replicates.
usage: python results.py <experiments dir> <figures dir>
"""
import os
import glob, json, sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

E, FIG = sys.argv[1], sys.argv[2]
sys.path.insert(0, f"{E}/scripts")
from style import BLUE, ORANGE, AQUA, INK, MUTED, LIGHT, setup, panel, save
setup()
PW = os.environ["PRC_WORK"]
W, O = f"{E}/work", f"{E}/out"
MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()

# ---------------------------------------------------------------- common frame
B = pd.read_parquet(f"{PW}/F_val_prestack.parquet").set_index("MVT_ID")
ids = B.index
y = B.y.to_numpy(float)
M = pd.read_parquet(f"{PW}/final/movements.parquet", columns=["MVT_ID", "PHASE", "FLIGHT", "ADEP", "ADES", "MVT_TIME_UTC", "SCHED_TIME_UTC",
                                                              "LOBT_f", "split"])
Md = M[(M.PHASE == "DEP") & (M.split == "train")].set_index("MVT_ID").reindex(ids)
mo = Md.MVT_TIME_UTC.dt.month.to_numpy()
day = pd.factorize(Md.MVT_TIME_UTC.dt.strftime("%m-%d"))[0]
apt = Md.ADEP.astype(str).to_numpy()
d = (Md.MVT_TIME_UTC - Md.SCHED_TIME_UTC).dt.total_seconds().to_numpy()
typical = (y >= 0) & (y <= 7200)
NDAY = day.max() + 1
rng = np.random.default_rng(2026)
BOOT = rng.integers(0, NDAY, (4000, NDAY))
WT = np.stack([np.bincount(b, minlength=NDAY) for b in BOOT]).astype(float)
CNT = np.bincount(day, minlength=NDAY).astype(float)


def rmse(p, m=None):
    e = p - y if m is None else (p - y)[m]
    return float(np.sqrt(np.mean(e ** 2)))


def ci(p_new, p_old, m=None):
    k = np.ones(len(y)) if m is None else m.astype(float)
    a = np.bincount(day, k * (p_new - y) ** 2, NDAY); b = np.bincount(day, k * (p_old - y) ** 2, NDAY)
    n = WT @ np.bincount(day, k, NDAY)
    diff = np.sqrt((WT @ a) / n) - np.sqrt((WT @ b) / n)
    return [float(np.quantile(diff, 0.025)), float(np.quantile(diff, 0.975))]


def summary(p):
    return dict(nonrome=rmse(p, apt != "LIRF"), rmse=rmse(p), typical=rmse(p, typical), mae=float(np.mean(np.abs(p - y))), janjul=rmse(p, np.isin(mo, [1, 7])),
                febjun=rmse(p, np.isin(mo, [2, 6])))


R = {}
col = lambda f, c, key="MVT_ID": pd.read_parquet(f).set_index(key)[c].reindex(ids).to_numpy(float)

# ---------------------------------------------------------------- E1 / E2
A = pd.read_parquet(f"{W}/ablation/ablation_oof.parquet").set_index("MVT_ID").reindex(ids)
AOBT = pd.read_parquet(f"{W}/train_X.parquet", columns=["MVT_ID", "g_AOBT"]).set_index("MVT_ID").g_AOBT.reindex(ids).to_numpy(float)
stands = pd.read_parquet(f"{PW}/final/movements.parquet", columns=["MVT_ID", "RUNWAY", "STAND"]).set_index("MVT_ID").reindex(ids)
folds = B.fold.to_numpy()
lut = np.zeros(len(ids)); am = np.zeros(len(ids))
key = pd.Series(apt) + "|" + stands.RUNWAY.astype(str).to_numpy() + "|" + stands.STAND.astype(str).to_numpy()
for k in np.unique(folds):
    tr, te = folds != k, folds == k
    ma = pd.Series(y[tr]).groupby(apt[tr]).mean()
    am[te] = ma.reindex(apt[te]).to_numpy()
    mk = pd.Series(y[tr]).groupby(key[tr].to_numpy()).agg(["mean", "size"])
    t = mk.reindex(key[te].to_numpy())
    n = t["size"].fillna(0).to_numpy()
    lut[te] = (n * t["mean"].fillna(0).to_numpy() + 20 * am[te]) / (n + 20)
aobt = np.where(np.isfinite(AOBT), np.maximum(AOBT, 0), am)
base_models = [("Airport mean", am), ("Stand and runway mean", lut), ("NM-derived taxi-out", aobt)]
steps = [("cum_A_flight", "Flight and airport attributes"), ("cum_B_nm", "+ NM times"), ("cum_C_traffic", "+ traffic and turnaround"),
         ("cum_D_weather", "+ weather"), ("cum_E_adsb", "+ ADS-B ground tracks"), ("cum_F_opdi", "+ OPDI events"),
         ("cum_G_queue", "+ queue context (all 227)")]
prev = None
R["references"] = {n: summary(p) for n, p in base_models}
R["features"] = []
for c, name in steps:
    p = A[c].to_numpy(float)
    rec = dict(name=name, **summary(p))
    if prev is not None:
        rec["delta"] = rec["rmse"] - rmse(prev); rec["ci"] = ci(p, prev)
        rec["delta_typical"] = rec["typical"] - rmse(prev, typical)
    R["features"].append(rec); prev = p
direct = A.direct_all.to_numpy(float)
mixes = [("direct_all", "Direct regression"), ("mix_hard", "Hard gate, classifier"), ("mix_soft", "Soft gate, classifier weight"),
         ("mix_sse", "Soft gate, squared-error weight")]
R["mixture"] = []
for c, name in mixes:
    p = A[c].to_numpy(float)
    rec = dict(name=name, **summary(p))
    rec["delta"] = rec["rmse"] - rmse(direct); rec["ci"] = ci(p, direct)
    cp = (apt == "LIRF") & (d > 3600)
    rec["rome_late"] = rmse(p, cp)
    R["mixture"].append(rec)

# ---------------------------------------------------------------- E-chain
V = B.copy()
C = pd.read_parquet(f"{PW}/stack_jj/cv_oof.parquet").set_index("MVT_ID")["corr"].reindex(ids).to_numpy()
s0 = V.final.to_numpy(float)
mv = (apt != "LIRF") & (s0 <= 3000)
s1 = s0.copy(); s1[mv] = np.maximum(s0[mv] + 0.5 * C[mv], 0)
H = pd.read_parquet(os.environ["PRC_HEADS"],
                    columns=["MVT_ID", "p", "n", "override"]).set_index("MVT_ID").reindex(ids)
Cd = pd.concat([pd.read_parquet(f) for f in glob.glob(f"{PW}/traj_fold/cand_*_r1300k.parquet")]).drop_duplicates("MVT_ID").set_index("MVT_ID").candidate.reindex(ids).to_numpy()
pp, nn = H.p.to_numpy(float), H.n.to_numpy(float)
el = np.isfinite(Cd) & (pp <= 0.2) & (nn <= 3000) & (s1 <= 3000) & ~H["override"].fillna(True).astype(bool).to_numpy()
s2 = s1.copy(); s2[el] = np.maximum(s1[el] + 0.3 * (1 - pp[el]) * np.clip(Cd[el] - nn[el], -900, 900), 0)
s3 = col(f"{W}/chain/sys_rules.parquet", "sys")
Dm = pd.concat([pd.read_parquet(f) for f in glob.glob(f"{W}/chain/mo12_*_m*.parquet")])
s4 = Dm.set_index("MVT_ID").after.reindex(ids).to_numpy(float); s4 = np.where(np.isfinite(s4), s4, s3)
s5 = col(f"{W}/chain/meta_mo12.parquet", "pred"); s5 = np.where(np.isfinite(s5), s5, s4)

# evidence steps (post/evidence_rules.py), month-held-out
BANDS = [-1, 60, 180, 600, 1e12]
dep = M[(M.PHASE == "DEP") & M.LOBT_f.isna() & M.ADEP.astype(str).isin({"LIRF", "LTFM", "EGLL", "LEMD", "EDDM"}) & (M.split == "train")].copy()
arr = M[(M.PHASE == "ARR") & M.LOBT_f.notna()][["FLIGHT", "ADEP", "ADES", "MVT_TIME_UTC", "LOBT_f"]].rename(columns={"MVT_TIME_UTC": "T_arr", "LOBT_f": "LOBT_a"})
for c_ in ["FLIGHT", "ADEP", "ADES"]:
    dep[c_] = dep[c_].astype(str); arr[c_] = arr[c_].astype(str)
o = dep.merge(arr, on=["FLIGHT", "ADEP", "ADES"]); o["dt"] = (o.T_arr - o.MVT_TIME_UTC).dt.total_seconds()
o = o[(o.dt >= 600) & (o.dt <= 72000)].sort_values("dt").drop_duplicates("MVT_ID")
gwin = pd.Series((o.MVT_TIME_UTC - o.LOBT_a).dt.total_seconds().to_numpy(), index=o.MVT_ID.to_numpy()).reindex(ids).to_numpy()
lo, hi = gwin - 3631, gwin + 3631
s6a = s5.copy(); ins = np.isfinite(gwin) & (s6a > lo) & (s6a < hi)
up = ins & ((lo < 120) | ((hi - s6a) <= (s6a - lo))); dn = ins & ~up
s6a[up] = np.where((apt[up] == "LIRF") & (d[up] > hi[up]), d[up], hi[up]); s6a[dn] = lo[dn]
AD = pd.read_parquet(f"{PW}/final/evidence/adsb_features.parquet", columns=["MVT_ID", "ab_taxi_left_st", "ab_unc_st"]).set_index("MVT_ID").reindex(ids)
ev = AD.ab_taxi_left_st.to_numpy(float); ok = np.isfinite(ev) & (ev > 0) & (ev < 7200); lu = AD.ab_unc_st.to_numpy(float) <= 30
s6 = s6a.copy()
for m in range(1, 13):
    tr, te = ok & (mo != m), ok & (mo == m)
    off = pd.Series(y[tr] - ev[tr]).groupby(apt[tr]).agg(["median", "size"]); pooled = float(np.median(y[tr] - ev[tr]))
    offs = {a: (float(r["median"]) if r["size"] >= 50 else pooled) for a, r in off.iterrows()}
    ye_tr = ev[tr] + np.array([offs.get(a, pooled) for a in apt[tr]]); bt = np.digitize(np.abs(ye_tr - s6a[tr]), BANDS[1:-1])
    wts = {}
    for k in range(4):
        for u in (False, True):
            s = (bt == k) & (lu[tr] == u); x = (ye_tr - s6a[tr])[s]; rr = (y[tr] - s6a[tr])[s]
            wts[(k, u)] = float(np.clip((x * rr).sum() / max((x * x).sum(), 1e-9), 0, 1)) if s.sum() >= 100 else 0.0
    ye = ev[te] + np.array([offs.get(a, pooled) for a in apt[te]]); bb = np.digitize(np.abs(ye - s6a[te]), BANDS[1:-1])
    s6[te] = s6a[te] + np.array([wts[(k, bool(u))] for k, u in zip(bb, lu[te])]) * (ye - s6a[te])

# take-off second rule at Paris CDG (post/mvt_grid_rule.py), offset from the other months
sec = Md.MVT_TIME_UTC.dt.second.to_numpy()
flag = (apt == "LFPG") & (sec > 6) & (sec < 54) & Md.LOBT_f.notna().to_numpy()
ml = (Md.MVT_TIME_UTC - Md.LOBT_f).dt.total_seconds().to_numpy()
s7 = s6.copy()
for m in range(1, 13):
    off = np.median((ml - y)[flag & (mo != m)])
    te = flag & (mo == m)
    s7[te] = np.clip(np.maximum(s6[te], ml[te] - off), np.maximum(ml[te] - 3606, 0), ml[te] + 3606)

chain = [("Base estimate", s0), ("G1 neighbourhood stacking", s1), ("G2 trajectory encoding", s2),
         ("G3 record consistency", s3), ("G4 aggregate reconciliation", s4), ("G5 residual correction", s5), ("G6 surface evidence", s6),
         ("G7 timestamp consistency", s7)]
R["chain"] = []
prev = None
for name, p in chain:
    rec = dict(name=name, **summary(p))
    if prev is not None:
        rec["delta"] = rec["rmse"] - rmse(prev); rec["ci"] = ci(p, prev)
        rec["delta_typical"] = rec["typical"] - rmse(prev, typical)
        rec["delta_nonrome"] = rec["nonrome"] - rmse(prev, apt != "LIRF")
        rec["ci_nonrome"] = ci(p, prev, apt != "LIRF")
        rec["months_better"] = int(sum(rmse(p, mo == m) < rmse(prev, mo == m) for m in range(1, 13)))
        rec["monthly"] = [rmse(p, mo == m) - rmse(prev, mo == m) for m in range(1, 13)]
    R["chain"].append(rec); prev = p
R["total_delta"] = dict(delta=rmse(s7) - rmse(s0), ci=ci(s7, s0), delta_typical=rmse(s7, typical) - rmse(s0, typical))
R["monthly_final"] = [rmse(s7, mo == m) for m in range(1, 13)]
R["airports_final"] = {a: dict(base=rmse(s0, apt == a), final=rmse(s7, apt == a), typical=rmse(s7, (apt == a) & typical)) for a in sorted(set(apt))}

# ---------------------------------------------------------------- E3 reconciliation
def load(pattern, c):
    T = pd.concat([pd.read_parquet(f) for f in glob.glob(pattern)])
    v = T.set_index("MVT_ID")[c].reindex(ids).to_numpy(float)
    return np.where(np.isfinite(v), v, s3)


arms = [("Uniform", load(f"{W}/recon/simple_m*.parquet", "equal")), ("Proportional to predicted delay", load(f"{W}/recon/simple_m*.parquet", "proportional")),
        ("Error-variance weighted", load(f"{W}/recon/simple_m*.parquet", "wls")), ("Bayesian posterior", s4),
        ("Posterior and error-variance mean", 0.5 * s4 + 0.5 * load(f"{W}/recon/simple_m*.parquet", "wls")),
        ("Posterior, permuted totals", load(f"{W}/recon/shuffled_m*.parquet", "after")),
        ("Posterior, label totals (oracle)", load(f"{W}/recon/oracle_m*.parquet", "after"))]
R["recon_input"] = summary(s3)
R["recon"] = []
for name, p in arms:
    rec = dict(name=name, **summary(p))
    rec["delta"] = rec["rmse"] - rmse(s3); rec["ci"] = ci(p, s3)
    rec["delta_typical"] = rec["typical"] - rmse(s3, typical)
    rec["delta_nonrome"] = rec["nonrome"] - rmse(s3, apt != "LIRF")
    rec["ci_nonrome"] = ci(p, s3, apt != "LIRF")
    rec["months_better"] = int(sum(rmse(p, mo == m) < rmse(s3, mo == m) for m in range(1, 13)))
    R["recon"].append(rec)

# ---------------------------------------------------------------- anatomy of the remaining error
se = (s7 - y) ** 2
copy = (apt == "LIRF") & (d > 3600) & (np.abs(y - d) <= 10)
shift = (y > 80000)
nonm = Md.LOBT_f.isna().to_numpy()
cats = [("Date-shifted off-block", shift), ("No NM record", nonm & ~shift),
        ("Rome, schedule-coincident", copy & ~nonm & ~shift), ("Other, taxi-out > 30 min", (y > 1800) & ~copy & ~nonm & ~shift)]
rest = ~(cats[0][1] | cats[1][1] | cats[2][1] | cats[3][1])
cats.append(("Taxi-out ≤ 30 min", rest))
R["anatomy"] = [dict(name=n, flights=float(m.mean()), error=float(se[m].sum() / se.sum()), n=int(m.sum())) for n, m in cats]
srt = np.sort(se)[::-1]
R["top_error_share"] = {str(k): float(srt[:k].sum() / srt.sum()) for k in [14, 100, 2085]}
pd.DataFrame({"MVT_ID": ids, "mo": mo, "apt": apt, "y": y, "base": s0, "final": s7}).to_parquet(f"{O}/chain_predictions.parquet", index=False)
json.dump(R, open(f"{O}/results.json", "w"), indent=1)

# ---------------------------------------------------------------- figure: features and mixture
fig, (a, b) = plt.subplots(1, 2, figsize=(7.1, 2.75), layout="constrained", gridspec_kw={"width_ratios": [1.45, 1]})
F_ = R["features"]
yy = np.arange(len(F_))[::-1]
a.barh(yy, [r["rmse"] for r in F_], 0.6, color=BLUE)
for r, i in zip(F_, yy):
    a.text(r["rmse"] + 3, i, f"{r['rmse']:.1f}", va="center", fontsize=6.8)
    a.plot(r["typical"], i, "o", ms=4.5, mfc="white", mec=INK, mew=1.1)
a.set_yticks(yy); a.set_yticklabels([r["name"] for r in F_]); a.tick_params(axis="y", length=0); a.spines["left"].set_visible(False)
a.set_xlabel("RMSE (s)"); a.set_xlim(0, max(r["rmse"] for r in F_) * 1.13); a.grid(axis="x", color=LIGHT, lw=0.6)
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
a.legend(handles=[Patch(color=BLUE, label="all departures"), Line2D([], [], marker="o", ls="", mfc="white", mec=INK, ms=4.5, label="taxi-out ≤ 2 h")],
         loc="upper center", bbox_to_anchor=(0.4, 1.13), ncol=2, frameon=False, fontsize=6.8)
Mx = R["mixture"]
yy = np.arange(len(Mx))[::-1]
for r, i in zip(Mx, yy):
    b.plot(r["ci"], [i, i], color=BLUE, lw=1.6)
    b.plot(r["delta"], i, "o", ms=5, color=BLUE)
    if r["delta"]:
        b.annotate(f"{r['delta']:+.1f}", (r["delta"], i), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=6.8, bbox=dict(fc="white", ec="none", pad=0.6))
b.axvline(0, color=MUTED, lw=0.8, ls=(0, (3, 3)))
b.set_yticks(yy); b.set_yticklabels([r["name"].replace(", ", ",\n") for r in Mx])
b.tick_params(axis="y", length=0); b.spines["left"].set_visible(False); b.set_ylim(-0.6, len(Mx) - 0.4)
b.set_xlabel("Change in RMSE vs. direct regression (s)")
panel(a, "a", x=-0.55); panel(b, "b", x=-0.45)
save(fig, f"{FIG}/ablation.pdf")

# ---------------------------------------------------------------- figure: chain
ch = R["chain"][1:]
fig, (a, b) = plt.subplots(1, 2, figsize=(7.1, 2.85), layout="constrained", gridspec_kw={"width_ratios": [1, 1.25]}, sharey=True)
yy = np.arange(len(ch))[::-1]
for r, i in zip(ch, yy):
    a.plot(r["ci"], [i, i], color=BLUE, lw=1.8)
    a.plot(r["delta"], i, "o", ms=5, color=BLUE)
    a.annotate(f"{r['delta']:+.2f}", (r["delta"], i), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=6.8, bbox=dict(fc="white", ec="none", pad=0.6))
    for m, v in enumerate(r["monthly"]):
        b.plot(np.clip(v, -10, 4), i + (m - 5.5) * 0.018, "o", ms=3.4, color=ORANGE if m in (0, 6) else BLUE, alpha=0.8, mew=0)
for ax in (a, b):
    ax.axvline(0, color=MUTED, lw=0.8, ls=(0, (3, 3))); ax.grid(axis="y", color=LIGHT, lw=0.5)
a.set_yticks(yy); a.set_yticklabels([r["name"] for r in ch]); a.tick_params(axis="y", length=0)
a.set_ylim(-0.6, len(ch) - 0.4)
a.set_xlabel("Change in pooled RMSE (s), 95 % interval")
b.set_xlabel("Change in monthly RMSE (s)"); b.set_xlim(-10.4, 4.4); b.tick_params(axis="y", length=0)
b.legend(handles=[Line2D([], [], marker="o", ls="", color=ORANGE, ms=3.6, label="January, July"), Line2D([], [], marker="o", ls="", color=BLUE, ms=3.6, label="other months")],
         loc="lower left", frameon=False, fontsize=6.8)
panel(a, "a", x=-0.02); panel(b, "b", x=-0.02)
save(fig, f"{FIG}/chain.pdf")

# ---------------------------------------------------------------- figure: reconciliation
rc = R["recon"]
fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.5), layout="constrained", sharey=True)
yy = np.arange(len(rc))[::-1]
for ax, key, ck, title, letter in [(axs[0], "delta", "ci", "All airports", "a"), (axs[1], "delta_nonrome", "ci_nonrome", "Excluding Rome", "b")]:
    for r, i in zip(rc, yy):
        c = BLUE if r["name"] == "Bayesian posterior" else (ORANGE if ("permuted" in r["name"] or "oracle" in r["name"]) else "#7d8794")
        ax.plot(r[ck], [i, i], color=c, lw=1.8)
        ax.plot(r[key], i, "o", ms=5, color=c)
        ax.annotate(f"{r[key]:+.2f}".replace("-0.00", "0.00").replace("+0.00", "0.00"), (r[key], i), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=6.6, bbox=dict(fc="white", ec="none", pad=0.6))
    ax.axvline(0, color=MUTED, lw=0.8, ls=(0, (3, 3))); ax.grid(axis="x", color=LIGHT, lw=0.6)
    ax.set_title(title, fontsize=7.8); ax.set_xlabel("Change in RMSE (s)")
    ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False); panel(ax, letter, x=-0.04, y=1.02)
axs[0].set_yticks(yy); axs[0].set_yticklabels([r["name"].replace("Posterior, ", "Posterior,\n").replace("Proportional to ", "Proportional to\n").replace("Posterior and ", "Posterior and\n") for r in rc]); axs[0].set_ylim(-0.6, len(rc) - 0.3)
save(fig, f"{FIG}/reconciliation.pdf")

# ---------------------------------------------------------------- figure: remaining error
an = R["anatomy"]
fig, ax = plt.subplots(figsize=(7.1, 1.95), layout="constrained")
yy = np.arange(len(an))[::-1]
ax.barh(yy + 0.19, [r["flights"] * 100 for r in an], 0.34, color="#b9c2cc", label="share of departures")
ax.barh(yy - 0.19, [r["error"] * 100 for r in an], 0.34, color=BLUE, label="share of squared error")
for r, i in zip(an, yy):
    ax.text(r["error"] * 100 + 0.8, i - 0.19, f"{r['error'] * 100:.0f} %", va="center", fontsize=6.8)
    f_ = r["flights"] * 100
    ax.text(f_ + 0.8, i + 0.19, f"{f_:.3f} %" if f_ < 0.1 else (f"{f_:.1f} %"), va="center", fontsize=6.8, color=MUTED)
ax.set_yticks(yy); ax.set_yticklabels([r["name"] for r in an]); ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
ax.set_xlabel("Share (%)"); ax.set_xlim(0, 108); ax.legend(frameon=False, fontsize=6.8, loc="center right")
save(fig, f"{FIG}/anatomy.pdf")

# ---------------------------------------------------------------- console summary
for k in ["references", "features", "mixture", "chain", "recon_input", "recon", "anatomy", "top_error_share", "total_delta", "airports_final"]:
    v = R[k]
    if isinstance(v, list):
        print(f"== {k}")
        for r in v:
            print("  ", {a_: (round(b_, 3) if isinstance(b_, float) else ([round(x, 2) for x in b_] if a_ in ("ci",) else b_)) for a_, b_ in r.items() if a_ != "monthly"})
    else:
        print(f"== {k}", json.dumps(v, default=float)[:900])
