"""Post-processing of a base run whose out-of-fold predictions may cover any set of 2025 months (v23: all twelve).

usage: python post_v23.py <oof.parquet> <rank_components.parquet> <out_dir> [--corr-months all|jj] [--cv fold|day] [--no-rome] [--tag NAME]

Steps (each printed on Jan+Jul and on all OOF months):
 (0) engine weights (detector by log-loss, normal branch by RMSE on clean rows) and the notebook's assembly rules;
 (1) Rome copy probability replaced by sigmoid(0.5*logit(stage2(p)) + 0.5*logit(p_head)) (rome_integrate.py recipe;
     stage2 cross-fitted over month-pair folds, head = 12-month SSE-trained Rome head, out-of-fold by the same folds);
 (2) schedule-copy term removed where the LOBT window makes a copy impossible;
 (3) ADS-B + OPDI residual corrector (FEATS_STP + OPDI, BIG LightGBM), trained on rows of --corr-months
     ('jj' = Jan+Jul only, the old recipe; 'all' = every OOF month), cross-fitted by month-pair fold (default) or by day;
     corrections applied except at LFPG/LTFM;
 (4) LOBT window projection.
Ranking rows get the same chain with models fitted on all OOF rows.  Writes <out_dir>/val_<tag>.parquet and
<out_dir>/rank_<tag>.parquet (MVT_ID, pred) plus a submission-format file in the template order.
"""
import os, sys, json, argparse
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupKFold

ROOT = "<project_root>"
sys.path.insert(0, ROOT + "/research_leaps_2026_10_04/analysis/adsb")
import corrector as c
from corrector_cfg import FEATS_STP, add_stand, eligible, first_xy
from v17_lib import BIG

ap = argparse.ArgumentParser()
ap.add_argument("oof"); ap.add_argument("rank"); ap.add_argument("out")
ap.add_argument("--corr-months", default="all"); ap.add_argument("--cv", default="fold")
ap.add_argument("--no-rome", action="store_true"); ap.add_argument("--tag", default="v23")
ap.add_argument("--feat", default="<scratch>")
ap.add_argument("--seeds", type=int, default=1); ap.add_argument("--mixcorr", action="store_true"); ap.add_argument("--dump", default=""); ap.add_argument("--rome-p", default="exp13", choices=["exp13", "gated", "stand", "gated_blend"]); ap.add_argument("--rome-kumo", type=float, default=0.0); ap.add_argument("--kumo-copy-dir", default="<scratch>")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
P3 = "<scratch>"
ROME = ROOT + "/research_gap_2026_10_04/rome/"
CACHE = "<scratch>"
W = 3606.0
EXC = {"LFPG", "LTFM"}; OPDI_ONLY_EXC = {"LIRF"}
OF = ["o_linked", "d_o_first", "d_o_grd1", "d_o_twy1", "d_o_park", "d_o_rwy", "o_park_use", "o_grd1_park", "o_grd1_use",
      "o_n_twy", "o_n_rwy", "o_n_park", "o_ref_eq", "o_n_ev"]
FE = FEATS_STP + OF
ENG = ["xgboost", "catboost"]
lg = lambda p: np.log(np.clip(p, 1e-5, 1 - 1e-5) / (1 - np.clip(p, 1e-5, 1 - 1e-5)))
sig = lambda z: 1 / (1 + np.exp(-z))

V = pd.read_parquet(args.oof); C = pd.read_parquet(args.rank)
if "fold" not in V.columns:
    V["fold"] = "1-7"
V["fold"] = V.fold.astype(str)
FOLDS = sorted(V.fold.unique())
ENG = [e for e in ENG if f"{e}_detector" in V.columns and f"{e}_detector" in C.columns]
print("OOF rows", len(V), "folds", FOLDS, "| rank rows", len(C), "| engines", ENG, flush=True)
assert V.MVT_ID.is_unique and C.MVT_ID.is_unique and len(C) == 344841

# ---------------- (0) engine weights + assembly
def simplex(k, step=0.1):
    m = int(round(1 / step)); pts = []
    def rec(pre, left, d):
        if d == k - 1: pts.append(np.array(pre + [left]) / m); return
        for i in range(left + 1): rec(pre + [i], left - i, d + 1)
    rec([], m, 0); return pts
def logloss(y, p): p = np.clip(p, 1e-6, 1 - 1e-6); return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
def normal_branch(F, e, r):
    ga = F.g_AOBT.to_numpy("float64"); fin = F.aobt_missing.to_numpy() == 0
    gate = fin & (ga > 0) & (ga <= 3600)
    return np.where(gate, (1 - r) * F[f"{e}_direct"].to_numpy() + r * (ga + F[f"{e}_resid"].to_numpy()), F[f"{e}_direct"].to_numpy())
yv = V.y.to_numpy(float); fill = V.is_fill.to_numpy() == 1; clean = ~fill & (yv <= 7200)
wd = min(simplex(2), key=lambda w: logloss(fill, sum(wi * V[f"{e}_detector"].to_numpy() for wi, e in zip(w, ENG))))
RW = {}
for e in ENG:
    RW[e] = min((0.0, 0.25, 0.4, 0.5, 0.6, 0.75), key=lambda r: np.mean((normal_branch(V, e, r)[clean] - yv[clean]) ** 2))
wn = min(simplex(2), key=lambda w: np.mean((sum(wi * normal_branch(V, e, RW[e]) for wi, e in zip(w, ENG))[clean] - yv[clean]) ** 2))
print("weights detector", dict(zip(ENG, wd)), "normal", dict(zip(ENG, wn)), "resid", RW, flush=True)
for F in (V, C):
    F["p"] = sum(wi * F[f"{e}_detector"].to_numpy() for wi, e in zip(wd, ENG))
    F["n"] = sum(wi * normal_branch(F, e, RW[e]) for wi, e in zip(wn, ENG))

A = pd.read_parquet(CACHE, columns=["MVT_ID", "MVT_TIME_UTC", "LOBT_f", "SCHED_TIME_UTC", "AOBT_3_f"])
dayv = V[["MVT_ID"]].merge(A[["MVT_ID", "MVT_TIME_UTC"]], on="MVT_ID", how="left").MVT_TIME_UTC.dt.strftime("%Y-%m-%d").to_numpy()
V["day"] = dayv
jj = V.mo.isin([1, 7]).to_numpy()

def show(pred, tag, extra=""):
    e = (pred - yv) ** 2
    s = f"{tag:52s} Jan+Jul {np.sqrt(e[jj].mean()):7.2f} (Jan {np.sqrt(e[V.mo.to_numpy() == 1].mean()):7.2f} Jul {np.sqrt(e[V.mo.to_numpy() == 7].mean()):7.2f})"
    if (~jj).any(): s += f" | all months {np.sqrt(e.mean()):7.2f} | other months {np.sqrt(e[~jj].mean()):7.2f}"
    print(s + extra, flush=True)

for F in (V, C):
    F["pred"], F["override"] = c.assemble(F, F.n.to_numpy())
show(V.pred.to_numpy(), "(0) base assembled")

# ---------------- (1) Rome probability
if not args.no_rome:
    B = pd.read_parquet(CACHE, columns=["MVT_ID", "MVT_TIME_UTC", "LOBT_f", "SCHED_TIME_UTC", "ADES"])
    B["gL"] = (B.MVT_TIME_UTC - B.LOBT_f).dt.total_seconds()
    B["hour"] = B.SCHED_TIME_UTC.dt.tz_localize("UTC").dt.tz_convert("Europe/Rome").dt.hour
    B["ades_code"] = B.ADES.astype("object").fillna("??").astype(str).str[:2].map(lambda s: ord(s[0]) * 32 + ord(s[1]) if len(s) >= 2 else 0)
    B = B[["MVT_ID", "gL", "hour", "ades_code"]]
    def rfeat(df):
        d = df[["MVT_ID", "p", "n", "g_SCHED", "aobt_missing"] + (["y", "fold"] if "y" in df else [])].merge(B, on="MVT_ID", how="left")
        d["lp"] = lg(d.p.values); d["g"] = d.g_SCHED; d["gn"] = d.g - d.n; d["nm"] = 1 - d.aobt_missing
        return d
    RF = ["lp", "g", "n", "gn", "nm", "gL", "hour", "ades_code"]
    RP = dict(objective="regression", learning_rate=0.05, num_leaves=7, min_data_in_leaf=80, feature_fraction=0.9, lambda_l2=10, verbose=-1, num_threads=8)
    def s2fit(a, rounds=60):
        ga, na, ya, lpa = a.g.values, a.n.values, a.y.values, a.lp.values
        def obj(pred, ds):
            p = sig(lpa + pred); r = p * ga + (1 - p) * na - ya; d = ga - na
            return 2 * r * d * p * (1 - p) / 1e4, np.maximum(2 * (d * p * (1 - p)) ** 2, 1e3) / 1e4
        return lgb.train({**RP, "objective": obj}, lgb.Dataset(a[RF], np.zeros(len(a))), rounds)
    vl = (V.apt.astype(str) == "LIRF").to_numpy() & ~V.override.to_numpy() & (yv < 85000)
    VL = rfeat(V[vl]).reset_index(drop=True)
    z = np.zeros(len(VL))
    if len(FOLDS) > 1:
        for f in FOLDS:
            te = VL.fold.to_numpy() == f
            z[te] = s2fit(VL[~te]).predict(VL[te][RF], raw_score=True)
    else:                                    # one fold only (old Jan+Jul runs): Jan scored by a Jul-trained model and vice versa
        mo = V.mo.to_numpy()[vl]
        for mth in (1, 7):
            te = mo == mth; z[te] = s2fit(VL[~te]).predict(VL[te][RF], raw_score=True)
    if args.rome_p == "exp13":
        H = pd.read_parquet(ROME + "exp13_oof.parquet")[["MVT_ID", "fold", "p_sse"]]
    else:                                     # Codex 5 Oct study: same-airline same-stand arrival context (codex_rome/REPORT.md)
        src = "rome_stand_new_features.parquet" if args.rome_p == "stand" else "rome_validated_new_features.parquet"
        col = "p_new_blend" if args.rome_p == "gated_blend" else "p_new"
        NR = pd.read_parquet(os.path.dirname(os.path.abspath(__file__)) + "/codex_rome/" + src)
        H = NR[NR.probability_source == "oof_month_pair"][["MVT_ID", "fold", col]].rename(columns={col: "p_sse"})
        HT_NEW = NR[NR.probability_source != "oof_month_pair"][["MVT_ID", col]].rename(columns={col: "p_head"})
    H["fold"] = H.fold.str.replace(r"[() ]", "", regex=True).str.replace(",", "-")
    if args.rome_kumo > 0:                    # Kumo in-context copy classifier (kumo3c), logit-mixed into the head probability
        KO = pd.read_parquet(args.kumo_copy_dir + "/kumo_copy_oof.parquet")[["MVT_ID", "q1"]]
        H = H.merge(KO, on="MVT_ID", how="left")
        H["p_sse"] = np.where(H.q1.notna(), sig((1 - args.rome_kumo) * lg(H.p_sse.values) + args.rome_kumo * lg(H.q1.fillna(0.5).values)), H.p_sse)
        H = H.drop(columns="q1")
    HV = VL[["MVT_ID", "fold"]].merge(H, on=["MVT_ID", "fold"], how="left")
    miss = HV.p_sse.isna().to_numpy()
    print(f"Rome rows {len(VL):,}; head OOF missing for {miss.sum()} rows (kept stage-2 only there)", flush=True)
    pnew = np.where(miss, sig(VL.lp.values + z), sig(0.5 * (VL.lp.values + z) + 0.5 * lg(HV.p_sse.fillna(0.5).values)))
    V.loc[vl, "p"] = pnew
    m_full = s2fit(VL)
    cl = (C.apt.astype(str) == "LIRF").to_numpy() & ~C.override.to_numpy()
    CL = rfeat(C[cl]).reset_index(drop=True)
    Ht = pd.read_parquet(ROME + "rome_head_test.parquet")[["MVT_ID", "p_head"]] if args.rome_p == "exp13" else HT_NEW
    if args.rome_kumo > 0:
        KR = pd.read_parquet(args.kumo_copy_dir + "/kumo_copy_rank.parquet")[["MVT_ID", "q1"]]
        Ht = Ht.merge(KR, on="MVT_ID", how="left")
        Ht["p_head"] = np.where(Ht.q1.notna(), sig((1 - args.rome_kumo) * lg(Ht.p_head.values) + args.rome_kumo * lg(Ht.q1.fillna(0.5).values)), Ht.p_head)
        Ht = Ht.drop(columns="q1")
    CH = CL[["MVT_ID"]].merge(Ht, on="MVT_ID", how="left"); assert CH.p_head.notna().all()
    C.loc[cl, "p"] = sig(0.5 * (CL.lp.values + m_full.predict(CL[RF], raw_score=True)) + 0.5 * lg(CH.p_head.values))
    for F in (V, C):
        F["pred"], F["override"] = c.assemble(F, F.n.to_numpy())
    show(V.pred.to_numpy(), "(1) + Rome head")

# ---------------- features for (2)-(4)
X = pd.read_parquet(args.feat)
O = pd.concat([pd.read_parquet(P3 + "match_all2025n.parquet"), pd.read_parquet(P3 + "match_2026n.parquet")]).drop(columns=["split", "apt"])
O = O.drop_duplicates("MVT_ID")
def window(F):
    F = F.merge(A, on="MVT_ID", how="left")
    F["gL"] = (F.MVT_TIME_UTC - F.LOBT_f).dt.total_seconds()
    F["s_out"] = (F.SCHED_TIME_UTC - F.LOBT_f).dt.total_seconds().abs() > W
    F["gA3"] = (F.MVT_TIME_UTC - F.AOBT_3_f).dt.total_seconds()
    return F.drop(columns=["MVT_TIME_UTC", "LOBT_f", "SCHED_TIME_UTC", "AOBT_3_f"])
def build(F, split):
    D = F.merge(X[X.split == split].drop(columns=["split"] + (["day"] if "day" in F.columns else [])), on="MVT_ID", how="left")
    D = D.merge(O, on="MVT_ID", how="left")
    D = window(add_stand(first_xy(c.add_features(D))))
    assert len(D) == len(F) and (D.MVT_ID.to_numpy() == F.MVT_ID.to_numpy()).all()
    return D
def refresh(F, pred):
    F = F.copy(); F["pred"] = pred
    for k in ["taxi_left", "taxi_at_stand", "taxi_first", "turn_min"]:
        F["d_" + k] = F[k] - F.pred
    F["d_taxi_left_st"] = F.taxi_left_st - F.pred; F["d_taxi_at_st"] = F.taxi_at_st - F.pred; F["d_n"] = F.n - F.pred
    for k in ["first", "grd1", "twy1", "park", "rwy"]:
        F[f"d_o_{k}"] = F[f"o_taxi_{k}"] - F.pred
    return F
def nocopy(F):
    m = (F.s_out & ~F.override & (F.p > 0)).to_numpy()
    pred = F.pred.to_numpy().copy(); pred[m] = np.maximum(F.n.to_numpy()[m], 0)
    return pred, m
def clip2(pred, gL, gA):
    out = np.where(np.isnan(gL), pred, np.clip(pred, np.maximum(gL - W, 0), gL + W))
    deep = (np.nan_to_num(gL - W, nan=-1e18) - pred > W) & (gA - 51 >= gL - W) & (gA - 51 <= gL + W)
    out[deep] = gA[deep] - 51
    return out, deep

D = build(V, "train"); T = build(C, "rank")
apt = D.apt.astype(str).to_numpy(); gL = D.gL.to_numpy()
D = refresh(D, D.pred.to_numpy()); T = refresh(T, T.pred.to_numpy())
pv, mv = nocopy(D); D = refresh(D, pv)
pt, mt = nocopy(T); T = refresh(T, pt)
show(pv, "(2) + copy term removed outside window")

if args.dump:
    keep = list(dict.fromkeys(["MVT_ID", "y", "mo", "fold", "day", "apt", "pred", "p", "n", "g_SCHED", "override", "gL", "gA3", "is_fill"] + FE + ["t_takeoff", "partial", "o_taxi_grd1", "o_taxi_twy1"]))
    D[[k for k in keep if k in D.columns]].to_parquet(args.dump + "_val.parquet", index=False)
    T[[k for k in keep if k in T.columns]].to_parquet(args.dump + "_rank.parquet", index=False)
    print("dumped", args.dump, flush=True)
def elig_of(F):
    a = F.apt.astype(str).to_numpy()
    op_ev = (F.o_taxi_grd1.notna() | F.o_taxi_twy1.notna()).to_numpy()
    return eligible(F) | (op_ev & ~F.override.to_numpy() & ~np.isin(a, list(OPDI_ONLY_EXC)))
ev = elig_of(D); evt = elig_of(T)
cm = jj if args.corr_months == "jj" else np.ones(len(D), bool)
print(f"corrector: eligible validation rows {ev.sum():,} (training on {(ev & cm).sum():,}, months={args.corr_months}, cv={args.cv}); eligible ranking rows {evt.sum():,}", flush=True)
r_all = (D.y - D.pred).clip(-c.CLIP, c.CLIP).to_numpy()
def mk(seed): return lgb.LGBMRegressor(**{**BIG, "random_state": seed})
corr = np.zeros(len(D))
groups = D.fold.to_numpy() if (args.cv == "fold" and len(FOLDS) > 1) else D.day.to_numpy()
nsplit = len(FOLDS) if (args.cv == "fold" and len(FOLDS) > 1) else 10
idx_ev = np.flatnonzero(ev)
for tr, te in GroupKFold(nsplit).split(idx_ev, groups=groups[idx_ev]):
    tri = idx_ev[tr]; tri = tri[cm[tri]]; tei = idx_ev[te]
    pr = np.zeros(len(tei))
    for s in range(args.seeds):
        pr += mk(s).fit(D.iloc[tri][FE], r_all[tri]).predict(D.iloc[tei][FE]) / args.seeds
    corr[tei] = pr
app = ev & ~np.isin(apt, list(EXC))
full = D.pred.to_numpy().copy(); full[app] = np.maximum(full[app] + corr[app], 0)
show(full, "(3) + ADS-B/OPDI corrector")
if args.mixcorr:
    # structured: correct the NORMAL branch with ADS-B (trained on clean non-copy rows), re-mix with p on copy-prone rows
    Dn = refresh(D, D.n.to_numpy())
    rn = (D.y - D.n).clip(-c.CLIP, c.CLIP).to_numpy()
    clean_ = (D.is_fill.to_numpy() == 0) & (D.y.to_numpy() <= 7200)
    corr_n = np.zeros(len(D))
    for tr, te in GroupKFold(nsplit).split(idx_ev, groups=groups[idx_ev]):
        tri = idx_ev[tr]; tri = tri[cm[tri] & clean_[tri]]; tei = idx_ev[te]
        corr_n[tei] = mk(0).fit(Dn.iloc[tri][FE], rn[tri]).predict(Dn.iloc[tei][FE])
    pp = D.p.to_numpy(); gg = D.g_SCHED.to_numpy(); nn = D.n.to_numpy()
    for thr in (0.02, 0.05, 0.1):
        sel = app & (pp > thr) & ~D.override.to_numpy() & ~D.s_out.to_numpy()
        alt = full.copy(); alt[sel] = np.maximum(pp[sel] * gg[sel] + (1 - pp[sel]) * np.maximum(nn[sel] + corr_n[sel], 0), 0)
        e0 = (full - yv) ** 2; e1 = (alt - yv) ** 2; lirf = apt == "LIRF"
        show(alt, f"(3b) structured mixture on p>{thr} ({sel.sum()} rows)", f" | LIRF rows {np.sqrt(e0[lirf].mean()):.1f}->{np.sqrt(e1[lirf].mean()):.1f}")
fv, dv = clip2(full, gL, D.gA3.to_numpy())
show(fv, "(4) + LOBT window", f" | deep rows {dv.sum()}")

# ranking chain
fit_rows = np.flatnonzero(ev & cm)
ct = np.zeros(len(T))
for s in range(args.seeds):
    ct += mk(s).fit(D.iloc[fit_rows][FE], r_all[fit_rows]).predict(T[FE]) / args.seeds
appt = evt & ~T.apt.astype(str).isin(EXC).to_numpy()
ft = T.pred.to_numpy().copy(); ft[appt] = np.maximum(ft[appt] + ct[appt], 0)
ft, dt_ = clip2(ft, T.gL.to_numpy(), T.gA3.to_numpy())
print(f"ranking: corrected {appt.sum():,} rows, copy term removed on {mt.sum():,}, deep window rows {dt_.sum()}", flush=True)

tag = args.tag
pd.DataFrame({"MVT_ID": D.MVT_ID.to_numpy(), "day": D.day.to_numpy(), "fold": D.fold.to_numpy(), "mo": D.mo.to_numpy(), "apt": apt, "y": yv,
              "base": V.pred.to_numpy(), "nocopy": pv, "corr_oof": full, "final": fv, "elig": ev, "p": D.p.to_numpy(), "n": D.n.to_numpy(),
              "override": D.override.to_numpy()}).to_parquet(f"{args.out}/val_{tag}.parquet", index=False)
pd.DataFrame({"MVT_ID": T.MVT_ID.to_numpy(), "pred": ft, "p": T.p.to_numpy(), "n": T.n.to_numpy(), "override": T.override.to_numpy(),
              "elig": evt}).to_parquet(f"{args.out}/rank_{tag}.parquet", index=False)
json.dump({"weights_detector": list(map(float, wd)), "weights_normal": list(map(float, wn)), "resid": RW, "folds": FOLDS,
           "corr_months": args.corr_months, "cv": args.cv, "rome": not args.no_rome}, open(f"{args.out}/cfg_{tag}.json", "w"), indent=1)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from testmix import score as tm_score
Vt = pd.DataFrame({"MVT_ID": D.MVT_ID.to_numpy(), "y": yv, "mo": D.mo.to_numpy(), "base": V.pred.to_numpy(), "corr": full, "final": fv})
for col in ("base", "corr", "final"):
    a = tm_score(Vt, col); j = tm_score(Vt, col, months=[1, 7])
    print(f"2026-mix ordinary RMSE estimate [{col}]: all OOF months {a['est_rmse']:.2f} | Jan+Jul only {j['est_rmse']:.2f}", flush=True)
print("wrote", f"{args.out}/val_{tag}.parquet", f"{args.out}/rank_{tag}.parquet")
