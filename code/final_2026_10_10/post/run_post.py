"""Fit the OOF-trained post-processing models of one base system and apply the chain to ranking rows.

usage:
  python run_post.py --oof-heads F_heads.parquet --oof-raw "<glob of raw OOF fold files>" --movements movements.parquet
                     --evidence-dir <dir with adsb_features.parquet, opdi_features.parquet, context_features.parquet>
                     --rank-comp rank_components.parquet --rome-head rome_head_test.parquet
                     --kumo-direct kd.parquet --kumo-resid kr.parquet --ag ag.parquet --out out_dir
  --verify-state F_state.parquet : take p / n / override of the ranking rows from a frozen production state instead of
                                   the base components (checks this implementation against the saved v28 intermediates).
OOF inputs (2025): --oof-heads = post_v23 validation frame of the system (p, n, override, nocopy, final per 2025 row);
--oof-raw = the base model's raw out-of-fold columns (<engine>_detector/_direct/_resid) for the Rome stage-2 fit.
Writes out_dir/rank_post.parquet (MVT_ID, p, n, override, post, s3, kumo, ag) and out_dir/post_report.json.
"""
import argparse, glob, json, os, sys, time
import numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import postlib as L

ap = argparse.ArgumentParser()
ap.add_argument("--oof-heads", required=True); ap.add_argument("--oof-raw", required=True)
ap.add_argument("--movements", required=True); ap.add_argument("--evidence-dir", required=True)
ap.add_argument("--rank-comp"); ap.add_argument("--engine", default="catboost")
ap.add_argument("--rome-head"); ap.add_argument("--kumo-copy"); ap.add_argument("--rome-kumo", type=float, default=0.3)
ap.add_argument("--kumo-direct"); ap.add_argument("--kumo-resid"); ap.add_argument("--ag")
ap.add_argument("--verify-state"); ap.add_argument("--out", required=True)
ap.add_argument("--head-gate", type=float, default=0.0,
                help="where n or the prediction before the Kumo / AG heads exceeds this, the heads may only raise it (final file: 3000; 0 = off as in v24-v30)")
ap.add_argument("--head-gate-apts", default="LIRF", help="airports the guard applies to (comma list; 'ALL' = every airport as in v31)")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
t0 = time.time()
log = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
rep = {}

M = pd.read_parquet(args.movements, columns=["MVT_ID", "PHASE", "ADEP", "ADES", "MVT_TIME_UTC", "LOBT_f", "SCHED_TIME_UTC", "AOBT_3_f", "ARVT_3_f"])
M = M[M.PHASE == "DEP"].drop(columns="PHASE").reset_index(drop=True)
EVD = args.evidence_dir
AB = pd.read_parquet(f"{EVD}/adsb_features.parquet"); OP = pd.read_parquet(f"{EVD}/opdi_features.parquet")
CX = pd.read_parquet(f"{EVD}/context_features.parquet")
CXCOLS = [c for c in CX.columns if c.startswith("cx_")]
CX = CX.rename(columns={c: c[3:] for c in CXCOLS}); S3F = [c[3:] for c in CXCOLS]
log("evidence rows: adsb", len(AB), "opdi", len(OP), "context", len(CX))

# ------------------------------------------------------------------ OOF frame (2025)
H = pd.read_parquet(args.oof_heads)
G = M[["MVT_ID"]].copy()
D = H.copy()
# g_AOBT / aobt_missing / g_SCHED / arv3_minus_T of the OOF rows from the movement table
mm = D[["MVT_ID"]].merge(M, on="MVT_ID", how="left")
T = mm.MVT_TIME_UTC
D["g_AOBT"] = (T - mm.AOBT_3_f).dt.total_seconds().to_numpy(); D["aobt_missing"] = mm.AOBT_3_f.isna().astype("int8").to_numpy()
D["g_SCHED"] = (T - mm.SCHED_TIME_UTC).dt.total_seconds().to_numpy()
D = L.attach_evidence(D, AB, OP)
D = L.add_window(D, M)
D = L.corr_features(D, D.nocopy.to_numpy())
ev = L.eligible(D)
rep["oof_eligible"] = int(ev.sum()); rep["oof_eligible_agree_with_saved"] = float((ev == D.elig.to_numpy()).mean())
log(f"OOF rows {len(D):,}; corrector-eligible {ev.sum():,} (agreement with saved flag {rep['oof_eligible_agree_with_saved']:.5f})")
yv = D.y.to_numpy(float)
r_all = np.clip(yv - D.nocopy.to_numpy(), -L.CLIP, L.CLIP)
corr_model = lgb.LGBMRegressor(**{**L.BIG, "random_state": 0}).fit(D.loc[ev, L.FE], r_all[ev])
corr_model.booster_.save_model(f"{args.out}/corrector.txt")
log("corrector fitted")

# stage 3 on the post_v23 output (pf = final)
V = H[["MVT_ID", "y", "p", "n", "override", "final", "apt"]].merge(CX, on="MVT_ID", how="left")
V["pf"] = V.final; V["apt_c"] = pd.Categorical(V.apt.astype(str), categories=L.APTS10)
S3X = ["pf", "p", "n", "apt_c"] + S3F
ok = ~V.override.to_numpy().astype(bool)
r3 = np.clip(V.y.to_numpy(float) - V.pf.to_numpy(), -1800, 1800)
s3_model = lgb.LGBMRegressor(**L.S3P).fit(V.loc[ok, S3X], r3[ok])
s3_model.booster_.save_model(f"{args.out}/stage3.txt")
log("stage 3 fitted")

# Rome stage 2 on raw OOF LIRF rows
R = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(args.oof_raw))], ignore_index=True)
e = args.engine
R["p"] = R[f"{e}_detector"]; R["n"] = L.normal_branch(R[f"{e}_direct"], R[f"{e}_resid"], R.g_AOBT, R.aobt_missing)
_, R["override"] = L.assemble(R, R.n.to_numpy())
vl = (R.apt.astype(str) == "LIRF").to_numpy() & ~R.override.to_numpy() & (R.y.to_numpy() < 85000)
VL = L.rome_frame(R[vl], M)
rome_model = L.s2fit(VL)
rome_model.save_model(f"{args.out}/rome_stage2.txt")
rep["rome_stage2_rows"] = int(len(VL)); rep["rome_stage2_folds"] = sorted(R.fold.astype(str).unique().tolist())
log(f"Rome stage 2 fitted on {len(VL):,} LIRF rows from folds {rep['rome_stage2_folds']}")

# ------------------------------------------------------------------ ranking rows
if args.verify_state:
    C = pd.read_parquet(args.verify_state)[["MVT_ID", "p", "n", "override", "apt"]]
    cm = C[["MVT_ID"]].merge(M, on="MVT_ID", how="left"); T = cm.MVT_TIME_UTC
    C["g_AOBT"] = (T - cm.AOBT_3_f).dt.total_seconds().to_numpy(); C["aobt_missing"] = cm.AOBT_3_f.isna().astype("int8").to_numpy()
    C["g_SCHED"] = (T - cm.SCHED_TIME_UTC).dt.total_seconds().to_numpy()
    C["arv3_minus_T"] = (cm.ARVT_3_f - T).dt.total_seconds().to_numpy()
    pred, ovr = L.assemble(C, C.n.to_numpy())
    rep["verify_override_agree"] = float((ovr == C.override.to_numpy(bool)).mean())
    C["pred"] = pred
else:
    C = pd.read_parquet(args.rank_comp)
    C["p"] = C[f"{e}_detector"]; C["n"] = L.normal_branch(C[f"{e}_direct"], C[f"{e}_resid"], C.g_AOBT, C.aobt_missing)
    C["pred"], C["override"] = L.assemble(C, C.n.to_numpy())
    cl = (C.apt.astype(str) == "LIRF").to_numpy() & ~C.override.to_numpy()
    CL = L.rome_frame(C[cl], M)
    Hd = pd.read_parquet(args.rome_head)[["MVT_ID", "p_head"]]
    if args.kumo_copy:                     # Kumo in-context copy classifier, logit-mixed into the head (post_v23 --rome-kumo)
        KR = pd.read_parquet(args.kumo_copy)[["MVT_ID", "q1"]]
        Hd = Hd.merge(KR, on="MVT_ID", how="left")
        Hd["p_head"] = np.where(Hd.q1.notna(), L.sig((1 - args.rome_kumo) * L.lg(Hd.p_head.values) + args.rome_kumo * L.lg(Hd.q1.fillna(0.5).values)), Hd.p_head)
        rep["rome_kumo_cover"] = float(Hd.q1.notna().mean())
    CH = CL[["MVT_ID"]].merge(Hd, on="MVT_ID", how="left")
    miss = CH.p_head.isna().to_numpy()
    rep["rome_rank_rows"] = int(cl.sum()); rep["rome_head_missing"] = int(miss.sum())
    z2 = rome_model.predict(CL[L.RF], raw_score=True)
    pr = np.where(miss, L.sig(CL.lp.values + z2), L.sig(0.5 * (CL.lp.values + z2) + 0.5 * L.lg(CH.p_head.fillna(0.5).values)))
    C.loc[cl, "p"] = pr
    C["pred"], C["override"] = L.assemble(C, C.n.to_numpy())
C = L.add_window(C, M)
C = L.attach_evidence(C, AB, OP)
C = L.corr_features(C, C.pred.to_numpy())
pt, mt = L.nocopy(C)
C = L.corr_features(C, pt)
evt = L.eligible(C)
ct = corr_model.predict(C[L.FE])
appt = evt & ~C.apt.astype(str).isin(L.EXC_CORR).to_numpy()
ft = pt.copy(); ft[appt] = np.maximum(ft[appt] + ct[appt], 0)
ft, deep = L.clip2(ft, C.gL.to_numpy(), C.gA3.to_numpy())
C["post"] = ft
rep.update(rank_rows=int(len(C)), copy_removed=int(mt.sum()), corrected=int(appt.sum()), deep_window=int(deep.sum()))
# stage 3
C3 = C[["MVT_ID", "p", "n", "apt"]].merge(CX, on="MVT_ID", how="left")
C3["pf"] = C.post.to_numpy(); C3["apt_c"] = pd.Categorical(C3.apt.astype(str), categories=L.APTS10)
sel = C.apt.astype(str).isin(L.S3_APTS).to_numpy() & ~C.override.to_numpy().astype(bool)
s3 = s3_model.predict(C3[S3X])
C["s3"] = np.where(sel, np.maximum(C.post.to_numpy() + s3, 0), C.post.to_numpy())
rep["stage3_rows"] = int(sel.sum())
# Kumo + AG heads
def head(path, col):
    if not path:
        return np.full(len(C), np.nan)
    h = pd.read_parquet(path); return C[["MVT_ID"]].merge(h[["MVT_ID", col]], on="MVT_ID", how="left")[col].to_numpy(float)
kd, kr, nag = head(args.kumo_direct, "n_kumo"), head(args.kumo_resid, "n_kumo"), head(args.ag, "n_LightGBMXT")
pv, nv, ov = C.p.to_numpy(float), C.n.to_numpy(float), C.override.to_numpy(bool)
C["kumo"] = L.kumo_step(C.s3.to_numpy(), pv, nv, ov, kd, kr)
C["ag"] = L.ag_step(C.kumo.to_numpy(), pv, nv, ov, nag)
if args.head_gate > 0:   # departures predicted long: the heads may raise the prediction, never lower it
    long_ = ~((nv <= args.head_gate) & (C.s3.to_numpy() <= args.head_gate)); s3v = C.s3.to_numpy()
    if args.head_gate_apts != "ALL":   # Rome: its long predictions come from the schedule-copy term, not from the normal taxi
        long_ &= C.apt.astype(str).isin(args.head_gate_apts.split(",")).to_numpy()
    rep["head_gate"] = args.head_gate; rep["head_gate_rows_lowered_blocked"] = int((long_ & (C.ag.to_numpy() < s3v)).sum())
    C["kumo"] = np.where(long_, np.maximum(C.kumo.to_numpy(), s3v), C.kumo.to_numpy())
    C["ag"] = np.where(long_, np.maximum(C.ag.to_numpy(), s3v), C.ag.to_numpy())
rep.update(kumo_direct_cover=float(np.isfinite(kd).mean()), kumo_resid_cover=float(np.isfinite(kr).mean()), ag_cover=float(np.isfinite(nag).mean()))
C[["MVT_ID", "p", "n", "override", "post", "s3", "kumo", "ag"]].to_parquet(f"{args.out}/rank_post.parquet", index=False)
json.dump(rep, open(f"{args.out}/post_report.json", "w"), indent=1)
log(json.dumps(rep))
if args.verify_state:
    S = pd.read_parquet(args.verify_state).set_index("MVT_ID").loc[C.MVT_ID]
    for mine, theirs in [("s3", "before"), ("kumo", "kumo"), ("ag", "ag_saved")]:
        d = C[mine].to_numpy() - S[theirs].to_numpy()
        log(f"verify {mine:5s} vs saved {theirs:9s}: RMS {np.sqrt(np.mean(d ** 2)):8.3f}  max {np.abs(d).max():9.2f}  rows |d|>1 s {(np.abs(d) > 1).sum():,}")
