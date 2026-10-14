#!/usr/bin/env python3
"""Rebuild peaceful-bridge_final.parquet from the stored components (stages B3-B15 of code/final_2026_10_10/run_final_models.sh).

python main_final.py                 # run every stage, write output/peaceful-bridge_final.parquet, compare with reference/
python main_final.py --from B6       # restart at a stage (earlier outputs stay in work/)
python main_final.py --trace         # also log every file the stages read (work/trace.log)
KUMO_W=0.6 STACK_W=0.75 META_W=1.4 META_WL=0.84 python main_final.py --until B12   # B15 "strong" component (copy
                                     # work/final/submission/level_out.parquet to weights/predictions/final/strong_level_out.parquet)
"""
import argparse, glob, hashlib, json, os, subprocess, sys, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "code"; HERE = CODE / "final_2026_10_10"
WORK = ROOT / "work"; W = WORK / "final"
OUT = Path(__file__).resolve().parent / "output"
FZ = CODE / "research_goal220_2026_10_07" / "data"
PY = sys.executable
STAGES = ["B3", "B4", "B4b", "B5", "B6", "B7", "B9", "B9b", "B10", "B11", "B12", "B13", "B14", "B15"]


def layout(manifest):
    for item in json.loads(Path(manifest).read_text()):
        dst = ROOT / item["dst"]; src = Path(item["src"]) if os.path.isabs(item["src"]) else ROOT / item["src"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.is_symlink() or dst.exists():
            continue
        dst.symlink_to(src)
    for d in ["post_f", "stack", "submission"]:
        (W / d).mkdir(parents=True, exist_ok=True)
    (WORK / "daily").mkdir(parents=True, exist_ok=True); OUT.mkdir(exist_ok=True)


def run(cmd, env=None, cwd=None, out=None):
    e = dict(os.environ); e.update(env or {})
    t0 = time.time(); print("  $", " ".join(str(c) for c in cmd)[:230], flush=True)
    f = open(out, "w") if out else None
    r = subprocess.run([str(c) for c in cmd], env=e, cwd=cwd, stdout=f or None)
    if f: f.close()
    if r.returncode:
        sys.exit(f"stage command failed ({r.returncode})")
    print(f"    {time.time() - t0:.0f}s", flush=True)


def stage(name, args):
    P = lambda *a: HERE.joinpath(*a)
    sub = W / "submission"; post = W / "post_f"; stk = W / "stack"; traj = W / "traj"
    pru25, pru26 = WORK / "pru" / "all_pre_departure_delays_2025.csv", WORK / "pru" / "all_pre_departure_delays_2026.csv"
    pub25, pub26 = FZ / "frozen_rank" / "taxi_out_additional_time_2025.csv", FZ / "frozen_rank" / "taxi_out_additional_time_2026.csv"
    trajs = ",".join(str(traj / f) for f in ["traj_rank.parquet", "traj_rank_s1.parquet", "traj_rank_s2.parquet"])
    if name == "B3":
        run([PY, P("post", "run_post.py"), "--oof-heads", FZ / "frozen_validation" / "F_heads.parquet",
             "--oof-raw", str(WORK / "kout*" / "prc-2026-taxi-out-v26[abc]" / "prc2026" / "outputs" / "oof_fold_*.parquet"),
             "--movements", W / "movements.parquet", "--evidence-dir", W / "evidence",
             "--rank-comp", W / "base_f" / "prc2026" / "outputs" / "rank_components.parquet",
             "--rome-head", W / "rome" / "rome_gated_final.parquet", "--kumo-copy", W / "aux" / "kumo_copy_rank.parquet",
             "--kumo-direct", W / "aux" / "kumo_direct_rank.parquet", "--kumo-resid", W / "aux" / "kumo_resid_rank.parquet",
             "--ag", W / "aux" / "ag_rank.parquet", "--head-gate", "3000", "--out", post])
    elif name == "B4":
        C = pd.read_parquet(post / "rank_post.parquet"); C[["MVT_ID"]].assign(pred=C.ag).to_parquet(stk / "rank_ag.parquet", index=False)
        run([PY, "prepare.py"], cwd=P("stacker"), out=stk / "prepare.log",
            env={"PRC_STACK_CACHE": str(stk), "PRC_STACK_EVAL": str(WORK / "F_val_prestack.parquet"), "PRC_STACK_RANK": str(stk / "rank_ag.parquet")})
        run([PY, P("stacker", "stacker.py"), "full", stk, stk / "stacker_rank.parquet"])
        run([PY, P("post", "apply_stacker.py"), post / "rank_post.parquet", stk / "stacker_rank.parquet", W / "movements.parquet", post / "stacked_pred.parquet"])
    elif name == "B4b":
        run([PY, P("post", "apply_trajectory.py"), post / "rank_post.parquet", post / "stacked_pred.parquet", trajs, post / "system_pred.parquet"])
    elif name == "B5":
        run([PY, P("post", "final_rules.py"), post / "system_pred.parquet", W / "movements.parquet", W / "rome" / "rome_head_final.parquet",
             pub25, pub26, W / "data" / "final_submitting.parquet", sub / "rules_out.parquet", "--caps", "--report", sub / "rules_report.json"])
    elif name == "B6":
        run([PY, P("post", "apply_daily.py"), sub / "rules_out.parquet", W / "movements.parquet", pru25, pru26, WORK, sub / "daily.parquet"],
            out=sub / "daily_report.json")
    elif name == "B7":
        run([PY, P("validation", "rules_oof.py"), WORK, WORK / "daily" / "sys_rules.parquet"])
        procs = []
        for g in ["1,5,9", "2,6,10", "3,7,11", "4,8,12"]:
            tag = g.replace(",", "_"); e = dict(os.environ); e["PRC_SYS_FILE"] = str(WORK / "daily" / "sys_rules.parquet")
            procs.append(subprocess.Popen([PY, str(P("validation", "daily_mo12.py")), str(WORK / "daily" / f"mo12_rulesmo12_{tag}.parquet"), g],
                                          env=e, stdout=open(WORK / "daily" / f"mo12_rulesmo12_{tag}.log", "w")))
        for p in procs:
            if p.wait(): sys.exit("daily_mo12 failed")
    elif name == "B9":
        env = {"META_LONG": "1", "META_DIAG": "1", "META_PDD25": str(pru25), "META_PDD26": str(pru26),
               "META_TRAJ25": str(WORK / "traj_fold" / "cand_*_r1300k.parquet"), "META_TRAJ26": trajs,
               "META_SEQ25": str(traj / "seqsum_train.parquet"), "META_SEQ26": str(traj / "seqsum_rank.parquet"),
               "META_MO12_OUT": str(sub / "meta_mo12_2025.parquet"),
               "META_ADSB25": str(W / "evidence" / "adsb_features.parquet"), "META_ADSB26": str(W / "evidence" / "adsb_features.parquet")}
        run([PY, P("post", "meta_corrector.py"), sub / "daily.parquet", sub / "daily_daily_sidecar.parquet", post / "rank_post.parquet",
             W / "movements.parquet", str(WORK / "daily" / "mo12_rulesmo12_*_m*.parquet"), FZ / "frozen_validation" / "F_heads.parquet", sub / "meta.parquet"], env=env)
    elif name == "B9b":
        run([PY, P("post", "rome_resolve.py"), sub / "meta.parquet", sub / "daily_daily_sidecar.parquet", W / "movements.parquet", pru25, pru26, WORK, sub / "resolved.parquet"])
    elif name == "B10":
        run([PY, P("post", "evidence_rules.py"), sub / "resolved.parquet", W / "movements.parquet", W / "evidence" / "adsb_features.parquet",
             sub / "meta_mo12_2025.parquet", sub / "evidence_out.parquet", "--report", sub / "evidence_report.json"])
    elif name == "B11":
        pub = ROOT / "data" / "competition" / "ranking.parquet"
        also = ["--also", pub] if pub.exists() else []
        run([PY, P("post", "mvt_grid_rule.py"), sub / "evidence_out.parquet", W / "data" / "final_ranking.parquet", W / "movements.parquet",
             sub / "grid_out.parquet", *also, "--report", sub / "mvt_grid_report.json"])
    elif name == "B12":
        run([PY, P("post", "level_final.py"), sub / "grid_out.parquet", W / "data" / "final_ranking.parquet", W / "movements.parquet", pub25, pub26,
             sub / "level_out.parquet", "--report", sub / "level_final_report.json"])
    elif name == "B13":
        # release blend: January / July rows averaged with the run of the same chain on the public ranking release (the v45 upload)
        run([PY, P("post", "release_blend.py"), sub / "level_out.parquet", ROOT / "reference" / "peaceful-bridge_v45.parquet",
             W / "data" / "final_ranking.parquet", ROOT / "data" / "competition" / "ranking.parquet", sub / "release_out.parquet",
             "--report", sub / "release_blend_report.json"])
    elif name == "B14":
        # public-board experiments only (v47-v50 uploads): leaderboard-weighted blend of pipeline generations; its public file must
        # equal the v50 upload. NOT used by the final file (B15 starts from the B13 output).
        run([PY, P("post", "generation_blend.py"), P("post", "generation_blend_spec.json"), ROOT / "reference", sub / "release_out.parquet",
             ROOT / "data" / "competition" / "ranking.parquet", W / "data" / "final_ranking.parquet", sub / "generation_public.parquet",
             sub / "generation_out.parquet"])
        ref = ROOT / "reference" / "peaceful-bridge_v50.parquet"
        print("    public file sha", sha(sub / "generation_public.parquet")[:12], "v50 upload sha", sha(ref)[:12])
    elif name == "B15":
        # stronger learned corrections, same change on every month outside LIRF (stored "strong" run, see post/strong_feb_jun.py)
        run([PY, P("post", "strong_feb_jun.py"), sub / "release_out.parquet", sub / "level_out.parquet",
             ROOT / "weights" / "predictions" / "final" / "strong_level_out.parquet", ROOT / "data" / "competition" / "ranking.parquet",
             W / "data" / "final_ranking.parquet", sub / "peaceful-bridge_final.parquet", "--all-months"])


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def check(out, ref):
    A, B = pd.read_parquet(out), pd.read_parquet(ref)
    assert len(A) == len(B) and (A.MVT_ID_mvt.to_numpy() == B.MVT_ID_mvt.to_numpy()).all(), "row order differs"
    d = A.TAXITIME_SEC_mvt.to_numpy(float) - B.TAXITIME_SEC_mvt.to_numpy(float)
    print(f"rows {len(A)}  identical {np.mean(d == 0):.4%}  RMS diff {np.sqrt(np.mean(d ** 2)):.3f} s  max |diff| {np.abs(d).max():.0f} s")
    print("sha256 output   ", sha(out)[:16]); print("sha256 reference", sha(ref)[:16])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", default="B3", choices=STAGES); ap.add_argument("--only", default="")
    ap.add_argument("--until", default="B15", choices=STAGES)
    ap.add_argument("--manifest", default=str(Path(__file__).resolve().parent / "manifest.json"))
    ap.add_argument("--trace", action="store_true"); ap.add_argument("--no-layout", action="store_true")
    a = ap.parse_args()
    if not a.no_layout:
        layout(a.manifest)
    os.environ["PRC_MOVEMENTS"] = str(W / "movements.parquet")
    if a.trace:
        os.environ["TRACE_LOG"] = str(WORK / "trace.log"); os.environ["PYTHONPATH"] = str(ROOT / "tools" / "trace") + os.pathsep + os.environ.get("PYTHONPATH", "")
    todo = [a.only] if a.only else STAGES[STAGES.index(a.start):STAGES.index(a.until) + 1]
    t0 = time.time()
    for s in todo:
        print(f"== {s}", flush=True); stage(s, a)
    fin = W / "submission" / "peaceful-bridge_final.parquet"
    if fin.exists() and "B15" in todo:
        OUT.mkdir(exist_ok=True); (OUT / fin.name).write_bytes(fin.read_bytes())
        ref = ROOT / "reference" / "peaceful-bridge_final.parquet"
        if ref.exists():
            check(OUT / fin.name, ref)
    print(f"done in {(time.time() - t0) / 60:.1f} min")
