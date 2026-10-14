"""ADS-B residual corrector on top of the v13 system.  Grouped-by-day CV on the Jan+Jul 2025 validation months.

usage: python corrector.py <features_all.parquet> <out_dir>
Base = v13 validation prediction rebuilt from the v12-model OOF components and the Kumo holdout (normal branch
0.7 / 0.3), assembled exactly as in audit_2026_10_03/analyze.py.  Only ADS-B-matched rows that are not under a
hard override (Rome no-AOBT rule, ARVT_3 < takeoff rule) are corrected.  A control model with the same rows and
no ADS-B features shows how much of the gain is ADS-B rather than generic recalibration.
"""
import json, os, sys
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import GroupKFold

R = "<project_root>/prc_taxi_v10_research/outputs/"
CLIP = 1800.0


def assemble(frame, normal):
    prob = frame.p.to_numpy(); gs = frame.g_SCHED.to_numpy(); ga = frame.g_AOBT.to_numpy()
    pred = prob * gs + (1 - prob) * normal
    rome = (frame.apt.astype(str) == "LIRF").to_numpy() & (frame.aobt_missing.to_numpy() == 1) & (gs > 14000)
    tl = (frame.arv3_minus_T.to_numpy() < 0) & (ga > 3000)
    ev = prob * gs + (1 - prob) * normal
    pred[rome] = gs[rome]; pred[tl] = .75 * ga[tl] + .25 * ev[tl]
    return np.maximum(pred, 0), rome | tl


def add_features(D):
    for c in ["taxi_left", "taxi_at_stand", "taxi_first", "turn_min"]:
        D["d_" + c] = D[c] - D.pred
    D["unc"] = D.t_left - D.t_at_stand
    D["src"] = D.stand_src.map({"inbound": 2, "static": 1, "none": 0}).astype(float)
    D["match_cs"] = D.match_cs.astype(float)
    D["apt_c"] = pd.Categorical(D.apt.astype(str), categories=sorted(D.apt.astype(str).unique()))
    D["d_n"] = D.n - D.pred
    return D


ADSB_F = ["d_taxi_left", "d_taxi_at_stand", "d_taxi_first", "d_turn_min", "unc", "rest_dur", "src", "gs_first",
          "n_pts", "max_gap", "dt_takeoff", "match_cs"]
BASE_F = ["apt_c", "pred", "p", "d_n", "g_AOBT", "aobt_missing"]
PARAMS = dict(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=100, subsample=0.8,
              subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0, objective="huber", alpha=200.0, verbose=-1)


def cv(D, feats, groups, k=10):
    oof = np.zeros(len(D))
    for tr, te in GroupKFold(k).split(D, groups=groups):
        mdl = lgb.LGBMRegressor(**PARAMS).fit(D.iloc[tr][feats], D.r.iloc[tr].clip(-CLIP, CLIP))
        oof[te] = mdl.predict(D.iloc[te][feats])
    return oof


if __name__ == "__main__":
    feat_path, out_dir = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    V = pd.read_parquet(R + "kaggle_v11/validation_oof.parquet")
    K = pd.read_parquet(R + "kumo_blend/kumo_holdout.parquet").set_index("MVT_ID").loc[V.MVT_ID]
    V["n"] = 0.7 * V.n.to_numpy() + 0.3 * K.n_kumo.to_numpy()
    V["pred"], V["override"] = assemble(V, V.n.to_numpy())
    y = V.y.to_numpy(float)
    print(f"v13 validation rebuilt: RMSE {np.sqrt(np.mean((V.pred - y) ** 2)):.2f} (expected ~315.1)")

    X = pd.read_parquet(feat_path)
    X = X[X.split == "train"].drop(columns=["split"])
    D = V.merge(X, on="MVT_ID", how="left")
    assert len(D) == len(V)
    D = add_features(D)
    D["r"] = D.y - D.pred
    elig = D.t_takeoff.notna() & ~D.override
    E = D[elig].reset_index(drop=True)
    print(f"eligible (matched, no override): {len(E):,} of {len(D):,} ({len(E) / len(D) * 100:.1f}%)")

    res = {}
    for name, feats in [("adsb", BASE_F + ADSB_F), ("control_no_adsb", BASE_F)]:
        oof = cv(E, feats, E.day)
        res[name] = oof
    ordm = (D.y <= 7200) & (D.is_fill == 0)
    base_sse = ((D.pred - D.y) ** 2).sum()
    report = {}
    for name, oof in res.items():
        for s in [0.5, 0.75, 1.0]:
            new = D.pred.copy(); new[elig.values] = np.maximum(E.pred + s * oof, 0).values
            e_new = (new - D.y) ** 2; e_old = (D.pred - D.y) ** 2
            rec = dict(all=float(np.sqrt(e_new.mean())), all_base=float(np.sqrt(e_old.mean())),
                       ordinary=float(np.sqrt(e_new[ordm].mean())), ordinary_base=float(np.sqrt(e_old[ordm].mean())),
                       eligible=float(np.sqrt(e_new[elig].mean())), eligible_base=float(np.sqrt(e_old[elig].mean())),
                       dSSE_pct=float((e_new.sum() / base_sse - 1) * 100),
                       Jan=float(np.sqrt(e_new[D.mo == 1].mean())), Jan_base=float(np.sqrt(e_old[D.mo == 1].mean())),
                       Jul=float(np.sqrt(e_new[D.mo == 7].mean())), Jul_base=float(np.sqrt(e_old[D.mo == 7].mean())))
            report[f"{name}@{s}"] = rec
            print(f"{name:16s} s={s:4.2f} | all {rec['all_base']:.2f}->{rec['all']:.2f} | ordinary {rec['ordinary_base']:.2f}->"
                  f"{rec['ordinary']:.2f} | eligible {rec['eligible_base']:.1f}->{rec['eligible']:.1f} | "
                  f"Jan {rec['Jan_base']:.1f}->{rec['Jan']:.1f} Jul {rec['Jul_base']:.1f}->{rec['Jul']:.1f} | SSE {rec['dSSE_pct']:+.2f}%")

    oof = res["adsb"]
    E["corr"] = oof; E["new"] = np.maximum(E.pred + oof, 0)
    E["e_old"] = (E.pred - E.y) ** 2; E["e_new"] = (E.new - E.y) ** 2
    print("\nby airport (eligible rows):")
    print(E.groupby("apt").apply(lambda g: pd.Series(dict(n=len(g), share_all=len(g) / (D.apt == g.name).sum(),
          rmse_old=np.sqrt(g.e_old.mean()), rmse_new=np.sqrt(g.e_new.mean()),
          dSSE_bn=(g.e_new.sum() - g.e_old.sum()) / 1e9))).round(3).to_string())
    print("\nby evidence type:")
    print(E.groupby("stand_src").apply(lambda g: pd.Series(dict(n=len(g), rmse_old=np.sqrt(g.e_old.mean()),
          rmse_new=np.sqrt(g.e_new.mean()), mean_abs_corr=g["corr"].abs().mean()))).round(1).to_string())
    print("\ncorrection size quantiles:", E["corr"].abs().quantile([.5, .9, .99, .999, 1]).round(0).to_dict())
    big = E.y > 7200
    print(f"rows with label > 7200 among eligible: {big.sum()}, SSE change there {(E.e_new[big].sum() - E.e_old[big].sum()) / 1e9:+.2f} bn")
    worst = (E.e_new - E.e_old).nlargest(5)
    print("five rows the corrector hurts most (label, base, new):")
    print(E.loc[worst.index, ["apt", "y", "pred", "new", "stand_src", "d_taxi_left", "d_taxi_first"]].round(0).to_string())
    E[["MVT_ID", "day", "apt", "y", "pred", "corr", "new", "stand_src"]].to_parquet(os.path.join(out_dir, "corrector_oof.parquet"))
    json.dump(report, open(os.path.join(out_dir, "corrector_cv.json"), "w"), indent=1)
