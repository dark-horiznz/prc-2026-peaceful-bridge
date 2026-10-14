import itertools
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path("<project_root>")
R = Path("<scratch>")
S = R / "3372f966-b6bd-402f-aff5-f84edaca1651/scratchpad"
P3 = R / "83432f18-1b60-4ae6-8e20-7e603dde2c40/scratchpad"
POST = R / "74870dc6-c38c-4396-a103-2646935ffe3f/scratchpad/post_v21test"
FEAT = R / "6374282e-a56e-4c46-b540-df32154fdb80/scratchpad/adsb_full/features_425.parquet"
CACHE = Path("<scratch>")


def rmse(p, y, mask=None):
    p = np.asarray(p, float)
    y = np.asarray(y, float)
    if mask is None:
        mask = np.ones(len(y), bool)
    return float(np.sqrt(np.mean((p[mask] - y[mask]) ** 2)))


def simplex4():
    return [np.array(w, float) / 10 for w in itertools.product(range(11), repeat=4) if sum(w) == 10]


def vload(path, name):
    return pd.read_parquet(path)[["MVT_ID", "y", "final", "elig", "is_fill"]].rename(columns={"final": name})


def main():
    print("== artifact availability ==")
    for p in [
        P3 / "wrapper_test2/base_round3_val.parquet",
        S / "v19romer3/base_round3_val.parquet",
        S / "v21romer3/base_round3_val.parquet",
        POST / "val_v21test.parquet",
        POST / "rank_v21test.parquet",
    ]:
        print(p, p.exists())

    print("\n== v23 assembler validation join and weights ==")
    V = vload(P3 / "wrapper_test2/base_round3_val.parquet", "A")
    B = vload(S / "v19romer3/base_round3_val.parquet", "B")[["MVT_ID", "B"]]
    C = vload(S / "v21romer3/base_round3_val.parquet", "C")[["MVT_ID", "C"]]
    Dv0 = pd.read_parquet(POST / "val_v21test.parquet")
    Dv = Dv0[Dv0.mo.isin([1, 7])][["MVT_ID", "final", "apt", "mo"]].rename(columns={"final": "D"})
    print("rows A/B/C/D", len(V), len(B), len(C), len(Dv))
    Vm = V.merge(B, on="MVT_ID").merge(C, on="MVT_ID").merge(Dv, on="MVT_ID", how="inner")
    print("joined rows", len(Vm), "unique", Vm.MVT_ID.is_unique)
    missing = set(V.MVT_ID) - set(Vm.MVT_ID)
    print("A rows missing after inner join", len(missing))

    F = pd.read_parquet(FEAT, columns=["MVT_ID", "split", "t_takeoff", "partial"])
    O = pd.concat(
        [
            pd.read_parquet(P3 / f"opdi/match_{y}n.parquet", columns=["MVT_ID", "o_taxi_grd1", "o_taxi_twy1"])
            for y in (2025, 2026)
        ]
    ).drop_duplicates("MVT_ID")
    F = F.merge(O, on="MVT_ID", how="left")
    F["ev"] = F.t_takeoff.notna() | (F.partial == 1) | F.o_taxi_grd1.notna() | F.o_taxi_twy1.notna()
    Vm = Vm.merge(F[["MVT_ID", "ev"]], on="MVT_ID", how="left")
    y = Vm.y.to_numpy()
    jan = (Vm.mo == 1).to_numpy()
    grp_none = (~Vm.ev.fillna(False).to_numpy()) & (Vm.apt.astype(str).to_numpy() != "LIRF")
    M = np.vstack([Vm[k].to_numpy() for k in "ABCD"])
    grid = simplex4()

    def best(mask):
        return min(grid, key=lambda w: (((w @ M[:, mask]) - y[mask]) ** 2).sum())

    masks = {
        "E_all": ~grp_none,
        "E_jan": ~grp_none & jan,
        "E_jul": ~grp_none & ~jan,
        "N_all": grp_none,
        "N_jan": grp_none & jan,
        "N_jul": grp_none & ~jan,
    }
    weights = {k: best(v) for k, v in masks.items()}
    for k, w in weights.items():
        print(k, w.tolist(), "rows", int(masks[k].sum()))

    def blend(w_e, w_n):
        return np.where(grp_none, w_n @ M, w_e @ M)

    for name, w_e, w_n in [
        ("all/all", weights["E_all"], weights["N_all"]),
        ("jan/jan", weights["E_jan"], weights["N_jan"]),
        ("jul/jul", weights["E_jul"], weights["N_jul"]),
        ("v22_style", np.array([0.3, 0.3, 0.4, 0.0]), np.array([1.0, 0.0, 0.0, 0.0])),
    ]:
        p = blend(w_e, w_n)
        print(
            name,
            "rmse all/jan/jul/none/evidence",
            round(rmse(p, y), 3),
            round(rmse(p, y, jan), 3),
            round(rmse(p, y, ~jan), 3),
            round(rmse(p, y, grp_none), 3),
            round(rmse(p, y, ~grp_none), 3),
        )
    p_cross_jan = blend(weights["E_jul"], weights["N_jul"])
    p_cross_jul = blend(weights["E_jan"], weights["N_jan"])
    print(
        "cross-month tuned rmse jan_from_jul/jul_from_jan",
        round(rmse(p_cross_jan, y, jan), 3),
        round(rmse(p_cross_jul, y, ~jan), 3),
    )

    print("\n== feature-file evidence mask mismatch ==")
    base = R / "6374282e-a56e-4c46-b540-df32154fdb80/scratchpad/adsb_full"

    def ev_from(path):
        raw = pd.read_parquet(path, columns=["MVT_ID", "split", "t_takeoff", "partial"])
        out = raw.merge(O, on="MVT_ID", how="left")
        out["ev"] = out.t_takeoff.notna() | (out.partial == 1) | out.o_taxi_grd1.notna() | out.o_taxi_twy1.notna()
        return out.set_index("MVT_ID")[["split", "ev"]]

    E425 = ev_from(base / "features_425.parquet")
    E425v2 = ev_from(base / "features_425_v2.parquet")
    EJ = E425.join(E425v2, lsuffix="_425", rsuffix="_v2")
    print("same id set", set(E425.index) == set(E425v2.index), "rows 425/v2", len(E425), len(E425v2))
    for sp in ["train", "rank"]:
        s = EJ[(EJ.split_425 == sp) & (EJ.split_v2 == sp)]
        print(sp, "rows", len(s), "ev diff", int((s.ev_425 != s.ev_v2).sum()))

    print("\n== post_v23 test output composition ==")
    PV = Dv0
    print("val rows", len(PV), "months", sorted(PV.mo.unique().tolist()))
    for col in ["elig", "override"]:
        print(col, PV[col].value_counts(dropna=False).to_dict())
    print("fill eligible rows", int(((PV.is_fill == 1) & PV.elig).sum()) if "is_fill" in PV else "no is_fill column")
    print("y>7200 eligible rows", int(((PV.y > 7200) & PV.elig).sum()))
    print("y>=85000 eligible rows", int(((PV.y >= 85000) & PV.elig).sum()))
    for mo in [1, 7]:
        m = PV.mo == mo
        print("month", mo, "rmse base/final", round(rmse(PV.base, PV.y, m), 3), round(rmse(PV.final, PV.y, m), 3))

    print("\n== rank eligibility masks and patch overlaps ==")
    rank = pd.read_parquet(POST / "rank_v21test.parquet")
    tpl = pd.read_parquet(ROOT / "research_leaps_2026_10_04/candidates/peaceful-bridge_v18.parquet")
    print("rank rows/unique/orderable", len(rank), rank.MVT_ID.is_unique, set(tpl.MVT_ID_mvt.astype("int64")) == set(rank.MVT_ID))
    A = pd.read_parquet(
        CACHE,
        columns=[
            "MVT_ID",
            "PHASE",
            "ADEP",
            "ADES",
            "FLIGHT",
            "MVT_TIME_UTC",
            "SCHED_TIME_UTC",
            "LOBT_f",
            "AOBT_3_f",
            "split",
            "BLOCK_TIME_UTC",
        ],
    )
    deps = A[(A.PHASE == "DEP") & (A.split == "rank")]
    ids = tpl.MVT_ID_mvt.astype("int64")
    rdeps = deps.set_index("MVT_ID").loc[ids]
    print("rank months", rdeps.MVT_TIME_UTC.dt.month.value_counts().sort_index().to_dict())
    print("LIRF rank rows", int((rdeps.ADEP == "LIRF").sum()))
    print("no LOBT LIRF rank rows", int(((rdeps.ADEP == "LIRF") & rdeps.LOBT_f.isna()).sum()))

    # Tail patch candidates.
    d = A[(A.PHASE == "DEP") & (A.ADEP == "LIRF") & A.LOBT_f.isna()].copy()
    d["g"] = (d.MVT_TIME_UTC - d.SCHED_TIME_UTC).dt.total_seconds()
    tail_ids = set(d[(d.split == "rank") & (d.g > 14400) & (d.g <= 25000)].MVT_ID.astype("int64"))

    # Arrival rule candidates, matching post_lirf_arrival.py.
    APT = {"EDDF", "EDDM", "EGLL", "EHAM", "LEBL", "LEMD", "LFPG", "LIRF", "LSZH", "LTFM"}
    dep = A[(A.PHASE == "DEP") & (A.split == "rank")]
    arr = A[A.PHASE == "ARR"]
    nm = dep[dep.LOBT_f.isna() & (dep.ADEP.astype(str) == "LIRF") & dep.ADES.astype(str).isin(APT)]
    cand = arr[["FLIGHT", "ADEP", "ADES", "MVT_TIME_UTC", "LOBT_f", "AOBT_3_f"]].rename(
        columns={"MVT_TIME_UTC": "T_arr", "LOBT_f": "LOBT_a", "AOBT_3_f": "AOBT_a"}
    )
    m = nm.merge(cand, on=["FLIGHT", "ADEP", "ADES"], how="inner")
    m["dt"] = (m.T_arr - m.MVT_TIME_UTC).dt.total_seconds()
    m = m[(m.dt > 0) & (m.dt < 6 * 3600)].sort_values("dt").drop_duplicates("MVT_ID")
    m = m[m.LOBT_a.notna() & m.AOBT_a.notna()].copy()
    m["gL"] = (m.MVT_TIME_UTC - m.LOBT_a).dt.total_seconds()
    m["gA"] = (m.MVT_TIME_UTC - m.AOBT_a).dt.total_seconds()
    m["gS"] = (m.MVT_TIME_UTC - m.SCHED_TIME_UTC).dt.total_seconds()
    arr_ids = set(m[((m.gS - m.gL).abs() <= 3606) & (m.gS >= 4400)].MVT_ID.astype("int64"))
    print("tail candidates", len(tail_ids), "arrival candidates", len(arr_ids), "overlap", len(tail_ids & arr_ids))
    if tail_ids & arr_ids:
        print("overlap ids", sorted(tail_ids & arr_ids)[:20])

    v13 = pd.read_parquet("<downloads>/peaceful-bridge_v13.parquet")
    v14 = pd.read_parquet("<downloads>/peaceful-bridge_v14.parquet")
    hedge_ids = set(v14.MVT_ID_mvt.astype("int64")[(v13.TAXITIME_SEC_mvt != v14.TAXITIME_SEC_mvt).to_numpy()])
    print("hedge ids", len(hedge_ids), "tail overlap", len(hedge_ids & tail_ids), "arrival overlap", len(hedge_ids & arr_ids))


if __name__ == "__main__":
    main()
