"""Rome hard-rule rows: v14 hedge (band x date-cross) vs band x ADS-B state, leave-one-out / leave-one-month-out."""
import sys, numpy as np, pandas as pd
R = pd.read_parquet(sys.argv[1] + "/adsb_full/lirf_dayshift.parquet")
loc = lambda s: s.dt.tz_localize("UTC").dt.tz_convert("Europe/Rome")
est = R.MVT_TIME_UTC - pd.Timedelta(minutes=17)
R["cross"] = (loc(est).dt.normalize().dt.tz_localize(None) - loc(R.SCHED_TIME_UTC).dt.normalize().dt.tz_localize(None)).dt.days.clip(0, 1)
R["D"] = R.gs; R["y"] = R.TAXITIME_SEC
R["cls"] = np.select([(R.y - R.D).abs() <= 10, (R.y > 80000) & (R.y < 92000), R.y <= 7200], ["echo", "p24", "norm"], "other")
R["b"] = pd.cut(R.D, [14400, 20000, 30000, 50000, 1e9], labels=False)
near = R.dt_at_mvt.abs()
R["st"] = np.select([near <= 900, R.dt_day_before.abs() <= 3 * 3600, near <= 3 * 3600, R.covered],
                    ["at_mvt", "day_before", "off_mvt", "not_seen"], "no_adsb")
tr = R[R.split == "train"].reset_index(drop=True); rk = R[R.split == "rank"].reset_index(drop=True)
print("2025 class by (band, ADS-B state):")
print(pd.crosstab([tr.b, tr.st], tr.cls).to_string())
print("\nranking rows by (band, state):"); print(pd.crosstab(rk.b, rk.st).to_string())
NORM = 1200.0; P24 = 86400 + 1150.0
PRI = {"echo": 0.7, "p24": 0.1, "norm": 0.2}


def pred(train, row, keys, alpha=1.0):
    m = np.ones(len(train), bool)
    for k in keys:
        m &= (train[k] == row[k]).to_numpy()
    g = train[m]; tot = len(g) + alpha * 3
    p = {c: ((g.cls == c).sum() + alpha * PRI[c] * 3) / tot for c in PRI}
    s = sum(p.values())
    return (p["echo"] * row.D + p["p24"] * P24 + p["norm"] * NORM) / s


rules = {"R0 all-in (rule)": None, "v14: band x cross": ["b", "cross"], "band x ADS-B state": ["b", "st"],
         "band x cross x state": ["b", "cross", "st"], "ADS-B state only": ["st"]}
res = {}
for name, keys in rules.items():
    se_loo, se_lomo = [], []
    for i, row in tr.iterrows():
        if keys is None:
            p1 = p2 = row.D
        else:
            p1 = pred(tr.drop(i), row, keys)
            p2 = pred(tr[tr.MVT_TIME_UTC.dt.month != row.MVT_TIME_UTC.month], row, keys)
        se_loo.append((row.y - p1) ** 2); se_lomo.append((row.y - p2) ** 2)
    res[name] = (np.array(se_loo), np.array(se_lomo))
b0 = res["R0 all-in (rule)"]
for name, (a, b) in res.items():
    print(f"{name:24s} LOO SSE {a.sum():.3e} ({(a.sum() / b0[0].sum() - 1) * 100:+.1f}%) | LOMO {b.sum():.3e} ({(b.sum() / b0[1].sum() - 1) * 100:+.1f}%)")
rng = np.random.default_rng(0)
for name in ["band x ADS-B state", "band x cross x state"]:
    r = []
    for _ in range(4000):
        ix = rng.integers(0, len(tr), len(tr)); r.append(res[name][1][ix].sum() / res["v14: band x cross"][1][ix].sum())
    r = np.array(r)
    print(f"{name} vs v14 (LOMO): ratio median {np.median(r):.3f}, 95% CI [{np.quantile(r, .025):.3f}, {np.quantile(r, .975):.3f}], P(better) {np.mean(r < 1):.2f}")
rk["pred_v14"] = [pred(tr, row, ["b", "cross"]) for _, row in rk.iterrows()]
rk["pred_state"] = [pred(tr, row, ["b", "st"]) for _, row in rk.iterrows()]
rk["pred_cross_state"] = [pred(tr, row, ["b", "cross", "st"]) for _, row in rk.iterrows()]
print("\nranking rows where the ADS-B-state hedge differs from v14 by > 2000 s:")
x = rk[(rk.pred_state - rk.pred_v14).abs() > 2000]
print(x[["MVT_ID", "FLIGHT", "D", "b", "cross", "st", "pred_v14", "pred_state", "pred_cross_state"]].round(0).to_string(index=False))
rk.to_parquet(sys.argv[1] + "/adsb_full/lirf_hedge_rank.parquet")
