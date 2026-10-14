"""Day-level diagnostics of the daily reconciliation, per departure (features for the meta-corrector).

For each airport and take-off day (UTC): EUROCONTROL's count minus ours, the published total minus the predicted delay
contributions before and after the daily layer (seconds, and per departure), the number of departures delayed by more than
1 h, and the departure's own share of the day's predicted contribution after the layer.

    diag(frame, K) -> DataFrame(MVT_ID, dd_dn, dd_res_before, dd_res_after, dd_res_after_pf, dd_nlong, dd_share)
frame: MVT_ID, ADEP, MVT_TIME_UTC, SCHED_TIME_UTC, before, after; K: daily targets (apt, day, K, n_euro) from daily_layer.daily_targets.
"""
import numpy as np, pandas as pd


def diag(frame, K):
    f = frame[["MVT_ID", "ADEP", "MVT_TIME_UTC", "SCHED_TIME_UTC", "before", "after"]].copy()
    f["apt"] = f.ADEP.astype(str); f["day"] = f.MVT_TIME_UTC.dt.strftime("%Y-%m-%d")
    f["d"] = (f.MVT_TIME_UTC - f.SCHED_TIME_UTC).dt.total_seconds()
    f["cb"] = np.maximum(0, f.d - f.before); f["ca"] = np.maximum(0, f.d - f.after)
    g = f.groupby(["apt", "day"]).agg(n=("MVT_ID", "size"), cb=("cb", "sum"), ca=("ca", "sum"), nlong=("d", lambda s: int((s > 3600).sum()))).reset_index()
    g = g.merge(K[["apt", "day", "K", "n_euro"]], on=["apt", "day"], how="left")
    g["dd_dn"] = g.n_euro - g.n; g["dd_res_before"] = g.K - g.cb; g["dd_res_after"] = g.K - g.ca
    g["dd_res_after_pf"] = g.dd_res_after / g.n.clip(lower=1); g["dd_nlong"] = g.nlong
    f = f.merge(g[["apt", "day", "ca", "dd_dn", "dd_res_before", "dd_res_after", "dd_res_after_pf", "dd_nlong"]].rename(columns={"ca": "day_ca"}),
                on=["apt", "day"], how="left")
    f["dd_share"] = f.ca / f.day_ca.clip(lower=1)
    return f[["MVT_ID", "dd_dn", "dd_res_before", "dd_res_after", "dd_res_after_pf", "dd_nlong", "dd_share"]]


def diag2(frame, K):
    """diag() plus: share of the day's predicted contribution from departures delayed > 1 h, the day's mean move of the daily
    layer, the unexplained total per long departure, and the previous / next day's unexplained total per departure."""
    base = diag(frame, K)
    f = frame[["MVT_ID", "ADEP", "MVT_TIME_UTC", "SCHED_TIME_UTC", "before", "after"]].copy()
    f["apt"] = f.ADEP.astype(str); f["day"] = pd.to_datetime(f.MVT_TIME_UTC.dt.strftime("%Y-%m-%d"))
    f["d"] = (f.MVT_TIME_UTC - f.SCHED_TIME_UTC).dt.total_seconds(); f["ca"] = np.maximum(0, f.d - f.after)
    f["ca_long"] = np.where(f.d > 3600, f.ca, 0.0); f["mv"] = f.after - f.before
    g = f.groupby(["apt", "day"]).agg(n=("MVT_ID", "size"), ca=("ca", "sum"), cal=("ca_long", "sum"), mv=("mv", "mean"),
                                      nlong=("d", lambda s: int((s > 3600).sum()))).reset_index()
    k = K.assign(day=pd.to_datetime(K.day))[["apt", "day", "K"]]
    g = g.merge(k, on=["apt", "day"], how="left"); g["res_pf"] = (g.K - g.ca) / g.n.clip(lower=1)
    g["dd_long_share"] = g.cal / g.ca.clip(lower=1); g["dd_move_mean"] = g.mv; g["dd_res_per_long"] = (g.K - g.ca) / g.nlong.clip(lower=1)
    for lag, name in [(1, "dd_res_prev_pf"), (-1, "dd_res_next_pf")]:
        sh = g[["apt", "day", "res_pf"]].copy(); sh["day"] = sh.day + pd.Timedelta(days=lag)
        g = g.merge(sh.rename(columns={"res_pf": name}), on=["apt", "day"], how="left")
    f = f.merge(g[["apt", "day", "dd_long_share", "dd_move_mean", "dd_res_per_long", "dd_res_prev_pf", "dd_res_next_pf"]], on=["apt", "day"], how="left")
    return base.merge(f[["MVT_ID", "dd_long_share", "dd_move_mean", "dd_res_per_long", "dd_res_prev_pf", "dd_res_next_pf"]], on="MVT_ID", how="left")
