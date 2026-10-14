"""Daily reconciliation with EUROCONTROL's published daily pre-departure delay.

EUROCONTROL's file all_pre_departure_delays_<year>.csv gives, per airport and day, DLY_ALL_PRE_2 (minutes). On the 2025
labels 60 * DLY_ALL_PRE_2 equals sum_i max(0, d_i - y_i) over the airport's departures of that take-off day (UTC), where
d = take-off - schedule is known for every flight and y is the taxi-out: correlation 0.9996, median ratio 0.9999 over the
3,650 airport-days (validation/daily_identity.py). So each airport-day carries one exact equation on the hidden y.

The idea of using this file as a constraint was first described publicly by another participant during the challenge;
this implementation is our own:
  * ordinary rows (d <= 1 h): their predicted contribution is off by a common day effect -n_eff * s (s = mean y - pred over
    the day's delayed ordinary rows, n_eff of them); prior s ~ Student-t(5) per airport, fitted on 2025 days;
  * long rows (d > 1 h): a discrete prior over y. At LIRF a point at y = d (off-block recorded at the schedule) with weight
    pi = (pred - tau) / (d - tau) plus held-taxi spread around tau; elsewhere the airport's residual spread around pred;
    10 % broad component; NM-matched rows truncated to the LOBT window; the prior is tilted so its mean equals pred;
  * likelihood: R = K - sum_ordinary max(0, d - pred) = A - n_eff * s + eps, A = long rows' contribution,
    eps ~ Student-t(3) with scale sqrt(s0^2 + kappa^2 dn^2 + jitter^2 n), dn = EUROCONTROL's count - ours;
  * exact posterior by convolution over the long rows (60 s bins) and a grid over s; long rows take E[y | K];
    ordinary rows move by b * (E[s | K] - s_bar), b by delayed / not delayed and d band (fitted on 2025).
"""
import numpy as np, pandas as pd
from scipy import stats
from scipy.signal import fftconvolve

BIN = 60.0
import os as _os
LONG_D = float(_os.environ.get("DL_LONG_D", "3600"))          # rows with d above this get a per-row prior
S0_MULT = float(_os.environ.get("DL_S0_MULT", "1"))           # scale of the day equation's noise (experiments)
EPS_DF = float(_os.environ.get("DL_EPS_DF", "3"))             # Student-t degrees of freedom of that noise
KAPPA_MULT = float(_os.environ.get("DL_KAPPA_MULT", "1"))     # weight of the departure-count mismatch in the noise
IFR_ONLY = _os.environ.get("DL_IFR", "1") == "1"             # EUROCONTROL's totals cover IFR departures only (VFR left out)
LOAD_APT = _os.environ.get("DL_LOAD_APT", "0") == "1"       # ordinary-row loadings per airport (shrunk to the pooled ones)
SKIP_APTS = set(x for x in _os.environ.get("DL_FIX_SKIP", "LIRF").split(",") if x)   # airports left out of the IFR / count fixes
DN_MEAN = _os.environ.get("DL_DNMEAN", "1") == "1"           # remove the expected delay of flights EUROCONTROL counts and we lack
NEAR_D = _os.environ.get("DL_NEAR_D", "0") == "1"           # outside Rome: point at y = d (rejected on 2025: Apr +5.4, Aug +9.1)
NEAR_BANDS = [3600, 7200, 14400, 1e12]
LONG_D_LIRF = float(_os.environ.get("DL_LONG_D_LIRF", str(LONG_D)))   # Rome: schedule copies also among shorter delays
thr = lambda apt: LONG_D_LIRF if apt == "LIRF" else LONG_D
DAYKEY = _os.environ.get("DL_DAYKEY", "offblock")   # EUROCONTROL's day is the UTC date of the off-block (2025: LTFM counts match
                                                   # on 92 % of days that way vs 19 % by take-off date); ranking rows: predicted off-block
WRAP = _os.environ.get("DL_WRAP", "0") == "1"   # Rome, no NM AOBT, d > 14 h: at-schedule / 24 h + taxi / held prior from 2025 counts
WRAP_BANDS = [50000, 60000, 70000, 80000, 1e12]   # the 24 h mode occurred only above ~14 h in 2025 (8-14 h: 30 of 30 at schedule)
W = 3606.0
D_BANDS = [-1e9, 900, 1800, 2700, 3600]
BROAD = 0.0


def daily_targets(path, apts):
    P = pd.read_csv(path); P = P[P.APT_ICAO.isin(apts)].copy()
    P["K"] = P.DLY_ALL_PRE_2 * 60.0
    return P.rename(columns={"APT_ICAO": "apt", "FLT_DATE": "day", "FLT_DEP_IFR_2": "n_euro"})[["apt", "day", "K", "n_euro"]]


def frame(M, ids, pred):
    """rows: MVT_ID, apt, day (take-off UTC date), d, pred, lo / hi (LOBT window on y; nan without an NM LOBT)."""
    f = pd.DataFrame({"MVT_ID": np.asarray(ids, "int64"), "pred": np.asarray(pred, float)})
    m = M.set_index("MVT_ID").loc[f.MVT_ID]
    f["apt"] = m.ADEP.astype(str).to_numpy()
    DK_APTS = _os.environ.get("DL_DAYKEY_APTS", "LTFM,LEMD")   # airports keyed on the off-block day (experiment: LTFM, LEMD only)
    if DAYKEY == "offblock" and DK_APTS != "ALL":
        okey = f.apt.isin(DK_APTS.split(",")).to_numpy()
        tko = m.MVT_TIME_UTC.dt.strftime("%Y-%m-%d").to_numpy()
        ofb = (m.MVT_TIME_UTC - pd.to_timedelta(np.clip(np.nan_to_num(f.pred.to_numpy()), 0, 2400), unit="s")).dt.strftime("%Y-%m-%d").to_numpy()
        f["day"] = np.where(okey, ofb, tko)
    elif DAYKEY == "offblock":
        # a flight's delay contribution belongs to the day of its off-block when held at the gate (take-off minus an ordinary taxi);
        # flights recorded at the schedule contribute nothing wherever they are counted, so the prediction is capped at 2,400 s here
        f["day"] = (m.MVT_TIME_UTC - pd.to_timedelta(np.clip(np.nan_to_num(f.pred.to_numpy()), 0, 2400), unit="s")).dt.strftime("%Y-%m-%d").to_numpy()
    else:
        f["day"] = m.MVT_TIME_UTC.dt.strftime("%Y-%m-%d").to_numpy()
    f["ifr"] = ((m.FLIGHT_RULE.astype(str) == "I") | m.LOBT_f.notna() | m.ADEP.astype(str).isin(SKIP_APTS)).to_numpy() if "FLIGHT_RULE" in m else True
    f["noaobt"] = m.AOBT_3_f.isna().to_numpy() if "AOBT_3_f" in m else False
    rl = lambda x: x.dt.tz_localize("UTC").dt.tz_convert("Europe/Rome").dt.normalize().dt.tz_localize(None)
    f["cross"] = np.clip((rl(m.MVT_TIME_UTC) - rl(m.SCHED_TIME_UTC)).dt.days.to_numpy(), 0, 1)
    f["d"] = (m.MVT_TIME_UTC - m.SCHED_TIME_UTC).dt.total_seconds().to_numpy()
    gL = (m.MVT_TIME_UTC - m.LOBT_f).dt.total_seconds().to_numpy()
    f["lo"] = np.maximum(gL - W, 0); f["hi"] = gL + W
    return f


# ------------------------------------------------------------------------------------------------ fitting on 2025
def fit(f, y, T):
    """f: frame of labelled rows (pred = out-of-fold prediction), y: labels, T: daily targets. Returns per-airport params."""
    f = f.assign(y=np.asarray(y, float)); P = {}
    if IFR_ONLY:
        f = f[f.ifr]
    for apt, g in f.groupby("apt"):
        LD = thr(apt); o = g[g.d <= LD]; dl = o.pred < o.d
        e = (np.maximum(0, o.d - o.y) - np.maximum(0, o.d - o.pred))
        day = pd.DataFrame({"day": o.day, "e": e, "dl": dl}).groupby("day").agg(E=("e", "sum"), n=("dl", "sum"))
        s = (-day.E / day.n.clip(lower=1))[day.n >= 5]
        loc, scale = stats.t.fit(s.to_numpy(), fix_df=5)[1:]
        lg = g[g.d > LD]
        res = (lg.y - lg.pred).clip(-3600, 3600).to_numpy()
        held = g[(g.d > LONG_D) & (g.y <= 3600)].y.to_numpy()        # held-taxi spread (LIRF long rows not at schedule)
        if apt == "LIRF":
            held = g[(g.d > LD) & (np.abs(g.y - g.d) > 600) & (g.y <= 3600)].y.to_numpy()
        tot = g.assign(c=np.maximum(0, g.d - g.y)).groupby("day").agg(lab=("c", "sum"), n=("c", "size")).reset_index()
        tt = tot.merge(T[T.apt == apt], on="day")
        r = (tt.K - tt.lab).to_numpy(); same = (tt.n == tt.n_euro).to_numpy()
        s0 = 1.4826 * np.median(np.abs(r[same] - np.median(r[same]))) if same.sum() > 20 else 1.4826 * np.median(np.abs(r))
        kappa = max(np.median((tt.K / tt.n_euro.clip(lower=1)).to_numpy()), 300.0)
        near = []
        for b in range(3):
            gb = g[(g.d > NEAR_BANDS[b]) & (g.d <= NEAR_BANDS[b + 1])]
            near.append(float(((gb.y - gb.d).abs() <= 900).mean()) if len(gb) > 100 else 0.0)
        wrap = None
        if apt == "LIRF" and "noaobt" in g:
            w = g[g.noaobt & (g.d > WRAP_BANDS[0])]
            cls = np.select([(w.y - w.d).abs() <= 60, (w.y >= 84000) & (w.y <= 92000)], [0, 1], 2)
            band = np.clip(np.searchsorted(WRAP_BANDS, w.d.to_numpy(), side="right") - 1, 0, 3)
            wrap = {"counts": {(b, c): np.bincount(cls[(band == b) & (w.cross.to_numpy() == c)], minlength=3).tolist() for b in range(4) for c in (0, 1)},
                    "taxi": (w.y[cls == 1] - 86400).to_numpy()}
        P[apt] = dict(s_loc=float(loc), s_scale=float(scale), res=res, held=held, tau=float(np.median(held)) if len(held) else 900.0,
                      s0=float(max(s0, 60.0)), kappa=float(kappa), near=near, wrap=wrap)
    return P


def fit_loadings(f, y, new_s, P):
    """b per (delayed, d band): through-origin slope of y - pred on the day update (E[s|K] - s_loc), ordinary rows."""
    f = f.assign(y=np.asarray(y, float), u=new_s - f.apt.map({a: P[a]["s_loc"] for a in P}).to_numpy())
    o = f[(f.d <= LONG_D) & np.isfinite(f.u) & (f.y <= 10800)]
    B = {}
    for dl in (True, False):
        for k in range(4):
            g = o[((o.pred < o.d) == dl) & (o.d > D_BANDS[k]) & (o.d <= D_BANDS[k + 1])]
            B[(dl, k)] = float(np.clip((g.u * (g.y - g.pred)).sum() / max((g.u ** 2).sum(), 1e-9), -0.5, 2.5)) if len(g) > 500 else (0.8 if dl else 0.2)
            if LOAD_APT:   # per-airport slopes shrunk toward the pooled one (prior weight = half the mean airport's sum of u^2)
                sxx = {a: (h.u ** 2).sum() for a, h in g.groupby("apt")}; tau = 0.5 * np.mean(list(sxx.values())) if sxx else 0.0
                for a, h in g.groupby("apt"):
                    B[(a, dl, k)] = float(np.clip(((h.u * (h.y - h.pred)).sum() + tau * B[(dl, k)]) / max(sxx[a] + tau, 1e-9), -0.5, 2.5))
    return B


# ------------------------------------------------------------------------------------------------ posterior per day
def _tilt(yv, q, target):
    """exponential tilting of pmf q on values yv so that its mean equals target (clipped to the support)."""
    target = float(np.clip(target, yv.min() + 1, yv.max() - 1))
    z = (yv - yv.mean()) / max(yv.std(), 1.0)
    def mean(l):
        w = q * np.exp(np.clip(l * z, -50, 50)); return (w * yv).sum() / w.sum()
    lo, hi = -30.0, 30.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if mean(mid) < target: lo = mid
        else: hi = mid
    w = q * np.exp(np.clip(lo * z, -50, 50)); return w / w.sum()


def _long_prior(r, p):
    """support and pmf over y for one long row r (Series with d, pred, lo, hi, apt) given airport params p."""
    d, pred = r.d, r.pred
    lo = 0.0 if not np.isfinite(r.lo) else r.lo; hi = d + 900.0 if not np.isfinite(r.hi) else min(r.hi, d + 900.0)
    if hi <= lo + 60: hi = lo + 120
    if r.apt == "LIRF" and WRAP and p.get("wrap") and getattr(r, "noaobt", False) and d > WRAP_BANDS[0]:
        b = int(np.clip(np.searchsorted(WRAP_BANDS, d, side="right") - 1, 0, 3)); c = int(getattr(r, "cross", 1))
        n = np.array(p["wrap"]["counts"][(b, c)], float) + np.array([0.5, 0.5, 0.25])      # Dirichlet: at schedule, 24 h + taxi, held
        q3 = n / n.sum()
        tx = p["wrap"]["taxi"]; wv = 86400 + (np.quantile(tx, [0.1, 0.3, 0.5, 0.7, 0.9]) if len(tx) >= 5 else np.array([800, 1000, 1136, 1300, 1700.0]))
        hv = np.round(np.quantile(p["held"], np.linspace(0.05, 0.95, 19)) / BIN) * BIN if len(p["held"]) > 50 else np.arange(600, 3601, 300.0)
        yv = np.concatenate([[d], wv, hv]); q = np.concatenate([[q3[0]], np.full(len(wv), q3[1] / len(wv)), np.full(len(hv), q3[2] / len(hv))])
        return yv, q / q.sum()      # no tilt: the 2025 class odds are the prior; the day total separates held from the other two
    if r.apt == "LIRF":
        tau = p["tau"]; pi = float(np.clip((pred - tau) / (d - tau), 0, 0.98)) if d > tau + 60 else 0.0
        hv = np.round(np.quantile(p["held"], np.linspace(0.01, 0.99, 41)) / BIN) * BIN if len(p["held"]) > 50 else np.arange(300, 3601, 120.0)
        yv = np.concatenate([hv, [d]]); q = np.concatenate([np.full(len(hv), (1 - pi) / len(hv)), [pi]])
    else:
        rv = np.round(np.quantile(p["res"], np.linspace(0.02, 0.98, 41)) / BIN) * BIN if len(p["res"]) > 50 else np.arange(-1200, 1201, 120.0)
        yv = pred + rv; q = np.full(len(yv), 1.0 / len(yv))
        if NEAR_D and d > pred + 1800:
            b = int(np.clip(np.searchsorted(NEAR_BANDS, d, side="left") - 1, 0, 2)); w = max(p["near"][b], 0.001)
            yv = np.concatenate([yv, [d]]); q = np.concatenate([(1 - w) * q, [w]])
    if BROAD > 0:   # v1 had a 10 % broad component; it let single far-delayed flights absorb a whole day's mismatch
        broad = np.linspace(lo, hi, 25)
        yv = np.concatenate([yv, broad]); q = np.concatenate([(1 - BROAD) * q, np.full(len(broad), BROAD / len(broad))])
    keep = (yv >= lo) & (yv <= hi)
    if keep.sum() < 2:
        return np.array([pred]), np.array([1.0])
    yv, q = yv[keep], q[keep] / q[keep].sum()
    return yv, _tilt(yv, q, pred)


def _t(x, scale, df):
    return stats.t.pdf(x / scale, df) / scale


def solve_day(rows, K, n_euro, p, jitter=0.0):
    """rows: long + ordinary rows of one airport-day. Returns (new prediction for long rows (array aligned with rows,
    nan for ordinary), E[s | K])."""
    d = rows.d.to_numpy(); pred = rows.pred.to_numpy(); long_ = d > thr(rows.apt.iloc[0])
    ordn = ~long_; n_eff = int((pred[ordn] < d[ordn]).sum())
    R = K - np.maximum(0, d[ordn] - pred[ordn]).sum()
    dn = (n_euro - len(rows)) if np.isfinite(n_euro) else 0.0
    if DN_MEAN and dn != 0 and rows.apt.iloc[0] not in SKIP_APTS:   # flights in EUROCONTROL's count that we lack (dn > 0) add their delay to K; extra rows of ours (dn < 0) are not in K
        cbar = np.maximum(0, d[ordn] - pred[ordn]).sum() / max(int(ordn.sum()), 1)   # typical ordinary flight (long delays would inflate it)
        R -= dn * cbar
    eps = np.sqrt((S0_MULT * p["s0"]) ** 2 + (KAPPA_MULT * p["kappa"] * dn) ** 2 + jitter ** 2 * len(rows))
    sq = stats.t.ppf(np.linspace(0.005, 0.995, 41), 5) * p["s_scale"] + p["s_loc"]
    sw = stats.t.pdf((sq - p["s_loc"]) / p["s_scale"], 5); sw /= sw.sum()
    # long rows: contribution pmfs on BIN bins
    L = []
    for _, r in rows[long_].iterrows():
        yv, q = _long_prior(r, p)
        cb = np.round(np.maximum(0, r.d - yv) / BIN).astype(int)
        o = cb.min(); arr = np.bincount(cb - o, weights=q)
        L.append((yv, q, cb, o, arr))
    # total of the long rows' contributions: prefix / suffix convolutions
    def conv(a, b):
        return (a[0] + b[0], np.clip(fftconvolve(a[1], b[1]), 0, None) if len(a[1]) * len(b[1]) > 4096 else np.convolve(a[1], b[1]))
    one = (0, np.array([1.0]))
    pre = [one]
    for x in L: pre.append(conv(pre[-1], (x[3], x[4])))
    suf = [one]
    for x in reversed(L): suf.append(conv(suf[-1], (x[3], x[4])))
    suf = suf[::-1]
    tot_o, tot = pre[-1]
    # f(A) = sum_s w_s t3(R - A + n_eff s): evaluated on the bins of A
    def fA(Abins):
        A = Abins[:, None] * BIN
        return (sw[None, :] * _t(R - A + n_eff * sq[None, :], eps, EPS_DF)).sum(1)
    Ab = tot_o + np.arange(len(tot)); post_A = tot * fA(Ab)
    Z = post_A.sum()
    if not np.isfinite(Z) or Z <= 0:
        return np.full(len(rows), np.nan), np.nan
    # E[s | K]
    ws = sw * np.array([(tot * _t(R - Ab * BIN + n_eff * s, eps, EPS_DF)).sum() for s in sq]); Es = (ws * sq).sum() / ws.sum()
    out = np.full(len(rows), np.nan); li = np.flatnonzero(long_)
    F = fA(Ab)                                         # f on the support of the total
    for k, (yv, q, cb, o, arr) in enumerate(L):
        a = conv(pre[k], suf[k + 1])                  # all other long rows (a[0] + o == tot_o)
        # likelihood of this row's contribution bin o + m: sum_i P_-k(i) F[i + m], m = 0 .. len(arr) - 1
        lik = np.clip(fftconvolve(F, a[1][::-1], mode="valid"), 0, None) if len(a[1]) > 1 else F[:len(arr)] * a[1][0]
        w = q * lik[cb - o]
        out[li[k]] = (w * yv).sum() / w.sum() if w.sum() > 0 else rows.pred.iloc[li[k]]
    return out, Es


def apply(f, T, P, B=None, jitter=0.0, log=None):
    """f: frame (pred), T: daily targets, P: params. Returns new predictions and the per-row E[s|K] (nan on long rows)."""
    f = f.reset_index(drop=True); new = f.pred.to_numpy().copy(); Es_row = np.full(len(f), np.nan)
    Tm = T.set_index(["apt", "day"])
    grp = f[f.ifr] if (IFR_ONLY and "ifr" in f) else f
    for (apt, day), g in grp.groupby(["apt", "day"]):
        if (apt, day) not in Tm.index or apt not in P:
            continue
        t = Tm.loc[(apt, day)]
        if not np.isfinite(t.K) or (np.isfinite(t.n_euro) and len(g) < 0.5 * t.n_euro):
            continue   # day only partly in the frame (e.g. 31 May reached by 1 June take-offs just after midnight)
        out, Es = solve_day(g, float(t.K), float(t.n_euro), P[apt], jitter)
        if not np.isfinite(Es):
            continue
        idx = g.index.to_numpy(); lg = np.isfinite(out)
        new[idx[lg]] = out[lg]
        Es_row[idx[~lg]] = Es
        if B is not None:
            o = idx[~lg]; dl = f.pred.to_numpy()[o] < f.d.to_numpy()[o]
            band = np.clip(np.searchsorted(D_BANDS, f.d.to_numpy()[o], side="left") - 1, 0, 3)
            b = np.array([B.get((apt, bool(x), int(k)), B[(bool(x), int(k))]) for x, k in zip(dl, band)])
            new[o] = f.pred.to_numpy()[o] + b * (Es - P[apt]["s_loc"])
    lo, hi = f.lo.to_numpy(), f.hi.to_numpy(); fin = np.isfinite(lo)
    new[fin] = np.clip(new[fin], lo[fin], hi[fin])
    return np.maximum(new, 0), Es_row
