"""Data figures of the paper (vector PDF). usage: python figures_data.py <experiments dir> <figures dir>"""
import os
import json, sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, LinearSegmentedColormap
from matplotlib import patheffects

E, FIG = sys.argv[1], sys.argv[2]
OUT = f"{E}/out"
sys.path.insert(0, f"{E}/scripts")
from style import BLUE, ORANGE, AQUA, INK, MUTED, LIGHT, setup, panel, save
setup()
NAMES = {"EDDF": "Frankfurt", "EDDM": "Munich", "EGLL": "London Heathrow", "EHAM": "Amsterdam", "LEBL": "Barcelona",
         "LEMD": "Madrid", "LFPG": "Paris CDG", "LIRF": "Rome Fiumicino", "LSZH": "Zurich", "LTFM": "Istanbul"}
A = pd.read_csv(f"{OUT}/airports.csv").set_index("apt")
F = json.load(open(f"{OUT}/data_facts.json"))

# ---------------------------------------------------------------- study area
AIR = {"EGLL": (-0.4543, 51.47, -7, 6, "right"), "EHAM": (4.7639, 52.3086, 6, 5, "left"), "EDDF": (8.5706, 50.0333, 6, 3, "left"),
       "LFPG": (2.5479, 49.0097, -7, -2, "right"), "EDDM": (11.7861, 48.3538, 7, -1, "left"), "LSZH": (8.5492, 47.4647, -5, -9, "right"),
       "LEMD": (-3.5626, 40.4719, -4, -10, "center"), "LEBL": (2.0785, 41.2971, 5, -9, "left"), "LIRF": (12.2389, 41.8003, 5, -9, "left"),
       "LTFM": (28.7519, 41.2753, -6, -11, "right")}
fig, (g, t) = plt.subplots(1, 2, figsize=(7.1, 3.15), gridspec_kw={"width_ratios": [1.3, 1]}, layout="constrained")
g.set_facecolor("#eef4f8")
for ring in json.load(open(f"{E}/data/natural_earth_land.json")):
    lon, lat = zip(*ring)
    g.fill(lon, lat, fc="#fbfaf7", ec="#c3c7c2", lw=0.5)
for code, (lon, lat, dx, dy, ha) in AIR.items():
    g.scatter(lon, lat, s=8 + A.loc[code, "n"] / 6000, color=ORANGE if code == "LIRF" else BLUE, ec="white", lw=0.8, zorder=3)
    txt = g.annotate(code, (lon, lat), xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=6.6, color=INK, zorder=4)
    txt.set_path_effects([patheffects.withStroke(linewidth=2, foreground="white")])
g.set_xlim(-11, 33); g.set_ylim(35, 57); g.set_aspect(1.45)
g.set_xticks([]); g.set_yticks([])
for s in g.spines.values():
    s.set_visible(False)
order = A.sort_values("median").index
for i, code in enumerate(order):
    r = A.loc[code]; c = ORANGE if code == "LIRF" else BLUE
    t.plot([r.q10 / 60, r.p90 / 60], [i, i], color=c, lw=1.2, alpha=0.45, solid_capstyle="round")
    t.plot([r.q25 / 60, r.q75 / 60], [i, i], color=c, lw=4.5, solid_capstyle="round")
    t.plot(r["median"] / 60, i, "o", ms=4.6, mfc="white", mec=c, mew=1.4)
    t.plot(r.p99 / 60, i, "|", ms=8, color=c, mew=1.4)
t.set_yticks(range(len(order))); t.set_yticklabels([NAMES[c] for c in order])
t.set_xlabel("Taxi-out time (min)"); t.set_xlim(0, 70); t.tick_params(axis="y", length=0)
t.grid(axis="x", color=LIGHT, lw=0.6); t.spines["left"].set_visible(False)
panel(g, "a"); panel(t, "b", x=-0.42)
save(fig, f"{FIG}/study_area.pdf")

# ---------------------------------------------------------------- concentration
C = pd.read_csv(f"{OUT}/concentration.csv")
fig, (a, b) = plt.subplots(1, 2, figsize=(7.1, 2.85), gridspec_kw={"width_ratios": [1, 1.15]}, layout="constrained")
a.plot(C.frac * 100, C.share * 100, color=BLUE, lw=1.8)
a.set_xscale("log"); a.set_xlim(0.002, 100); a.set_ylim(0, 100)
a.set_xticks([0.01, 0.1, 1, 10, 100]); a.set_xticklabels(["0.01%", "0.1%", "1%", "10%", "100%"]); a.minorticks_off()
a.set_xlabel("Departures, largest deviations first"); a.set_ylabel("Share of squared deviation (%)")
for k in ["100", "2085"]:
    fr = int(k) / F["departures"] * 100; sh = F["share_sqdev_top"][k] * 100
    a.plot(fr, sh, "o", ms=5, mfc="white", mec=BLUE, mew=1.4)
    a.annotate(f"{int(k):,} flights: {sh:.0f}%", (fr, sh), xytext=(8, -11), textcoords="offset points", ha="left", fontsize=7, color=INK)
a.grid(color=LIGHT, lw=0.6)
order = A.sort_values("se_share").index
yy = np.arange(len(order))
b.barh(yy + 0.19, A.loc[order, "n_share"] * 100, 0.34, color="#b9c2cc", label="share of departures")
b.barh(yy - 0.19, A.loc[order, "se_share"] * 100, 0.34, color=[ORANGE if c == "LIRF" else BLUE for c in order], label="share of squared deviation")
b.set_yticks(yy); b.set_yticklabels([NAMES[c] for c in order]); b.tick_params(axis="y", length=0)
b.set_xlabel("Share (%)"); b.spines["left"].set_visible(False); b.grid(axis="x", color=LIGHT, lw=0.6)
for i, c in enumerate(order):
    if c == "LIRF":
        b.text(A.loc[c, "se_share"] * 100 + 0.8, i - 0.19, f"{A.loc[c, 'se_share'] * 100:.0f}%", va="center", fontsize=7)
        b.text(A.loc[c, "n_share"] * 100 + 0.8, i + 0.19, f"{A.loc[c, 'n_share'] * 100:.0f}%", va="center", fontsize=7, color=MUTED)
from matplotlib.patches import Patch
b.legend(handles=[Patch(color="#b9c2cc", label="departures"), Patch(color=BLUE, label="squared deviation"), Patch(color=ORANGE, label="Rome")],
         loc="lower right", frameon=False, fontsize=7)
panel(a, "a"); panel(b, "b", x=-0.33)
save(fig, f"{FIG}/concentration.pdf")

# ---------------------------------------------------------------- schedule-copy signature
M = pd.read_parquet(os.path.join(os.environ["PRC_WORK"], "final", "movements.parquet"), columns=["ADEP", "PHASE", "split", "MVT_TIME_UTC", "SCHED_TIME_UTC", "TAXITIME_SEC"])
M = M[(M.split == "train") & (M.PHASE == "DEP")]
M["d"] = (M.MVT_TIME_UTC - M.SCHED_TIME_UTC).dt.total_seconds() / 60
M["y"] = M.TAXITIME_SEC / 60
late = M[(M.d > 60) & (M.d <= 240)]
cmap = LinearSegmentedColormap.from_list("b", ["#dbe8f7", "#6da0de", "#2a78d6", "#123a6b"])
fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.55), gridspec_kw={"width_ratios": [1, 1, 1.15]}, layout="constrained")
for ax, (name, sel) in zip(axs[:2], [("Rome Fiumicino", late.ADEP.astype(str) == "LIRF"), ("Other nine airports", late.ADEP.astype(str) != "LIRF")]):
    s = late[sel]
    h = np.histogram2d(s.d, s.y.clip(0, 239.9), bins=[np.arange(60, 241, 3), np.arange(0, 241, 3)])[0] / len(s)
    im = ax.pcolormesh(np.arange(60, 241, 3), np.arange(0, 241, 3), np.where(h > 0, h, np.nan).T, norm=LogNorm(3e-6, 0.03), cmap=cmap, rasterized=True)
    ax.plot([60, 240], [60, 240], color=ORANGE, lw=0.8, ls=(0, (3, 3)))
    ax.set_title(name, fontsize=8, color=INK); ax.set_xlabel("Schedule gap d (min)")
    ax.set_xticks([60, 120, 180, 240])
axs[0].set_ylabel("Recorded taxi-out (min)")
axs[0].annotate("schedule-coincident\nrecords (y = d)", xy=(168, 168), xytext=(70, 200), fontsize=6.6, color=INK,
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.7))
cb = fig.colorbar(im, ax=axs[:2], location="bottom", shrink=0.6, aspect=38, pad=0.04)
cb.set_label("share of late departures per cell", fontsize=6.8); cb.ax.tick_params(labelsize=6.3)
T = pd.read_csv(f"{OUT}/copy_tolerance.csv")
ax = axs[2]
oth = T[T.apt != "LIRF"].groupby("tol")[["match", "late"]].sum()
rom = T[T.apt == "LIRF"].set_index("tol")
for df, c, lab in [(rom, ORANGE, "Rome"), (oth, BLUE, "other nine")]:
    ax.plot(df.index.to_numpy() + 1, df.match / df.late * 100, "-o", ms=3, color=c, lw=1.5)
    ax.text(df.index[-1] + 1, df.match.iloc[-1] / df.late.iloc[-1] * 100 + (0.5 if lab == "Rome" else 0.6), lab, color=INK, ha="right", va="bottom", fontsize=7)
ax.set_xscale("log"); ax.set_xticks([1, 3, 11, 31, 121, 301]); ax.set_xticklabels(["0", "2", "10", "30", "120", "300"])
ax.set_xlabel("Tolerance |y − d| (s)"); ax.set_ylabel("Schedule-coincident share (%)"); ax.set_ylim(0, 16); ax.grid(color=LIGHT, lw=0.6)
panel(axs[0], "a"); panel(axs[1], "b"); panel(ax, "c")
save(fig, f"{FIG}/copy_signature.pdf")

# ---------------------------------------------------------------- NM join window + daily identity
H = pd.read_csv(f"{OUT}/lobt_gap_hist.csv")
J = pd.read_csv(f"{OUT}/daily_identity.csv")
fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.1, 2.45), layout="constrained")
a.bar(H.left / 60 + 100 / 120, H.n.where(H.n > 0), width=100 / 60 * 1.02, color=BLUE, linewidth=0)
a.set_yscale("log"); a.set_xlabel("Recorded minus filed off-block (min)"); a.set_ylabel("Departures")
for x in (-60.1, 60.1):
    a.axvline(x, color=ORANGE, lw=0.9, ls=(0, (3, 2)))
a.text(0, H.n.max() * 2.2, "±3,606 s", ha="center", fontsize=7, color=INK)
a.set_xlim(-75, 75); a.set_ylim(top=H.n.max() * 6); a.set_xticks([-60, -30, 0, 30, 60])
apt_c = np.where(J.apt == "LIRF", ORANGE, BLUE)
b.scatter(J.lab / 3600, J.K / 3600, s=3, c=apt_c, alpha=0.45, lw=0, rasterized=True)
lim = [3, max(J.lab.max(), J.K.max()) / 3600 * 1.15]
b.plot(lim, lim, color=MUTED, lw=0.7, ls=(0, (3, 3)))
b.set_xscale("log"); b.set_yscale("log"); b.set_xlim(lim); b.set_ylim(lim)
b.set_xlabel("Total from labels (h)"); b.set_ylabel("Published total (h)")
b.text(0.05, 0.93, f"3,650 airport-days\nr = {F['day_corr']:.4f}", transform=b.transAxes, va="top", fontsize=7)
err = ((J.K - J.lab) / J.n).abs().sort_values().to_numpy()
c.plot(np.maximum(err, 0.02), np.arange(1, len(err) + 1) / len(err) * 100, color=BLUE, lw=1.6)
c.set_xscale("log"); c.set_xlim(0.02, 300); c.set_ylim(0, 100)
c.set_xticks([0.1, 1, 10, 100]); c.set_xticklabels(["0.1", "1", "10", "100"])
c.set_xlabel("Absolute difference per departure (s)"); c.set_ylabel("Airport-days (%)"); c.grid(color=LIGHT, lw=0.6)
for q, v in [(50, F["day_abs_err_per_dep_median"]), (95, F["day_abs_err_per_dep_p95"])]:
    c.plot(v, q, "o", ms=4.5, mfc="white", mec=BLUE, mew=1.3)
    c.annotate(f"{q}th: {v:.1f} s" if q == 50 else f"95th: {v:.0f} s", (v, q), xytext=(6, -9), textcoords="offset points", fontsize=7)
panel(a, "a"); panel(b, "b"); panel(c, "c")
save(fig, f"{FIG}/constraints.pdf")

# ---------------------------------------------------------------- ADS-B coverage
V = pd.read_csv(f"{OUT}/adsb_coverage.csv")
P = V.pivot(index="ADEP", columns="ym", values="ab_matched") * 100
P = P.loc[sorted(P.index, key=lambda k: NAMES[k])]
fig, ax = plt.subplots(figsize=(7.1, 2.8), layout="constrained")
cols = list(P.columns)
xs = [i if i < 12 else i + 0.6 for i in range(len(cols))]
edges_cm = LinearSegmentedColormap.from_list("c", ["#f3f5f8", "#a9c8ee", "#2a78d6", "#123a6b"])
for i, (x, col) in enumerate(zip(xs, cols)):
    for j, apt in enumerate(P.index):
        v = P.loc[apt, col]
        ax.add_patch(plt.Rectangle((x, j), 0.95, 0.92, fc=edges_cm(v / 100), ec="none"))
        ax.text(x + 0.475, j + 0.46, f"{v:.0f}", ha="center", va="center", fontsize=5.8, color="white" if v > 55 else INK)
ax.set_xlim(0, xs[-1] + 1); ax.set_ylim(len(P.index), 0)
ax.set_yticks(np.arange(len(P.index)) + 0.46); ax.set_yticklabels([NAMES[k] for k in P.index])
M_ = ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"]
ax.set_xticks([x + 0.475 for x in xs]); ax.set_xticklabels([M_[int(c[5:]) - 1] for c in cols])
ax.xaxis.tick_top(); ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
n25 = sum(c.startswith("2025") for c in cols)
ax.text(n25 / 2, len(P.index) + 0.55, "2025 (training)", ha="center", fontsize=7.5)
ax.text((xs[n25] + xs[-1] + 1) / 2, len(P.index) + 0.55, "2026 (scored)", ha="center", fontsize=7.5)
save(fig, f"{FIG}/coverage.pdf")
