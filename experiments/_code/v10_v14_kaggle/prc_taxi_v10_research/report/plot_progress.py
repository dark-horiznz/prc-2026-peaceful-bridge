"""Public score by submission (peaceful-bridge). Data comes from the leaderboard API snapshot saved by the fetch step."""
import json, sys, textwrap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

src = sys.argv[1]; out = sys.argv[2]
def ordinal(n):
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"
d = json.load(open(src))
scores = {v: s for _, v, s in d["mine"]}
steps = {
    4: "earlier\nbaseline", 5: "AOBT proxy\nhybrid", 6: "per-airport\nspecialists", 7: "bigger\nmodels", 8: "retrain\n(GPU noise)",
    9: "copy detector +\nnormal-taxi", 10: "CatBoost +\nXGBoost (GPU)", 11: "+ Kumo\nblend",
    12: "+ weather,\nrotation", 13: "+ Kumo\non v12",
}
vers = [v for v in range(4, 14) if v in scores]
y = [scores[v] for v in vers]

INK, INK2, MUTED, GRID, AXIS, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
BLUE, GREY = "#2a78d6", "#898781"
fam = [f for f in ("Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans") if any(f == x.name for x in font_manager.fontManager.ttflist)][0]
plt.rcParams.update({"font.family": fam, "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})

fig, ax = plt.subplots(figsize=(12.4, 6.6))
fig.subplots_adjust(left=0.07, right=0.975, top=0.80, bottom=0.215)
ax.set_ylim(206, 314)
ax.set_xlim(-0.55, len(vers) - 0.35)
for t in range(220, 311, 20):
    ax.axhline(t, color=GRID, lw=1, zorder=0)
for s in ax.spines.values(): s.set_visible(False)
ax.spines["bottom"].set_visible(True); ax.spines["bottom"].set_color(AXIS)
ax.tick_params(axis="both", length=0, labelcolor=MUTED, labelsize=10.5)
ax.set_yticks(range(220, 311, 20))

# reference lines
leader, median = d["leader"], d["median"]
ax.axhline(leader, color=INK2, lw=1, ls=(0, (4, 3)), zorder=1)
ax.text(len(vers) - 0.4, leader - 1.6, f"leader {leader:.1f}", ha="right", va="top", color=INK2, fontsize=10.5)

# line: grey for earlier work, blue from v9 (when this analysis started)
xs = list(range(len(vers)))
i9 = vers.index(9)
ax.plot(xs[: i9 + 1], y[: i9 + 1], color=GREY, lw=2, solid_capstyle="round", zorder=2)
ax.plot(xs[i9:], y[i9:], color=BLUE, lw=2.4, solid_capstyle="round", zorder=2)
for i, (v, s) in enumerate(zip(vers, y)):
    c = GREY if v < 9 else BLUE
    last = v == vers[-1]
    ax.scatter([i], [s], s=(150 if last else 62), color=c, edgecolor=SURF, linewidth=2, zorder=3)
    ax.text(i, s + (6.4 if last else 5.4), f"{s:.2f}", ha="center", va="bottom", fontsize=(12.5 if last else 10.5),
            fontweight=("bold" if last else "normal"), color=INK if last else INK2, zorder=4)
    if i > 0:
        dlt = s - y[i - 1]
        ax.text(i, s - 6.2, f"{dlt:+.1f}", ha="center", va="top", fontsize=9.5, color=(MUTED if dlt > 0 else (BLUE if v >= 9 else MUTED)), zorder=4)

ax.set_xticks(xs)
ax.set_xticklabels([f"v{v}" for v in vers], fontsize=11.5, color=INK, fontweight="bold")
ax.tick_params(axis="x", pad=8)
for i, v in enumerate(vers):
    ax.annotate(steps[v], xy=(i, 0), xycoords=("data", "axes fraction"), xytext=(0, -42), textcoords="offset points",
                ha="center", va="top", fontsize=9.3, color=INK2 if v >= 9 else MUTED, linespacing=1.25)

# text
fig.text(0.07, 0.935, "peaceful-bridge: public score by submission", fontsize=19, fontweight="bold", color=INK, ha="left")
gain = scores[13] - scores[9]
fig.text(0.07, 0.885, f"RMSE on the public leaderboard, lower is better. Best {scores[13]:.2f} (v13), {ordinal(d['rank'])} of {d['teams']} teams "
         f"(median team {median:.1f}). {scores[9] - scores[13]:.1f} points better than v9.", fontsize=11.5, color=INK2, ha="left")
fig.text(0.07, 0.848, f"v1 ({scores[1]:.1f}) and v3 ({scores[3]:.1f}) are off the scale. Grey: earlier work (v4 to v8). Blue: this analysis (v9 onward). Small numbers: change from the previous submission.",
         fontsize=9.8, color=MUTED, ha="left")
fig.savefig(out, dpi=200)
print("saved", out)
