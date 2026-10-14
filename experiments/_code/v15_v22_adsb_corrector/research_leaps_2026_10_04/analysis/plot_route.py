"""Public score so far and the projected route (ranges are judgements, not measurements).

usage: python plot_route.py <out.png> <route.json>
route.json: {"history": [[label, score, step-text], ...], "plan": [[label, lo, hi, step-text], ...],
             "leader": x, "rank_lines": {"20th": x, "30th": x}}
"""
import json, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

out, cfg = sys.argv[1], json.load(open(sys.argv[2]))
hist, plan = cfg["history"], cfg["plan"]
INK, INK2, MUTED, GRID, AXIS, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
BLUE, ORANGE = "#2a78d6", "#d9822b"
fam = [f for f in ("Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans") if any(f == x.name for x in font_manager.fontManager.ttflist)][0]
plt.rcParams.update({"font.family": fam, "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF})

fig, ax = plt.subplots(figsize=(13.2, 6.8))
fig.subplots_adjust(left=0.065, right=0.975, top=0.83, bottom=0.2)
n_h, n_p = len(hist), len(plan)
xs_h = list(range(n_h)); xs_p = list(range(n_h, n_h + n_p))
ax.set_xlim(-0.6, n_h + n_p - 0.4)
lo_y, hi_y = 206, 296
ax.set_ylim(lo_y, hi_y)
for t in range(210, 296, 10):
    ax.axhline(t, color=GRID, lw=1, zorder=0)
for s in ax.spines.values():
    s.set_visible(False)
ax.spines["bottom"].set_visible(True); ax.spines["bottom"].set_color(AXIS)
ax.tick_params(axis="both", length=0, labelcolor=MUTED, labelsize=10.5)

# reference lines
ax.axhline(cfg["leader"], color=INK2, lw=1, ls=(0, (4, 3)), zorder=1)
ax.text(-0.5, cfg["leader"] + 1.0, f"leader {cfg['leader']:.1f}", ha="left", va="bottom", color=INK2, fontsize=10)
for name, v in cfg["rank_lines"].items():
    ax.axhline(v, color=AXIS, lw=1, ls=(0, (1, 2.5)), zorder=1)
    ax.text(-0.5, v + 0.8, f"{name} place {v:.1f}", ha="left", va="bottom", color=MUTED, fontsize=9.5)

# history
yh = [h[1] for h in hist]
ax.plot(xs_h, yh, color=BLUE, lw=2.4, zorder=2, solid_capstyle="round")
for i, (lab, s, txt) in enumerate(hist):
    last = i == n_h - 1
    ax.scatter([i], [s], s=(150 if last else 60), color=BLUE, edgecolor=SURF, linewidth=2, zorder=3)
    ax.text(i, s + 2.2, f"{s:.1f}", ha="center", va="bottom", fontsize=(12 if last else 10),
            fontweight=("bold" if last else "normal"), color=(INK if last else INK2))

# plan: ranges as vertical bars from the previous midpoint
prev = yh[-1]
for j, (lab, lo, hi, txt) in enumerate(plan):
    x = xs_p[j]
    mid = (lo + hi) / 2
    ax.plot([x - 1, x], [prev, mid], color=ORANGE, lw=2, ls=(0, (3, 2)), zorder=2)
    ax.fill_between([x - 0.18, x + 0.18], [lo, lo], [hi, hi], color=ORANGE, alpha=0.22, lw=0, zorder=2)
    ax.scatter([x], [mid], s=60, color=ORANGE, edgecolor=SURF, linewidth=2, zorder=3)
    ax.text(x, hi + 1.2, f"{lo:.0f}–{hi:.0f}", ha="center", va="bottom", fontsize=10, color=ORANGE, fontweight="bold")
    prev = mid

labels = [h[0] for h in hist] + [p[0] for p in plan]
ax.set_xticks(xs_h + xs_p)
ax.set_xticklabels(labels, fontsize=11, color=INK, fontweight="bold")
steps = [h[2] for h in hist] + [p[3] for p in plan]
for x, txt in zip(xs_h + xs_p, steps):
    ax.text(x, lo_y - 6.5, txt, ha="center", va="top", fontsize=8.6, color=(INK2 if x < n_h else ORANGE), linespacing=1.15)
ax.text(-0.6, hi_y + 9, "peaceful-bridge: public score and the route from here", fontsize=16, fontweight="bold", color=INK, va="bottom")
ax.text(-0.6, hi_y + 4.2, cfg.get("subtitle", ""), fontsize=10.5, color=MUTED, va="bottom")
ax.text(-0.6, hi_y + 0.5, "lower is better · blue = submitted · orange = projected range (judgement, not measured)", fontsize=9.5, color=MUTED, va="bottom")
fig.savefig(out, dpi=150)
print("wrote", out)
