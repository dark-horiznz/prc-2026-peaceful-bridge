import csv
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
root = Path(__file__).resolve().parents[1]
rows = list(csv.DictReader(open(root / "results" / "versions.csv")))
x = [int(r["version"][1:]) for r in rows]; y = [float(r["rmse"]) for r in rows]

# results/score_trajectory.png: every version (log scale) and v9 onward
fig, (a0, a1) = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1, 1.5]})
a0.plot(x, y, "-o", ms=3, lw=1.1, color="#1f4e79"); a0.set_yscale("log"); a0.set_yticks([225, 250, 300, 400, 600]); a0.yaxis.set_major_formatter(ScalarFormatter())
a0.set_title("all versions (log scale)"); a0.set_xlabel("submission version"); a0.set_ylabel("RMSE, January + July 2026 (s)"); a0.grid(alpha=.3, which="both")
zx = [v for v in x if v >= 9]; zy = [y[x.index(v)] for v in zx]
a1.plot(zx, zy, "-o", ms=3.5, lw=1.2, color="#1f4e79")
a1.set_title("v9 onward"); a1.set_xlabel("submission version"); a1.grid(alpha=.3); a1.set_xlim(8, max(zx) + 1)
fig.suptitle("Taxi-out RMSE by submission version"); fig.tight_layout(); fig.savefig(root / "results" / "score_trajectory.png", dpi=170)

# code/final_2026_10_10/figures/public_score_trajectory.png: score per upload and best so far, v9 onward
best, b = [], float("inf")
for v in zy:
    b = min(b, v); best.append(b)
fig, ax = plt.subplots(figsize=(13, 6.2))
ax.plot(zx, zy, "-o", ms=3.5, lw=1.0, color="#9aa3ad", label="score per upload")
ax.step(zx, best, where="post", lw=2.2, color="#1f6fd1", label="best so far")
ax.set_xticks(zx); ax.tick_params(axis="x", labelsize=7)
ax.set_xlabel("upload version"); ax.set_ylabel("RMSE, January + July 2026 (s)"); ax.grid(alpha=.3); ax.legend(loc="upper right")
ax.set_title("RMSE by upload version"); fig.tight_layout()
fig.savefig(root / "code" / "final_2026_10_10" / "figures" / "public_score_trajectory.png", dpi=150)
print("saved", len(x), "points; last", y[-1])
