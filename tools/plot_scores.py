import csv
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
root = Path(__file__).resolve().parents[1]
rows = list(csv.DictReader(open(root / "results" / "versions.csv")))
x = [int(r["version"][1:]) for r in rows]; y = [float(r["rmse"]) for r in rows]
marks = {9: "copy detector", 13: "Kumo blend", 15: "ADS-B corrector", 18: "NM window", 24: "12-month OOF", 32: "daily reconciliation", 37: "meta-corrector", 40: "day diagnostics", 45: "EGLL level", 46: "model-only (release blend)", 50: "leaderboard-weighted blend"}
fig, (a0, a1) = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1, 1.5]})
a0.plot(x, y, "-o", ms=3, lw=1.1, color="#1f4e79"); a0.set_yscale("log"); a0.set_yticks([225, 250, 300, 400, 600]); a0.yaxis.set_major_formatter(ScalarFormatter())
a0.set_title("all versions (log scale)"); a0.set_xlabel("submission version"); a0.set_ylabel("RMSE, January + July 2026 (s)"); a0.grid(alpha=.3, which="both")
zx = [v for v in x if v >= 9]; zy = [y[x.index(v)] for v in zx]
a1.plot(zx, zy, "-o", ms=3.5, lw=1.2, color="#1f4e79")
for v, t in marks.items():
    if v < 9: continue
    i = zx.index(v); a1.annotate(f"v{v} {t}", (zx[i], zy[i]), textcoords="offset points", xytext=(-6 if v >= 46 else 5, -16 if v >= 46 else 9), fontsize=8, rotation=0 if v >= 46 else 30, ha="right" if v >= 46 else "left")
a1.set_ylim(214, 295); a1.set_title("v9 onward"); a1.set_xlabel("submission version"); a1.grid(alpha=.3); a1.set_xlim(8, 51)
fig.suptitle("Taxi-out RMSE by submission version"); fig.tight_layout(); fig.savefig(root / "results" / "score_trajectory.png", dpi=170)
print("saved", len(x), "points; final", y[-1])
