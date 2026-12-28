"""Shared figure style."""
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, LIGHT = "#1c1c1a", "#6f6e69", "#e6e5e0"


def setup():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Source Sans 3", "Source Sans Pro", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 7.6, "axes.labelsize": 7.6, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": "#9b9a94",
        "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False, "text.color": INK, "axes.labelcolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK, "ytick.labelcolor": INK, "xtick.major.width": 0.6,
        "ytick.major.width": 0.6, "pdf.fonttype": 42, "axes.axisbelow": True, "figure.dpi": 150, "savefig.dpi": 300,
    })


def panel(ax, letter, x=-0.12, y=1.04):
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontsize=8.5, fontweight="bold", va="bottom", ha="left")


def save(fig, path):
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(path.replace(".pdf", ".png"), bbox_inches="tight", pad_inches=0.02, dpi=200)
    plt.close(fig)
    print("wrote", path)
