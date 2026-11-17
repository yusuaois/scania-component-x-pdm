"""Plot style and fixed colour order used in all figures."""
from __future__ import annotations

import matplotlib.pyplot as plt


C_BLUE, C_ORANGE, C_AQUA, C_YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"

C_MAGENTA, C_GREEN, C_VIOLET, C_RED = "#e87ba4", "#008300", "#6250d6", "#e34948"

CAT = [C_BLUE, C_ORANGE, C_AQUA, C_YELLOW, C_MAGENTA, C_GREEN, C_VIOLET, C_RED]

SEQ = ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]  # classes 0..4 (ordinal)

C_UNKNOWN = "#8c8b86"

C_CENS, C_REP = C_BLUE, C_ORANGE  # censored / repaired

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def set_style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150,
        "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "axes.titleweight": "bold",
        "axes.titlesize": 11, "axes.labelsize": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7,
        "xtick.color": INK2, "ytick.color": INK2,
        "lines.linewidth": 2, "legend.frameon": False,
        "axes.prop_cycle": plt.cycler(color=CAT),
    })
