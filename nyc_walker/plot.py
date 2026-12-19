"""Optional Matplotlib helpers for a notebook. Importing nyc_walker needs no GUI."""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from .grid import AVENUES, Trip


def plot_paths(trip: Trip, paths: dict[str, str]):
    """Draw a corner-level schematic for each named fixed path."""
    if not paths:
        raise ValueError("Provide at least one named route")
    first, last = sorted([AVENUES.index(node.avenue) for node in (trip.start, trip.end)])
    south, north = sorted([trip.start.street, trip.end.street])
    colors = ("#1764cf", "#087b67", "#b25220", "#7451a9")
    width = max(3.4, (last - first + 1) * 0.92)
    height = max(3.6, min(15, (north - south + 1) * 0.86 + 1.5))
    fig, axes = plt.subplots(1, len(paths), figsize=(width * len(paths), height),
                             squeeze=False, layout="constrained")
    for i, (title, path) in enumerate(paths.items()):
        ax = axes[0, i]
        color = colors[i % len(colors)]
        ax.set(xlim=(first - 0.42, last + 0.42), ylim=(south - 0.38, north + 0.38))
        ax.set_aspect("auto")
        for x in range(first - 1, last + 1):
            for y in range(south - 1, north + 1):
                block = FancyBboxPatch((x + 0.14, y + 0.14), 0.72, 0.72,
                                       boxstyle="round,pad=0,rounding_size=0.048",
                                       facecolor="#e2e8eb", edgecolor="none")
                ax.add_patch(block)
        ax.set_title(title, fontsize=13, fontweight="bold", color=color, pad=14)
        ax.set_xticks(range(first, last + 1), AVENUES[first:last + 1])
        ax.set_yticks(range(south, north + 1), [f"E {s}" for s in range(south, north + 1)])
        ax.tick_params(length=0, labelsize=9, colors="#435465", pad=6)
        ax.spines[:].set_visible(False)
        corners = trip.corners(path)
        coords = np.array([(AVENUES.index(c.avenue) + (0.105 if "E" in c.side else -0.105),
                            c.street + (0.105 if "N" in c.side else -0.105)) for c in corners])
        ax.plot(*coords.T, color=color, lw=3, solid_joinstyle="round", zorder=2)
        for a, b in zip(coords, coords[1:]):
            if np.linalg.norm(b - a) > 0.5:
                mid = (a + b) / 2
                ax.scatter(*mid, color="white", edgecolor=color, s=28, lw=1.7, zorder=3)
        for idx, label in [(0, "A"), (-1, "B")]:
            if len(coords) == 1:
                label = "A/B"
            ax.text(*coords[idx], label, color="white", ha="center", va="center",
                    fontsize=9, weight="bold", zorder=4,
                    bbox=dict(boxstyle="circle,pad=0.38", facecolor=color, edgecolor="white"))
    fig.supxlabel("Hollow dots mark where the next countdown becomes visible.",
                  fontsize=10, color="#435465")
    return fig
