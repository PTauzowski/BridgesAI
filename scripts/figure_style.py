"""Shared style of the figures: one font, one palette, 300 dpi.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# canonical class colours (icshm.utils.image.DETERMINISTIC_PALETTE), the paper's legend
CLASS_RGB = {0: (0, 0, 0), 1: (0, 114, 178), 2: (230, 159, 0), 3: (0, 158, 115), 4: (204, 121, 167)}
CLASS_NAME = {0: "background", 1: "deck", 2: "cable", 3: "tower", 4: "foundation"}
CLASS_COL = {k: tuple(c / 255 for c in v) for k, v in CLASS_RGB.items()}
DPI = 300
COL_W, PAGE_W = 3.5, 7.1  # inches: single column, full width

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7,
    "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6, "axes.linewidth": 0.5,
    "savefig.dpi": DPI, "pdf.fonttype": 42, "ps.fonttype": 42, "figure.dpi": 100,
})


def palette(ids: np.ndarray) -> np.ndarray:
    out = np.zeros(ids.shape + (3,), np.uint8)
    for k, c in CLASS_RGB.items():
        out[ids == k] = c
    return out


def overlay(rgb: np.ndarray, ids: np.ndarray, alpha: float = 0.55) -> np.ndarray:
    """Label colours over the image on non-background pixels (as icshm.gui.rendering.overlay)."""
    out = rgb.astype(np.float32).copy()
    fg = ids > 0
    out[fg] = (1 - alpha) * out[fg] + alpha * palette(ids)[fg]
    return out.clip(0, 255).astype(np.uint8)


def image_axis(ax, img, label=None, corner=None):
    ax.imshow(img, interpolation="lanczos" if img.ndim == 3 else "nearest")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(0.4)
    if label:
        ax.set_title(label, pad=2)
    if corner:
        ax.text(0.02, 0.04, corner, transform=ax.transAxes, color="white", fontsize=6.5, ha="left", va="bottom",
                bbox=dict(boxstyle="round,pad=0.15", fc=(0, 0, 0, 0.55), ec="none"))


def save(fig, path_stem, vector=True):
    path_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(path_stem) + ".png", dpi=DPI, bbox_inches="tight", pad_inches=0.02)
    if vector:
        fig.savefig(str(path_stem) + ".pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
