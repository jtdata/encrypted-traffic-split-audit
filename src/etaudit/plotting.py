"""One place to set matplotlib style for anything published from this repo.

Per the notebook standard, no chart that ends up in `reports/figures/` uses
matplotlib's defaults. `set_style()` is called once, before the first figure
in a notebook.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.patches import Rectangle

#: Colour roles are kept semantically separate, as in the portfolio's first
#: project: class colours are only ever used for classes, split colours only
#: for split membership or protocol, and neutral tones only for axis furniture.
CLASS_COLOURS = {
    "C2": "#4B44A6",
    "CHAT": "#1B7A72",
    "FILE_TRANSFER": "#B0432E",
    "STREAMING": "#D98E04",
    "VOIP": "#D6349C",
}

#: Display names for the class codes used in the data.
CLASS_LABELS = {
    "C2": "C2",
    "CHAT": "Chat",
    "FILE_TRANSFER": "File Transfer",
    "STREAMING": "Streaming",
    "VOIP": "VoIP",
}

#: One colour per split protocol, ordered from the paper's (lightest, most
#: optimistic) to the strictest (darkest).
PROTOCOL_COLOURS = {"window": "#86B6EF", "connection": "#2A78D6", "capture": "#0D366B"}

#: One tone per model family in notebook 05, kept out of the class and
#: protocol hues: greys for single models, one accent for the combination.
MODEL_COLOURS = {
    "lightgbm": "#111827",
    "prototypical": "#4B5563",
    "mlp": "#9CA3AF",
    "packet_cnn": "#6B4F2A",
    "features+packets": "#C2410C",
}

#: Display names for the model keys.
MODEL_LABELS = {
    "lightgbm": "LightGBM (features)",
    "prototypical": "Prototypical network (paper)",
    "mlp": "Same network, softmax",
    "packet_cnn": "Packet-sequence CNN",
    "features+packets": "LightGBM + CNN average",
}

PALETTE = {"train": "#1B7A72", "test": "#D98E04", "neutral": "#B0B7C0", "reference_line": "#141D26"}


def set_style() -> None:
    """Apply the shared rcParams. Safe to call more than once."""
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#3A3F4B",
            "axes.grid": False,
            "axes.axisbelow": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "legend.frameon": False,
        }
    )


def draw_protocol(ax: Axes, test_windows: np.ndarray, title: str) -> None:
    """Draw a toy dataset as nested boxes and colour its windows by split side.

    The toy layout is fixed: two capture files, each with three connections of
    four windows, so the three protocols can be compared side by side. Each
    window is a small square; connections and capture files are the outlines
    around them.

    Args:
        ax: target axes.
        test_windows: boolean array of shape (2, 3, 4), ``True`` where the window
            is in the test set (capture, connection, window).
        title: axes title.
    """
    for c in range(2):
        x0 = c * 5.2
        ax.add_patch(Rectangle((x0, 0), 4.8, 4.4, fill=False, lw=1.4, ec=PALETTE["reference_line"]))
        ax.text(x0 + 2.4, 4.6, f"capture file {c + 1}", ha="center", va="bottom", fontsize=8)
        for k in range(3):
            y0 = 0.3 + (2 - k) * 1.35
            ax.add_patch(
                Rectangle((x0 + 0.2, y0), 4.4, 1.1, fill=False, lw=0.8, ls="--", ec="#6B7280")
            )
            for w in range(4):
                colour = PALETTE["test"] if test_windows[c, k, w] else PALETTE["train"]
                ax.add_patch(Rectangle((x0 + 0.45 + w * 1.05, y0 + 0.2), 0.8, 0.7, color=colour))
    ax.set_xlim(-0.2, 10.2)
    ax.set_ylim(-0.2, 5.2)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, loc="left", fontsize=10)


def plot_confusion(ax: Axes, shares: np.ndarray, classes: tuple[str, ...], title: str) -> None:
    """Row-normalised confusion matrix with every cell annotated.

    Rows are true classes and columns predicted ones, matching the paper's
    Fig. 4, so the diagonal is per-class recall and can be compared with it
    directly.
    """
    names = [CLASS_LABELS.get(c, c) for c in classes]
    ax.imshow(shares, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(classes)):
        for j in range(len(classes)):
            value = shares[i, j]
            ax.text(
                j,
                i,
                f"{value:.3f}" if value >= 0.0005 else "0",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if value > 0.6 else PALETTE["reference_line"],
            )
    ax.set_xticks(range(len(classes)), names, rotation=30, ha="right")
    ax.set_yticks(range(len(classes)), names)
    ax.set_xlabel("predicted class")
    ax.set_ylabel("true class")
    ax.set_title(title, loc="left")
