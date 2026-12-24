# ==========================================================
# Shared plotting style
#
# Every figure is drawn once, on the dark background of the README.
# Inside `paper_style()` the same figure is recoloured when it is saved:
# white background, print sizes, panel letters instead of titles. The
# data and the plotting code are the same in both.
#
# Author: Lorenzo Monti
# ==========================================================


# --- Standard library imports ---
import re
from contextlib import contextmanager

# --- Third-party imports ---
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import Collection
from matplotlib.colors import LinearSegmentedColormap, to_rgb, to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.text import Annotation, Text


# --- Palette ---
BG     = "#07090f"     # deep space background
FG     = "#dfe6f2"     # foreground text and ticks
ACCENT = "#5ac8fa"     # hull and bubble wall
TRACER = "#ffe066"     # test particles
EDGE   = "#39405280"   # subtle frame colour

# --- The same roles in print, distinguishable by colour-blind readers ---
INK = {BG: "#ffffff", FG: "#000000", ACCENT: "#0072b2", TRACER: "#d55e00",
       EDGE: "#b0b0b0"}

# --- Plain text of the dark figures, as symbols and shorter labels ---
PAPER_TEXT = (
    (r"time since the flux is switched on", "time"),
    (r"average over three resonance spacings", "running average"),
    (r"incident intensity", "incident"),
    (r"at the centre / incident", "/ incident"),
    (r"beyond the Bogoliubov\ncutoff: no analogue", "beyond\nthe cutoff"),
    (r"uniform coupling needs\na trap above m c\^2", r"trap $> mc^2$"),
    (r"published\nset-ups", "published"),
    (r"\b1 round trips", "1 round trip"),
    (r"R~", r"$\\tilde{R}$"),
    (r"\brho\b(?=[^}]*=)", r"$\\rho$"),
    (r"(?<=\d) xi\b", r"$\\,\\xi$"),
    (r"^l = ", r"$\\ell$ = "),
    (r"\b([ABTN])(?= = )", r"$\1$"),
    (r"(\d\.\d)e([+-])0*(\d+)",
     lambda m: rf"${m[1]}\times10^{{{m[2].strip('+')}{m[3]}}}$"),
)

_paper_width = None    # inches while paper_style() is active, else None


@contextmanager
def paper_style(width=7.0):
    """
    Save figures for print: `width` inches across, on white. Meant for the
    line plots of `comparison`, not for the colour maps and the skies.
    """

    global _paper_width
    previous, _paper_width = _paper_width, float(width)
    try:
        yield
    finally:
        _paper_width = previous


def _ink(colour):
    """Print colour of a dark-style one, keeping its transparency."""

    red, green, blue, alpha = to_rgba(colour)
    for dark, light in INK.items():
        if np.allclose((red, green, blue), to_rgb(dark), atol=2e-3):
            return (*to_rgb(light), alpha)
    # any other colour: darken it until it stands out on white
    luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
    shade = min(1.0, 0.55 / luminance) if luminance > 0.0 else 1.0
    return (red * shade, green * shade, blue * shade, alpha)


def _paper_text(text):
    for pattern, replacement in PAPER_TEXT:
        text = re.sub(pattern, replacement, text)
    return text


def _legend_above(ax):
    """Move the legend above the panel, in as many columns as fit."""

    handles, labels = ax.get_legend_handles_labels()
    ax.get_legend().remove()
    labels = [label if "$" in label else _paper_text(label)
              for label in labels]
    for columns in range(min(len(labels), 3), 0, -1):
        legend = ax.legend(handles, labels, loc="lower left", ncols=columns,
                           bbox_to_anchor=(-0.02, 1.0), frameon=False,
                           fontsize=6.5, labelcolor=INK[FG], handlelength=1.6,
                           columnspacing=1.0, labelspacing=0.3,
                           borderaxespad=0.2, borderpad=0.1)
        ax.figure.canvas.draw()
        if legend.get_window_extent().width <= 1.05 * ax.bbox.width:
            break


def _keep_inside(ax):
    """Notes with an arrow: on one line, or below their point if too long."""

    for note in ax.texts:
        if not (isinstance(note, Annotation) and note.arrow_patch):
            continue
        box = note.get_window_extent()
        if box.x1 > ax.bbox.x1:
            low = (box.y0 - 2.0 * box.height - ax.bbox.y0) / ax.bbox.height
            note.set(ha="right", va="bottom", anncoords="axes fraction")
            note.set_position((0.97, low))
        else:
            note.set(text=note.get_text().replace("\n", ": "), va="top")


def _to_paper(fig, width):
    """Recolour and resize a dark figure for print."""

    rows = fig.axes[0].get_gridspec().nrows
    fig.set_size_inches(width, 3.0 if rows == 1 else 2.3 * rows)

    for artist in fig.findobj():
        if isinstance(artist, Line2D):
            artist.set_color(_ink(artist.get_color()))
            artist.set_markerfacecolor(_ink(artist.get_markerfacecolor()))
            artist.set_markeredgecolor(_ink(artist.get_markeredgecolor()))
            artist.set_linewidth(0.65 * artist.get_linewidth())
            artist.set_markersize(0.65 * artist.get_markersize())
        elif isinstance(artist, Text):
            artist.set_color(_ink(artist.get_color()))
            artist.set_fontsize(6.5)
            if "$" not in artist.get_text():
                artist.set_text(_paper_text(artist.get_text()))
            if isinstance(artist, Annotation) and artist.arrow_patch:
                artist.arrow_patch.set_color(_ink(FG))
        elif isinstance(artist, Patch):
            artist.set_facecolor(_ink(artist.get_facecolor()))
            artist.set_edgecolor(_ink(artist.get_edgecolor()))
        elif isinstance(artist, Collection):
            artist.set_facecolor([_ink(c) for c in artist.get_facecolor()])
            artist.set_edgecolor([_ink(c) for c in artist.get_edgecolor()])

    for letter, ax in zip("abcdefgh", fig.axes):
        numbers = [note for note in ax.texts if isinstance(note, Annotation)
                   and note.anncoords == "offset points"]
        if numbers:
            ax.margins(0.09)    # room for the numbers beside the points
        for note in numbers:
            note.set(fontsize=5.5, position=(3.5, 2.0))
        ax.tick_params(which="both", colors=INK[FG], labelsize=7,
                       grid_color=INK[FG])
        ax.xaxis.label.set_fontsize(8)
        ax.yaxis.label.set_fontsize(8)
        for spine in ax.spines.values():
            spine.set_color("#404040")
            spine.set_linewidth(0.6)
        ax.set_title("")
        if len(fig.axes) > 1:
            ax.annotate(f"({letter})", (0.0, 1.0), (-26.0, 4.0),
                        xycoords="axes fraction", textcoords="offset points",
                        fontsize=8, color=INK[FG])
    # the legends change the size of the panels, and the other way round
    fig.tight_layout()
    for ax in fig.axes:
        if ax.get_legend():
            _legend_above(ax)
    fig.tight_layout()
    fig.canvas.draw()
    for ax in fig.axes:
        _keep_inside(ax)


def bubble_colormap():
    """
    Diverging map for the expansion scalar: blue where space contracts,
    the background colour at theta = 0, red where it expands. Keeping
    the neutral value dark stops the vacuum from washing out to white.
    """

    return LinearSegmentedColormap.from_list(
        "warp",
        ["#7fd3ff", "#2b6cff", "#101a33", BG, "#331410", "#c9451b", "#ffb469"],
    )


def dark_axes(ax, three_d=False, grid=True):
    """Apply the palette to a 2D or 3D axis."""

    ax.set_facecolor(BG)

    if three_d:
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_pane_color((0.03, 0.04, 0.06, 1.0))
            axis.label.set_color(FG)
            axis._axinfo["grid"]["color"] = (0.25, 0.28, 0.35, 0.35)
        ax.tick_params(colors=FG, labelsize=8)
    else:
        for spine in ax.spines.values():
            spine.set_color(EDGE)
        ax.tick_params(colors=FG, labelsize=9)
        ax.xaxis.label.set_color(FG)
        ax.yaxis.label.set_color(FG)
        if grid:
            ax.grid(alpha=0.15, color=FG, linewidth=0.5)
        else:
            ax.grid(False)

    ax.title.set_color(FG)
    return ax


def dark_figure(*args, **kwargs):
    """`plt.subplots` with the space palette already applied."""

    fig, axes = plt.subplots(*args, **kwargs)
    fig.patch.set_facecolor(BG)
    return fig, axes


def style_colorbar(colorbar, label):
    """Match a colorbar to the palette."""

    colorbar.set_label(label, color=FG)
    colorbar.ax.yaxis.set_tick_params(color=FG, labelcolor=FG)
    colorbar.outline.set_edgecolor(EDGE)
    return colorbar


def annotation_box():
    """Semi-transparent box for in-axes annotations."""

    return dict(facecolor=BG, edgecolor=EDGE, boxstyle="round,pad=0.35",
                alpha=0.85)


def save(fig, path, dpi=160):
    """
    Save with the correct background and close the figure. Inside
    `paper_style()` the figure is converted for print first.
    """

    if _paper_width is None:
        fig.savefig(path, dpi=dpi, facecolor=BG)
    else:
        _to_paper(fig, _paper_width)
        fig.savefig(path, dpi=max(dpi, 300), facecolor=INK[BG])
    plt.close(fig)
    return path
