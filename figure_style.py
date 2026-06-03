"""
figure_style.py — Publication-quality styling for PathoTrace v11 figures.

Conforms to *Science* / *Nature* figure guidelines:
  • Vector EPS output (primary) + 1200 DPI TIFF fallback
  • Arial font family throughout
  • Line weight ≥ 0.5 pt
  • RGB colour space
  • Single-column width: 8.5 cm; double-column: 17.8 cm
  • Consistent palette and symbol vocabulary across all panels
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import numpy as np

# ---------------------------------------------------------------------------
# GLOBAL RC PARAMETERS (enforced before every figure)
# ---------------------------------------------------------------------------

def set_publication_rc():
    """Reset rcParams to journal-standard values."""
    plt.rcParams.update({
        # Font
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7,
        "axes.titlesize": 8,
        "axes.labelsize": 7,
        "xtick.labelsize": 6,
        "ytick.labelsize": 6,
        "legend.fontsize": 6,
        "figure.titlesize": 9,

        # Lines
        "axes.linewidth": 0.6,
        "lines.linewidth": 1.0,
        "lines.markersize": 4,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.minor.width": 0.3,
        "ytick.minor.width": 0.3,
        "xtick.major.size": 3,
        "ytick.major.size": 3,

        # Panels
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 300,
        "savefig.dpi": 1200,
        "savefig.transparent": False,
        "pdf.compression": 9,

        # Colours (RGB)
        "axes.edgecolor": "#333333",
        "axes.labelcolor": "#333333",
        "xtick.color": "#333333",
        "ytick.color": "#333333",
        "text.color": "#333333",
    })

# ---------------------------------------------------------------------------
# UNIFIED PALETTE
# ---------------------------------------------------------------------------

class Palette:
    """Journal-standard colour vocabulary."""
    # Primary
    PRIMARY    = "#1F4E79"   # Deep blue — main series
    SECONDARY  = "#C55A11"   # Burnt orange — comparisons / highlights
    TERTIARY   = "#70AD47"   # Forest green — positive / feasible
    WARNING    = "#C00000"   # Crimson — danger / infeasible / attack
    NEUTRAL    = "#A5A5A5"   # Neutral grey — baselines / reference

    # Phase coding (consistent across all phase diagrams)
    ORDERED    = "#2E7D32"   # Dark green
    CRITICAL   = "#F57C00"   # Dark orange
    DISORDERED = "#C62828"   # Dark red

    # Auxiliary
    LIGHT_BLUE = "#5B9BD5"
    LIGHT_ORG  = "#FFC000"
    PURPLE     = "#7B4EA3"
    TEAL       = "#4A9B8E"
    BROWN      = "#8D6E63"

    # Background fills
    FILL_ORDERED    = "#C8E6C9"
    FILL_CRITICAL   = "#FFE0B2"
    FILL_DISORDERED = "#FFCDD2"

    # Sequential bar palettes (10 categories)
    BAR10 = [
        "#1F4E79", "#C55A11", "#70AD47", "#C00000", "#7B4EA3",
        "#4A9B8E", "#FFC000", "#8D6E63", "#5B9BD5", "#A5A5A5",
    ]

    # Diverging (for heatmaps: low → high)
    DIVERGING = "RdYlGn"

    @staticmethod
    def phase_color(phase: str) -> str:
        return {
            "ORDERED": Palette.ORDERED,
            "CRITICAL": Palette.CRITICAL,
            "DISORDERED": Palette.DISORDERED,
        }.get(phase, Palette.NEUTRAL)

    @staticmethod
    def phase_fill(phase: str) -> str:
        return {
            "ORDERED": Palette.FILL_ORDERED,
            "CRITICAL": Palette.FILL_CRITICAL,
            "DISORDERED": Palette.FILL_DISORDERED,
        }.get(phase, "#EEEEEE")


# ---------------------------------------------------------------------------
# SIZE HELPERS (cm → inches)
# ---------------------------------------------------------------------------

def cm_to_inch(cm: float) -> float:
    return cm / 2.54

SINGLE_COL = cm_to_inch(8.5)   # 3.35 in
DOUBLE_COL = cm_to_inch(17.8)  # 7.01 in
MAX_HEIGHT = cm_to_inch(24.0)  # 9.45 in

# ---------------------------------------------------------------------------
# SAVE HELPER
# ---------------------------------------------------------------------------

def save_figure(fig, output_path: Path, formats=("eps", "tiff", "png")):
    """
    Save figure in multiple publication formats.
    EPS  : vector, primary submission format for line art.
    TIFF : 1200 DPI raster fallback (LZW compression).
    PNG  : 300 DPI preview / web.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    for fmt in formats:
        if fmt == "eps":
            out = output_path.with_suffix(".eps")
            fig.savefig(out, format="eps", bbox_inches="tight",
                        facecolor="white", edgecolor="none")
        elif fmt == "tiff":
            out = output_path.with_suffix(".tiff")
            fig.savefig(out, format="tiff", dpi=1200, bbox_inches="tight",
                        facecolor="white", edgecolor="none",
                        pil_kwargs={"compression": "tiff_lzw"})
        elif fmt == "png":
            out = output_path.with_suffix(".png")
            fig.savefig(out, format="png", dpi=300, bbox_inches="tight",
                        facecolor="white", edgecolor="none")
    print(f"[Figures] Saved {output_path.stem} (.eps / .tiff / .png)")


# ---------------------------------------------------------------------------
# ANNOTATION HELPERS
# ---------------------------------------------------------------------------

def add_panel_label(ax, label: str, x=-0.12, y=1.05, fontsize=10, weight="bold"):
    """Add bold panel letter (A, B, C…) outside top-left of axes."""
    ax.text(x, y, label, transform=ax.transAxes, fontsize=fontsize,
            fontweight=weight, va="bottom", ha="right", color="#333333")


def add_stats_bracket(ax, x1, x2, y, pval_text: str, h=0.02):
    """Draw a significance bracket between two x-positions."""
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], lw=0.8, color="#333333")
    ax.text((x1 + x2) / 2, y + h + 0.01, pval_text, ha="center", va="bottom",
            fontsize=5)


def style_legend(ax, loc="best", ncols=1, frameon=False):
    """Compact, borderless legend."""
    leg = ax.legend(loc=loc, ncol=ncols, frameon=frameon,
                    handlelength=1.2, handletextpad=0.4)
    if leg is not None:
        for text in leg.get_texts():
            text.set_fontsize(6)


# ---------------------------------------------------------------------------
# GRIDSPEC HELPERS
# ---------------------------------------------------------------------------

def figure_with_grid(nrows, ncols, figwidth=DOUBLE_COL, figheight=None,
                     wspace=0.35, hspace=0.40, **gridspec_kwargs):
    """Create a figure with standardized gridspec."""
    if figheight is None:
        figheight = figwidth * (nrows / ncols) * 0.85
    fig = plt.figure(figsize=(figwidth, min(figheight, MAX_HEIGHT)))
    gs = fig.add_gridspec(nrows, ncols, wspace=wspace, hspace=hspace, **gridspec_kwargs)
    return fig, gs
