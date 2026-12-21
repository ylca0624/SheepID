#!/usr/bin/env python3
"""Shared styling, color systems, name normalization, rounding, and export utilities
for publication-grade SheepID figures (Arial, 600 DPI PNG/TIFF + vector PDF).
"""
from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
import hashlib
import os
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Directory layout parameterized via environment variables (with clean relative defaults)
REPO_ROOT = Path(__file__).resolve().parents[2]
IN_DIR = Path(os.environ.get("DATA_DIR", REPO_ROOT / "data" / "figure_inputs"))
TBL_DIR = Path(os.environ.get("TABLE_DIR", REPO_ROOT / "data" / "tables"))
FIG_DIR = Path(os.environ.get("OUT_DIR", REPO_ROOT / "outputs" / "figures"))

MM_TO_IN = 1.0 / 25.4
FIG_WIDTH_MM = 176.0

# Core accent colors
BLUE = "#2B6CB0"
LIGHTBLUE = "#6FA0D4"
PALEBLUE = "#D7E6F5"
RED = "#D53022"
CORAL = "#E8685A"
GOLD = "#E68A00"
AMBER = "#F2B138"
GREEN = "#2E8B57"
TEAL = "#008B8B"
PURPLE = "#7E3AA8"
DARKGREY = "#222222"
MIDGREY = "#666666"
LIGHTGREY = "#B8BEC6"
GRID_COLOR = "#EAEAEA"

# Unified 12 regional/breeding groups across Fig. 1, Fig. 4B, Fig. S1, Fig. S2, Fig. S3, Fig. S4
# G3 (#E67E22 warm orange) and G12 (#6E3B1E deep chocolate sienna) are maximally separated;
# G2, G5, and G8 use rich saturated pigments to prevent cross-figure fading.
GROUP_SPECS: dict[int, dict[str, str]] = {
    1:  {"code": "G1",  "name": "G1 Mongolian lineage",          "short": "Mongolian lineage",          "color": "#C62828", "marker": "o", "text": "#FFFFFF"},
    2:  {"code": "G2",  "name": "G2 Tibetan Plateau",            "short": "Tibetan Plateau",            "color": "#7B1E4A", "marker": "s", "text": "#FFFFFF"},
    3:  {"code": "G3",  "name": "G3 Southwest China",            "short": "Southwest China",            "color": "#E67E22", "marker": "^", "text": "#FFFFFF"},
    4:  {"code": "G4",  "name": "G4 Xinjiang\u2013Central Asia", "short": "Xinjiang\u2013Central Asia", "color": "#1B4F72", "marker": "v", "text": "#FFFFFF"},
    5:  {"code": "G5",  "name": "G5 Chinese cultivated",         "short": "Chinese cultivated",         "color": "#D84A88", "marker": "D", "text": "#FFFFFF"},
    6:  {"code": "G6",  "name": "G6 Moroccan",                   "short": "Moroccan",                   "color": "#9A7D0A", "marker": "P", "text": "#FFFFFF"},
    7:  {"code": "G7",  "name": "G7 International fine-wool",    "short": "International fine-wool",    "color": "#2E6FD8", "marker": "X", "text": "#FFFFFF"},
    8:  {"code": "G8",  "name": "G8 Dairy",                      "short": "Dairy",                      "color": "#008B8B", "marker": "*", "text": "#FFFFFF"},
    9:  {"code": "G9",  "name": "G9 New Zealand dual-purpose",   "short": "New Zealand dual-purpose",   "color": "#2E8B57", "marker": "<", "text": "#FFFFFF"},
    10: {"code": "G10", "name": "G10 NW European meat/wool",     "short": "NW European meat/wool",      "color": "#E5B80B", "marker": ">", "text": "#111111"},
    11: {"code": "G11", "name": "G11 Nordic\u2013Baltic",        "short": "Nordic\u2013Baltic",         "color": "#7E3AA8", "marker": "h", "text": "#FFFFFF"},
    12: {"code": "G12", "name": "G12 South African-developed",   "short": "South African-developed",    "color": "#6E3B1E", "marker": "p", "text": "#FFFFFF"},
}

GROUP_COLORS: dict[int, str] = {k: v["color"] for k, v in GROUP_SPECS.items()}
GROUP_NAMES: dict[int, str] = {k: v["name"] for k, v in GROUP_SPECS.items()}
GROUP_SHORT: dict[int, str] = {k: v["short"] for k, v in GROUP_SPECS.items()}
GROUP_MARKERS: dict[int, str] = {k: v["marker"] for k, v in GROUP_SPECS.items()}
GROUP_TEXT_COLORS: dict[int, str] = {k: v["text"] for k, v in GROUP_SPECS.items()}

# High-contrast discrete palette for within-group breed zooming (Fig. 1 B-M, up to 11 breeds)
BREED_DISCRETE_PALETTE = [
    "#D53022",  # crimson
    "#1F6FB2",  # cobalt blue
    "#1B9E77",  # emerald teal
    "#E68A00",  # amber orange
    "#7E3AA8",  # royal purple
    "#C2185B",  # magenta rose
    "#00838F",  # deep cyan
    "#6D4C41",  # warm brown
    "#558B2F",  # olive green
    "#3949AB",  # indigo
    "#263238",  # charcoal slate
]
BREED_DISCRETE_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "<", ">", "h", "*"]

# Unified 3 breeding systems
SYSTEM_ORDER = ["Specialized_commercial", "Chinese_cultivated", "Local"]
SYSTEM_LABELS = {
    "Specialized_commercial": "Specialized commercial",
    "Chinese_cultivated": "Chinese cultivated",
    "Local": "Local",
}
SYSTEM_LABELS_N = {
    "Specialized_commercial": "Specialized commercial (16)",
    "Chinese_cultivated": "Chinese cultivated (4)",
    "Local": "Local (24)",
}
SYSTEM_COLORS = {
    "Specialized_commercial": RED,
    "Chinese_cultivated": GOLD,
    "Local": BLUE,
}
SYSTEM_MARKERS = {
    "Specialized_commercial": "o",
    "Chinese_cultivated": "D",
    "Local": "^",
}

COMMERCIAL_GROUPS = {7, 8, 9, 10, 11, 12}
CHINESE_CULT_GROUPS = {5}


def system_from_group(g: int) -> str:
    gi = int(g)
    if gi in COMMERCIAL_GROUPS:
        return "Specialized_commercial"
    if gi in CHINESE_CULT_GROUPS:
        return "Chinese_cultivated"
    return "Local"


def clean_breed_name(raw: str) -> str:
    s = str(raw).strip()
    if s.endswith(" Sheep"):
        s = s[:-6]
    # Enforce canonical English spelling across all 44 breeds
    fix = {
        "Small-tailed Han": "Small Tail Han",
        "Large-tailed Han": "Large Tailed Han",
        "Yunnan Semi-fine-wool": "Yunnan Semi Fine Wool",
        "Baikal Fine-fleeced": "Baikal Fine Fleeced",
        "SA Mutton Merino": "South African Mutton Merino",
        "Manech T. Rousse": "Manech T\u00eate Rousse",
    }
    return fix.get(s, s)


def clean_breed_comp(comp: str) -> str:
    parts = []
    for seg in str(comp).split(";"):
        if ":" in seg:
            b, c = seg.split(":", 1)
            parts.append(f"{clean_breed_name(b)}:{c.strip()}")
    return ";".join(parts)


def parse_breed_comp(comp: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for seg in str(comp).split(";"):
        if ":" in seg:
            b, c = seg.split(":", 1)
            out[clean_breed_name(b)] = int(c.strip())
    return out


# Canonical 16 candidate region labels (en-dash for gene pairs, DUSP27 without parenthetical)
LOCUS_CANONICAL_MAP = {
    "TBXT-linked locus": "TBXT",
    "01_TBXT": "TBXT",
    "TBXT": "TBXT",
    "SLC45A2": "SLC45A2",
    "02_SLC45A2": "SLC45A2",
    "B4GALNT2\u2013IGF2BP1 locus": "B4GALNT2\u2013IGF2BP1",
    "B4GALNT2/IGF2BP1": "B4GALNT2\u2013IGF2BP1",
    "03_B4GALNT2": "B4GALNT2\u2013IGF2BP1",
    "DUSP27": "DUSP27",
    "04_DUSP27": "DUSP27",
    "ZFAT region": "ZFAT",
    "05_ZFAT": "ZFAT",
    "ZFAT": "ZFAT",
    "EDN3 region": "EDN3",
    "06_EDN3": "EDN3",
    "EDN3": "EDN3",
    "EXT2\u2013ALX4 region": "EXT2\u2013ALX4",
    "EXT2/ALX4": "EXT2\u2013ALX4",
    "07_EXT2_ALX4": "EXT2\u2013ALX4",
    "FGF7\u2013FBN1-containing region": "FGF7\u2013FBN1",
    "FGF7/FBN1": "FGF7\u2013FBN1",
    "08_FGF7_FBN1": "FGF7\u2013FBN1",
    "BNC2": "BNC2",
    "09_BNC2": "BNC2",
    "RXFP2": "RXFP2",
    "10_RXFP2": "RXFP2",
    "PPARGC1A": "PPARGC1A",
    "11_PPARGC1A": "PPARGC1A",
    "LYST": "LYST",
    "12_LYST": "LYST",
    "DIO2\u2013TSHR region": "DIO2\u2013TSHR",
    "DIO2/TSHR": "DIO2\u2013TSHR",
    "13_DIO2_TSHR": "DIO2\u2013TSHR",
    "HMGA2\u2013MSRB3 region": "HMGA2\u2013MSRB3",
    "HMGA2/MSRB3": "HMGA2\u2013MSRB3",
    "14_HMGA2_MSRB3": "HMGA2\u2013MSRB3",
    "SPIRE2\u2013MC1R region": "SPIRE2\u2013MC1R",
    "SPIRE2/MC1R": "SPIRE2\u2013MC1R",
    "15_SPIRE2_MC1R": "SPIRE2\u2013MC1R",
    "IGFBP4": "IGFBP4",
    "16_IGFBP4": "IGFBP4",
}


def clean_locus_name(raw: str) -> str:
    s = str(raw).strip()
    if s in LOCUS_CANONICAL_MAP:
        return LOCUS_CANONICAL_MAP[s]
    s = re.sub(r"\s*\(STYXL2\)", "", s)
    s = s.replace("/", "\u2013")
    return LOCUS_CANONICAL_MAP.get(s, s)


def fmt_gene(name: str) -> str:
    """Format gene or en-dash gene pair with italic gene symbols for matplotlib mathtext."""
    c = clean_locus_name(name)
    if "\u2013" in c:
        a, b = c.split("\u2013", 1)
        return rf"$\mathit{{{a}}}$" + "\u2013" + rf"$\mathit{{{b}}}$"
    return rf"$\mathit{{{c}}}$"


def round_half_up(val: float, ndigits: int = 1) -> float:
    q = Decimal("1") if ndigits == 0 else Decimal("1." + "0" * ndigits)
    return float(Decimal(str(val)).quantize(q, rounding=ROUND_HALF_UP))


def fmt_half_up(val: float, ndigits: int = 1) -> str:
    q = Decimal("1") if ndigits == 0 else Decimal("1." + "0" * ndigits)
    d = Decimal(str(val)).quantize(q, rounding=ROUND_HALF_UP)
    if ndigits == 0:
        return f"{int(d):,}"
    return f"{d:.{ndigits}f}"


def setup_rcparams() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "mathtext.default": "regular",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.60,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": "#222222",
        "ytick.color": "#222222",
        "text.color": "#222222",
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })


def add_panel_label(
    fig: plt.Figure,
    ax: plt.Axes,
    letter: str,
    dx: float = -0.045,
    dy: float = 0.010,
    fontsize: float = 10.0,
) -> None:
    pos = ax.get_position()
    fig.text(
        max(0.004, pos.x0 + dx),
        min(0.996, pos.y1 + dy),
        letter,
        fontsize=fontsize,
        fontweight="bold",
        ha="left",
        va="bottom",
        color="#111111",
    )


def check_text_bounds(fig: plt.Figure, tol_px: float = 2.0) -> list[str]:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fw, fh = fig.get_size_inches() * fig.dpi
    # Collect tick labels that lie outside their axis view interval (unrendered by matplotlib)
    hidden_ticks: set[int] = set()
    for ax in fig.axes:
        x0, x1 = sorted(ax.get_xlim())
        y0, y1 = sorted(ax.get_ylim())
        for t in list(ax.xaxis.get_major_ticks()) + list(ax.xaxis.get_minor_ticks()):
            loc = t.get_loc()
            if loc < x0 - 1e-9 or loc > x1 + 1e-9 or not t.label1.get_visible():
                hidden_ticks.add(id(t.label1))
            if loc < x0 - 1e-9 or loc > x1 + 1e-9 or not t.label2.get_visible():
                hidden_ticks.add(id(t.label2))
        for t in list(ax.yaxis.get_major_ticks()) + list(ax.yaxis.get_minor_ticks()):
            loc = t.get_loc()
            if loc < y0 - 1e-9 or loc > y1 + 1e-9 or not t.label1.get_visible():
                hidden_ticks.add(id(t.label1))
            if loc < y0 - 1e-9 or loc > y1 + 1e-9 or not t.label2.get_visible():
                hidden_ticks.add(id(t.label2))

    outside = []
    for txt in fig.findobj(matplotlib.text.Text):
        if id(txt) in hidden_ticks or not txt.get_visible() or not txt.get_text().strip():
            continue
        ax_parent = getattr(txt, "axes", None)
        if ax_parent is not None and not ax_parent.axison and txt not in ax_parent.texts and txt is not ax_parent.title:
            continue
        bb = txt.get_window_extent(renderer=renderer)
        if not np.all(np.isfinite([bb.x0, bb.y0, bb.x1, bb.y1])):
            continue
        if bb.x0 < -tol_px or bb.y0 < -tol_px or bb.x1 > fw + tol_px or bb.y1 > fh + tol_px:
            outside.append(f"{txt.get_text()!r} ({bb.x0:.1f},{bb.y0:.1f},{bb.x1:.1f},{bb.y1:.1f}) vs ({fw:.1f},{fh:.1f})")
    return outside


def save_figure(fig: plt.Figure, stem: str, dpi: int = 600) -> list[Path]:
    """Export 600 DPI PNG, 600 DPI LZW-compressed TIFF, and vector PDF into OUT_DIR."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    export_dpi = int(os.environ.get("FIG_DPI", dpi))
    out_png = FIG_DIR / f"{stem}.png"
    out_tif = FIG_DIR / f"{stem}.tiff"
    out_pdf = FIG_DIR / f"{stem}.pdf"
    fig.savefig(out_png, dpi=export_dpi)
    fig.savefig(out_tif, dpi=export_dpi, pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(out_pdf, dpi=export_dpi)
    return [out_png, out_tif, out_pdf]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def relax_mst_positions(
    pos: dict[str, np.ndarray],
    radii: dict[str, float],
    min_gap: float = 0.08,
    iters: int = 350,
) -> dict[str, np.ndarray]:
    ids = list(pos.keys())
    coords = {k: np.array(v, dtype=float) for k, v in pos.items()}
    for _ in range(iters):
        moved = False
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                a, b = ids[i], ids[j]
                d = coords[b] - coords[a]
                dist = float(np.hypot(d[0], d[1]))
                req = radii[a] + radii[b] + min_gap
                if dist < req:
                    if dist < 1e-6:
                        d = np.array([1.0, 0.0])
                        dist = 1.0
                    push = 0.5 * (req - dist) * (d / dist)
                    coords[a] -= push
                    coords[b] += push
                    moved = True
        if not moved:
            break
    return coords
