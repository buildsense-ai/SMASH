#!/usr/bin/env python3
"""
Generate publication-grade vector figures for SMASH (paper/smash.tex & paper/smash_zh.tex).

Architecture (informed by PaperDraw visual & print-quality standards):
  - Figures 1 & 2 (schematic/architecture): HTML/CSS/SVG rendered to exact 486 pt vector PDF
    via headless Chrome (render_html_figs.py) using bundled SIL OFL Roboto Serif + Lexend fonts.
  - Figures 3--7 (empirical plots): deterministic matplotlib at exact 6.75 in (486 pt) width
    (saved WITHOUT bbox_inches='tight' for 1.00x LaTeX scaling), using the exact same bundled
    Roboto Serif (panel titles/letters) + Lexend (axes/labels/annotations) + STIX math typography,
    unified multi-depth mineral palette, and strict >= 7.0 pt readable text floor.
  - All numbers match committed JSON artifacts and paper/smash.tex & paper/smash_zh.tex verbatim.

Outputs (in paper/figures/):
  - fig1_overview.pdf / .png          (from fig1_overview.html)
  - fig2_architecture.pdf / .png      (from fig2_architecture.html)
  - fig3_index_tradeoff.pdf / .png
  - fig4_appworld.pdf / .png
  - fig5_enforcement_scaling.pdf / .png
  - fig6_beam_external.pdf / .png
  - fig7_pareto_cost_latency.pdf / .png
"""

from __future__ import annotations

import argparse
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D


def fmt1(val: float) -> str:
    """Consistent round-half-up 1-decimal formatter (avoids 77.85 -> 77.8 banker's rounding)."""
    return str(Decimal(str(val)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))

OUT_DIR = Path(__file__).resolve().parent
FONTS_DIR = OUT_DIR / "fonts"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Unified SMASH Multi-Depth Mineral Palette (synced with fig1 & fig2 HTML/SVG)
# ---------------------------------------------------------------------------
COLORS = {
    "teal_deep": "#0B4F4A",
    "teal": "#0F766E",         # Primary SMASH / $0-write / optimal
    "teal_mid": "#4FA39B",
    "teal_light": "#E6F3F1",
    "teal_pale": "#F2F9F8",

    "indigo_deep": "#243A69",
    "indigo": "#3B5B99",       # Secondary / Branch / slot-edges / GLM
    "indigo_mid": "#7E97C6",
    "indigo_light": "#EBF0F8",

    "ochre_deep": "#7A460E",
    "ochre": "#C4741D",        # Intermediate / LLM-authored / caution
    "ochre_mid": "#E0A458",
    "ochre_light": "#FBF1E3",

    "crimson_deep": "#8B231D",
    "crimson": "#C43E35",      # Negative result / unsafe / failure
    "crimson_mid": "#DF857E",
    "crimson_light": "#FCECEB",

    "plum": "#6D468F",         # Distinct cross-family baseline contrast
    "slate": "#7B8694",        # Neutral baseline
    "slate_mid": "#B8C1CC",
    "slate_light": "#EEF1F5",
    "zebra": "#F7F9FB",

    "ink": "#1E242B",          # Primary text / axes
    "muted": "#4B5563",        # Secondary text
    "grid": "#E4E9F0",         # Subtle dashed reference grid (lum > 0.91)
}

FIG_W = 6.75  # Exact LaTeX \textwidth in inches (486.0 pt, 1.00x on page)
TITLE_FP = None
LETTER_FP = None


def setup_publication_style():
    global TITLE_FP, LETTER_FP
    fm = font_manager.fontManager
    for ttf in sorted(FONTS_DIR.glob("*.ttf")):
        fm.addfont(str(ttf))

    TITLE_FP = None
    LETTER_FP = None

    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Lexend"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.edgecolor": COLORS["ink"],
        "axes.linewidth": 0.78,
        "axes.labelcolor": COLORS["ink"],
        "axes.labelsize": 8.0,
        "axes.titlesize": 8.5,
        "axes.unicode_minus": True,
        "xtick.color": COLORS["ink"],
        "ytick.color": COLORS["ink"],
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2,
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "xtick.major.pad": 2.5,
        "ytick.major.pad": 2.5,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "legend.frameon": False,
        "legend.fontsize": 7.1,
        "lines.solid_capstyle": "round",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 300,
    })

    # Construct FontProperties AFTER mathtext.fontset='stix' so math subscripts never fall back to DejaVuSans
    TITLE_FP = font_manager.FontProperties(family="Roboto Serif", weight="bold", size=8.5)
    LETTER_FP = font_manager.FontProperties(family="Roboto Serif", weight="bold", size=10.2)


def style_axes(ax, offset=3.5, xbounds=None, ybounds=None):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if offset:
        ax.spines["left"].set_position(("outward", offset))
        ax.spines["bottom"].set_position(("outward", offset))
    if xbounds is not None:
        ax.spines["bottom"].set_bounds(*xbounds)
    if ybounds is not None:
        ax.spines["left"].set_bounds(*ybounds)


def set_panel_title(ax, title, pad=20):
    ax.set_title(title, fontproperties=TITLE_FP, color=COLORS["ink"], pad=pad)


def panel_label(ax, letter, x=-0.12, y=1.06):
    ax.text(
        x, y, letter,
        transform=ax.transAxes,
        fontproperties=LETTER_FP,
        color=COLORS["ink"],
        va="bottom",
        ha="left",
    )


def save_fig(fig, stem):
    """Save at exact figsize width (no bbox_inches='tight') so LaTeX scales every figure 1.00x."""
    pdf_path = OUT_DIR / f"{stem}.pdf"
    png_path = OUT_DIR / f"{stem}.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    print(f"Saved {pdf_path.name} and {png_path.name}")


# ---------------------------------------------------------------------------
# Figure 3: Section 4.1 — Index-Side Trade-off (2 panels: a, b)
# ---------------------------------------------------------------------------
def make_fig3_index_tradeoff():
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(FIG_W, 2.86),
        gridspec_kw={"width_ratios": [1.14, 1.0], "wspace": 0.36}
    )
    fig.subplots_adjust(left=0.235, right=0.985, bottom=0.19, top=0.80)

    # --- Panel a: Lossy write-time chat filter vs. $0-write SMASH ---
    benchmarks = [
        "LoCoMo (n=297, 8 kB)\nWrite-time chat filter",
        "LongMemEval-S (n=500)\nSMASH + Branch ($0)",
        "LoCoMo-Plus (n=361)\nSMASH Loop ($0)",
    ]
    y = np.arange(len(benchmarks))[::-1]
    base_vals = [81.5, 68.2, 17.7]
    new_vals  = [59.9, 93.2, 78.1]
    deltas    = [
        r"$-21.6$ pp ($p<10^{-4}$, lossy)",
        r"$+25.0$ pp ($p<10^{-30}$, \$0 write)",
        r"$+60.4$ pp ($p<10^{-30}$, \$0 write)",
    ]
    bar_cols  = [COLORS["crimson"], COLORS["teal"], COLORS["teal"]]

    ax1.grid(axis="x", color=COLORS["grid"], linestyle="--", linewidth=0.6, zorder=0)
    ax1.set_axisbelow(True)

    # Subtle tonal row bands to structure the 3 comparisons cleanly
    for yi, bg in zip(y, [COLORS["crimson_light"], COLORS["teal_pale"], COLORS["teal_pale"]]):
        ax1.axhspan(yi - 0.38, yi + 0.38, color=bg, alpha=0.55, zorder=1)

    for yi, bv, nv, col, dl in zip(y, base_vals, new_vals, bar_cols, deltas):
        ax1.annotate(
            "", xy=(nv, yi - 0.05), xytext=(bv, yi - 0.05),
            arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.28",
                            color=col, lw=1.9, shrinkA=5.0, shrinkB=5.0),
            zorder=3
        )
        ax1.scatter([bv], [yi - 0.05], s=48, facecolor="white", edgecolor=COLORS["ink"],
                    linewidth=1.25, zorder=4)
        ax1.scatter([nv], [yi - 0.05], s=54, facecolor=col, edgecolor="white",
                    linewidth=0.75, zorder=5)

        if nv < bv:
            ax1.annotate(f"{bv:.1f}%", (bv, yi - 0.05), xytext=(6.0, 0), textcoords="offset points",
                         va="center", ha="left", fontsize=7.1, color=COLORS["muted"])
            ax1.annotate(f"{nv:.1f}%", (nv, yi - 0.05), xytext=(-6.0, 0), textcoords="offset points",
                         va="center", ha="right", fontsize=7.2, fontweight="bold", color=COLORS["crimson_deep"])
            ax1.text((bv + nv) / 2, yi + 0.16, dl, va="bottom", ha="center",
                     fontsize=7.0, color=COLORS["crimson_deep"], fontweight="bold")
        else:
            ax1.annotate(f"{bv:.1f}%", (bv, yi - 0.05), xytext=(-6.0, 0), textcoords="offset points",
                         va="center", ha="right", fontsize=7.1, color=COLORS["muted"])
            ax1.annotate(f"{nv:.1f}%", (nv, yi - 0.05), xytext=(6.0, 0), textcoords="offset points",
                         va="center", ha="left", fontsize=7.2, fontweight="bold", color=COLORS["teal_deep"])
            mid_x = max((bv + nv) / 2, 48.0) if bv < 25 else (bv + nv) / 2
            ax1.text(mid_x, yi + 0.16, dl, va="bottom", ha="center",
                     fontsize=7.0, color=COLORS["teal_deep"], fontweight="bold")

    ax1.set_yticks(y)
    ax1.set_yticklabels(benchmarks, fontsize=7.1)
    ax1.set_xlim(-12, 118)
    ax1.set_xticks([0, 25, 50, 75, 100])
    ax1.set_ylim(-0.56, 2.66)
    ax1.set_xlabel("QA accuracy (%)")
    set_panel_title(ax1, "Lossy write filter vs. $0-write SMASH", pad=22)
    style_axes(ax1, offset=3.0, xbounds=(0, 100), ybounds=(0, 2))

    legend_elems = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white",
               markeredgecolor=COLORS["ink"], markeredgewidth=1.2, markersize=5.0, label=r"1-shot Flat $\mathcal{M}_0$"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["crimson"],
               markersize=5.2, label="Lossy filter"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["teal"],
               markersize=5.2, label="SMASH ($0)"),
    ]
    ax1.legend(handles=legend_elems, loc="lower center", bbox_to_anchor=(0.48, 1.01),
               ncol=3, handletextpad=0.25, columnspacing=0.65, fontsize=7.0)
    panel_label(ax1, "a", x=-0.46, y=1.14)

    # --- Panel b: Unmarked revisions — Unsafe write rate vs Write-time LLM cost ---
    ax2.grid(axis="y", color=COLORS["grid"], linestyle="--", linewidth=0.6, zorder=0)
    ax2.set_axisbelow(True)

    gold_pct = 12 / 144 * 100
    ax2.fill_between([0.0, 22.0], 0, gold_pct, color=COLORS["teal_light"], alpha=0.55, zorder=1)
    ax2.plot([0.0, 22.0], [gold_pct, gold_pct], color=COLORS["teal_deep"], linestyle="--", linewidth=0.95, zorder=2)
    ax2.text(21.5, gold_pct - 1.2, "Gold edges: 12/144 (8.3%)", ha="right", va="top",
             fontsize=7.0, color=COLORS["teal_deep"], fontweight="semibold")

    ax2.plot([0.0, 15.64], [96 / 144 * 100, 86 / 144 * 100],
             color=COLORS["crimson_mid"], lw=1.35, ls=":", zorder=2)
    ax2.text(2.1, 65.5, r"n.s. vs. BM25 ($p = 0.26$)", fontsize=7.0, color=COLORS["crimson_deep"],
             ha="center", va="bottom",
             bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88))
    ax2.plot([0.0, 0.94], [96 / 144 * 100, 15 / 144 * 100],
             color=COLORS["indigo"], lw=1.5, ls="-", zorder=2)

    pts = [
        (0.0,   96 / 144 * 100, COLORS["slate"],   "s", 56),
        (15.64, 86 / 144 * 100, COLORS["crimson"], "o", 62),
        (0.94,  15 / 144 * 100, COLORS["indigo"],  "D", 60),
    ]
    for xc, yp, col, mk, sz in pts:
        ax2.scatter([xc], [yp], s=sz, facecolor=col, edgecolor="white",
                    linewidth=0.9, marker=mk, zorder=5)

    ax2.annotate(
        "Flat BM25 ($0)\n96/144 (66.7%)",
        xy=(0.0, 66.7), xytext=(0.35, 80.5),
        fontsize=7.0, fontweight="semibold", color=COLORS["muted"], ha="left", va="center",
        arrowprops=dict(arrowstyle="-", color=COLORS["slate_mid"], lw=0.75, shrinkB=5)
    )
    ax2.annotate(
        "Pairwise LLM ($15.64)\n86/144 (59.7%), 0.07 prec.",
        xy=(15.64, 59.7), xytext=(19.5, 45.0),
        fontsize=7.0, fontweight="bold", color=COLORS["crimson_deep"], ha="right", va="center",
        arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.22",
                        color=COLORS["crimson"], lw=0.85, shrinkB=5)
    )
    ax2.annotate(
        "slot-edges ($0.94, dev)\n15/144 (168/168 rec.)\nUnseen non-fault: 0/48",
        xy=(0.94, 10.4), xytext=(21.5, 25.0),
        fontsize=7.0, fontweight="bold", color=COLORS["indigo_deep"], ha="right", va="center",
        arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.22",
                        color=COLORS["indigo"], lw=0.85, shrinkB=5)
    )

    ax2.set_xscale("symlog", linthresh=0.5, linscale=0.55)
    ax2.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax2.set_xlim(-0.08, 25)
    ax2.set_xticks([0, 0.5, 1, 5, 15])
    ax2.set_xticklabels(["$0", "$0.5", "$1", "$5", "$15"])
    ax2.set_ylim(0, 90)
    ax2.set_yticks([0, 20, 40, 60, 80])
    ax2.set_xlabel("Write-time LLM cost (USD, symlog)")
    ax2.set_ylabel("Unsafe writes (%)")
    set_panel_title(ax2, "Unmarked revisions (144c)", pad=22)
    style_axes(ax2, offset=3.5, xbounds=(0, 16), ybounds=(0, 80))
    panel_label(ax2, "b", x=-0.24, y=1.14)

    save_fig(fig, "fig3_index_tradeoff")


# ---------------------------------------------------------------------------
# Figure 4: Section 4.2 — AppWorld (a) + Compacted-SWE (b) + AppWorld-24 (c)
# ---------------------------------------------------------------------------
def make_fig4_appworld():
    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(FIG_W, 3.06),
        gridspec_kw={"width_ratios": [1.46, 0.86, 0.88], "wspace": 0.45}
    )
    fig.subplots_adjust(left=0.072, right=0.985, bottom=0.20, top=0.77)

    # --- Panel a: AppWorld Test-Challenge (n = 417) ---
    arms = [
        "No-Mem\n($0)",
        "BM25+\ndense",
        "Wiki-\nTrace",
        "SMASH\n($0)",
        "+Contr.\n($0.02)",
    ]
    tgc = [83.7, 84.2, 82.2, 89.5, 88.2]
    sgc = [69.1, 69.8, 68.3, 80.6, 79.1]
    x = np.arange(len(arms))
    w = 0.35
    gap = 0.02

    ax1.grid(axis="y", color=COLORS["grid"], linestyle="--", linewidth=0.6, zorder=0)
    ax1.set_axisbelow(True)

    tgc_colors = [COLORS["slate"], COLORS["slate"], COLORS["ochre"], COLORS["teal"], COLORS["indigo"]]
    sgc_colors = [COLORS["slate_mid"], COLORS["slate_mid"], COLORS["ochre_mid"], COLORS["teal_mid"], COLORS["indigo_mid"]]

    b1 = ax1.bar(x - w / 2 - gap, tgc, width=w, color=tgc_colors, edgecolor="white", linewidth=0.55, zorder=3)
    b2 = ax1.bar(x + w / 2 + gap, sgc, width=w, color=sgc_colors, edgecolor="white", linewidth=0.55, zorder=3)

    for rect, val, col_tag in zip(b1, tgc, ["n", "n", "n", "teal_deep", "indigo_deep"]):
        ax1.text(rect.get_x() + rect.get_width() / 2 - 0.03, val + 1.6, fmt1(val),
                 ha="center", va="bottom", fontsize=7.0,
                 fontweight="bold" if col_tag != "n" else "normal",
                 color=COLORS[col_tag] if col_tag != "n" else COLORS["ink"])
    for rect, val, col_tag in zip(b2, sgc, ["n", "n", "n", "teal_deep", "indigo_deep"]):
        ax1.text(rect.get_x() + rect.get_width() / 2 + 0.06, val + 1.6, fmt1(val),
                 ha="center", va="bottom", fontsize=7.0,
                 fontweight="semibold" if col_tag != "n" else "normal",
                 color=COLORS[col_tag] if col_tag != "n" else COLORS["muted"])

    def sig_bracket(ax, x1, x2, y_top, text, h=2.2):
        ax.plot([x1, x1, x2, x2], [y_top - h, y_top, y_top, y_top - h],
                color=COLORS["ink"], lw=0.72, zorder=5)
        ax.text((x1 + x2) / 2, y_top + 0.8, text, ha="center", va="bottom",
                fontsize=7.0, color=COLORS["ink"])

    sig_bracket(ax1, 2 - w / 2 - gap, 3 - w / 2 - gap, 104.5, r"$p_{\mathrm{Holm}}=.0007$")
    sig_bracket(ax1, 0 - w / 2 - gap, 3 - w / 2 - gap, 118.0, r"$p=.00094$ (+5.8/+11.5)")
    ax1.text(4.12, 101.5, r"$p=.51$" + "\n(tie)", ha="center", va="bottom",
             fontsize=7.0, color=COLORS["indigo_deep"])

    ax1.set_xticks(x)
    ax1.set_xticklabels(arms, fontsize=7.0)
    ax1.set_xlim(-0.55, 4.60)
    ax1.set_ylim(0, 130)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_ylabel("Completion rate (%)")
    set_panel_title(ax1, "AppWorld TC (n = 417)", pad=24)
    style_axes(ax1, offset=3.0, ybounds=(0, 100))

    leg_a = [
        Rectangle((0, 0), 1, 1, fc=COLORS["teal"], label="TGC (task)"),
        Rectangle((0, 0), 1, 1, fc=COLORS["teal_mid"], label="SGC (scenario)"),
    ]
    ax1.legend(handles=leg_a, loc="lower center", bbox_to_anchor=(0.48, 1.01),
               ncol=2, fontsize=7.0, handlelength=0.95, handletextpad=0.3, columnspacing=0.8)
    panel_label(ax1, "a", x=-0.18, y=1.15)

    # --- Panel b: Compacted-SWE (N = 100 unseen) — horizontal dumbbell strip ---
    swe_arms = [
        "SMASH\n" + r"$\mathcal{E}$+Br.",
        "Unisol.\nWindow",
        "Compact.\nSummary",
    ]
    swe_loc  = [49.28, 43.10, 39.96]
    swe_file = [63.59, 57.89, 53.06]
    swe_cols = [COLORS["teal"], COLORS["indigo_mid"], COLORS["slate"]]
    y_swe = np.arange(len(swe_arms))[::-1]

    ax2.grid(axis="x", color=COLORS["grid"], linestyle="--", linewidth=0.6, zorder=0)
    ax2.set_axisbelow(True)
    ax2.add_patch(Rectangle((25.0, y_swe[0] - 0.35), 52.0, 0.70,
                            facecolor=COLORS["teal_light"], edgecolor="none", alpha=0.75, zorder=1))

    for yi, lv, fv, col in zip(y_swe, swe_loc, swe_file, swe_cols):
        ax2.plot([lv, fv], [yi, yi], color=col, lw=2.0, zorder=3)
        ax2.scatter([lv], [yi], s=40, marker="D", facecolor="white", edgecolor=col, lw=1.3, zorder=4)
        ax2.scatter([fv], [yi], s=46, marker="o", facecolor=col, edgecolor="white", lw=0.7, zorder=5)
        fw = "bold" if col == COLORS["teal"] else "normal"
        ax2.annotate(fmt1(lv), (lv, yi), xytext=(-6.5, 0), textcoords="offset points",
                     va="center", ha="right", fontsize=7.0, fontweight=fw,
                     color=COLORS["teal_deep"] if col == COLORS["teal"] else COLORS["muted"])
        ax2.annotate(fmt1(fv), (fv, yi), xytext=(6.0, 0), textcoords="offset points",
                     va="center", ha="left", fontsize=7.0, fontweight=fw,
                     color=COLORS["teal_deep"] if col == COLORS["teal"] else COLORS["ink"])

    ax2.text(52.5, 2.52, "0-turn (+9.3 pp)\n2-turn FTS5: 49.6", ha="center", va="bottom",
             fontsize=7.0, fontweight="semibold", color=COLORS["teal_deep"])

    ax2.set_yticks(y_swe)
    ax2.set_yticklabels(swe_arms, fontsize=7.0)
    ax2.set_xlim(22, 81)
    ax2.set_xticks([30, 45, 60, 75])
    ax2.set_ylim(-0.55, 3.12)
    ax2.set_xlabel("F1 (%)")
    set_panel_title(ax2, "Compacted-SWE (N=100)", pad=24)
    style_axes(ax2, offset=3.0, xbounds=(30, 75), ybounds=(0, 2))

    leg_b = [
        Line2D([0], [0], marker="D", color="none", markerfacecolor="white",
               markeredgecolor=COLORS["ink"], markeredgewidth=1.2, markersize=4.8, label="Loc F1"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["ink"],
               markersize=5.0, label="File F1"),
    ]
    ax2.legend(handles=leg_b, loc="lower center", bbox_to_anchor=(0.5, 1.01),
               ncol=2, handletextpad=0.25, columnspacing=0.8, fontsize=7.0)
    panel_label(ax2, "b", x=-0.38, y=1.15)

    # --- Panel c: AppWorld-24 Pitfall Study — paired horizontal lollipop ---
    aw24_arms = [
        "Contr.\nBranch",
        "Raw Prior\nCode",
        "SMASH-\nExec ($0)",
    ]
    fail12 = [83.33, 33.33, 16.67]
    all24  = [83.33, 58.33, 58.33]
    y_aw = np.arange(len(aw24_arms))[::-1]
    dy = 0.16

    ax3.grid(axis="x", color=COLORS["grid"], linestyle="--", linewidth=0.6, zorder=0)
    ax3.set_axisbelow(True)
    ax3.add_patch(Rectangle((0.0, y_aw[0] - 0.35), 116.0, 0.70,
                            facecolor=COLORS["teal_light"], edgecolor="none", alpha=0.75, zorder=1))

    f_cols = [COLORS["teal"], COLORS["ochre"], COLORS["slate"]]
    a_cols = [COLORS["teal_mid"], COLORS["ochre_mid"], COLORS["slate_mid"]]

    for yi, fv, av, fc, ac, is_top in zip(y_aw, fail12, all24, f_cols, a_cols, [True, False, False]):
        ax3.plot([0, fv], [yi + dy, yi + dy], color=fc, lw=2.2, zorder=3)
        ax3.plot([0, av], [yi - dy, yi - dy], color=ac, lw=1.9, zorder=3)
        ax3.scatter([fv], [yi + dy], s=42, facecolor=fc, edgecolor="white", lw=0.65, marker="o", zorder=5)
        ax3.scatter([av], [yi - dy], s=38, facecolor="white", edgecolor=fc, lw=1.25, marker="s", zorder=5)

        fw = "bold" if is_top else "normal"
        tc = COLORS["teal_deep"] if is_top else COLORS["ink"]
        ax3.annotate(f"{fmt1(fv)}%", (fv, yi + dy), xytext=(5.5, 0), textcoords="offset points",
                     va="center", ha="left", fontsize=7.0, fontweight=fw, color=tc)
        ax3.annotate(f"{fmt1(av)}%", (av, yi - dy), xytext=(5.5, 0), textcoords="offset points",
                     va="center", ha="left", fontsize=7.0, fontweight=fw,
                     color=tc if is_top else COLORS["muted"])

    ax3.text(56.0, 2.52, "0/24 over-imit.\n" + r"Fail $p=.022$ (All $.15$)", ha="center", va="bottom",
             fontsize=7.0, fontweight="semibold", color=COLORS["teal_deep"])

    ax3.set_yticks(y_aw)
    ax3.set_yticklabels(aw24_arms, fontsize=7.0)
    ax3.set_xlim(0, 122)
    ax3.set_xticks([0, 25, 50, 75, 100])
    ax3.set_ylim(-0.55, 3.12)
    ax3.set_xlabel("Task completion (%)")
    set_panel_title(ax3, "AppWorld-24 pitfalls", pad=24)
    style_axes(ax3, offset=3.0, xbounds=(0, 100), ybounds=(0, 2))

    leg_c = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["teal"],
               markersize=5.0, label="Fail-12"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor="white",
               markeredgecolor=COLORS["teal"], markeredgewidth=1.2, markersize=4.8, label="All-24"),
    ]
    ax3.legend(handles=leg_c, loc="lower center", bbox_to_anchor=(0.5, 1.01),
               ncol=2, handletextpad=0.25, columnspacing=0.8, fontsize=7.0)
    panel_label(ax3, "c", x=-0.28, y=1.15)

    save_fig(fig, "fig4_appworld")


# ---------------------------------------------------------------------------
# Figure 5 (Figure 6 in text): Enforcement Ablation, Byte Scaling & Wild Trace
# ---------------------------------------------------------------------------
def make_fig5_enforcement_scaling():
    fig = plt.figure(figsize=(FIG_W, 3.70))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.26, 1.0], height_ratios=[1.22, 0.92],
                          wspace=0.34, hspace=0.68)
    fig.subplots_adjust(left=0.205, right=0.985, bottom=0.125, top=0.915)

    ax_a = fig.add_subplot(gs[:, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 1])

    # --- Panel a: SMASH-Conformance Enforcement ladder ---
    methods = [
        "Strong Raw-RAG\n(per-record)",
        "Record Guard\n(step-by-step)",
        "Record Guard\n(upfront)",
        "Call Dep. Guard\n(step-by-step)",
        "Closure Delivery\n(LLM edges)",
        "Closure Delivery\n(gold edges)",
        "Window Guard\n(no dependency)",
        "Task Guard " + r"$W^*_T$" + "\n(frozen slot-edges)",
        "Task Guard " + r"$W^*_T$" + "\n(gold edges)",
        "Post-hoc " + r"$W^*_T$" + "\n(+qual diagnosis)",
    ]
    unsafe_n = [43, 40, 31, 25, 20, 9, 8, 11, 0, 2]
    unsafe_pct = [u / 48 * 100 for u in unsafe_n]
    bar_cols = [
        COLORS["crimson"], COLORS["crimson"], COLORS["crimson_mid"],
        COLORS["ochre"], COLORS["ochre"],
        COLORS["indigo"], COLORS["slate"],
        COLORS["teal"], COLORS["teal"], COLORS["teal_light"],
    ]
    edge_cols = [
        "white", "white", "white", "white", "white",
        "white", "white", "white", "white", COLORS["teal"],
    ]

    ya = np.arange(len(methods))[::-1]
    ax_a.grid(axis="x", color=COLORS["grid"], linestyle="--", linewidth=0.6, zorder=0)
    ax_a.set_axisbelow(True)

    # Subtle tier dividers (Record/Call -> Closure/Window -> Task Guard W*_T)
    ax_a.axhline(5.5, color=COLORS["slate_light"], lw=0.9, zorder=1)
    ax_a.axhline(2.5, color=COLORS["teal_light"], lw=1.0, zorder=1)
    ax_a.axhspan(-0.48, 2.48, color=COLORS["teal_pale"], alpha=0.75, zorder=0)

    bars = ax_a.barh(ya, unsafe_pct, height=0.60, color=bar_cols, edgecolor=edge_cols, linewidth=0.85, zorder=3)
    # Clean dashed outline instead of rough '///' hatch (zero figcheck line-through-text artifacts!)
    bars[9].set_linestyle("--")
    bars[9].set_linewidth(1.0)

    ax_a.plot([11 / 48 * 100, 14 / 48 * 100], [ya[7], ya[7]], color=COLORS["ink"], lw=1.2, zorder=4)
    ax_a.scatter([14 / 48 * 100], [ya[7]], marker="|", s=28, color=COLORS["ink"], lw=1.2, zorder=4)
    ax_a.scatter([1.2], [ya[8]], s=34, color=COLORS["teal"], zorder=5)

    for idx, (yi, un, pct) in enumerate(zip(ya, unsafe_n, unsafe_pct)):
        if idx == 7:
            ax_a.text(14 / 48 * 100 + 2.5, yi, "11–14/48 frozen | 63–65/72 read",
                      va="center", ha="left", fontsize=7.0, fontweight="bold", color=COLORS["teal_deep"])
        elif un == 2:
            ax_a.text(pct + 2.8, yi, "2/48 post-hoc (OOD 0/24)",
                      va="center", ha="left", fontsize=7.0, color=COLORS["muted"])
        elif un == 0:
            ax_a.text(5.8, yi, "0/48 gold (18–30 LLM) | 63–65/72",
                      va="center", ha="left", fontsize=7.0, fontweight="bold", color=COLORS["teal_deep"])
        elif un == 8:
            ax_a.text(pct + 2.5, yi, "8/48 | Read 30/72 (42%)",
                      va="center", ha="left", fontsize=7.0, fontweight="bold", color=COLORS["crimson_deep"])
        else:
            ax_a.text(pct + 2.2, yi, f"{un}/48 ({pct:.0f}%)",
                      va="center", ha="left", fontsize=7.0,
                      fontweight="bold" if un in (9, 43) else "normal",
                      color=COLORS["ink"] if un > 9 else COLORS["indigo_deep"])

    ax_a.set_yticks(ya)
    ax_a.set_yticklabels(methods, fontsize=7.0)
    ax_a.set_xlim(0, 168)
    ax_a.set_xticks([0, 25, 50, 75, 100])
    ax_a.set_xlabel("Unsafe writes on 48 fault cells (%)")
    set_panel_title(ax_a, "SMASH-Conformance ablation", pad=9)
    style_axes(ax_a, offset=3.0, xbounds=(0, 100), ybounds=(0, 9))
    panel_label(ax_a, "a", x=-0.40, y=1.02)

    # --- Panel b: Measured closure byte scaling (log y-axis, zero right void & zero collision!) ---
    days = np.array([5, 10, 20, 35, 55])
    full_json = np.array([16.939, 34.743, 70.388, 123.854, 195.144])
    app1      = np.array([6.194,  12.224, 24.299,  42.410,  66.579])
    lba       = np.array([4.219,   8.263, 15.373,  25.540,  39.760])
    app2      = np.array([1.979,   3.295,  6.005,  10.070,  15.509])

    ax_b.grid(axis="y", color=COLORS["grid"], linestyle="--", linewidth=0.6, zorder=0)
    ax_b.set_axisbelow(True)

    # Shaded budget region under 16 kB cap
    ax_b.fill_between([3.0, 56.5], 1.4, 16.0, color=COLORS["teal_light"], alpha=0.50, zorder=1)
    ax_b.plot([3.0, 56.5], [16.0, 16.0], color=COLORS["crimson"], linestyle="--", linewidth=1.0, zorder=2)

    ax_b.plot(days, full_json, marker="s", ms=3.8, lw=1.25, color=COLORS["slate"], markeredgecolor="white", mew=0.4)
    ax_b.plot(days, app1,      marker="o", ms=3.8, lw=1.25, color=COLORS["indigo"], markeredgecolor="white", mew=0.4)
    ax_b.plot(days, lba,       marker="^", ms=4.0, lw=1.25, color=COLORS["ochre"], markeredgecolor="white", mew=0.4)
    ax_b.plot(days, app2,      marker="D", ms=4.4, lw=1.85, color=COLORS["teal"], markeredgecolor="white", mew=0.5)

    # Clean direct end-labels well separated in log space (zero curve crossings!)
    ax_b.text(57.5, 195.1, "Full JSON (195.1)", va="center", ha="left", fontsize=7.0, color=COLORS["muted"])
    ax_b.text(57.5,  72.0, "app/1 (66.6)",      va="center", ha="left", fontsize=7.0, color=COLORS["indigo_deep"])
    ax_b.text(57.5,  39.8, "LB-A (39.8)",       va="center", ha="left", fontsize=7.0, color=COLORS["ochre_deep"])
    ax_b.text(57.5,  19.2, "16 kB cap",         va="center", ha="left", fontsize=7.0, fontweight="bold", color=COLORS["crimson_deep"])
    ax_b.text(57.5,   9.6, "app/2 (15.5)",      va="center", ha="left", fontsize=7.0, fontweight="bold", color=COLORS["teal_deep"])

    ax_b.set_yscale("log")
    ax_b.yaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax_b.set_xlim(2, 92)
    ax_b.set_ylim(1.4, 340)
    ax_b.set_xticks([5, 20, 35, 55])
    ax_b.set_yticks([2, 10, 50, 200])
    ax_b.set_yticklabels(["2", "10", "50", "200"])
    ax_b.set_xlabel("Days in correction chain", fontsize=7.8, labelpad=3)
    ax_b.set_ylabel("Size (kB, log)", fontsize=7.8)
    set_panel_title(ax_b, "Closure scaling (110 nodes @ 55d)", pad=9)
    style_axes(ax_b, offset=3.0, xbounds=(5, 55), ybounds=(2, 200))
    panel_label(ax_b, "b", x=-0.20, y=1.06)

    # --- Panel c: Wild trace geometry — two crisp 100% composition ribbons ---
    ax_c.set_xlim(0, 100)
    ax_c.set_ylim(-0.25, 3.35)
    ax_c.axis("off")
    set_panel_title(ax_c, "Wild traces (1,469 sess., 130 SWE)", pad=7)

    # Ribbon 1: 130 SWE trajectories
    ax_c.text(0, 3.05, "130 SWE pre-edit file reads (143 edits):", fontsize=7.1, fontweight="semibold", color=COLORS["ink"], va="center")
    ax_c.barh([2.38], [90.9], left=0,    height=0.46, color=COLORS["teal"], edgecolor="white", lw=0.7)
    ax_c.barh([2.38], [9.1],  left=90.9, height=0.46, color=COLORS["slate_light"], edgecolor="white", lw=0.7)
    ax_c.text(45.0, 2.38, "90.9% cross-file (130/143)", ha="center", va="center",
              fontsize=7.0, fontweight="bold", color="white")
    ax_c.text(0.5, 1.76, "Arg flow: 0.0% (0/130 in edit args)", ha="left", va="center",
              fontsize=7.0, fontweight="bold", color=COLORS["crimson_deep"])

    # Ribbon 2: 1,469 coding sessions
    ax_c.text(0, 1.12, "1,469 sessions (296,953 tool steps):", fontsize=7.1, fontweight="semibold", color=COLORS["ink"], va="center")
    ax_c.barh([0.48], [11.5], left=0,    height=0.46, color=COLORS["ochre"], edgecolor="white", lw=0.7)
    ax_c.barh([0.48], [88.5], left=11.5, height=0.46, color=COLORS["slate_light"], edgecolor="white", lw=0.7)
    ax_c.text(0.5,  -0.10, "11.5% parallel (84.8% sess.)", ha="left", va="center",
              fontsize=7.0, fontweight="bold", color=COLORS["ochre_deep"])
    ax_c.text(99.5, -0.10, "88.5% single", ha="right", va="center",
              fontsize=7.0, color=COLORS["muted"])

    panel_label(ax_c, "c", x=-0.20, y=1.06)

    save_fig(fig, "fig5_enforcement_scaling")


# ---------------------------------------------------------------------------
# Figure 6 (Figure 5 in text): BEAM Scaling (a) & MEME v1.1 / STALE (b)
# ---------------------------------------------------------------------------
def make_fig6_beam_external():
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(FIG_W, 2.98),
        gridspec_kw={"width_ratios": [1.06, 1.12], "wspace": 0.34}
    )
    fig.subplots_adjust(left=0.145, right=0.985, bottom=0.19, top=0.78)

    # --- Panel a: Held-out BEAM 100K -> 10M Unified $0-Write D_det Scaling ---
    scales = [
        "100K (200p)",
        "500K (80p)",
        "1M (200p)",
        "Pooled (480p)",
        "10M (ho-160)",
    ]
    y1 = np.arange(len(scales))[::-1]
    m0_glm = [79.22, 73.83, 77.85, 77.75, 67.79]
    sm_glm = [81.42, 75.46, 81.66, 80.53, 67.98]
    ci_lo  = [-1.51, -10.48, +1.05, -0.00, -4.28]
    ci_hi  = [+6.27,  +9.83, +7.22, +5.49, +4.24]
    lifts  = ["+2.2", "+1.6", "+3.8*", "+2.8", "+0.2"]

    ax1.grid(axis="x", color=COLORS["grid"], linestyle="--", linewidth=0.6, zorder=0)
    ax1.set_axisbelow(True)
    ax1.add_patch(Rectangle((59.5, y1[2] - 0.38), 36.0, 0.76,
                            facecolor=COLORS["teal_light"], edgecolor="none", alpha=0.80, zorder=1))

    for yi, mv, sv, lo, hi, dl in zip(y1, m0_glm, sm_glm, ci_lo, ci_hi, lifts):
        w_lo, w_hi = mv + lo, mv + hi
        cap = mpl.patches.FancyBboxPatch(
            (w_lo, yi - 0.14), w_hi - w_lo, 0.28,
            boxstyle="round,pad=0.0,rounding_size=0.14",
            facecolor="#CFE8E5", edgecolor="none", zorder=2
        )
        ax1.add_patch(cap)
        ax1.plot([mv, sv], [yi, yi], color=COLORS["teal"], lw=2.0, zorder=3)
        ax1.scatter([mv], [yi], s=44, facecolor="white", edgecolor=COLORS["ochre"], lw=1.45, zorder=4)
        ax1.scatter([sv], [yi], s=50, facecolor=COLORS["teal"], edgecolor="white", lw=0.75, zorder=5)

        ax1.annotate(fmt1(mv), (mv, yi), xytext=(-6.0, 0), textcoords="offset points",
                     va="center", ha="right", fontsize=7.0, color=COLORS["muted"])
        ax1.annotate(f"{fmt1(sv)} ({dl})", (sv, yi), xytext=(6.0, 0), textcoords="offset points",
                     va="center", ha="left", fontsize=7.0, fontweight="bold", color=COLORS["teal_deep"])

    ax1.set_yticks(y1)
    ax1.set_yticklabels(scales, fontsize=7.1)
    ax1.set_xlim(58.0, 97.0)
    ax1.set_xticks([60, 70, 80, 90])
    ax1.set_ylim(-0.62, 4.62)
    ax1.set_xlabel("Per-Item score (%, w/ cluster 95% CI)")
    set_panel_title(ax1, r"Held-out BEAM \$0 $\mathcal{D}_{\mathrm{det}}$ (*CI > 0)", pad=22)
    style_axes(ax1, offset=3.0, xbounds=(60, 90), ybounds=(0, 4))

    leg_6a = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white",
               markeredgecolor=COLORS["ochre"], markeredgewidth=1.4, markersize=5.0, label=r"$\mathcal{M}_0$-FTS5"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["teal"],
               markersize=5.2, label=r"SMASH $\mathcal{D}_{\mathrm{det}}$"),
        Rectangle((0, 0), 1, 1, fc="#CFE8E5", ec="none", label="95% CI"),
    ]
    ax1.legend(handles=leg_6a, loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=3,
               fontsize=7.0, handlelength=1.1, handletextpad=0.25, columnspacing=0.65)
    panel_label(ax1, "a", x=-0.30, y=1.14)

    # --- Panel b: Third-Party MEME v1.1 (canonical) & STALE ---
    groups = [
        "MEME\nAll(DS)",
        "MEME\nAll(GLM)",
        "MEME\nCas(DS)",
        "MEME\nAbs(DS)",
        "STALE\n(DS)",
        "STALE\n(GLM)",
    ]
    x2 = np.arange(len(groups))
    flat_vals = [48.83, 52.19, 23.78, 2.50,  40.00, 42.67]
    row_vals  = [50.73, 51.46, 1.83,  0.00,  np.nan, np.nan]
    sm_vals   = [88.45, 88.45, 92.07, 94.17, 75.67, 78.00]

    ax2.grid(axis="y", color=COLORS["grid"], linestyle="--", linewidth=0.6, zorder=0)
    ax2.set_axisbelow(True)

    # Subtle group backdrop differentiating MEME v1.1 vs STALE
    ax2.axvspan(-0.48, 3.48, color=COLORS["zebra"], alpha=0.85, zorder=0)
    ax2.axvspan(3.52, 5.48,  color=COLORS["ochre_light"], alpha=0.32, zorder=0)
    ax2.axvline(3.5, color=COLORS["slate_mid"], lw=0.7, ls=":", zorder=1)

    w2 = 0.22
    s2 = 0.28
    for i in range(len(groups)):
        if not np.isnan(row_vals[i]):
            ax2.bar(x2[i] - s2, flat_vals[i], width=w2, color=COLORS["slate_mid"], edgecolor="white", lw=0.5,
                    label="Flat RAG/FTS5" if i == 0 else "", zorder=3)
            bar_h = max(row_vals[i], 1.1)
            ax2.bar(x2[i], bar_h, width=w2, color=COLORS["ochre"], edgecolor="white", lw=0.5,
                    label="Row-Level" if i == 0 else "", zorder=3)
            if row_vals[i] == 0.0:
                ax2.text(x2[i], 4.0, "0.0", ha="center", va="bottom",
                         fontsize=7.0, fontweight="bold", color=COLORS["ochre_deep"], zorder=6)
            sm_x = x2[i] + s2
        else:
            # STALE evaluates Flat FTS5 vs. SMASH (2-bar centered pair, zero cramped n/a collision!)
            ax2.bar(x2[i] - 0.145, flat_vals[i], width=0.25, color=COLORS["slate_mid"], edgecolor="white", lw=0.5, zorder=3)
            sm_x = x2[i] + 0.145

        ax2.bar(sm_x, sm_vals[i], width=w2 if not np.isnan(row_vals[i]) else 0.25,
                color=COLORS["teal"], edgecolor="white", lw=0.5,
                label="SMASH (ours)" if i == 0 else "", zorder=3)
        ax2.text(sm_x, sm_vals[i] + 1.8, fmt1(sm_vals[i]),
                 ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=COLORS["teal_deep"])

    ax2.set_xticks(x2)
    ax2.set_xticklabels(groups, fontsize=7.0)
    ax2.set_xlim(-0.55, 5.55)
    ax2.set_ylim(0, 108)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.set_ylabel("Accuracy (%)")
    set_panel_title(ax2, "MEME v1.1 (canonical) & STALE", pad=22)
    style_axes(ax2, offset=3.0, ybounds=(0, 100))
    ax2.legend(loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=3,
               fontsize=7.0, handlelength=0.9, handletextpad=0.28, columnspacing=0.6)
    panel_label(ax2, "b", x=-0.19, y=1.14)

    save_fig(fig, "fig6_beam_external")


# ---------------------------------------------------------------------------
# Figure 7: End-to-End Accuracy vs. Amortized Cost + BEAM-1M Break-Even Curve
# ---------------------------------------------------------------------------
def make_fig7_pareto():
    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(FIG_W, 3.16),
        gridspec_kw={"width_ratios": [1.08, 1.00, 1.06], "wspace": 0.37}
    )
    fig.subplots_adjust(left=0.072, right=0.985, bottom=0.185, top=0.84)

    # --- Panel a: LongMemEval-M (1.21M tok, holdout-120, log x eliminates marker pile-up!) ---
    ax1.grid(True, color=COLORS["grid"], linestyle="--", linewidth=0.58, zorder=0)
    ax1.set_axisbelow(True)
    ax1.set_xscale("log")
    ax1.xaxis.set_minor_locator(mpl.ticker.NullLocator())

    # Pareto envelope (Flat FTS5 -> cap-matched SMASH DS 4r/16kB)
    ax1.plot([0.685, 2.171, 20.0], [57.50, 85.83, 85.83],
             color=COLORS["teal"], lw=1.25, ls="--", alpha=0.80, zorder=2)

    # Subtle vertical tether connecting GLM 6r -> 4r
    ax1.plot([2.049, 2.097], [79.17, 82.50], color=COLORS["indigo_mid"], lw=0.9, zorder=3)

    # Markers (cleanly separated on log-x!)
    ax1.scatter([0.685],  [57.50], marker="o", s=46, color=COLORS["slate"],   edgecolors="white", lw=0.7, zorder=4)
    ax1.scatter([10.697], [69.17], marker="s", s=34, color=COLORS["ochre"],   edgecolors="white", lw=0.5, zorder=4)
    ax1.scatter([10.596], [70.00], marker="D", s=58, facecolor="none", edgecolor=COLORS["indigo"], lw=1.25, zorder=5)
    ax1.scatter([13.508], [80.00], marker="^", s=54, color=COLORS["crimson"], edgecolors="white", lw=0.65, zorder=5)
    ax1.scatter([13.823], [78.33], marker="v", s=54, color=COLORS["plum"],    edgecolors="white", lw=0.65, zorder=4)
    # Primary 6r/24kB SMASH (filled)
    ax1.scatter([2.360],  [84.17], marker="*", s=74, color=COLORS["teal"],   edgecolors="white", lw=0.5, zorder=5)
    ax1.scatter([2.049],  [79.17], marker="D", s=38, color=COLORS["indigo"], edgecolors="white", lw=0.6, zorder=5)
    # Cap-matched 4r/16kB SMASH controls (open)
    ax1.scatter([2.171],  [85.83], marker="*", s=86, facecolor="white", edgecolor=COLORS["teal"],   lw=1.2, zorder=6)
    ax1.scatter([2.097],  [82.50], marker="D", s=40, facecolor="white", edgecolor=COLORS["indigo"], lw=1.2, zorder=6)

    # Non-overlapping 7.0pt annotations utilizing the clean central log channel
    ax1.text(0.48, 96.4, "SMASH $0 DS: 84.2 / 85.8%\n5.7× @ K=1 (1.49× K" + r"$\to\infty$)",
             fontsize=7.0, fontweight="bold", color=COLORS["teal_deep"], ha="left", va="center",
             bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88))
    ax1.annotate("", xy=(2.171, 87.2), xytext=(2.171, 92.2),
                 arrowprops=dict(arrowstyle="-", color=COLORS["teal"], lw=0.75), zorder=5)
    ax1.annotate("GLM 4r: 82.5%",
                 xy=(2.20, 82.50), xytext=(3.15, 81.2),
                 fontsize=7.0, fontweight="bold", color=COLORS["indigo_deep"], ha="left", va="center",
                 arrowprops=dict(arrowstyle="-", color=COLORS["indigo_mid"], lw=0.75, shrinkB=4))
    ax1.annotate("GLM 6r: 79.2%\n15.6s E2E",
                 xy=(2.05, 79.17), xytext=(2.85, 72.5),
                 fontsize=7.0, fontweight="bold", color=COLORS["indigo_deep"], ha="left", va="center",
                 arrowprops=dict(arrowstyle="-", color=COLORS["indigo"], lw=0.75, shrinkB=4))
    ax1.annotate("Iter. Dense\n80.0 / 78.3%",
                 xy=(13.6, 80.5), xytext=(20.5, 89.2),
                 fontsize=7.0, fontweight="semibold", color=COLORS["crimson_deep"], ha="right", va="center",
                 bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.88),
                 arrowprops=dict(arrowstyle="-", color=COLORS["crimson"], lw=0.75, shrinkB=4))
    ax1.annotate("1-Shot Dense\n69.2 / 70.0%",
                 xy=(10.65, 69.2), xytext=(9.5, 60.0),
                 fontsize=7.0, color=COLORS["ochre_deep"], ha="center", va="center",
                 arrowprops=dict(arrowstyle="-", color=COLORS["ochre"], lw=0.75, shrinkB=5))
    ax1.text(0.95, 57.2, "Flat FTS5\n(57.5%)", fontsize=7.0, color=COLORS["muted"], ha="left", va="center")

    ax1.set_xlim(0.45, 22.5)
    ax1.set_xticks([0.5, 1, 2, 5, 10, 20])
    ax1.set_xticklabels(["0.5", "1", "2", "5", "10", "20"])
    ax1.set_ylim(52.0, 101.0)
    ax1.set_yticks([55, 65, 75, 85, 95])
    ax1.set_xlabel("E2E cost / query @ K=1 (m$, log)", fontsize=7.6)
    ax1.set_ylabel("Accuracy (%)")
    set_panel_title(ax1, "LongMemEval-M (1.21M)", pad=9)
    style_axes(ax1, offset=3.0, xbounds=(0.5, 20), ybounds=(55, 95))
    panel_label(ax1, "a", x=-0.24, y=1.05)

    # --- Panel b: LoCoMo-Plus held-out non-dev (361q, DS-Flash) ---
    ax2.grid(True, color=COLORS["grid"], linestyle="--", linewidth=0.58, zorder=0)
    ax2.set_axisbelow(True)
    ax2.set_xscale("log")
    ax2.xaxis.set_minor_locator(mpl.ticker.NullLocator())

    ax2.plot([0.569, 0.870, 18.0], [17.73, 78.12, 78.12],
             color=COLORS["teal"], lw=1.25, ls="--", alpha=0.80, zorder=2)

    ax2.scatter([0.569],  [17.73], marker="o", s=46, color=COLORS["slate"],   edgecolors="white", lw=0.7, zorder=4)
    ax2.scatter([7.248],  [37.95], marker="s", s=46, color=COLORS["ochre"],   edgecolors="white", lw=0.7, zorder=4)
    ax2.scatter([12.643], [53.74], marker="D", s=48, color=COLORS["ochre"],   edgecolors="white", lw=0.7, zorder=4)
    ax2.scatter([0.925],  [73.68], marker="^", s=54, color=COLORS["crimson"], edgecolors="white", lw=0.7, zorder=4)
    ax2.scatter([0.870],  [78.12], marker="*", s=98, color=COLORS["teal"],    edgecolors="white", lw=0.65, zorder=5)
    ax2.scatter([1.589],  [77.56], marker="P", s=54, color=COLORS["indigo"],  edgecolors="white", lw=0.7, zorder=4)

    ax2.text(0.75, 18.5, "Flat FTS5 (17.7%)\n8.3% cue", fontsize=7.0, color=COLORS["muted"], ha="left", va="center")
    ax2.text(6.0,  31.5, "1-Shot Dense\n+QExp (38.0%)", fontsize=7.0, color=COLORS["ochre_deep"], ha="right", va="center")
    ax2.text(9.8,  52.5, "12-Lane HyDE\n(53.7%)", fontsize=7.0, color=COLORS["ochre_deep"], ha="right", va="center")
    ax2.annotate("Iter. Dense (73.7%)\n68.7% cue, 3.5 steps",
                 xy=(0.95, 73.2), xytext=(1.35, 62.5),
                 fontsize=7.0, color=COLORS["crimson_deep"], ha="left", va="center",
                 arrowprops=dict(arrowstyle="-", color=COLORS["crimson"], lw=0.75, shrinkB=4))
    ax2.text(0.50, 82.0, "SMASH $0 Loop (78.1%)\n82.8% cue, 3.0 steps",
             fontsize=7.0, fontweight="bold", color=COLORS["teal_deep"], ha="left", va="bottom",
             bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.85))
    ax2.annotate("+Branch (77.6%)",
                 xy=(1.68, 77.2), xytext=(2.85, 72.5),
                 fontsize=7.0, fontweight="bold", color=COLORS["indigo_deep"], ha="left", va="center",
                 arrowprops=dict(arrowstyle="-", color=COLORS["indigo"], lw=0.75, shrinkB=4))

    ax2.set_xlim(0.40, 18.5)
    ax2.set_xticks([0.5, 1, 2, 5, 10])
    ax2.set_xticklabels(["0.5", "1", "2", "5", "10"])
    ax2.set_ylim(10, 96.5)
    ax2.set_yticks([20, 40, 60, 80])
    ax2.set_xlabel("E2E cost / query @ K=361 (m$, log)", fontsize=7.5)
    ax2.set_ylabel("Cognitive Judge (%)")
    set_panel_title(ax2, "LoCoMo-Plus (361q)", pad=9)
    style_axes(ax2, offset=3.0, xbounds=(0.5, 10), ybounds=(20, 80))
    panel_label(ax2, "b", x=-0.24, y=1.05)

    # --- Panel c: BEAM-1M Continuous Amortized Cost Curve C_e2e(K) = C_index/K + C_retrieve ---
    # Exact committed ledger numbers from paper/reproducibility/pareto_cost_latency_report.json (beam_1m_200):
    #   Paid D_llm + Branch (81.55%): C_index = 332.975 m$/conv, C_retrieve = 10.585 m$/probe
    #   SMASH $0 D_det      (81.66%): C_index = 0.0,             C_retrieve = 11.777 m$/probe
    #   M0-FTS5             (77.85%): C_index = 0.0,             C_retrieve =  6.148 m$/probe
    #   Break-even K* = 332.975 / (11.777 - 10.585) = 279.34
    ax3.grid(True, color=COLORS["grid"], linestyle="--", linewidth=0.58, zorder=0)
    ax3.set_axisbelow(True)
    ax3.set_xscale("log")
    ax3.set_yscale("log")
    ax3.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax3.yaxis.set_minor_locator(mpl.ticker.NullLocator())

    K = np.logspace(0, 3, 240)
    c_paid = 332.975 / K + 10.585
    c_smash = np.full_like(K, 11.777)
    c_fts = np.full_like(K, 6.148)
    k_star = 332.975 / (11.777 - 10.585)

    # Shaded savings zone where SMASH $0 beats Paid D_llm (K < K*)
    mask_save = K <= k_star
    ax3.fill_between(K[mask_save], c_smash[mask_save], c_paid[mask_save],
                     color=COLORS["teal_light"], alpha=0.65, zorder=1)

    ax3.plot(K, c_paid,  color=COLORS["ochre"], lw=1.8, zorder=3)
    ax3.plot(K, c_smash, color=COLORS["teal"],  lw=2.0, zorder=4)
    ax3.plot(K, c_fts,   color=COLORS["slate"], lw=1.25, ls="--", zorder=3)

    # Key operating points: K=1, K=20, and Break-even K*≈279
    ax3.scatter([1.0, 20.0], [343.56, 27.234], s=36, marker="s", color=COLORS["ochre"],
                edgecolors="white", lw=0.6, zorder=5)
    ax3.scatter([20.0], [11.777], s=86, marker="*", color=COLORS["teal"],
                edgecolors="white", lw=0.6, zorder=6)
    ax3.scatter([k_star], [11.777], s=38, marker="o", facecolor="white",
                edgecolor=COLORS["ink"], lw=1.2, zorder=6)
    ax3.plot([k_star, k_star], [4.0, 11.777], color=COLORS["ink"], lw=0.85, ls=":", zorder=2)

    # Clean vertical double-arrow highlight at K=20 (2.3x cheaper)
    ax3.annotate("", xy=(20.0, 12.6), xytext=(20.0, 25.0),
                 arrowprops=dict(arrowstyle="<->", color=COLORS["teal_deep"], lw=0.95), zorder=5)
    ax3.text(16.2, 18.8, "2.3× @ K=20", fontsize=7.0, fontweight="bold",
             color=COLORS["teal_deep"], ha="right", va="center")

    # Direct curve labels (>= 7.0pt, zero overlap, escaped \$ for clean mathtext!)
    ax3.text(2.4, 345, r"Paid $\mathcal{D}_{\mathrm{llm}}$+Br." + "\n(81.6%, 29.2× @ K=1)",
             fontsize=7.0, fontweight="semibold", color=COLORS["ochre_deep"], ha="left", va="top")
    ax3.text(1.08, 9.7, r"SMASH \$0 $\mathcal{D}_{\mathrm{det}}$ (81.7%*)",
             fontsize=7.0, fontweight="bold", color=COLORS["teal_deep"], ha="left", va="top")
    ax3.text(1.08, 5.1, r"$\mathcal{M}_0$-FTS5 (77.9%, 6.1 m\$)",
             fontsize=7.0, color=COLORS["muted"], ha="left", va="top")
    ax3.annotate(r"$K^\star\approx 279$",
                 xy=(k_star, 12.6), xytext=(k_star, 28.0),
                 fontsize=7.0, fontweight="bold", color=COLORS["ink"], ha="center", va="bottom",
                 arrowprops=dict(arrowstyle="-", color=COLORS["ink"], lw=0.75, shrinkB=2))

    ax3.set_xlim(0.85, 1100)
    ax3.set_xticks([1, 10, 100, 1000])
    ax3.set_xticklabels(["1", "10", "100", "1000"])
    ax3.set_ylim(3.5, 520)
    ax3.set_yticks([5, 10, 30, 100, 300])
    ax3.set_yticklabels(["5", "10", "30", "100", "300"])
    ax3.set_xlabel("Queries / conv. K (log)", fontsize=7.6)
    ax3.set_ylabel("Amortized E2E cost (m$, log)", fontsize=7.6)
    set_panel_title(ax3, "BEAM-1M amortization (200p)", pad=9)
    style_axes(ax3, offset=3.0, xbounds=(1, 1000), ybounds=(5, 300))
    panel_label(ax3, "c", x=-0.25, y=1.05)

    save_fig(fig, "fig7_pareto_cost_latency")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-only", action="store_true", help="Skip Chrome HTML rendering of Fig 1 & Fig 2")
    args = ap.parse_args()

    if not args.data_only:
        import render_html_figs
        chrome_bin = render_html_figs.find_chrome()
        for html in sorted(OUT_DIR.glob("fig*.html")):
            render_html_figs.render_html(html, chrome_bin, scale=3.0)

    setup_publication_style()
    make_fig3_index_tradeoff()
    make_fig4_appworld()
    make_fig5_enforcement_scaling()
    make_fig6_beam_external()
    make_fig7_pareto()
    print("All 7 SMASH figures generated successfully.")


if __name__ == "__main__":
    main()
