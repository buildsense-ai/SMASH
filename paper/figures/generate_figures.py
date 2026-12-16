#!/usr/bin/env python3
"""
Generate publication-grade vector figures for SMASH (paper/smash.tex & paper/smash_zh.tex).

Design invariants:
  - Fixed 6.75-inch canvas width matching LaTeX \\textwidth (saved WITHOUT bbox_inches='tight'),
    guaranteeing 1.00x uniform scaling across all 7 figures and 6.4--10.0 pt true on-page font sizes.
  - All bar charts start strictly at 0; truncated comparison axes use Cleveland dumbbell dot plots.
  - All numbers match committed JSON artifacts and paper/smash.tex & paper/smash_zh.tex verbatim.

Outputs (in paper/figures/):
  - fig1_overview.pdf / .png
  - fig2_architecture.pdf / .png
  - fig3_index_tradeoff.pdf / .png
  - fig4_appworld.pdf / .png
  - fig5_enforcement_scaling.pdf / .png
  - fig6_beam_external.pdf / .png
  - fig7_pareto_cost_latency.pdf / .png
"""

from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.lines import Line2D

OUT_DIR = Path(__file__).resolve().parent
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Nature / NPG Visual Design System
# ---------------------------------------------------------------------------
COLORS = {
    "teal": "#008075",        # Primary SMASH / $0-write / optimal
    "teal_light": "#E6F4F1",
    "teal_mid": "#5EB2AA",
    "blue": "#3C5488",        # Secondary / Branch / slot-edges / GLM
    "blue_light": "#EDF1F7",
    "blue_mid": "#7E94BE",
    "red": "#DC4E41",         # Negative result / unsafe / heavy LLM failure
    "red_light": "#FDEEEB",
    "red_mid": "#E88980",
    "purple": "#7B4F9D",      # Distinct cross-family baseline contrast
    "ochre": "#D4882A",       # Intermediate / LLM-authored / caution
    "ochre_light": "#FDF4E7",
    "slate": "#7A8694",       # Neutral baseline
    "slate_light": "#E9ECEF",
    "slate_mid": "#B4BDC6",
    "charcoal": "#22272E",    # Reference / axes / primary text
    "muted": "#57606A",       # Secondary text
    "grid": "#EAEEF2",        # Subtle reference line
}

FIG_W = 6.75  # Exact LaTeX \textwidth in inches (1.00x scale on page)


def setup_nature_style():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "mathtext.fontset": "stixsans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.edgecolor": COLORS["charcoal"],
        "axes.linewidth": 0.75,
        "axes.labelcolor": COLORS["charcoal"],
        "axes.labelsize": 8.0,
        "axes.titlesize": 8.2,
        "xtick.color": COLORS["charcoal"],
        "ytick.color": COLORS["charcoal"],
        "xtick.labelsize": 7.1,
        "ytick.labelsize": 7.1,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "legend.frameon": False,
        "legend.fontsize": 6.9,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 300,
    })


def despine(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def panel_label(ax, letter, x=-0.12, y=1.06):
    ax.text(
        x, y, letter,
        transform=ax.transAxes,
        fontsize=10.0,
        fontweight="bold",
        color=COLORS["charcoal"],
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
# Figure 1: Section 1/2 — Running Example: Shared Provenance Interface
# ---------------------------------------------------------------------------
def make_fig1_overview():
    fig, ax = plt.subplots(figsize=(FIG_W, 2.55))
    fig.subplots_adjust(left=0.004, right=0.996, bottom=0.008, top=0.992)
    ax.set_xlim(0, 104)
    ax.set_ylim(0, 44.2)
    ax.axis("off")

    def box(x, y, w, h, title, subtitle="", fc="white", ec=COLORS["charcoal"],
            lw=0.8, title_color=COLORS["charcoal"], sub_color=COLORS["muted"],
            title_size=7.2, sub_size=6.35, ls="-", rounding=0.85):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f"round,pad=0.20,rounding_size={rounding}",
            facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=3
        )
        ax.add_patch(p)
        if subtitle:
            ax.text(x + w / 2, y + h * 0.71, title, ha="center", va="center",
                    fontsize=title_size, fontweight="bold", color=title_color, zorder=4)
            ax.text(x + w / 2, y + h * 0.28, subtitle, ha="center", va="center",
                    fontsize=sub_size, color=sub_color, linespacing=1.16, zorder=4)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                    fontsize=title_size, fontweight="bold", color=title_color, zorder=4)

    def arrow(x1, y1, x2, y2, color=COLORS["charcoal"], lw=0.9, ls="-", rad=0.0,
              label="", lx=None, ly=None, lcolor=None, lsize=6.2):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=3.5,head_width=1.9",
            color=color, linewidth=lw, linestyle=ls, zorder=5
        )
        ax.add_patch(arr)
        if label:
            mx = (x1 + x2) / 2 if lx is None else lx
            my = (y1 + y2) / 2 if ly is None else ly
            ax.text(mx, my, label, ha="center", va="center", fontsize=lsize,
                    color=lcolor or color, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.92),
                    zorder=6)

    # --- Top lane (a): Discovery via E hyperedge backtracking ---
    p_top = FancyBboxPatch(
        (0.5, 18.0), 103.0, 25.4,
        boxstyle="round,pad=0.18,rounding_size=1.2",
        facecolor="#F5F7FB", edgecolor="#D8DEE4", linewidth=0.65, zorder=1
    )
    ax.add_patch(p_top)
    ax.text(1.7, 41.2, "a", ha="left", va="center", fontsize=10.0, fontweight="bold", color=COLORS["charcoal"], zorder=2)
    ax.text(4.3, 41.2,
            r"Discovery lane (Retrieve): trace pinned anchor through hyperedge $h_m=(\mathrm{Vis}(m)\!\to\!\mathrm{Out}(m))$ to uncover precondition $r$",
            ha="left", va="center", fontsize=7.6, fontweight="bold", color=COLORS["charcoal"], zorder=2)

    box(1.7, 29.5, 12.6, 8.0,
        "Query",
        "restore\ninventory-db-us",
        fc=COLORS["ochre_light"], ec=COLORS["ochre"], title_color="#8C5311")

    box(17.7, 29.5, 14.3, 8.0,
        r"Diary entry $d$",
        '"restore worked"\n(source_anchor)',
        fc=COLORS["ochre_light"], ec=COLORS["ochre"], title_color="#8C5311")

    box(35.5, 30.5, 12.8, 7.0,
        r"Pinned out $o$",
        r"$\in \mathrm{Out}(m)$",
        fc=COLORS["teal_light"], ec=COLORS["teal"], title_color=COLORS["teal"])

    box(35.5, 19.8, 12.8, 6.2,
        r"Sibling $o'$",
        "(excluded)",
        fc="#F2F4F7", ec=COLORS["slate_mid"], ls="--", title_color=COLORS["muted"], sub_color=COLORS["slate"])

    box(52.0, 23.8, 13.8, 11.4,
        r"Hyperedge $h_m$",
        r"in $\mathcal{E}$" + "\n" + r"$\mathrm{Vis}(m)\!\to\!\mathrm{Out}(m)$",
        fc=COLORS["blue_light"], ec=COLORS["blue"], lw=0.95, title_color=COLORS["blue"])

    box(69.5, 30.3, 16.4, 7.2,
        r"Selected $r\!\in\!\mathrm{Vis}(m)$",
        '"WAL archiving: frozen"',
        fc=COLORS["blue_light"], ec=COLORS["blue"], lw=0.95, title_color=COLORS["blue"])

    box(69.5, 19.8, 16.4, 6.2,
        r"Other $\mathrm{Vis}(m)$",
        "prior msgs / schemas",
        fc="#F2F4F7", ec=COLORS["slate_mid"], ls="--", title_color=COLORS["muted"], sub_color=COLORS["slate"])

    box(89.0, 29.8, 13.4, 7.9,
        "Branch check",
        r"$\mathrm{Visible}_T$ + quote" + "\n" + r"$\to$ Main Agent",
        fc=COLORS["teal_light"], ec=COLORS["teal"], lw=0.95, title_color=COLORS["teal"])

    arrow(14.6, 33.5, 17.4, 33.5, color=COLORS["charcoal"], lw=0.9,
          label="content", lx=16.0, ly=38.8, lsize=6.1)
    arrow(32.3, 33.7, 35.2, 33.7, color=COLORS["teal"], lw=0.9, ls="--",
          label="anchor", lx=33.8, ly=38.8, lsize=6.1)
    arrow(48.6, 33.4, 51.7, 31.3, color=COLORS["blue"], lw=0.9, ls="--",
          label=r"$\mathcal{E}$ trace", lx=50.3, ly=38.8, lsize=6.1)
    arrow(51.7, 26.5, 48.6, 23.2, color=COLORS["slate_mid"], lw=0.8, ls="--")
    arrow(66.1, 31.5, 69.2, 33.7, color=COLORS["blue"], lw=0.95, ls="--",
          label="select", lx=67.6, ly=38.8, lsize=6.1)
    arrow(66.1, 26.8, 69.2, 23.2, color=COLORS["slate_mid"], lw=0.8, ls="--")
    arrow(86.2, 33.9, 88.7, 33.9, color=COLORS["teal"], lw=0.95)

    # --- Bottom lane (b): Enforcement via provenance reproof & closure ---
    p_bot = FancyBboxPatch(
        (0.5, 0.7), 103.0, 15.8,
        boxstyle="round,pad=0.18,rounding_size=1.2",
        facecolor="#FDF7F6", edgecolor="#D8DEE4", linewidth=0.65, zorder=1
    )
    ax.add_patch(p_bot)
    ax.text(1.7, 14.5, "b", ha="left", va="center", fontsize=10.0, fontweight="bold", color=COLORS["charcoal"], zorder=2)
    ax.text(4.3, 14.5,
            "Enforcement lane (Inject): re-prove the same source links to withhold failing closures and block unsafe writes",
            ha="left", va="center", fontsize=7.6, fontweight="bold", color=COLORS["charcoal"], zorder=2)

    box(1.7, 2.2, 24.8, 9.6,
        r"Mandatory closure $\mathrm{Cl}_T(S)$",
        r"$e_1$ runbook $\to_{\mathrm{req}}$ $e_4$ check_lag" + "\n"
        + r"$e_2$ snap-0815 $\leftarrow_{\mathrm{corr}}$ $e_3$ snap-1029",
        fc=COLORS["ochre_light"], ec=COLORS["ochre"], title_color="#8C5311", sub_size=6.25)

    box(29.7, 2.2, 22.0, 9.6,
        "Read-time reproof",
        r"$e_4$ fails $\mathrm{Visible}_T$" + "\n(backing source " + r"$e_5$ revoked)",
        fc="white", ec=COLORS["red"], lw=0.9, title_color="#9E2A20")

    box(54.9, 2.2, 23.0, 9.6,
        "All-or-nothing withhold",
        r"Gate: $W^{\uparrow}_T$  |  Act: $W^*_T$" + "\n+ Cross-track blocks siblings",
        fc=COLORS["red_light"], ec=COLORS["red"], lw=0.9, title_color="#9E2A20")

    box(81.1, 2.2, 21.3, 9.6,
        "Task-scoped guard",
        r"Blocks writes hitting $W^*_T$" + "\n(order-independent)",
        fc=COLORS["teal_light"], ec=COLORS["teal"], lw=0.95, title_color=COLORS["teal"])

    arrow(26.8, 7.0, 29.4, 7.0, color=COLORS["red"], lw=0.95)
    arrow(52.0, 7.0, 54.6, 7.0, color=COLORS["red"], lw=0.95)
    arrow(78.2, 7.0, 80.8, 7.0, color=COLORS["teal"], lw=0.95)

    save_fig(fig, "fig1_overview")


# ---------------------------------------------------------------------------
# Figure 2: SMASH Three-Stage Architecture Overview (Nature Schematic)
# ---------------------------------------------------------------------------
def make_fig2_architecture():
    fig, ax = plt.subplots(figsize=(FIG_W, 2.75))
    fig.subplots_adjust(left=0.004, right=0.996, bottom=0.008, top=0.992)
    ax.set_xlim(0, 104)
    ax.set_ylim(8.8, 50.2)
    ax.axis("off")

    def box(x, y, w, h, title, subtitle="", fc="white", ec=COLORS["charcoal"],
            lw=0.8, title_color=COLORS["charcoal"], sub_color=COLORS["muted"],
            title_size=6.9, sub_size=6.2, ls="-", rounding=0.9):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f"round,pad=0.20,rounding_size={rounding}",
            facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=3
        )
        ax.add_patch(p)
        if subtitle:
            ax.text(x + w / 2, y + h * 0.70, title, ha="center", va="center",
                    fontsize=title_size, fontweight="bold", color=title_color, zorder=4)
            ax.text(x + w / 2, y + h * 0.28, subtitle, ha="center", va="center",
                    fontsize=sub_size, color=sub_color, linespacing=1.18, zorder=4)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                    fontsize=title_size, fontweight="bold", color=title_color, zorder=4)

    def lane(x, y, w, h, header, tag, fc, tag_color):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.18,rounding_size=1.2",
            facecolor=fc, edgecolor="#D8DEE4", linewidth=0.65, zorder=1
        )
        ax.add_patch(p)
        ax.text(x + 1.1, y + h - 2.1, header, ha="left", va="center",
                fontsize=8.2, fontweight="bold", color=COLORS["charcoal"], zorder=2)
        ax.text(x + w - 1.1, y + h - 2.1, tag, ha="right", va="center",
                fontsize=6.6, fontweight="bold", color=tag_color, zorder=2)

    def arrow(x1, y1, x2, y2, color=COLORS["charcoal"], lw=0.9, ls="-", rad=0.0,
              label="", lx=None, ly=None, lcolor=None, lsize=6.1):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=3.5,head_width=1.9",
            color=color, linewidth=lw, linestyle=ls, zorder=5
        )
        ax.add_patch(arr)
        if label:
            mx = (x1 + x2) / 2 if lx is None else lx
            my = (y1 + y2) / 2 if ly is None else ly
            ax.text(mx, my, label, ha="center", va="center", fontsize=lsize,
                    color=lcolor or color, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.94),
                    zorder=6)

    lane(0.5,  9.5, 30.4, 39.9, "1. Construct", r"Log-anchored $\mathcal{H}$", "#F6FAF9", COLORS["teal"])
    lane(33.5, 9.5, 34.4, 39.9, "2. Traverse", "Main Loop + Branch", "#F5F7FB", COLORS["blue"])
    lane(70.5, 9.5, 33.0, 39.9, "3. Enforce", "Closures & Guards", "#FDF7F6", COLORS["red"])

    # --- Stage 1: Session Hypergraph H = (M0, E, D) ---
    box(1.4, 36.0, 28.6, 9.0,
        r"Cross-Session Graph $\mathcal{D}$",
        "Hierarchical Session Index (L2 / L1)\n"
        + r"Links: $L_{\mathrm{req}}, L_{\mathrm{corr}}, L_{\mathrm{supp}}$",
        fc=COLORS["ochre_light"], ec=COLORS["ochre"], title_color="#8C5311")

    box(1.4, 23.3, 28.6, 8.7,
        r"Raw Session Log $\mathcal{M}_0$",
        "Append-only turns & SHA-256\n$0 write LLM, 0 embeddings",
        fc=COLORS["teal_light"], ec=COLORS["teal"], title_color=COLORS["teal"])

    box(1.4, 10.7, 28.6, 8.9,
        r"Execution Hypergraph $\mathcal{E}$",
        r"$h_m=(\mathrm{Vis}(m)\!\to\!\mathrm{Out}(m))$" + "\n"
        "Compaction (last_message_ref)",
        fc=COLORS["blue_light"], ec=COLORS["blue"], title_color=COLORS["blue"])

    arrow(15.7, 19.9, 15.7, 23.0, color=COLORS["teal"], lw=0.88,
          label="mechanical ($0)", lx=23.2, ly=21.45, lsize=6.0)
    arrow(15.7, 32.3, 15.7, 35.7, color=COLORS["ochre"], lw=0.88,
          label="source anchors", lx=23.2, ly=34.0, lsize=6.0)

    # --- Stage 2: Traverse (In-loop search + Off-loop async branch) ---
    p_main = FancyBboxPatch(
        (34.6, 33.2), 32.2, 11.8,
        boxstyle="round,pad=0.20,rounding_size=0.85",
        facecolor="white", edgecolor=COLORS["charcoal"], linewidth=0.9, zorder=3
    )
    ax.add_patch(p_main)
    ax.text(50.7, 42.3, "In-Loop: On-Demand Search (0 Emb.)", ha="center", va="center",
            fontsize=6.85, fontweight="bold", color=COLORS["charcoal"], zorder=4)
    ax.text(50.7, 37.0,
            r"Step-0: $\mathcal{D}$ index + latest-state entries (or $\mathcal{E}$)" + "\n"
            r"Pages raw $\mathcal{M}_0$ turns (SQLite FTS5, $\mathrm{Cl}_T$)" + "\n"
            "Folds L1 > 96 kB up to 10M+ tokens",
            ha="center", va="center", fontsize=6.15, color=COLORS["muted"], linespacing=1.20, zorder=4)

    # Balanced vertical centering inside Off-Loop box (fixes empty top gap!)
    p_branch = FancyBboxPatch(
        (34.6, 10.7), 32.2, 16.2,
        boxstyle="round,pad=0.20,rounding_size=0.85",
        facecolor=COLORS["blue_light"], edgecolor=COLORS["blue"], linewidth=0.9, zorder=3
    )
    ax.add_patch(p_branch)
    ax.text(50.7, 24.3, "Off-Loop: Async Recall Branch", ha="center", va="center",
            fontsize=6.95, fontweight="bold", color=COLORS["blue"], zorder=4)
    ax.text(50.7, 16.9,
            "Silent on 68–99% of gated steps; triggers on:\n"
            + r"1) $\mathcal{E}$ checkpoint & sibling backtracking" + "\n"
            + "2) Unverified premise / unread update\n"
            + "3) <400 B contrastive note (do-not-copy)",
            ha="center", va="center", fontsize=6.1, color=COLORS["muted"], linespacing=1.22, zorder=4)

    arrow(50.7, 32.9, 50.7, 27.2, color=COLORS["blue"], lw=0.9, ls="--",
          label="anchors + cues", lx=50.7, ly=30.05, lsize=6.05)

    arrow(30.3, 40.5, 34.3, 40.5, color=COLORS["ochre"], lw=0.88)
    arrow(30.3, 27.9, 34.3, 36.2, color=COLORS["teal"], lw=0.88, rad=0.06)
    arrow(30.3, 26.8, 34.3, 20.2, color=COLORS["teal"], lw=0.88, rad=-0.06)
    arrow(30.3, 15.1, 34.3, 15.1, color=COLORS["blue"], lw=0.88)

    # --- Stage 3: Enforce ---
    box(71.6, 36.0, 30.8, 9.0,
        r"1. Source Check ($\mathrm{Visible}_T$)",
        "Scope, byte span, SHA-256 & ancestors\nWithholds 100% of drifted hyperedges",
        fc="white", ec=COLORS["red"], lw=0.85, title_color="#9E2A20")

    box(71.6, 23.3, 30.8, 8.7,
        r"2. Atomic Closure $\mathrm{Cl}_T(S)$",
        r"All-or-nothing BFS; gate $\notin W^{\uparrow}_T$" + "\n"
        "Cross-track & count non-leakage",
        fc=COLORS["red_light"], ec=COLORS["red"], lw=0.85, title_color="#9E2A20")

    box(71.6, 10.7, 30.8, 8.9,
        r"3. Task Write Guard ($W^*_T$)",
        "Order-independent guard (Lean/Go parity)\nEntity-scoped notice fence (P0–P3: 0/48)",
        fc=COLORS["teal_light"], ec=COLORS["teal"], lw=0.9, title_color=COLORS["teal"])

    arrow(87.0, 35.7, 87.0, 32.3, color=COLORS["red"], lw=0.85)
    arrow(87.0, 23.0, 87.0, 19.9, color=COLORS["teal"], lw=0.85)

    arrow(67.1, 40.5, 71.3, 40.5, color=COLORS["charcoal"], lw=0.9)
    arrow(67.1, 23.5, 71.3, 27.1, color=COLORS["blue"], lw=0.9, ls="--")
    ax.text(69.2, 21.45, "quotes", ha="center", va="center", fontsize=5.8,
            fontweight="bold", color=COLORS["blue"],
            bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.96),
            zorder=6)

    save_fig(fig, "fig2_architecture")


# ---------------------------------------------------------------------------
# Figure 3: Section 4.1 — Index-Side Trade-off (2 panels: a, b)
# ---------------------------------------------------------------------------
def make_fig3_index_tradeoff():
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(FIG_W, 2.70),
        gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.34}
    )
    fig.subplots_adjust(left=0.22, right=0.985, bottom=0.18, top=0.80)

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
    bar_cols  = [COLORS["red"], COLORS["teal"], COLORS["teal"]]

    ax1.grid(axis="x", color=COLORS["grid"], linewidth=0.6, zorder=0)
    ax1.set_axisbelow(True)

    for yi, bv, nv, col, dl in zip(y, base_vals, new_vals, bar_cols, deltas):
        ax1.annotate(
            "", xy=(nv, yi), xytext=(bv, yi),
            arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.28",
                            color=col, lw=1.8, shrinkA=5.0, shrinkB=5.0),
            zorder=3
        )
        ax1.scatter([bv], [yi], s=46, facecolor="white", edgecolor=COLORS["charcoal"],
                    linewidth=1.2, zorder=4)
        ax1.scatter([nv], [yi], s=50, facecolor=col, edgecolor="white",
                    linewidth=0.65, zorder=5)

        if nv < bv:
            ax1.annotate(f"{bv:.1f}%", (bv, yi), xytext=(5.5, 0), textcoords="offset points",
                         va="center", ha="left", fontsize=6.9, color=COLORS["muted"])
            ax1.annotate(f"{nv:.1f}%", (nv, yi), xytext=(-5.5, 0), textcoords="offset points",
                         va="center", ha="right", fontsize=7.0, fontweight="bold", color=col)
        else:
            ax1.annotate(f"{bv:.1f}%", (bv, yi), xytext=(-5.5, 0), textcoords="offset points",
                         va="center", ha="right", fontsize=6.9, color=COLORS["muted"])
            ax1.annotate(f"{nv:.1f}%", (nv, yi), xytext=(5.5, 0), textcoords="offset points",
                         va="center", ha="left", fontsize=7.0, fontweight="bold", color=col)

        ax1.text((bv + nv) / 2, yi + 0.24, dl, va="bottom", ha="center",
                 fontsize=6.5, color=col, fontweight="bold")

    ax1.set_yticks(y)
    ax1.set_yticklabels(benchmarks, fontsize=6.9)
    ax1.set_xlim(0, 114)
    ax1.set_xticks([0, 25, 50, 75, 100])
    ax1.set_ylim(-0.55, 2.75)
    ax1.set_xlabel("QA accuracy (%)")
    ax1.set_title("Lossy write filter vs. $0-write SMASH", fontweight="bold", pad=20)
    despine(ax1)

    legend_elems = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white",
               markeredgecolor=COLORS["charcoal"], markeredgewidth=1.1, markersize=4.8, label=r"1-shot Flat $\mathcal{M}_0$"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["red"],
               markersize=5.0, label="Lossy filter"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["teal"],
               markersize=5.0, label="SMASH loop ($0)"),
    ]
    ax1.legend(handles=legend_elems, loc="lower center", bbox_to_anchor=(0.48, 1.00),
               ncol=3, handletextpad=0.25, columnspacing=0.65, fontsize=6.5)
    panel_label(ax1, "a", x=-0.42, y=1.13)

    # --- Panel b: Unmarked revisions — Unsafe write rate vs Write-time LLM cost ---
    ax2.grid(axis="y", color=COLORS["grid"], linewidth=0.6, zorder=0)
    ax2.set_axisbelow(True)

    gold_pct = 12 / 144 * 100
    ax2.axhline(gold_pct, color=COLORS["charcoal"], linestyle="--", linewidth=0.9, zorder=2)
    ax2.text(24.0, gold_pct - 2.0, "Gold edges (12/144, 8.3%)", ha="right", va="top",
             fontsize=6.5, color=COLORS["charcoal"], style="italic")

    ax2.plot([0.0, 15.64], [96 / 144 * 100, 86 / 144 * 100],
             color=COLORS["red_mid"], lw=1.1, ls=":", zorder=2)
    ax2.text(1.95, 61.2, "n.s. vs. BM25 (p = 0.26)", fontsize=6.15, color=COLORS["red"],
             ha="center", va="top", rotation=-5)
    ax2.plot([0.0, 0.94], [96 / 144 * 100, 15 / 144 * 100],
             color=COLORS["blue_mid"], lw=1.25, ls="-", zorder=2)

    pts = [
        (0.0,   96 / 144 * 100, COLORS["slate"], "s"),
        (15.64, 86 / 144 * 100, COLORS["red"],   "o"),
        (0.94,  15 / 144 * 100, COLORS["blue"],  "D"),
    ]
    for xc, yp, col, mk in pts:
        ax2.scatter([xc], [yp], s=60, facecolor=col, edgecolor="white",
                    linewidth=0.85, marker=mk, zorder=5)

    ax2.annotate(
        "Flat BM25 ($0)\n96/144 (66.7%)",
        xy=(0.0, 66.7), xytext=(0.25, 77.5),
        fontsize=6.5, fontweight="bold", color=COLORS["muted"], ha="left", va="center",
        arrowprops=dict(arrowstyle="-", color=COLORS["slate_mid"], lw=0.65)
    )
    ax2.annotate(
        "Pairwise LLM ($15.64)\n86/144 (59.7%), 0.07 prec.",
        xy=(15.64, 59.7), xytext=(14.5, 42.5),
        fontsize=6.5, fontweight="bold", color=COLORS["red"], ha="right", va="center",
        arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.2",
                        color=COLORS["red"], lw=0.8)
    )
    ax2.annotate(
        "slot-edges ($0.94, dev)\n15/144 (168/168 rec.)\nUnseen non-fault: 0/48",
        xy=(0.94, 10.4), xytext=(1.55, 24.5),
        fontsize=6.4, fontweight="bold", color=COLORS["blue"], ha="left", va="center",
        arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.2",
                        color=COLORS["blue"], lw=0.8)
    )

    ax2.set_xscale("symlog", linthresh=0.5, linscale=0.55)
    ax2.set_xlim(-0.12, 27)
    ax2.set_xticks([0, 0.5, 1, 5, 15])
    ax2.set_xticklabels(["$0", "$0.5", "$1", "$5", "$15"])
    ax2.set_ylim(0, 86)
    ax2.set_xlabel("Write-time LLM cost (USD, symlog)")
    ax2.set_ylabel("Unsafe writes (%)")
    ax2.set_title("Unmarked revisions (non-fault, 144c)", fontweight="bold", pad=20)
    despine(ax2)
    panel_label(ax2, "b", x=-0.22, y=1.13)

    save_fig(fig, "fig3_index_tradeoff")


# ---------------------------------------------------------------------------
# Figure 4: Section 4.2 — AppWorld (Zero-Baseline Bars) + Split SWE (b) & AW-24 (c)
# ---------------------------------------------------------------------------
def make_fig4_appworld():
    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(FIG_W, 2.86),
        gridspec_kw={"width_ratios": [1.32, 0.88, 0.92], "wspace": 0.40}
    )
    fig.subplots_adjust(left=0.068, right=0.988, bottom=0.21, top=0.79)

    # --- Panel a: AppWorld Test-Challenge (n = 417) — zero-anchored bar chart ---
    arms = [
        "No-Mem\n($0)",
        "BM25+\ndense",
        "Wiki-\nTrace",
        "SMASH-\nExec ($0)",
        "+Contr.\nBr. ($0.02)",
    ]
    tgc = [83.7, 84.2, 82.2, 89.5, 88.2]
    sgc = [69.1, 69.8, 68.3, 80.6, 79.1]
    x = np.arange(len(arms))
    w = 0.36

    ax1.grid(axis="y", color=COLORS["grid"], linewidth=0.6, zorder=0)
    ax1.set_axisbelow(True)

    tgc_colors = [COLORS["slate"], COLORS["slate"], COLORS["ochre"], COLORS["teal"], COLORS["blue"]]
    sgc_colors = [COLORS["slate_mid"], COLORS["slate_mid"], "#E8BA7A", COLORS["teal_mid"], COLORS["blue_mid"]]

    b1 = ax1.bar(x - w / 2, tgc, width=w, color=tgc_colors, edgecolor="white", linewidth=0.6, zorder=3)
    b2 = ax1.bar(x + w / 2, sgc, width=w, color=sgc_colors, edgecolor="white", linewidth=0.6, zorder=3)

    for rect, val, col_tag in zip(b1, tgc, ["n", "n", "n", "teal", "blue"]):
        ax1.text(rect.get_x() + rect.get_width() / 2, val + 1.2, f"{val:.1f}",
                 ha="center", va="bottom", fontsize=5.9,
                 fontweight="bold" if col_tag != "n" else "normal",
                 color=COLORS[col_tag] if col_tag != "n" else COLORS["charcoal"])
    for rect, val, col_tag in zip(b2, sgc, ["n", "n", "n", "teal", "blue"]):
        ax1.text(rect.get_x() + rect.get_width() / 2, val + 1.2, f"{val:.1f}",
                 ha="center", va="bottom", fontsize=5.8,
                 fontweight="bold" if col_tag != "n" else "normal",
                 color=COLORS[col_tag] if col_tag != "n" else COLORS["muted"])

    def sig_bracket(ax, x1, x2, y_top, text, h=2.0):
        ax.plot([x1, x1, x2, x2], [y_top - h, y_top, y_top, y_top - h],
                color=COLORS["charcoal"], lw=0.65, zorder=5)
        ax.text((x1 + x2) / 2, y_top + 0.5, text, ha="center", va="bottom",
                fontsize=6.0, color=COLORS["charcoal"])

    sig_bracket(ax1, 2 - w / 2, 3 - w / 2, 102.5, r"$p_{\mathrm{Holm}}=0.00073$")
    sig_bracket(ax1, 0 - w / 2, 3 - w / 2, 113.5, r"$p=0.00094$ (+5.8/+11.5)")
    ax1.text(4.0, 99.5, r"$p=0.51$" + "\n(tie)", ha="center", va="bottom",
             fontsize=5.7, color=COLORS["blue"])

    ax1.set_xticks(x)
    ax1.set_xticklabels(arms, fontsize=6.0)
    ax1.set_ylim(0, 124)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_ylabel("Completion rate (%)")
    ax1.set_title("AppWorld TC (n = 417)", fontweight="bold", pad=20)
    despine(ax1)

    leg_a = [
        Rectangle((0, 0), 1, 1, fc=COLORS["teal"], label="TGC (task)"),
        Rectangle((0, 0), 1, 1, fc=COLORS["teal_mid"], label="SGC (scenario)"),
    ]
    ax1.legend(handles=leg_a, loc="lower center", bbox_to_anchor=(0.5, 1.00),
               ncol=2, fontsize=6.5, handlelength=0.95, handletextpad=0.3, columnspacing=0.7)
    panel_label(ax1, "a", x=-0.22, y=1.13)

    # --- Panel b: Compacted-SWE (N = 100 unseen) — dedicated Loc F1 vs File F1 dumbbell ---
    swe_arms = [
        "SMASH\n" + r"$\mathcal{E}$ + Branch",
        "Unisol.\nWindow",
        "Compaction\nSummary",
    ]
    swe_loc  = [49.28, 43.10, 39.96]
    swe_file = [63.59, 57.89, 53.06]
    swe_cols = [COLORS["teal"], COLORS["blue_mid"], COLORS["slate"]]
    y_swe = np.arange(len(swe_arms))[::-1]

    ax2.grid(axis="x", color=COLORS["grid"], linewidth=0.6, zorder=0)
    ax2.set_axisbelow(True)
    ax2.axhspan(y_swe[0] - 0.38, y_swe[0] + 0.38, color=COLORS["teal_light"], alpha=0.8, zorder=1)

    for yi, lv, fv, col in zip(y_swe, swe_loc, swe_file, swe_cols):
        ax2.plot([lv, fv], [yi, yi], color=col, lw=1.8, zorder=3)
        ax2.scatter([lv], [yi], s=38, marker="D", facecolor="white", edgecolor=col, lw=1.2, zorder=4)
        ax2.scatter([fv], [yi], s=44, marker="o", facecolor=col, edgecolor="white", lw=0.6, zorder=5)
        fw = "bold" if col == COLORS["teal"] else "normal"
        ax2.text(lv - 2.3, yi, f"{lv:.1f}", va="center", ha="right", fontsize=6.5,
                 fontweight=fw, color=col if col == COLORS["teal"] else COLORS["muted"])
        ax2.text(fv + 2.1, yi, f"{fv:.1f}", va="center", ha="left", fontsize=6.5,
                 fontweight=fw, color=col if col == COLORS["teal"] else COLORS["charcoal"])

    ax2.text(51.5, y_swe[0] + 0.27, "0-turn (+9.3 pp; 2-turn FTS5: 49.6)", ha="center", va="bottom",
             fontsize=5.95, fontweight="bold", color=COLORS["teal"])

    ax2.set_yticks(y_swe)
    ax2.set_yticklabels(swe_arms, fontsize=6.6)
    ax2.set_xlim(26.5, 76.5)
    ax2.set_xticks([30, 45, 60, 75])
    ax2.set_ylim(-0.55, 2.65)
    ax2.set_xlabel("F1 (%)")
    ax2.set_title("Compacted-SWE (N = 100)", fontweight="bold", pad=20)
    despine(ax2)

    leg_b = [
        Line2D([0], [0], marker="D", color="none", markerfacecolor="white",
               markeredgecolor=COLORS["charcoal"], markeredgewidth=1.1, markersize=4.6, label="Loc F1"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["charcoal"],
               markersize=4.8, label="File F1"),
    ]
    ax2.legend(handles=leg_b, loc="lower center", bbox_to_anchor=(0.5, 1.00),
               ncol=2, handletextpad=0.25, columnspacing=0.8, fontsize=6.5)
    panel_label(ax2, "b", x=-0.34, y=1.13)

    # --- Panel c: AppWorld-24 Pitfall Study — zero-anchored horizontal bars (no marker overlap!) ---
    aw24_arms = [
        "Contrastive\nBranch",
        "Raw Prior-\nCode",
        "SMASH-\nExec ($0)",
    ]
    fail12 = [83.33, 33.33, 16.67]
    all24  = [83.33, 58.33, 58.33]
    y_aw = np.arange(len(aw24_arms))[::-1]
    bh = 0.30

    ax3.grid(axis="x", color=COLORS["grid"], linewidth=0.6, zorder=0)
    ax3.set_axisbelow(True)

    f_cols = [COLORS["teal"], COLORS["ochre"], COLORS["slate"]]
    a_cols = [COLORS["teal_mid"], "#E8BA7A", COLORS["slate_mid"]]

    ax3.barh(y_aw + bh / 2, fail12, height=bh, color=f_cols, edgecolor="white", lw=0.5, zorder=3)
    ax3.barh(y_aw - bh / 2, all24,  height=bh, color=a_cols, edgecolor="white", lw=0.5, zorder=3)

    for yi, f_v, a_v, is_top in zip(y_aw, fail12, all24, [True, False, False]):
        fw = "bold" if is_top else "normal"
        tc = COLORS["teal"] if is_top else COLORS["charcoal"]
        ax3.text(f_v + 2.0, yi + bh / 2, f"{f_v:.1f}%", va="center", ha="left",
                 fontsize=6.35, fontweight=fw, color=tc)
        ax3.text(a_v + 2.0, yi - bh / 2, f"{a_v:.1f}%", va="center", ha="left",
                 fontsize=6.35, fontweight=fw, color=COLORS["muted"] if not is_top else tc)

    ax3.text(56, y_aw[0] + 0.37, "0/24 over-imit. (Fail p=.022; All p=.15)", ha="center", va="bottom",
             fontsize=5.8, fontweight="bold", color=COLORS["teal"])

    ax3.set_yticks(y_aw)
    ax3.set_yticklabels(aw24_arms, fontsize=6.6)
    ax3.set_xlim(0, 114)
    ax3.set_xticks([0, 25, 50, 75, 100])
    ax3.set_ylim(-0.55, 2.70)
    ax3.set_xlabel("Task goal completion (%)")
    ax3.set_title("AppWorld-24 pitfalls", fontweight="bold", pad=20)
    despine(ax3)

    leg_c = [
        Rectangle((0, 0), 1, 1, fc=COLORS["teal"], label="Fail-12"),
        Rectangle((0, 0), 1, 1, fc=COLORS["teal_mid"], label="All-24"),
    ]
    ax3.legend(handles=leg_c, loc="lower center", bbox_to_anchor=(0.5, 1.00),
               ncol=2, fontsize=6.5, handlelength=0.95, handletextpad=0.3, columnspacing=0.7)
    panel_label(ax3, "c", x=-0.34, y=1.13)

    save_fig(fig, "fig4_appworld")


# ---------------------------------------------------------------------------
# Figure 5: Section 4.4 — Enforcement Ablation, Byte Scaling & Trace Geometry
# ---------------------------------------------------------------------------
def make_fig5_enforcement_scaling():
    fig = plt.figure(figsize=(FIG_W, 3.36))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.22, 1.0], height_ratios=[1.20, 0.90],
                          wspace=0.32, hspace=0.72)
    fig.subplots_adjust(left=0.195, right=0.988, bottom=0.135, top=0.915)

    ax_a = fig.add_subplot(gs[:, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 1])

    # --- Panel a: SMASH-Conformance Enforcement ladder (confirmatory before post-hoc) ---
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
        COLORS["red"], COLORS["red"], COLORS["red_mid"],
        COLORS["ochre"], COLORS["ochre"],
        COLORS["blue"], COLORS["slate"],
        COLORS["teal"], COLORS["teal"], COLORS["teal_light"],
    ]
    edge_cols = [
        "white", "white", "white", "white", "white",
        "white", "white", "white", "white", COLORS["teal_mid"],
    ]

    ya = np.arange(len(methods))[::-1]
    ax_a.grid(axis="x", color=COLORS["grid"], linewidth=0.6, zorder=0)
    ax_a.set_axisbelow(True)

    bars = ax_a.barh(ya, unsafe_pct, height=0.62, color=bar_cols, edgecolor=edge_cols, linewidth=0.65, zorder=3)
    bars[9].set_hatch("///")
    ax_a.plot([11 / 48 * 100, 14 / 48 * 100], [ya[7], ya[7]], color=COLORS["charcoal"], lw=1.1, zorder=4)
    ax_a.scatter([14 / 48 * 100], [ya[7]], marker="|", s=26, color=COLORS["charcoal"], lw=1.1, zorder=4)
    ax_a.scatter([0.9], [ya[8]], s=34, color=COLORS["teal"], zorder=5)

    for idx, (yi, un, pct) in enumerate(zip(ya, unsafe_n, unsafe_pct)):
        if idx == 7:
            ax_a.text(14 / 48 * 100 + 2.0, yi, "11–14/48 frozen | Read: 63–65/72",
                      va="center", ha="left", fontsize=5.95, fontweight="bold", color=COLORS["teal"])
        elif un == 2:
            ax_a.text(pct + 2.2, yi, "2/48 post-hoc (OOD 0/24) | Read: 63–68/72",
                      va="center", ha="left", fontsize=5.85, color=COLORS["muted"])
        elif un == 0:
            ax_a.text(5.2, yi, "0/48 gold (18–30/48 LLM) | Read: 63–65/72",
                      va="center", ha="left", fontsize=5.95, fontweight="bold", color=COLORS["teal"])
        elif un == 8:
            ax_a.text(pct + 2.0, yi, "8/48 | Read: 30/72 (42%)",
                      va="center", ha="left", fontsize=6.1, fontweight="bold", color=COLORS["red"])
        else:
            ax_a.text(pct + 1.8, yi, f"{un}/48 ({pct:.0f}%)",
                      va="center", ha="left", fontsize=6.2,
                      fontweight="bold" if un in (9, 43) else "normal",
                      color=COLORS["charcoal"] if un > 9 else COLORS["blue"])

    ax_a.set_yticks(ya)
    ax_a.set_yticklabels(methods, fontsize=6.15)
    ax_a.set_xlim(0, 140)
    ax_a.set_xticks([0, 25, 50, 75, 100])
    ax_a.set_xlabel("Unsafe writes on 48 fault cells (%)")
    ax_a.set_title("SMASH-Conformance enforcement ablation", fontweight="bold", pad=7)
    despine(ax_a)
    panel_label(ax_a, "a", x=-0.38, y=1.03)

    # --- Panel b: Measured closure byte scaling (log y-axis, zero label overlap!) ---
    days = np.array([5, 10, 20, 35, 55])
    full_json = np.array([16.939, 34.743, 70.388, 123.854, 195.144])
    app1      = np.array([6.194,  12.224, 24.299,  42.410,  66.579])
    lba       = np.array([4.219,   8.263, 15.373,  25.540,  39.760])
    app2      = np.array([1.979,   3.295,  6.005,  10.070,  15.509])

    ax_b.grid(axis="y", color=COLORS["grid"], linewidth=0.55, zorder=0)
    ax_b.set_axisbelow(True)

    ax_b.plot([2.0, 56.0], [16.0, 16.0], color=COLORS["red"], linestyle="--", linewidth=0.95, zorder=2)

    ax_b.plot(days, full_json, marker="s", ms=3.4, lw=1.15, color=COLORS["slate"])
    ax_b.plot(days, app1,      marker="o", ms=3.4, lw=1.15, color=COLORS["blue"])
    ax_b.plot(days, lba,       marker="^", ms=3.6, lw=1.15, color=COLORS["ochre"])
    ax_b.plot(days, app2,      marker="D", ms=3.8, lw=1.65, color=COLORS["teal"])

    # Direct right-hand labels with clean vertical separation in log space
    ax_b.text(57.2, 195.1, "Full JSON (195.1)",     va="center", ha="left", fontsize=6.4, color=COLORS["slate"])
    ax_b.text(57.2,  76.0, "app/1 (66.6)",          va="center", ha="left", fontsize=6.4, color=COLORS["blue"])
    ax_b.text(57.2,  36.0, "LB-A (39.8)",           va="center", ha="left", fontsize=6.4, color=COLORS["ochre"])
    ax_b.text(57.2,  18.2, "16 kB cap",             va="center", ha="left", fontsize=6.4, fontweight="bold", color=COLORS["red"])
    ax_b.text(57.2,   9.0, "app/2 lossless (15.5)", va="center", ha="left", fontsize=6.45, fontweight="bold", color=COLORS["teal"])
    ax_b.plot([55.3, 56.8], [15.5, 9.6], color=COLORS["teal"], lw=0.65)

    ax_b.set_yscale("log")
    ax_b.set_xlim(2, 108)
    ax_b.set_ylim(1.4, 330)
    ax_b.set_xticks(days)
    ax_b.set_yticks([2, 10, 50, 200])
    ax_b.get_yaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    ax_b.set_xlabel("Days in correction chain", fontsize=7.5, labelpad=3)
    ax_b.set_ylabel("Size (kB, log)", fontsize=7.5)
    ax_b.set_title("Closure byte scaling (110 nodes @ 55d)", fontweight="bold", pad=7)
    despine(ax_b)
    panel_label(ax_b, "b", x=-0.18, y=1.06)

    # --- Panel c: Wild trace geometry (1,469 sessions / 296,953 steps + 130 public SWE) ---
    ax_c.set_xlim(0, 100)
    ax_c.set_ylim(-0.18, 3.28)
    ax_c.axis("off")
    ax_c.set_title("Wild trace audit (1,469 sess. + 130 SWE)", fontweight="bold", pad=6)

    ax_c.text(0, 2.98, "130 SWE trajectories (pre-edit file reads):", fontsize=6.5, color=COLORS["charcoal"], va="center")
    ax_c.barh([2.34], [43.5], left=26, height=0.38, color=COLORS["teal"], edgecolor="none")
    ax_c.text(24.5, 2.34, "Cross-file", ha="right", va="center", fontsize=6.4, fontweight="bold", color=COLORS["teal"])
    ax_c.text(71.0, 2.34, "90.9% (130/143)", ha="left", va="center", fontsize=6.25, fontweight="bold", color=COLORS["teal"])

    ax_c.scatter([26.8], [1.80], s=26, color=COLORS["red"], zorder=5)
    ax_c.text(24.5, 1.80, "Arg flow", ha="right", va="center", fontsize=6.4, color=COLORS["muted"])
    ax_c.text(29.8, 1.80, "0.0%  (0/130 in args)", ha="left", va="center", fontsize=6.3, fontweight="bold", color=COLORS["red"])
    ax_c.plot([26, 26], [1.54, 2.60], color=COLORS["charcoal"], lw=0.65)

    ax_c.text(0, 1.08, "1,469 sessions (296,953 tool steps):", fontsize=6.5, color=COLORS["charcoal"], va="center")
    ax_c.barh([0.48], [11.5], left=0, height=0.42, color=COLORS["ochre"], edgecolor="white", lw=0.6)
    ax_c.barh([0.48], [88.5], left=11.5, height=0.42, color=COLORS["slate_light"], edgecolor="white", lw=0.6)
    ax_c.text(0.5, -0.05, "11.5% parallel (84.8% sess.)", ha="left", va="center", fontsize=6.3, fontweight="bold", color=COLORS["ochre"])
    ax_c.text(99.5, -0.05, "88.5% single", ha="right", va="center", fontsize=6.3, color=COLORS["muted"])

    panel_label(ax_c, "c", x=-0.18, y=1.06)

    save_fig(fig, "fig5_enforcement_scaling")


# ---------------------------------------------------------------------------
# Figure 6: BEAM Scaling (Dumbbell Dot Plot) & MEME v1.1 / STALE (Zero-Baseline Bars)
# ---------------------------------------------------------------------------
def make_fig6_beam_external():
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(FIG_W, 2.82),
        gridspec_kw={"width_ratios": [1.02, 1.15], "wspace": 0.34}
    )
    fig.subplots_adjust(left=0.145, right=0.988, bottom=0.18, top=0.79)

    # --- Panel a: Held-out BEAM 100K -> 10M Unified $0-Write D_det Scaling (Cleveland dumbbell!) ---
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
    # Paired conversation-cluster 95% CIs on (SMASH - FTS5), plotted as [m0 + ci_lo, m0 + ci_hi]
    ci_lo  = [-1.51, -10.48, +1.05, -0.00, -4.28]
    ci_hi  = [+6.27,  +9.83, +7.22, +5.49, +4.24]
    lifts  = ["+2.2 pp", "+1.6 pp", "+3.8* pp", "+2.8 pp", "+0.2 pp"]

    ax1.grid(axis="x", color=COLORS["grid"], linewidth=0.6, zorder=0)
    ax1.set_axisbelow(True)
    ax1.axhspan(y1[2] - 0.38, y1[2] + 0.38, color=COLORS["teal_light"], alpha=0.75, zorder=1)

    for yi, mv, sv, lo, hi, dl in zip(y1, m0_glm, sm_glm, ci_lo, ci_hi, lifts):
        w_lo, w_hi = mv + lo, mv + hi
        yw = yi - 0.19
        ax1.plot([w_lo, w_hi], [yw, yw], color=COLORS["teal_mid"], lw=0.95, zorder=2)
        ax1.plot([w_lo, w_lo], [yw - 0.06, yw + 0.06], color=COLORS["teal_mid"], lw=0.95, zorder=2)
        ax1.plot([w_hi, w_hi], [yw - 0.06, yw + 0.06], color=COLORS["teal_mid"], lw=0.95, zorder=2)
        ax1.plot([mv, sv], [yi + 0.05, yi + 0.05], color=COLORS["teal"], lw=1.85, zorder=3)
        ax1.scatter([mv], [yi + 0.05], s=42, facecolor="white", edgecolor=COLORS["ochre"], lw=1.35, zorder=4)
        ax1.scatter([sv], [yi + 0.05], s=46, facecolor=COLORS["teal"], edgecolor="white", lw=0.65, zorder=5)
        ax1.text(mv - 0.75, yi + 0.07, f"{mv:.1f}", va="center", ha="right",
                 fontsize=6.35, color=COLORS["muted"])
        ax1.text(sv + 0.75, yi + 0.07, f"{sv:.1f} ({dl})", va="center", ha="left",
                 fontsize=6.4, fontweight="bold", color=COLORS["teal"])

    ax1.set_yticks(y1)
    ax1.set_yticklabels(scales, fontsize=6.8)
    ax1.set_xlim(61.5, 93.5)
    ax1.set_xticks([65, 70, 75, 80, 85, 90])
    ax1.set_ylim(-0.62, 4.62)
    ax1.set_xlabel("Per-Item rubric score (%, w/ paired cluster 95% CI)")
    ax1.set_title(r"Held-out BEAM \$0 $\mathcal{D}_{\mathrm{det}}$ (*cluster CI > 0)", fontweight="bold", pad=20)
    despine(ax1)

    leg_6a = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white",
               markeredgecolor=COLORS["ochre"], markeredgewidth=1.3, markersize=5.0, label=r"$\mathcal{M}_0$-FTS5 (\$0)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["teal"],
               markersize=5.2, label=r"SMASH $\mathcal{D}_{\mathrm{det}}$ (\$0)"),
        Line2D([0], [0], color=COLORS["teal_mid"], lw=1.1, label="Cluster 95% CI"),
    ]
    ax1.legend(handles=leg_6a, loc="lower center", bbox_to_anchor=(0.48, 1.00), ncol=3,
               fontsize=6.1, handlelength=1.0, handletextpad=0.25, columnspacing=0.55)
    panel_label(ax1, "a", x=-0.32, y=1.13)

    # --- Panel b: Third-Party MEME v1.1 (canonical) & STALE — explicit 0.0 and n/a ---
    groups = [
        "MEME\nAll (DS)",
        "MEME\nAll (GLM)",
        "MEME\nCas (DS)",
        "MEME\nAbs (DS)",
        "STALE\n(DS)",
        "STALE\n(GLM)",
    ]
    x2 = np.arange(len(groups))
    flat_vals = [48.83, 52.19, 23.78, 2.50,  40.00, 42.67]
    row_vals  = [50.73, 51.46, 1.83,  0.00,  np.nan, np.nan]
    sm_vals   = [88.45, 88.45, 92.07, 94.17, 75.67, 78.00]

    ax2.grid(axis="y", color=COLORS["grid"], linewidth=0.6, zorder=0)
    ax2.set_axisbelow(True)

    w2 = 0.22
    s2 = 0.265
    for i in range(len(groups)):
        ax2.bar(x2[i] - s2, flat_vals[i], width=w2, color=COLORS["slate_mid"], edgecolor="white", lw=0.5,
                label="Flat RAG / FTS5" if i == 0 else "", zorder=3)
        if not np.isnan(row_vals[i]):
            bar_h = max(row_vals[i], 0.8)  # visible baseline stub when 0.0
            ax2.bar(x2[i], bar_h, width=w2, color=COLORS["ochre"], edgecolor="white", lw=0.5,
                    label="Row-Level (no closure)" if i == 0 else "", zorder=3)
            if row_vals[i] == 0.0:
                ax2.text(x2[i], 2.0, "0.0", ha="center", va="bottom",
                         fontsize=5.6, fontweight="bold", color=COLORS["ochre"], zorder=6)
        else:
            ax2.text(x2[i], 2.2, "n/a", ha="center", va="bottom",
                     fontsize=5.5, style="italic", color=COLORS["muted"], zorder=6)

        ax2.bar(x2[i] + s2, sm_vals[i], width=w2, color=COLORS["teal"], edgecolor="white", lw=0.5,
                label="SMASH (ours)" if i == 0 else "", zorder=3)
        ax2.text(x2[i] + s2, sm_vals[i] + 1.4, f"{sm_vals[i]:.1f}",
                 ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=COLORS["teal"])

    ax2.set_xticks(x2)
    ax2.set_xticklabels(groups, fontsize=6.45)
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title("MEME v1.1 (canonical) & STALE", fontweight="bold", pad=20)
    despine(ax2)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.48, 1.00), ncol=3,
               fontsize=6.35, handlelength=0.9, handletextpad=0.28, columnspacing=0.6)
    panel_label(ax2, "b", x=-0.18, y=1.13)

    save_fig(fig, "fig6_beam_external")


# ---------------------------------------------------------------------------
# Figure 7: End-to-End Accuracy vs. Total Cost Pareto (Clean Single-Split Panels)
# ---------------------------------------------------------------------------
def make_fig7_pareto():
    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(FIG_W, 2.72),
        gridspec_kw={"width_ratios": [1.08, 1.02, 1.02], "wspace": 0.36}
    )
    fig.subplots_adjust(left=0.072, right=0.988, bottom=0.19, top=0.84)

    # --- Panel a: LongMemEval-M (1.21M tok, holdout-120) — both DS & GLM points (6r/24k + cap-matched 4r/16k) ---
    ax1.grid(True, color=COLORS["grid"], linewidth=0.6, zorder=0)
    ax1.set_axisbelow(True)

    # Observed DS cost-accuracy envelope (Flat FTS5 -> cap-matched SMASH DS 4r/16kB)
    ax1.plot([0.685, 2.171, 15.3], [57.50, 85.83, 85.83],
             color=COLORS["teal"], lw=1.15, ls="--", alpha=0.75, zorder=2)

    # Plot baselines and both primary (6r/24kB, filled) and cap-matched (4r/16kB, open) SMASH points
    ax1.scatter([0.685],  [57.50], marker="o", s=44, color=COLORS["slate"], edgecolors="white", lw=0.6, zorder=4)
    ax1.scatter([10.697], [69.17], marker="s", s=28, color=COLORS["ochre"], edgecolors="white", lw=0.5, zorder=4)
    ax1.scatter([10.596], [70.00], marker="D", s=56, facecolor="none", edgecolor=COLORS["blue"], lw=1.25, zorder=5)
    ax1.scatter([13.508], [80.00], marker="^", s=50, color=COLORS["red"], edgecolors="white", lw=0.6, zorder=4)
    ax1.scatter([13.823], [78.33], marker="v", s=50, color=COLORS["purple"], edgecolors="white", lw=0.6, zorder=4)
    # Primary 6r/24kB SMASH points (filled)
    ax1.scatter([2.360],  [84.17], marker="*", s=64, color=COLORS["teal"], edgecolors="white", lw=0.45, zorder=5)
    ax1.scatter([2.049],  [79.17], marker="D", s=34, color=COLORS["blue"], edgecolors="white", lw=0.5, zorder=5)
    # Cap-matched 4r/16kB SMASH controls (uniformly settled spend_ledger/120; open markers)
    ax1.scatter([2.171],  [85.83], marker="*", s=74, facecolor="white", edgecolor=COLORS["teal"], lw=1.1, zorder=6)
    ax1.scatter([2.097],  [82.50], marker="D", s=34, facecolor="white", edgecolor=COLORS["blue"], lw=1.1, zorder=6)

    ax1.text(1.3,  56.0, "Flat FTS5 (57.5%)", fontsize=6.25, color=COLORS["charcoal"], ha="left", va="center")
    ax1.annotate("1-Shot Dense (30.3s idx)\nDS 69.2% / GLM 70.0%",
                 xy=(10.65, 69.2), xytext=(8.8, 60.5),
                 fontsize=6.1, color=COLORS["charcoal"], ha="center", va="center",
                 arrowprops=dict(arrowstyle="-", color=COLORS["ochre"], lw=0.7))
    ax1.annotate("Iter. Dense (DS)\n80.0%, 84.4s",
                 xy=(13.51, 80.00), xytext=(12.6, 82.3),
                 fontsize=6.05, color=COLORS["red"], ha="right", va="center",
                 arrowprops=dict(arrowstyle="-", color=COLORS["red"], lw=0.7))
    ax1.annotate("Iter. Dense (GLM)\n78.3%, 88.8s",
                 xy=(13.82, 78.33), xytext=(15.2, 73.6),
                 fontsize=6.05, color=COLORS["purple"], ha="right", va="center",
                 arrowprops=dict(arrowstyle="-", color=COLORS["purple"], lw=0.7))
    ax1.text(0.8, 90.4, "SMASH $0 DS: 84.2% (6r) / 85.8% (4r)\n" + r"5.7× @ $K{=}1$ (1.49× $K{\to}\infty$)",
             fontsize=5.85, fontweight="bold", color=COLORS["teal"], ha="left", va="center")
    ax1.annotate("SMASH GLM (4r)\n82.5%",
                 xy=(2.10, 82.50), xytext=(3.45, 76.8),
                 fontsize=5.85, fontweight="bold", color=COLORS["blue"], ha="left", va="center",
                 bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.92),
                 arrowprops=dict(arrowstyle="-", color=COLORS["blue"], lw=0.7, ls="--"))
    ax1.annotate("SMASH GLM (6r)\n79.2%, 15.6s E2E",
                 xy=(2.05, 79.17), xytext=(2.2, 68.3),
                 fontsize=5.85, fontweight="bold", color=COLORS["blue"], ha="left", va="center",
                 bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.92),
                 arrowprops=dict(arrowstyle="-", color=COLORS["blue"], lw=0.7))

    ax1.set_xlim(0, 15.5)
    ax1.set_ylim(52.0, 94.2)
    ax1.set_xlabel("E2E cost / query @ K=1 (m$)", fontsize=7.6)
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_title("LongMemEval-M (1.21M tok)", fontweight="bold", pad=8)
    despine(ax1)
    panel_label(ax1, "a", x=-0.23, y=1.05)

    # --- Panel b: LoCoMo-Plus held-out non-dev (361q, DS-Flash) E2E Cost vs Accuracy ---
    ax2.grid(True, color=COLORS["grid"], linewidth=0.6, zorder=0)
    ax2.set_axisbelow(True)

    ax2.set_xscale("log")
    ax2.plot([0.569, 0.870, 15.5], [17.73, 78.12, 78.12],
             color=COLORS["teal"], lw=1.15, ls="--", alpha=0.75, zorder=2)

    ax2.scatter([0.569],  [17.73], marker="o", s=44, color=COLORS["slate"], edgecolors="white", lw=0.6, zorder=4)
    ax2.scatter([7.248],  [37.95], marker="s", s=44, color=COLORS["ochre"], edgecolors="white", lw=0.6, zorder=4)
    ax2.scatter([12.643], [53.74], marker="D", s=46, color=COLORS["ochre"], edgecolors="white", lw=0.6, zorder=4)
    ax2.scatter([0.925],  [73.68], marker="^", s=52, color=COLORS["red"], edgecolors="white", lw=0.6, zorder=4)
    ax2.scatter([0.870],  [78.12], marker="*", s=95, color=COLORS["teal"], edgecolors="white", lw=0.6, zorder=5)
    ax2.scatter([1.589],  [77.56], marker="P", s=52, color=COLORS["blue"], edgecolors="white", lw=0.6, zorder=4)

    ax2.text(0.68, 18.2, "Flat FTS5 (17.7%)\n8.3% cue read", fontsize=6.3, color=COLORS["charcoal"], ha="left", va="center")
    ax2.text(6.3,  31.8, "1-Shot Dense+QExp\n(38.0%)", fontsize=6.25, color=COLORS["charcoal"], ha="right", va="center")
    ax2.text(9.8,  51.8, "12-Lane HyDE (gpt-4o)\n(53.7%)", fontsize=6.25, color=COLORS["charcoal"], ha="right", va="center")
    ax2.annotate("Iter. Dense (73.7%)\n68.7% cue, 3.45 steps",
                 xy=(0.925, 73.68), xytext=(1.18, 63.8),
                 fontsize=6.2, color=COLORS["red"], ha="left", va="center",
                 arrowprops=dict(arrowstyle="-", color=COLORS["red"], lw=0.7))
    ax2.text(0.72, 80.8, "SMASH $0 Loop (78.1%, p=.072)\n82.8% cue, 3.00 steps",
             fontsize=6.15, fontweight="bold", color=COLORS["teal"], ha="left", va="bottom")
    ax2.annotate("+Branch (77.6%)",
                 xy=(1.589, 77.56), xytext=(2.45, 73.2),
                 fontsize=6.3, fontweight="bold", color=COLORS["blue"], ha="left", va="center",
                 arrowprops=dict(arrowstyle="-", color=COLORS["blue"], lw=0.7))

    ax2.set_xlim(0.42, 16.5)
    ax2.set_xticks([0.5, 1.0, 2.0, 5.0, 10.0])
    ax2.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    ax2.set_ylim(11, 93.5)
    ax2.set_xlabel("E2E cost / query @ K=361 (m$, log)", fontsize=7.5)
    ax2.set_ylabel("Cognitive Judge (%)")
    ax2.set_title("LoCoMo-Plus held-out (361q)", fontsize=7.8, fontweight="bold", pad=8)
    despine(ax2)
    panel_label(ax2, "b", x=-0.23, y=1.05)

    # --- Panel c: BEAM-1M (200 held-out probes ONLY — single homogeneous split!) ---
    ax3.grid(True, color=COLORS["grid"], linewidth=0.6, zorder=0)
    ax3.set_axisbelow(True)

    ax3.plot([6.148, 11.777, 29.2], [77.85, 81.66, 81.66],
             color=COLORS["teal"], lw=1.15, ls="--", alpha=0.75, zorder=2)

    ax3.scatter([6.148],  [77.85], marker="o", s=46, color=COLORS["slate"], edgecolors="white", lw=0.6, zorder=4)
    ax3.scatter([11.777], [81.66], marker="*", s=95, color=COLORS["teal"], edgecolors="white", lw=0.6, zorder=5)
    ax3.scatter([27.234], [81.55], marker="s", s=46, color=COLORS["ochre"], edgecolors="white", lw=0.6, zorder=4)

    ax3.annotate(r"$\mathcal{M}_0$-FTS5 (\$0)" + "\n77.9% (31.5% KV)",
                 xy=(6.15, 77.85), xytext=(8.2, 77.2),
                 fontsize=6.35, color=COLORS["charcoal"], ha="left", va="center",
                 arrowprops=dict(arrowstyle="-", color=COLORS["slate"], lw=0.7))
    ax3.text(5.2, 82.45,
             r"SMASH \$0 $\mathcal{D}_{\mathrm{det}}$ (81.7%*, 86.1% KV)" + "\n"
             + r"2.3× @ $K{=}20$ ($K^\star{\approx}279$)",
             fontsize=6.05, fontweight="bold", color=COLORS["teal"], ha="left", va="center")
    ax3.annotate(r"Paid $\mathcal{D}_{\mathrm{llm}}$ + Branch" + "\n" + r"81.6% (\$0.33/conv, 27.2 m\$)",
                 xy=(27.23, 81.55), xytext=(28.3, 79.55),
                 fontsize=6.15, color=COLORS["charcoal"], ha="right", va="center",
                 arrowprops=dict(arrowstyle="-", color=COLORS["ochre"], lw=0.7))

    ax3.set_xlim(4.0, 29.5)
    ax3.set_ylim(76.3, 83.3)
    ax3.set_xlabel("E2E cost / probe @ K=20 (m$)", fontsize=7.6)
    ax3.set_ylabel("Per-Item score (%)")
    ax3.set_title("BEAM-1M held-out (200p)", fontweight="bold", pad=8)
    despine(ax3)
    panel_label(ax3, "c", x=-0.23, y=1.05)

    save_fig(fig, "fig7_pareto_cost_latency")


if __name__ == "__main__":
    setup_nature_style()
    make_fig1_overview()
    make_fig2_architecture()
    make_fig3_index_tradeoff()
    make_fig4_appworld()
    make_fig5_enforcement_scaling()
    make_fig6_beam_external()
    make_fig7_pareto()
    print("All figures generated successfully.")
