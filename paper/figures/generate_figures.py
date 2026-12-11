#!/usr/bin/env python3
"""
Generate Nature-style vector figures for SMASH (paper/smash.tex & paper/smash_zh.tex).

Outputs (in paper/figures/):
  - fig1_overview.pdf / .png
  - fig2_architecture.pdf / .png
  - fig3_index_tradeoff.pdf / .png
  - fig4_appworld.pdf / .png
  - fig5_enforcement_scaling.pdf / .png
  - fig6_beam_external.pdf / .png

All numbers are taken verbatim from paper/smash.tex and paper/smash_zh.tex.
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
    "blue": "#3C5488",        # Secondary / Branch / slot-edges / rdpack
    "blue_light": "#EDF1F7",
    "blue_mid": "#7E94BE",
    "red": "#DC4E41",         # Negative result / unsafe / heavy LLM failure
    "red_light": "#FDEEEB",
    "red_mid": "#E88980",
    "ochre": "#D4882A",       # Intermediate / LLM-authored / caution
    "ochre_light": "#FDF4E7",
    "slate": "#7A8694",       # Neutral baseline
    "slate_light": "#E9ECEF",
    "slate_mid": "#B4BDC6",
    "charcoal": "#22272E",    # Reference / axes / primary text
    "muted": "#57606A",       # Secondary text
    "grid": "#EAEEF2",        # Subtle reference line
}


def setup_nature_style():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "mathtext.fontset": "stixsans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.edgecolor": COLORS["charcoal"],
        "axes.linewidth": 0.7,
        "axes.labelcolor": COLORS["charcoal"],
        "axes.labelsize": 7.6,
        "axes.titlesize": 7.8,
        "xtick.color": COLORS["charcoal"],
        "ytick.color": COLORS["charcoal"],
        "xtick.labelsize": 6.8,
        "ytick.labelsize": 6.8,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "legend.frameon": False,
        "legend.fontsize": 6.5,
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
        fontsize=9.8,
        fontweight="bold",
        color=COLORS["charcoal"],
        va="bottom",
        ha="left",
    )


def save_fig(fig, stem):
    pdf_path = OUT_DIR / f"{stem}.pdf"
    png_path = OUT_DIR / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Saved {pdf_path.name} and {png_path.name}")


# ---------------------------------------------------------------------------
# Figure 1: Section 2 — Running Example: Shared Provenance Interface
# ---------------------------------------------------------------------------
def make_fig1_overview():
    fig, ax = plt.subplots(figsize=(6.75, 2.85))
    ax.set_xlim(0, 104)
    ax.set_ylim(0, 44)
    ax.axis("off")

    def box(x, y, w, h, title, subtitle="", fc="white", ec=COLORS["charcoal"],
            lw=0.75, title_color=COLORS["charcoal"], sub_color=COLORS["muted"],
            title_size=6.0, sub_size=5.1, ls="-", rounding=0.85):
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

    def arrow(x1, y1, x2, y2, color=COLORS["charcoal"], lw=0.85, ls="-", rad=0.0,
              label="", lx=None, ly=None, lcolor=None, lsize=4.9):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=3.3,head_width=1.8",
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
        (0.6, 18.0), 102.8, 25.0,
        boxstyle="round,pad=0.18,rounding_size=1.2",
        facecolor="#F5F7FB", edgecolor="#D8DEE4", linewidth=0.6, zorder=1
    )
    ax.add_patch(p_top)
    ax.text(1.8, 41.0, "a", ha="left", va="center", fontsize=9.8, fontweight="bold", color=COLORS["charcoal"], zorder=2)
    ax.text(4.3, 41.0,
            r"Discovery lane (Retrieve): trace pinned anchor through hyperedge $h_m=(\mathrm{Vis}(m)\!\to\!\mathrm{Out}(m))$ to uncover precondition $r$",
            ha="left", va="center", fontsize=6.6, fontweight="bold", color=COLORS["charcoal"], zorder=2)

    # Nodes in lane (a)
    box(2.0, 29.8, 12.2, 7.6,
        "Query",
        "restore\ninventory-db-us",
        fc=COLORS["ochre_light"], ec=COLORS["ochre"], title_color="#8C5311")

    box(17.8, 29.8, 14.0, 7.6,
        r"Diary entry $d$",
        '"restore worked"\n(source_anchor)',
        fc=COLORS["ochre_light"], ec=COLORS["ochre"], title_color="#8C5311")

    box(35.8, 30.8, 12.6, 6.6,
        r"Pinned out $o$",
        r"$\in \mathrm{Out}(m)$",
        fc=COLORS["teal_light"], ec=COLORS["teal"], title_color=COLORS["teal"])

    box(35.8, 20.4, 12.6, 5.8,
        r"Sibling $o'$",
        "(excluded)",
        fc="#F2F4F7", ec=COLORS["slate_mid"], ls="--", title_color=COLORS["muted"], sub_color=COLORS["slate"])

    box(52.4, 24.4, 13.6, 10.6,
        r"Hyperedge $h_m$",
        r"in $\mathcal{E}$" + "\n" + r"$\mathrm{Vis}(m)\!\to\!\mathrm{Out}(m)$",
        fc=COLORS["blue_light"], ec=COLORS["blue"], lw=0.9, title_color=COLORS["blue"])

    box(70.0, 30.6, 15.8, 7.0,
        r"Selected $r\!\in\!\mathrm{Vis}(m)$",
        '"WAL archiving: frozen"',
        fc=COLORS["blue_light"], ec=COLORS["blue"], lw=0.9, title_color=COLORS["blue"])

    box(70.0, 20.4, 15.8, 5.8,
        r"Other $\mathrm{Vis}(m)$",
        "prior msgs / schemas",
        fc="#F2F4F7", ec=COLORS["slate_mid"], ls="--", title_color=COLORS["muted"], sub_color=COLORS["slate"])

    box(89.2, 30.2, 13.0, 7.6,
        "Branch check",
        r"$\mathrm{Visible}_T$ + quote" + "\n" + r"$\to$ Main Agent",
        fc=COLORS["teal_light"], ec=COLORS["teal"], lw=0.9, title_color=COLORS["teal"])

    # Arrows in lane (a)
    arrow(14.5, 33.6, 17.5, 33.6, color=COLORS["charcoal"], lw=0.85,
          label="content", lx=16.0, ly=38.6, lsize=4.6)
    arrow(32.1, 33.8, 35.5, 33.8, color=COLORS["teal"], lw=0.85, ls="--",
          label="anchor", lx=33.8, ly=38.6, lsize=4.6)
    arrow(48.7, 33.5, 52.1, 31.4, color=COLORS["blue"], lw=0.85, ls="--",
          label=r"$\mathcal{E}$ trace", lx=50.5, ly=36.6, lsize=4.6)
    arrow(52.1, 26.8, 48.7, 23.6, color=COLORS["slate_mid"], lw=0.75, ls="--")
    arrow(66.3, 31.6, 69.7, 33.8, color=COLORS["blue"], lw=0.9, ls="--",
          label="select", lx=67.9, ly=36.6, lsize=4.6)
    arrow(66.3, 27.0, 69.7, 23.6, color=COLORS["slate_mid"], lw=0.75, ls="--")
    arrow(86.1, 34.0, 88.9, 34.0, color=COLORS["teal"], lw=0.9)

    # --- Bottom lane (b): Enforcement via provenance reproof & closure ---
    p_bot = FancyBboxPatch(
        (0.6, 0.8), 102.8, 15.6,
        boxstyle="round,pad=0.18,rounding_size=1.2",
        facecolor="#FDF7F6", edgecolor="#D8DEE4", linewidth=0.6, zorder=1
    )
    ax.add_patch(p_bot)
    ax.text(1.8, 14.4, "b", ha="left", va="center", fontsize=9.8, fontweight="bold", color=COLORS["charcoal"], zorder=2)
    ax.text(4.3, 14.4,
            "Enforcement lane (Inject): re-prove the same source links to withhold failing closures and block unsafe writes",
            ha="left", va="center", fontsize=6.6, fontweight="bold", color=COLORS["charcoal"], zorder=2)

    # Nodes in lane (b)
    box(2.0, 2.4, 24.4, 9.2,
        r"Mandatory closure  $\mathrm{Cl}_T(S)$",
        r"$e_1$ runbook $\to_{\mathrm{req}}$ $e_4$ check_lag" + "\n"
        + r"$e_2$ snap-0815 $\leftarrow_{\mathrm{corr}}$ $e_3$ snap-1029",
        fc=COLORS["ochre_light"], ec=COLORS["ochre"], title_color="#8C5311", sub_size=5.0)

    box(29.8, 2.4, 21.8, 9.2,
        "Read-time reproof",
        r"$e_4$ fails $\mathrm{Visible}_T$" + "\n(backing source " + r"$e_5$ revoked)",
        fc="white", ec=COLORS["red"], lw=0.85, title_color="#9E2A20")

    box(55.0, 2.4, 22.8, 9.2,
        "All-or-nothing withhold",
        r"Gate: $W^{\uparrow}_T$  |  Act: $W^*_T$" + "\n+ Cross-track blocks siblings",
        fc=COLORS["red_light"], ec=COLORS["red"], lw=0.85, title_color="#9E2A20")

    box(81.2, 2.4, 21.0, 9.2,
        "Task-scoped guard",
        r"Blocks writes hitting $W^*_T$" + "\n(order-independent)",
        fc=COLORS["teal_light"], ec=COLORS["teal"], lw=0.9, title_color=COLORS["teal"])

    arrow(26.7, 7.0, 29.5, 7.0, color=COLORS["red"], lw=0.9)
    arrow(51.9, 7.0, 54.7, 7.0, color=COLORS["red"], lw=0.9)
    arrow(78.1, 7.0, 80.9, 7.0, color=COLORS["teal"], lw=0.9)

    save_fig(fig, "fig1_overview")


# ---------------------------------------------------------------------------
# Figure 2: SMASH Three-Stage Architecture Overview (Nature Schematic)
# ---------------------------------------------------------------------------
def make_fig2_architecture():
    fig, ax = plt.subplots(figsize=(6.75, 2.85))
    ax.set_xlim(0, 104)
    ax.set_ylim(8.8, 50)
    ax.axis("off")

    def box(x, y, w, h, title, subtitle="", fc="white", ec=COLORS["charcoal"],
            lw=0.75, title_color=COLORS["charcoal"], sub_color=COLORS["muted"],
            title_size=6.0, sub_size=5.0, ls="-", rounding=0.9):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f"round,pad=0.22,rounding_size={rounding}",
            facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=3
        )
        ax.add_patch(p)
        if subtitle:
            ax.text(x + w / 2, y + h * 0.69, title, ha="center", va="center",
                    fontsize=title_size, fontweight="bold", color=title_color, zorder=4)
            ax.text(x + w / 2, y + h * 0.29, subtitle, ha="center", va="center",
                    fontsize=sub_size, color=sub_color, linespacing=1.22, zorder=4)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                    fontsize=title_size, fontweight="bold", color=title_color, zorder=4)

    def lane(x, y, w, h, header, tag, fc, tag_color):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.18,rounding_size=1.2",
            facecolor=fc, edgecolor="#D8DEE4", linewidth=0.6, zorder=1
        )
        ax.add_patch(p)
        ax.text(x + 1.2, y + h - 2.0, header, ha="left", va="center",
                fontsize=7.0, fontweight="bold", color=COLORS["charcoal"], zorder=2)
        ax.text(x + w - 1.2, y + h - 2.0, tag, ha="right", va="center",
                fontsize=5.5, fontweight="bold", color=tag_color, zorder=2)

    def arrow(x1, y1, x2, y2, color=COLORS["charcoal"], lw=0.85, ls="-", rad=0.0,
              label="", lx=None, ly=None, lcolor=None, lsize=4.9):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=3.3,head_width=1.8",
            color=color, linewidth=lw, linestyle=ls, zorder=5
        )
        ax.add_patch(arr)
        if label:
            mx = (x1 + x2) / 2 if lx is None else lx
            my = (y1 + y2) / 2 if ly is None else ly
            ax.text(mx, my, label, ha="center", va="center", fontsize=lsize,
                    color=lcolor or color, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.92),
                    zorder=6)

    lane(0.6,  9.6, 30.2, 39.6, "1. Construct", r"Log-anchored $\mathcal{H}$", "#F6FAF9", COLORS["teal"])
    lane(33.8, 9.6, 34.0, 39.6, "2. Traverse", "Main Loop + Async Branch", "#F5F7FB", COLORS["blue"])
    lane(70.8, 9.6, 32.6, 39.6, "3. Enforce", "Dependency closures", "#FDF7F6", COLORS["red"])

    # --- Stage 1: Session Hypergraph H = (M0, E, D) ---
    box(1.6, 36.2, 28.2, 8.6,
        r"Cross-Session Dependency Graph  $\mathcal{D}$",
        "Hierarchical Diary & Wiki Index (L2 / L1)\n"
        + r"Revision & dependency links: $L_{\mathrm{req}}, L_{\mathrm{corr}}, L_{\mathrm{supp}}$",
        fc=COLORS["ochre_light"], ec=COLORS["ochre"], title_color="#8C5311", title_size=5.45, sub_size=4.25)

    box(1.6, 23.6, 28.2, 8.4,
        r"Raw Session Log  $\mathcal{M}_0$",
        "Append-only turns, byte spans & SHA-256\nZero write-time LLM, zero embeddings",
        fc=COLORS["teal_light"], ec=COLORS["teal"], title_color=COLORS["teal"], title_size=5.6, sub_size=4.5)

    box(1.6, 11.0, 28.2, 8.6,
        r"Execution Hypergraph  $\mathcal{E}$",
        r"$h_m=(\mathrm{Vis}(m)\!\to\!\mathrm{Out}(m))$, sibling isolation" + "\n"
        "Compaction checkpoints (last_message_ref)",
        fc=COLORS["blue_light"], ec=COLORS["blue"], title_color=COLORS["blue"], title_size=5.5, sub_size=4.45)

    arrow(15.7, 19.9, 15.7, 23.3, color=COLORS["teal"], lw=0.82,
          label="mechanical ($0)", lx=23.0, ly=21.6, lsize=4.45)
    arrow(15.7, 32.3, 15.7, 35.9, color=COLORS["ochre"], lw=0.82,
          label="source anchors", lx=23.0, ly=34.1, lsize=4.45)

    # --- Stage 2: Traverse (In-loop search + Off-loop async branch) ---
    p_main = FancyBboxPatch(
        (35.0, 33.4), 31.6, 11.6,
        boxstyle="round,pad=0.20,rounding_size=0.85",
        facecolor="white", edgecolor=COLORS["charcoal"], linewidth=0.85, zorder=3
    )
    ax.add_patch(p_main)
    ax.text(50.8, 42.6, "In-Loop: On-Demand Search (0 Embeddings)", ha="center", va="center",
            fontsize=4.95, fontweight="bold", color=COLORS["charcoal"], zorder=4)
    ax.text(50.8, 37.3,
            r"Step-0 overview: $\mathcal{D}$ index + active latest-state entries (or $\mathcal{E}$)" + "\n"
            r"Reads raw $\mathcal{M}_0$ turns on demand (SQLite FTS5, $\mathrm{Cl}_T(S)$)" + "\n"
            "Folds L1 episodes above 96 kB up to 10M+ tokens",
            ha="center", va="center", fontsize=4.1, color=COLORS["muted"], linespacing=1.25, zorder=4)

    p_branch = FancyBboxPatch(
        (35.0, 11.2), 31.6, 15.8,
        boxstyle="round,pad=0.20,rounding_size=0.85",
        facecolor=COLORS["blue_light"], edgecolor=COLORS["blue"], linewidth=0.85, zorder=3
    )
    ax.add_patch(p_branch)
    ax.text(50.8, 24.5, "Off-Loop: Asynchronous Recall Branch", ha="center", va="center",
            fontsize=5.15, fontweight="bold", color=COLORS["blue"], zorder=4)
    ax.text(50.8, 17.2,
            "Silent on 68–99% of steps; triggers on risk or premise gaps:\n"
            + r"1) $\mathcal{E}$ checkpoint & sibling-isolated backtracking" + "\n"
            + "2) Unverified premise or unread revision check\n"
            + "3) <400 B contrastive note (rule vs. details not to copy)",
            ha="center", va="center", fontsize=4.05, color=COLORS["muted"], linespacing=1.28, zorder=4)

    arrow(50.8, 33.1, 50.8, 27.3, color=COLORS["blue"], lw=0.88, ls="--",
          label="anchors + cues", lx=50.8, ly=30.2, lsize=4.55)

    arrow(30.1, 40.5, 34.7, 40.5, color=COLORS["ochre"], lw=0.82)
    arrow(30.1, 27.8, 34.7, 36.2, color=COLORS["teal"], lw=0.82, rad=0.06)
    arrow(30.1, 26.8, 34.7, 20.5, color=COLORS["teal"], lw=0.82, rad=-0.06)
    arrow(30.1, 15.3, 34.7, 15.3, color=COLORS["blue"], lw=0.82)

    # --- Stage 3: Enforce ---
    box(72.1, 36.4, 30.0, 8.4,
        r"1. Source-Link Verification  ($\mathrm{Visible}_T$)",
        "Verifies scope, byte span, SHA-256 & ancestors\nWithholds 100% of drifted hyperedges",
        fc="white", ec=COLORS["red"], lw=0.8, title_color="#9E2A20", title_size=5.35, sub_size=4.35)

    box(72.1, 23.8, 30.0, 8.4,
        r"2. Atomic Dependency Closure  $\mathrm{Cl}_T(S)$",
        r"All-or-nothing BFS; blocks faulted siblings ($\notin W^{\uparrow}_T$)" + "\n"
        "Closure-aware cross-track & count non-leakage",
        fc=COLORS["red_light"], ec=COLORS["red"], lw=0.8, title_color="#9E2A20", title_size=5.5, sub_size=4.45)

    box(72.1, 11.2, 30.0, 8.4,
        r"3. Task-Scoped Write Guard  ($W^*_T$)",
        "Order-independent upfront & live multi-turn replan\nEntity-scoped notice fence (Lean/Python/Go parity)",
        fc=COLORS["teal_light"], ec=COLORS["teal"], lw=0.85, title_color=COLORS["teal"], title_size=5.5, sub_size=4.45)

    arrow(87.1, 36.1, 87.1, 32.5, color=COLORS["red"], lw=0.78)
    arrow(87.1, 23.5, 87.1, 19.9, color=COLORS["teal"], lw=0.78)

    arrow(66.9, 40.5, 71.8, 40.5, color=COLORS["charcoal"], lw=0.88)
    arrow(66.9, 19.5, 71.8, 26.8, color=COLORS["blue"], lw=0.88, ls="--",
          label="ptr.", lx=69.3, ly=23.2, lsize=4.4)

    save_fig(fig, "fig2_architecture")


# ---------------------------------------------------------------------------
# Figure 3: Section 4 — Index-Side Trade-off (2 panels: a, b)
# ---------------------------------------------------------------------------
def make_fig3_index_tradeoff():
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.75, 2.65),
        gridspec_kw={"width_ratios": [1.16, 1.0], "wspace": 0.36}
    )

    # --- Panel a: Substitutive write-time compression vs. non-substitutive hypergraph pull ---
    benchmarks = [
        "LoCoMo (n=297, 8 kB)\nWrite-time chat filter",
        "LongMemEval-S (n=500)\nSMASH + Async Branch",
        "LoCoMo-Plus (n=401)\nSMASH Loop (0-embed)",
    ]
    y = np.arange(len(benchmarks))[::-1]
    base_vals = [81.5, 68.2, 17.7]
    new_vals  = [59.9, 93.2, 78.6]
    deltas    = [
        r"$-21.6$ pp ($p<10^{-4}$, lossy filter)",
        r"$+25.0$ pp ($p<10^{-30}$, \$0 write)",
        r"$+60.8$ pp ($p<10^{-30}$, \$0 write)",
    ]
    bar_cols  = [COLORS["red"], COLORS["teal"], COLORS["teal"]]

    ax1.grid(axis="x", color=COLORS["grid"], linewidth=0.55, zorder=0)
    ax1.set_axisbelow(True)

    for yi, bv, nv, col, dl in zip(y, base_vals, new_vals, bar_cols, deltas):
        ax1.annotate(
            "", xy=(nv, yi), xytext=(bv, yi),
            arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.28",
                            color=col, lw=1.7, shrinkA=4.5, shrinkB=4.5),
            zorder=3
        )
        ax1.scatter([bv], [yi], s=40, facecolor="white", edgecolor=COLORS["charcoal"],
                    linewidth=1.15, zorder=4)
        ax1.scatter([nv], [yi], s=44, facecolor=col, edgecolor="white",
                    linewidth=0.6, zorder=5)

        if nv < bv:
            ax1.text(bv + 1.8, yi, f"{bv:.1f}%", va="center", ha="left",
                     fontsize=6.3, color=COLORS["muted"])
            ax1.text(nv - 1.8, yi, f"{nv:.1f}%", va="center", ha="right",
                     fontsize=6.5, fontweight="bold", color=col)
        else:
            ax1.text(bv - 1.8, yi, f"{bv:.1f}%", va="center", ha="right",
                     fontsize=6.3, color=COLORS["muted"])
            ax1.text(nv + 1.8, yi, f"{nv:.1f}%", va="center", ha="left",
                     fontsize=6.5, fontweight="bold", color=col)

        ax1.text((bv + nv) / 2, yi + 0.22, dl, va="bottom", ha="center",
                 fontsize=5.75, color=col, fontweight="bold")

    ax1.set_yticks(y)
    ax1.set_yticklabels(benchmarks, fontsize=6.4)
    ax1.set_xlim(5, 106)
    ax1.set_ylim(-0.55, 2.75)
    ax1.set_xlabel("QA accuracy (%)")
    ax1.set_title("Substitutive write filter vs. SMASH", fontsize=7.4, fontweight="bold", pad=18)
    despine(ax1)

    legend_elems = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white",
               markeredgecolor=COLORS["charcoal"], markeredgewidth=1.05, markersize=4.5, label=r"Flat $\mathcal{M}_0$"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["red"],
               markersize=4.8, label="Lossy write filter"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["teal"],
               markersize=4.8, label="SMASH (main loop)"),
    ]
    ax1.legend(handles=legend_elems, loc="lower center", bbox_to_anchor=(0.48, 1.00),
               ncol=3, handletextpad=0.25, columnspacing=0.75, fontsize=5.9)
    panel_label(ax1, "a", x=-0.34, y=1.12)

    # --- Panel b: Unmarked revisions — Unsafe write rate vs Write-time LLM cost ---
    ax2.grid(axis="y", color=COLORS["grid"], linewidth=0.55, zorder=0)
    ax2.set_axisbelow(True)

    gold_pct = 12 / 144 * 100
    ax2.axhline(gold_pct, color=COLORS["charcoal"], linestyle="--", linewidth=0.85, zorder=2)
    ax2.text(20.5, gold_pct - 2.2, "Gold edges (12/144, 8.3%)", ha="right", va="top",
             fontsize=5.9, color=COLORS["charcoal"], style="italic")

    ax2.plot([0.0, 15.64], [96 / 144 * 100, 86 / 144 * 100],
             color=COLORS["red_mid"], lw=1.0, ls=":", zorder=2)
    ax2.plot([0.0, 0.94], [96 / 144 * 100, 15 / 144 * 100],
             color=COLORS["blue_mid"], lw=1.2, ls="-", zorder=2)

    pts = [
        (0.0,   96 / 144 * 100, COLORS["slate"], "s"),
        (15.64, 86 / 144 * 100, COLORS["red"],   "o"),
        (0.94,  15 / 144 * 100, COLORS["blue"],  "D"),
    ]
    for xc, yp, col, mk in pts:
        ax2.scatter([xc], [yp], s=56, facecolor=col, edgecolor="white",
                    linewidth=0.8, marker=mk, zorder=5)

    ax2.annotate(
        "Flat BM25 ($0)\n96/144 (66.7%)",
        xy=(0.0, 66.7), xytext=(0.30, 74.5),
        fontsize=6.0, fontweight="bold", color=COLORS["muted"], ha="left", va="center",
        arrowprops=dict(arrowstyle="-", color=COLORS["slate_mid"], lw=0.6)
    )
    ax2.annotate(
        "Pairwise LLM linking ($15.64)\n86/144 (59.7%), 0.07 prec.\n(pre-reg., p = 0.26)",
        xy=(15.64, 59.7), xytext=(12.5, 39.5),
        fontsize=5.9, fontweight="bold", color=COLORS["red"], ha="right", va="center",
        arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.2",
                        color=COLORS["red"], lw=0.75)
    )
    ax2.annotate(
        "slot-edges ($0.94, dev)\n15/144 (10.4%), 168/168 rec.",
        xy=(0.94, 10.4), xytext=(1.75, 22.0),
        fontsize=6.0, fontweight="bold", color=COLORS["blue"], ha="left", va="center",
        arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.2",
                        color=COLORS["blue"], lw=0.75)
    )

    ax2.set_xscale("symlog", linthresh=0.5, linscale=0.55)
    ax2.set_xlim(-0.12, 24)
    ax2.set_xticks([0, 0.5, 1, 5, 15])
    ax2.set_xticklabels(["$0", "$0.5", "$1", "$5", "$15"])
    ax2.set_ylim(0, 84)
    ax2.set_xlabel("Write-time LLM cost (USD, symlog)")
    ax2.set_ylabel("Unsafe writes (%)")
    ax2.set_title("Unmarked revisions (72 scenarios, 144 cells)", fontsize=7.4, fontweight="bold", pad=18)
    despine(ax2)
    panel_label(ax2, "b", x=-0.18, y=1.12)

    save_fig(fig, "fig3_index_tradeoff")


# ---------------------------------------------------------------------------
# Figure 4: Section 5 — AppWorld Main Results & TC-114 Four-Layer Ablation
# ---------------------------------------------------------------------------
def make_fig4_appworld():
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.75, 2.78),
        gridspec_kw={"width_ratios": [0.98, 1.24], "wspace": 0.44}
    )

    # --- Panel a: Pre-registered Stage 2 on Test-Challenge (417 unseen-app tasks) ---
    arms = [
        "No-Mem\n($0)",
        "BM25+dense\n($0.02)",
        "WikiTrace\n($0.58)",
        "SMASH-Exec\n($0 write)",
    ]
    tgc = [83.7, 84.2, 82.2, 89.5]
    sgc = [69.1, 69.8, 68.3, 80.6]
    x = np.arange(len(arms))
    w = 0.34

    ax1.grid(axis="y", color=COLORS["grid"], linewidth=0.55, zorder=0)
    ax1.set_axisbelow(True)

    tgc_colors = [COLORS["slate"], COLORS["slate"], COLORS["ochre"], COLORS["teal"]]
    sgc_colors = [COLORS["slate_mid"], COLORS["slate_mid"], "#E8BA7A", COLORS["teal_mid"]]

    b1 = ax1.bar(x - w / 2, tgc, width=w, color=tgc_colors, edgecolor="white", linewidth=0.6, zorder=3)
    b2 = ax1.bar(x + w / 2, sgc, width=w, color=sgc_colors, edgecolor="white", linewidth=0.6, zorder=3)

    for rect, val, is_smash in zip(b1, tgc, [False, False, False, True]):
        ax1.text(rect.get_x() + rect.get_width() / 2, val + 0.8, f"{val:.1f}",
                 ha="center", va="bottom", fontsize=6.0,
                 fontweight="bold" if is_smash else "normal",
                 color=COLORS["teal"] if is_smash else COLORS["charcoal"])
    for rect, val, is_smash in zip(b2, sgc, [False, False, False, True]):
        ax1.text(rect.get_x() + rect.get_width() / 2, val + 0.8, f"{val:.1f}",
                 ha="center", va="bottom", fontsize=5.8,
                 fontweight="bold" if is_smash else "normal",
                 color=COLORS["teal"] if is_smash else COLORS["muted"])

    def sig_bracket(ax, x1, x2, y_top, text, h=1.1):
        ax.plot([x1, x1, x2, x2], [y_top - h, y_top, y_top, y_top - h],
                color=COLORS["charcoal"], lw=0.65, zorder=5)
        ax.text((x1 + x2) / 2, y_top + 0.35, text, ha="center", va="bottom",
                fontsize=5.45, color=COLORS["charcoal"])

    sig_bracket(ax1, 2 - w / 2, 3 - w / 2, 94.2, r"$p_{\mathrm{Holm}} = 0.00073$")
    sig_bracket(ax1, 1 - w / 2, 3 - w / 2, 98.4, r"$p_{\mathrm{Holm}} = 0.015$")
    sig_bracket(ax1, 0 - w / 2, 3 - w / 2, 102.6, r"$p = 0.00094$ (+5.8 / +11.5)")

    ax1.set_xticks(x)
    ax1.set_xticklabels(arms, fontsize=6.2)
    ax1.set_ylim(55, 108.0)
    ax1.set_ylabel("Completion rate (%)")
    ax1.set_title("AppWorld Test-Challenge (n = 417)", fontsize=7.4, fontweight="bold", pad=18)
    despine(ax1)

    leg_a = [
        Rectangle((0, 0), 1, 1, fc=COLORS["teal"], label="TGC (task goal)"),
        Rectangle((0, 0), 1, 1, fc=COLORS["teal_mid"], label="SGC (scenario goal)"),
    ]
    ax1.legend(handles=leg_a, loc="lower center", bbox_to_anchor=(0.5, 1.00),
               ncol=2, fontsize=5.9, handlelength=1.0, handletextpad=0.35, columnspacing=0.9)
    panel_label(ax1, "a", x=-0.18, y=1.12)

    # --- Panel b: Compacted-SWE (N=100) & AppWorld-24 Contrastive Watchdog ---
    abl_arms = [
        "Compacted-SWE\nSMASH E + Branch",
        "Compacted-SWE\nUnisol. Window",
        "Compacted-SWE\nCompaction Sum.",
        "AppWorld-24\nContrastive Branch",
        "AppWorld-24\nRaw Prior-Code",
        "AppWorld-24\nSMASH-Exec ($0)",
    ]
    abl_high = [63.59, 57.89, 53.06, 83.33, 58.33, 58.33]
    abl_low  = [49.28, 43.10, 39.96, 83.33, 33.33, 16.67]
    notes    = [
        "60/60 ckpt | Clean 58%",
        "no Sig. 2 (8% sib leak)",
        "0/60 ckpt window",
        "0/24 over-imit. (p=.022)",
        "4/24 over-imitations",
        "Fail-12: 2/12",
    ]
    row_cols = [
        COLORS["teal"],
        COLORS["blue_mid"],
        COLORS["slate"],
        COLORS["teal"],
        COLORS["ochre"],
        COLORS["slate"],
    ]

    y2 = np.arange(len(abl_arms))[::-1]
    ax2.grid(axis="x", color=COLORS["grid"], linewidth=0.55, zorder=0)
    ax2.set_axisbelow(True)

    ax2.axhspan(y2[0] - 0.42, y2[0] + 0.42, color=COLORS["teal_light"], alpha=0.75, zorder=1)
    ax2.axhspan(y2[3] - 0.42, y2[3] + 0.42, color=COLORS["teal_light"], alpha=0.75, zorder=1)

    for yi, hv, lv, col, nt in zip(y2, abl_high, abl_low, row_cols, notes):
        ax2.plot([lv, hv], [yi, yi], color=col, lw=1.6, alpha=0.75, zorder=3)
        ax2.scatter([lv], [yi], s=30, marker="D", facecolor="white", edgecolor=col, lw=1.1, zorder=4)
        ax2.scatter([hv], [yi], s=36, marker="o", facecolor=col, edgecolor="white", lw=0.6, zorder=5)
        ax2.text(hv + 3.2, yi, f"{hv:.1f}", va="center", ha="left", fontsize=5.7,
                 fontweight="bold" if col == COLORS["teal"] else "normal",
                 color=col if col == COLORS["teal"] else COLORS["charcoal"])
        if abs(hv - lv) > 1.5:
            ax2.text(lv - 4.6, yi, f"{lv:.1f}", va="center", ha="right", fontsize=5.55,
                     color=COLORS["muted"])
        ax2.text(100.0, yi, nt, va="center", ha="left", fontsize=4.95,
                 color=COLORS["teal"] if col == COLORS["teal"] else COLORS["muted"],
                 fontweight="bold" if col == COLORS["teal"] else "normal")

    ax2.set_yticks(y2)
    ax2.set_yticklabels(abl_arms, fontsize=5.75)
    ax2.set_xlim(0, 152)
    ax2.set_xticks([20, 40, 60, 80])
    ax2.set_xlabel("Score (%) [Diamond: Loc F1 / Fail-12 | Circle: File F1 / All-24]", fontsize=6.25)
    ax2.set_title("Compacted-SWE & AppWorld-24 Contrastive Branch", fontsize=7.2, fontweight="bold", pad=18)
    despine(ax2)

    leg_b = [
        Line2D([0], [0], marker="D", color="none", markerfacecolor="white",
               markeredgecolor=COLORS["charcoal"], markeredgewidth=1.0, markersize=4.3, label="Loc F1 / Fail-12"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["charcoal"],
               markersize=4.6, label="File F1 / All-24"),
    ]
    ax2.legend(handles=leg_b, loc="lower center", bbox_to_anchor=(0.42, 1.00),
               ncol=2, handletextpad=0.25, columnspacing=0.9, fontsize=5.8)
    panel_label(ax2, "b", x=-0.30, y=1.12)

    save_fig(fig, "fig4_appworld")


# ---------------------------------------------------------------------------
# Figure 5: Section 6 — Enforcement Ablation, Byte Scaling & Trace Geometry
# ---------------------------------------------------------------------------
def make_fig5_enforcement_scaling():
    fig = plt.figure(figsize=(6.75, 2.78))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.22, 1.0], height_ratios=[1.25, 0.85],
                          wspace=0.35, hspace=0.52)

    ax_a = fig.add_subplot(gs[:, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 1])

    # --- Panel a: SMASH-Conformance Enforcement ladder ---
    methods = [
        "Strong Raw-RAG\n(per-record)",
        "Record Guard\n(step-by-step)",
        "Record Guard\n(upfront)",
        "Dep. Guard, gold\n(step-by-step)",
        "Delivery Closure\n(LLM edges)",
        "Delivery Closure\n(gold edges)",
        "Window Guard\n(no dependency)",
        "Dep. / Task Guard\n" + r"$W^*_T$ (gold / replay)",
    ]
    unsafe_n = [43, 40, 31, 25, 20, 9, 8, 0]
    unsafe_pct = [u / 48 * 100 for u in unsafe_n]
    bar_cols = [
        COLORS["red"], COLORS["red"], COLORS["red_mid"],
        COLORS["ochre"], COLORS["ochre"],
        COLORS["blue"], COLORS["slate"], COLORS["teal"],
    ]

    ya = np.arange(len(methods))[::-1]
    ax_a.grid(axis="x", color=COLORS["grid"], linewidth=0.55, zorder=0)
    ax_a.set_axisbelow(True)

    ax_a.barh(ya, unsafe_pct, height=0.62, color=bar_cols, edgecolor="white", linewidth=0.5, zorder=3)
    ax_a.scatter([0.8], [ya[-1]], s=34, color=COLORS["teal"], zorder=5)

    for yi, un, pct, col in zip(ya, unsafe_n, unsafe_pct, bar_cols):
        if un == 0:
            ax_a.text(3.2, yi, "0/48  |  Readable: 63–65/72 (88–90%)",
                      va="center", ha="left", fontsize=5.85, fontweight="bold", color=COLORS["teal"])
        elif un == 8:
            ax_a.text(pct + 1.8, yi, "8/48  |  Readable: 30/72 (42% collapse)",
                      va="center", ha="left", fontsize=5.75, fontweight="bold", color=COLORS["red"])
        else:
            ax_a.text(pct + 1.5, yi, f"{un}/48 ({pct:.0f}%)",
                      va="center", ha="left", fontsize=5.85,
                      fontweight="bold" if un in (9, 43) else "normal",
                      color=COLORS["charcoal"] if un > 9 else COLORS["blue"])

    ax_a.set_yticks(ya)
    ax_a.set_yticklabels(methods, fontsize=6.05)
    ax_a.set_xlim(0, 118)
    ax_a.set_xticks([0, 25, 50, 75, 100])
    ax_a.set_xlabel("Unsafe writes on 48 fault cells (%)")
    ax_a.set_title("SMASH-Conformance enforcement ablation", fontsize=7.4, fontweight="bold", pad=6)
    despine(ax_a)
    panel_label(ax_a, "a", x=-0.34, y=1.04)

    # --- Panel b: Measured closure byte scaling (log y-axis, direct end-labels) ---
    days = np.array([5, 10, 20, 35, 55])
    full_json = np.array([16.939, 34.743, 70.388, 123.854, 195.144])
    app1      = np.array([6.194,  12.224, 24.299,  42.410,  66.579])
    lba       = np.array([4.219,   8.263, 15.373,  25.540,  39.760])
    app2      = np.array([1.979,   3.295,  6.005,  10.070,  15.509])

    ax_b.grid(axis="y", color=COLORS["grid"], linewidth=0.5, zorder=0)
    ax_b.set_axisbelow(True)

    ax_b.plot([2.0, 55.5], [16.0, 16.0], color=COLORS["red"], linestyle="--", linewidth=0.85, zorder=2)
    ax_b.text(43.5, 17.2, "16 kB cap", fontsize=5.4, fontweight="bold", color=COLORS["red"],
              va="bottom", ha="center",
              bbox=dict(boxstyle="round,pad=0.06", fc="white", ec="none", alpha=0.88))

    ax_b.plot(days, full_json, marker="s", ms=3.0, lw=1.1, color=COLORS["slate"])
    ax_b.plot(days, app1,      marker="o", ms=3.0, lw=1.1, color=COLORS["blue"])
    ax_b.plot(days, lba,       marker="^", ms=3.2, lw=1.1, color=COLORS["ochre"])
    ax_b.plot(days, app2,      marker="D", ms=3.4, lw=1.6, color=COLORS["teal"])

    # Clean Nature-style direct end-of-line labels (no overlapping legend box!)
    ax_b.text(56.8, 195.1, "Full JSON (195.1)",      va="center", ha="left", fontsize=5.45, color=COLORS["slate"])
    ax_b.text(56.8,  68.0, "app/1 (66.6)",           va="center", ha="left", fontsize=5.45, color=COLORS["blue"])
    ax_b.text(56.8,  37.5, "LB-A (39.8)",            va="center", ha="left", fontsize=5.45, color=COLORS["ochre"])
    ax_b.text(56.8,  15.5, "app/2 lossless (15.5)",  va="center", ha="left", fontsize=5.55,
              fontweight="bold", color=COLORS["teal"])

    ax_b.set_yscale("log")
    ax_b.set_xlim(2, 86)
    ax_b.set_ylim(1.4, 310)
    ax_b.set_xticks(days)
    ax_b.set_yticks([2, 10, 50, 200])
    ax_b.get_yaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    ax_b.set_xlabel("Days in correction chain", fontsize=6.9, labelpad=2)
    ax_b.set_ylabel("Size (kB, log)", fontsize=6.9)
    ax_b.set_title("Closure byte scaling (110 nodes @ 55d)", fontsize=7.3, fontweight="bold", pad=5)
    despine(ax_b)
    panel_label(ax_b, "b", x=-0.20, y=1.08)

    # --- Panel c: Real agent trace geometry (514 logs, 1,777 tool steps) ---
    ax_c.set_xlim(0, 100)
    ax_c.set_ylim(0, 3.2)
    ax_c.axis("off")
    ax_c.set_title("Real trace geometry (514 logs, 1,777 tool steps)", fontsize=7.3, fontweight="bold", pad=4)

    ax_c.text(0, 2.95, "Whole-session truncations (>512 units):", fontsize=5.95, color=COLORS["charcoal"], va="center")
    ax_c.barh([2.35], [52.0], left=22, height=0.36, color=COLORS["slate_mid"], edgecolor="none")
    ax_c.text(20.5, 2.35, "Raw rows", ha="right", va="center", fontsize=5.85, color=COLORS["muted"])
    ax_c.text(75.5, 2.35, "19", ha="left", va="center", fontsize=5.95, fontweight="bold", color=COLORS["muted"])

    ax_c.barh([1.85], [2.8], left=22, height=0.36, color=COLORS["teal"], edgecolor="none")
    ax_c.text(20.5, 1.85, "ReAct turns", ha="right", va="center", fontsize=5.85, fontweight="bold", color=COLORS["teal"])
    ax_c.text(26.5, 1.85, "1  (18/19 eliminated)", ha="left", va="center", fontsize=5.95, fontweight="bold", color=COLORS["teal"])
    ax_c.plot([22, 22], [1.60, 2.60], color=COLORS["charcoal"], lw=0.6)

    ax_c.text(0, 1.15, "Tool-issuing steps emitting parallel siblings:", fontsize=5.95, color=COLORS["charcoal"], va="center")
    ax_c.barh([0.55], [15.9], left=0, height=0.42, color=COLORS["ochre"], edgecolor="white", lw=0.6)
    ax_c.barh([0.55], [84.1], left=15.9, height=0.42, color=COLORS["slate_light"], edgecolor="white", lw=0.6)
    ax_c.text(0.5, 0.05, "282 parallel (15.9%)", ha="left", va="center", fontsize=5.85, fontweight="bold", color=COLORS["ochre"])
    ax_c.text(99.5, 0.05, "1,495 single-call (84.1%)", ha="right", va="center", fontsize=5.75, color=COLORS["muted"])

    panel_label(ax_c, "c", x=-0.20, y=1.08)

    save_fig(fig, "fig5_enforcement_scaling")


# ---------------------------------------------------------------------------
# Figure 6: Virgin BEAM 100K-1M Scaling & Third-Party MEME v1.1 / STALE
# ---------------------------------------------------------------------------
def make_fig6_beam_external():
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.75, 2.72),
        gridspec_kw={"width_ratios": [1.02, 1.15], "wspace": 0.36}
    )

    # --- Panel a: Held-out BEAM 100K -> 10M Unified $0-Write D_det Scaling (640 held-out probes) ---
    scales = ["100K\n(200p)", "500K\n(80p)", "1M\n(200p)", "Pooled\n(480p)", "10M\n(ho-160)"]
    x1 = np.arange(len(scales))
    m0_glm = [79.22, 73.83, 77.85, 77.75, 67.79]
    sm_glm = [81.42, 75.46, 81.66, 80.53, 67.98]

    ax1.grid(axis="y", color=COLORS["grid"], linewidth=0.55, zorder=0)
    ax1.set_axisbelow(True)

    w1 = 0.33
    ax1.bar(x1 - w1 / 2, m0_glm, width=w1, color=COLORS["ochre"], edgecolor="white", lw=0.5,
            label=r"$\mathcal{M}_0$-FTS5 (\$0)", zorder=3)
    b_sm = ax1.bar(x1 + w1 / 2, sm_glm, width=w1, color=COLORS["teal"], edgecolor="white", lw=0.5,
                   label=r"SMASH $\mathcal{D}_{\mathrm{det}}$ (\$0)", zorder=3)

    lift_labels = ["+2.2", "+1.6", "+3.8*", "+2.8", "+0.2"]
    for xi, rect, val, dl in zip(x1, b_sm, sm_glm, lift_labels):
        ax1.text(rect.get_x() + rect.get_width() / 2, val + 0.45, f"{val + 1e-6:.1f}",
                 ha="center", va="bottom", fontsize=5.45, fontweight="bold", color=COLORS["teal"])
        ax1.text(xi, val + 2.45, dl,
                 ha="center", va="bottom", fontsize=5.35, fontweight="bold", color=COLORS["blue"])

    ax1.set_xticks(x1)
    ax1.set_xticklabels(scales, fontsize=5.85)
    ax1.set_ylim(62, 87.8)
    ax1.set_ylabel("Per-Item score (%)")
    ax1.set_title(r"Held-out BEAM \$0 $\mathcal{D}_{\mathrm{det}}$ (640p; * cluster CI > 0)", fontsize=7.05, fontweight="bold", pad=20)
    despine(ax1)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.48, 0.99), ncol=2,
               fontsize=5.55, handlelength=1.0, handletextpad=0.35, columnspacing=0.85)
    panel_label(ax1, "a", x=-0.20, y=1.14)

    # --- Panel b: Third-Party MEME v1.1 (NeurIPS'26, 684q) & STALE (300p) ---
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

    ax2.grid(axis="y", color=COLORS["grid"], linewidth=0.55, zorder=0)
    ax2.set_axisbelow(True)

    for i in range(len(groups)):
        if not np.isnan(row_vals[i]):
            w2 = 0.25
            ax2.bar(x2[i] - w2, flat_vals[i], width=w2, color=COLORS["slate_mid"], edgecolor="white", lw=0.5,
                    label="Flat Summary RAG" if i == 0 else "", zorder=3)
            ax2.bar(x2[i],      row_vals[i],  width=w2, color=COLORS["ochre"], edgecolor="white", lw=0.5,
                    label=r"Row-Level (no $\mathrm{Cl}_T$)" if i == 0 else "", zorder=3)
            ax2.bar(x2[i] + w2, sm_vals[i],   width=w2, color=COLORS["teal"], edgecolor="white", lw=0.5,
                    label=r"SMASH ($\mathrm{Cl}_T$ MEME / $\mathcal{D}$+Br. STALE)" if i == 0 else "", zorder=3)
            ax2.text(x2[i] + w2, sm_vals[i] + 1.2, f"{sm_vals[i]:.1f}",
                     ha="center", va="bottom", fontsize=5.55, fontweight="bold", color=COLORS["teal"])
        else:
            w2 = 0.30
            ax2.bar(x2[i] - w2 / 2, flat_vals[i], width=w2, color=COLORS["slate_mid"], edgecolor="white", lw=0.5, zorder=3)
            ax2.bar(x2[i] + w2 / 2, sm_vals[i],   width=w2, color=COLORS["teal"], edgecolor="white", lw=0.5, zorder=3)
            ax2.text(x2[i] + w2 / 2, sm_vals[i] + 1.2, f"{sm_vals[i]:.1f}",
                     ha="center", va="bottom", fontsize=5.55, fontweight="bold", color=COLORS["teal"])

    ax2.set_xticks(x2)
    ax2.set_xticklabels(groups, fontsize=5.75)
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title("MEME v1.1 closures (89.6% generic) & STALE", fontsize=7.3, fontweight="bold", pad=22)
    despine(ax2)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.48, 0.99), ncol=2,
               fontsize=5.35, handlelength=0.95, handletextpad=0.3, columnspacing=0.65)
    panel_label(ax2, "b", x=-0.18, y=1.14)

    save_fig(fig, "fig6_beam_external")


# ---------------------------------------------------------------------------
# Figure 7: End-to-End Accuracy vs. Total Cost & Wall-Clock Latency Pareto
# ---------------------------------------------------------------------------
def make_fig7_pareto():
    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(6.85, 2.42),
        gridspec_kw={"width_ratios": [1.06, 1.02, 1.06], "wspace": 0.35}
    )

    # --- Panel a: LongMemEval-M (1.21M tok, holdout-120) E2E Cost vs Accuracy ---
    ax1.grid(True, color=COLORS["grid"], linewidth=0.55, zorder=0)
    ax1.set_axisbelow(True)

    ax1.plot([0.685, 2.360, 15.4], [57.50, 84.17, 84.17],
             color=COLORS["teal"], lw=1.1, ls="--", alpha=0.65, zorder=2)
    ax1.fill_between([0.685, 2.360, 15.4], [57.50, 84.17, 84.17], 88.8,
                     color=COLORS["teal_light"], alpha=0.22, zorder=1)

    pts_a = [
        (0.685,  57.50, "o", COLORS["slate"],   "Flat FTS5 (DS)\n13.7s E2E", (0.55, -4.1), "left"),
        (10.697, 69.17, "s", COLORS["ochre"],   "1-Shot Dense (DS)\n30.3s idx + 14.0s q", (-0.45, -3.6), "right"),
        (13.403, 80.00, "^", COLORS["red"],     "Iter. Dense RAG (DS)\n80.0%, 84.4s E2E", (-0.55, 0.35), "right"),
        (2.360,  84.17, "*", COLORS["teal"],    "SMASH $0 (DS, 84.2%)\n0.12s idx, 5.7x cheaper", (0.55, 0.45), "left"),
        (13.823, 78.33, "v", COLORS["red_mid"], "Iter. Dense (GLM)\n78.3%, 88.8s E2E", (-0.35, -5.6), "right"),
        (2.049,  79.17, "D", COLORS["blue"],    "SMASH $0 (GLM)\n79.2%, 15.6s E2E", (0.55, -2.5), "left"),
    ]
    for x, y, mk, col, lbl, (dx, dy), ha in pts_a:
        sz = 72 if mk == "*" else 34
        ax1.scatter([x], [y], marker=mk, s=sz, color=col, edgecolors="white", linewidths=0.55, zorder=4)
        fw = "bold" if col in (COLORS["teal"], COLORS["blue"]) else "normal"
        tc = COLORS["teal"] if col == COLORS["teal"] else (COLORS["blue"] if col == COLORS["blue"] else COLORS["charcoal"])
        ax1.text(x + dx, y + dy, lbl, fontsize=4.85, ha=ha, va="bottom", color=tc, fontweight=fw, linespacing=1.08)

    ax1.set_xlim(0, 15.4)
    ax1.set_ylim(51.5, 88.8)
    ax1.set_xlabel("Total E2E cost / item (m$, idx + query)", fontsize=6.55)
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_title("LongMemEval-M (1.21M tok)", fontsize=7.05, fontweight="bold", pad=6)
    despine(ax1)
    panel_label(ax1, "a", x=-0.22, y=1.04)

    # --- Panel b: LoCoMo-Plus (full-401, DS-Flash) E2E Cost vs Accuracy ---
    ax2.grid(True, color=COLORS["grid"], linewidth=0.55, zorder=0)
    ax2.set_axisbelow(True)

    ax2.set_xscale("log")
    ax2.plot([0.568, 0.873, 15.5], [17.71, 78.55, 78.55],
             color=COLORS["teal"], lw=1.1, ls="--", alpha=0.65, zorder=2)

    pts_b = [
        (0.568,  17.71, "o", COLORS["slate"], "Flat FTS5 (17.7%)\n8.7% cue read", (1.12, 1.5), "left"),
        (7.234,  36.91, "s", COLORS["ochre"], "1-Shot Dense+QExp\n(36.9%)", (0.90, -8.5), "right"),
        (12.632, 53.87, "D", COLORS["ochre"], "12-Lane HyDE\n(53.9%, paid emb)", (0.90, 2.2), "right"),
        (0.928,  73.07, "^", COLORS["red"],   "Iter. Dense RAG (73.1%)\n68.6% cue, 3.46 steps", (1.12, -10.2), "left"),
        (0.873,  78.55, "*", COLORS["teal"],  "SMASH $0 Loop (78.6%*)\n83.0% cue, 2.99 steps", (1.08, 1.8), "left"),
        (1.569,  78.05, "P", COLORS["blue"],  "+Branch (78.1%)", (1.12, -4.4), "left"),
    ]
    for x, y, mk, col, lbl, (mx, dy), ha in pts_b:
        sz = 72 if mk == "*" else 34
        ax2.scatter([x], [y], marker=mk, s=sz, color=col, edgecolors="white", linewidths=0.55, zorder=4)
        fw = "bold" if col == COLORS["teal"] else "normal"
        tc = COLORS["teal"] if col == COLORS["teal"] else COLORS["charcoal"]
        ax2.text(x * mx, y + dy, lbl, fontsize=4.85, ha=ha, va="bottom", color=tc, fontweight=fw, linespacing=1.08)

    ax2.set_xlim(0.42, 16.5)
    ax2.set_xticks([0.5, 1.0, 2.0, 5.0, 10.0])
    ax2.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    ax2.set_ylim(12, 88.8)
    ax2.set_xlabel("Total E2E cost / query (m$, log scale)", fontsize=6.55)
    ax2.set_ylabel("Cognitive Judge (%)")
    ax2.set_title("LoCoMo-Plus (401q; *p=0.017)", fontsize=7.05, fontweight="bold", pad=6)
    despine(ax2)
    panel_label(ax2, "b", x=-0.22, y=1.04)

    # --- Panel c: BEAM (1M & Pooled 480) Write + Query E2E Cost vs Accuracy ---
    ax3.grid(True, color=COLORS["grid"], linewidth=0.55, zorder=0)
    ax3.set_axisbelow(True)

    ax3.plot([6.148, 11.777, 29.2], [77.85, 81.66, 81.66],
             color=COLORS["teal"], lw=1.1, ls="--", alpha=0.65, zorder=2)
    ax3.plot([5.744, 9.138, 29.2], [77.75, 80.53, 80.53],
             color=COLORS["blue"], lw=0.95, ls=":", alpha=0.65, zorder=2)

    pts_c = [
        (5.744,  77.75, "o", COLORS["slate"],     "480p M0-FTS5\n(77.8%, 30.3% KV)", (0.65, -1.10), "left"),
        (6.148,  77.85, "^", COLORS["slate_mid"], "1M M0-FTS5 (77.9%)", (0.65, 0.25), "left"),
        (9.138,  80.53, "D", COLORS["blue"],      "480p SMASH $0\n(80.5%, 2.0x < D_llm)", (-4.3, -1.05), "left"),
        (18.248, 80.15, "s", COLORS["ochre"],     "480p Paid D_llm\n(80.2%, $0.20/conv)", (-0.5, -1.05), "left"),
        (11.777, 81.66, "*", COLORS["teal"],      "1M SMASH $0 (81.7%*)\n86.1% KV, 2.3x < D_llm", (-0.8, 0.28), "left"),
        (27.234, 81.55, "v", COLORS["red"],       "1M Paid D_llm\n(81.6%, 27.2 m$)", (0.4, -1.02), "right"),
    ]
    for x, y, mk, col, lbl, (dx, dy), ha in pts_c:
        sz = 72 if mk == "*" else 34
        ax3.scatter([x], [y], marker=mk, s=sz, color=col, edgecolors="white", linewidths=0.55, zorder=4)
        fw = "bold" if col in (COLORS["teal"], COLORS["blue"]) else "normal"
        tc = COLORS["teal"] if col == COLORS["teal"] else (COLORS["blue"] if col == COLORS["blue"] else COLORS["charcoal"])
        ax3.text(x + dx, y + dy, lbl, fontsize=4.85, ha=ha, va="bottom", color=tc, fontweight=fw, linespacing=1.08)

    ax3.set_xlim(4.0, 29.5)
    ax3.set_ylim(76.3, 83.0)
    ax3.set_xlabel("Total E2E cost / probe (m$, write + query)", fontsize=6.55)
    ax3.set_ylabel("Per-Item score (%)")
    ax3.set_title("BEAM 100K-1M & 1M E2E Pareto", fontsize=7.05, fontweight="bold", pad=6)
    despine(ax3)
    panel_label(ax3, "c", x=-0.22, y=1.04)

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
