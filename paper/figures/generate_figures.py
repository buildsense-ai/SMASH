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
    fig, ax = plt.subplots(figsize=(6.75, 3.35))
    ax.set_xlim(0, 104)
    ax.set_ylim(0, 50)
    ax.axis("off")

    def box(x, y, w, h, title, subtitle="", fc="white", ec=COLORS["charcoal"],
            lw=0.75, title_color=COLORS["charcoal"], sub_color=COLORS["muted"],
            title_size=6.1, sub_size=5.15, ls="-", rounding=0.9):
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
                fontsize=7.2, fontweight="bold", color=COLORS["charcoal"], zorder=2)
        ax.text(x + w - 1.2, y + h - 2.0, tag, ha="right", va="center",
                fontsize=5.6, fontweight="bold", color=tag_color, zorder=2)

    def arrow(x1, y1, x2, y2, color=COLORS["charcoal"], lw=0.85, ls="-", rad=0.0,
              label="", lx=None, ly=None, lcolor=None, lsize=5.0):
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

    # Three stage swimlanes above the closed-loop write-back & metabolism band
    lane(0.6,  10.2, 30.8, 39.0, "1. Index", "$0 native + non-sub.", "#F6FAF9", COLORS["teal"])
    lane(34.4, 10.2, 32.8, 39.0, "2. Retrieve", "Pull + Watchdog", "#F5F7FB", COLORS["blue"])
    lane(70.2, 10.2, 33.2, 39.0, "3. Inject & Guard", "Fail-closed", "#FDF7F6", COLORS["red"])

    # --- Stage 1: Index & Continual Learning (E -> M0 -> M -> D) ---
    box(1.7, 39.4, 28.6, 6.0,
        r"Diary / Wiki Graph  $\mathcal{D}$",
        "Date Diary & topic Wiki; inbound backlinks\n"
        + r"3-hop / direct pins; $L_{\mathrm{req}}, L_{\mathrm{corr}}, L_{\mathrm{supp}}$",
        fc=COLORS["ochre_light"], ec=COLORS["ochre"], title_color="#8C5311", title_size=5.65, sub_size=4.45)

    box(1.7, 30.4, 28.6, 6.2,
        r"Cleaned Memory Graph  $\mathcal{M}$  (opt.)",
        "Exact-cut N:M contraction; assert./cond./omit.\n"
        "Active quote-bridge (question_index) + typed judg.",
        fc="#FBF6EE", ec=COLORS["ochre"], ls="--", title_color="#8C5311", title_size=5.55, sub_size=4.42)

    box(1.7, 21.4, 28.6, 6.0,
        r"Lossless Substrate  $\mathcal{M}_0$",
        "Canonical turns, byte offsets & SHA-256\nIdempotent redaction ($0 write LLM)",
        fc=COLORS["teal_light"], ec=COLORS["teal"], title_color=COLORS["teal"], title_size=5.65, sub_size=4.5)

    box(1.7, 11.4, 28.6, 7.0,
        r"Session Hypergraph $\mathcal{E}$ + Checkpoints",
        r"$h_m=(\mathrm{Vis}(m)\!\to\!\mathrm{Out}(m))$, sibling isolation" + "\n"
        "Checkpoint: summary + last_message_ref",
        fc=COLORS["blue_light"], ec=COLORS["blue"], title_color=COLORS["blue"], title_size=5.45, sub_size=4.45)

    # Strictly one-way upward derivation arrows
    arrow(16.0, 18.7, 16.0, 21.1, color=COLORS["teal"], lw=0.80,
          label="mechanical ($0)", lx=23.4, ly=19.9, lsize=4.45)
    arrow(16.0, 27.7, 16.0, 30.1, color=COLORS["ochre"], lw=0.80, ls="--",
          label="N:M contraction", lx=23.5, ly=28.9, lsize=4.45)
    arrow(16.0, 36.9, 16.0, 39.1, color=COLORS["ochre"], lw=0.80,
          label="3-hop / direct pin", lx=23.6, ly=38.0, lsize=4.45)

    # --- Stage 2: Retrieve (Scale-Branchless Pull + Silence-by-Default Watchdog Branch) ---
    p_main = FancyBboxPatch(
        (35.6, 34.4), 30.4, 10.8,
        boxstyle="round,pad=0.20,rounding_size=0.85",
        facecolor="white", edgecolor=COLORS["charcoal"], linewidth=0.85, zorder=3
    )
    ax.add_patch(p_main)
    ax.text(50.8, 42.9, "Main Agent: Scale-Branchless Pull (in-loop)", ha="center", va="center",
            fontsize=5.15, fontweight="bold", color=COLORS["charcoal"], zorder=4)
    ax.text(50.8, 38.2,
            r"Step-0 map: $\mathcal{D}$-Spine + $O(\mathrm{active})$ Pins (or direct $\mathcal{E}$)" + "\n"
            r"Pulls turn-atomic $\mathcal{M}_0$ (ReadReceipt, FTS5, $\mathrm{Cl}_T(S)$)" + "\n"
            "Consumes verified context & judges applicability",
            ha="center", va="center", fontsize=4.28, color=COLORS["muted"], linespacing=1.24, zorder=4)

    p_branch = FancyBboxPatch(
        (35.6, 12.0), 30.4, 15.0,
        boxstyle="round,pad=0.20,rounding_size=0.85",
        facecolor=COLORS["blue_light"], edgecolor=COLORS["blue"], linewidth=0.85, zorder=3
    )
    ax.add_patch(p_branch)
    ax.text(50.8, 24.6, "Watchdog Branch: Silence-by-Default (off-loop)", ha="center", va="center",
            fontsize=5.00, fontweight="bold", color=COLORS["blue"], zorder=4)
    ax.text(50.8, 17.5,
            "Triggers: write-prep/4xx, unverified premise, unread batch\n"
            + r"1) $\mathcal{E}$ & checkpoint backtrack (sibling-isolated)" + "\n"
            + r"2) $\mathcal{M}/\mathcal{M}_0$ scratchpad audit   3) Premise/cascade check" + "\n"
            "<400 B contrastive card / pointer (92–95% silent)",
            ha="center", va="center", fontsize=4.15, color=COLORS["muted"], linespacing=1.25, zorder=4)

    # Anchor + live trigger cue handoff from Main to Branch
    arrow(50.8, 34.1, 50.8, 27.3, color=COLORS["blue"], lw=0.88, ls="--",
          label="pins + trigger cues", lx=50.8, ly=30.7, lsize=4.55)

    # Links from Stage 1 -> Stage 2
    arrow(30.6, 42.4, 35.3, 41.2, color=COLORS["ochre"], lw=0.82)
    arrow(30.6, 33.5, 35.3, 22.8, color=COLORS["ochre"], lw=0.78, ls="--", rad=-0.06)
    arrow(30.6, 24.4, 35.3, 19.6, color=COLORS["teal"], lw=0.82, rad=-0.05)
    arrow(30.6, 14.9, 35.3, 15.8, color=COLORS["blue"], lw=0.82, rad=0.05)

    # --- Stage 3: Inject, Guard & Metabolism ---
    box(71.7, 38.6, 30.2, 6.6,
        r"1. Read-Time Reproof  ($\mathrm{Visible}_T$)",
        "3-hop / direct pins, scope, SHA-256 & ancestors",
        fc="white", ec=COLORS["red"], lw=0.8, title_color="#9E2A20", title_size=5.65, sub_size=4.5)

    box(71.7, 29.8, 30.2, 6.6,
        r"2. Fail-Closed Closure  $\mathrm{Cl}_T(S)$",
        r"All-or-nothing BFS; $W^{\uparrow}_T \subseteq W^*_T$",
        fc=COLORS["red_light"], ec=COLORS["red"], lw=0.8, title_color="#9E2A20", title_size=5.65, sub_size=4.5)

    box(71.7, 21.0, 30.2, 6.6,
        r"3. Cross-Track & Agg. Gate  ($\notin W^{\uparrow}_T$)",
        "Blocks faulted-closure siblings & count leakage",
        fc=COLORS["red_light"], ec=COLORS["red"], lw=0.8, title_color="#9E2A20", title_size=5.55, sub_size=4.5)

    box(71.7, 11.8, 30.2, 7.0,
        "4. Pack & Task-Scoped Tool Guard",
        "applicability/2, rdpack; block writes hitting " + r"$W^*_T$" + "\n"
        "Emits Observed / Delivered / Cited / Retained",
        fc=COLORS["teal_light"], ec=COLORS["teal"], lw=0.85, title_color=COLORS["teal"], title_size=5.65, sub_size=4.48)

    # Vertical flow inside Stage 3
    arrow(86.9, 38.3, 86.9, 36.7, color=COLORS["red"], lw=0.75)
    arrow(86.9, 29.5, 86.9, 27.9, color=COLORS["red"], lw=0.75)
    arrow(86.9, 20.7, 86.9, 19.1, color=COLORS["teal"], lw=0.75)

    # Stage 2 -> Stage 3 connections
    arrow(66.1, 41.8, 71.6, 41.8, color=COLORS["charcoal"], lw=0.88)
    arrow(66.1, 23.8, 71.6, 23.8, color=COLORS["blue"], lw=0.88, ls="--",
          label="ptr.", lx=68.8, ly=25.6, lsize=4.55)

    # --- Bottom Closed-Loop Feedback & Cross-Session Citation Write-Back Band ---
    p_bar = FancyBboxPatch(
        (0.6, 0.8), 102.8, 7.4,
        boxstyle="round,pad=0.16,rounding_size=0.9",
        facecolor="#F2F4F7", edgecolor=COLORS["charcoal"], linewidth=0.65, zorder=2
    )
    ax.add_patch(p_bar)
    ax.text(52.0, 6.3,
            "4. Feedback Evidence & Cross-Session Citation Write-Back  (over Shared Provenance Interface)",
            ha="center", va="center", fontsize=5.85, fontweight="bold", color=COLORS["charcoal"], zorder=3)
    ax.text(52.0, 3.8,
            r"$\mathrm{Observed}\supseteq\mathrm{Delivered}\supseteq\{\mathrm{Cited},\mathrm{Retained}\}$"
            + " (plain delivery " + r"$\neq$" + " used)  |  Dual-reproved session_graph_citations",
            ha="center", va="center", fontsize=5.15, color=COLORS["charcoal"], zorder=3)
    ax.text(52.0, 1.8,
            r"Vector cost accounting:  $\mathbf{C}_{\mathrm{total}} = (\mathbf{C}_{\mathrm{index}}\;[\$0\text{ native}],\;\mathbf{C}_{\mathrm{retrieve}}\;[\text{off-loop}],\;\mathbf{C}_{\mathrm{inject}}\;[\text{bounded bytes \& verified}])$",
            ha="center", va="center", fontsize=5.0, style="italic", color=COLORS["muted"], zorder=3)

    # Return loop arrows: Stage 3 -> Bottom Band -> Stage 1 (citations + new session logs)
    arrow(86.9, 11.5, 86.9, 8.5, color=COLORS["teal"], lw=0.85)
    arrow(16.0, 8.5, 16.0, 11.1, color=COLORS["teal"], lw=0.85,
          label="citations + new logs", lx=24.8, ly=9.4, lsize=4.5)

    save_fig(fig, "fig2_architecture")


# ---------------------------------------------------------------------------
# Figure 3: Section 4 — Index-Side Trade-off (2 panels: a, b)
# ---------------------------------------------------------------------------
def make_fig3_index_tradeoff():
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(6.75, 2.65),
        gridspec_kw={"width_ratios": [1.16, 1.0], "wspace": 0.36}
    )

    # --- Panel a: Write-time compression hurts vs Read-time rdpack recovers ---
    benchmarks = [
        "LoCoMo (n=297, 8 kB)\nWrite-time chat filter (QA)",
        "LoCoMo-Plus (n=80)\nIndex cards (8 kB cue rec.)",
        "BEAM-100K dev (n=185)\nRead-time rdpack (QA)",
    ]
    y = np.arange(len(benchmarks))[::-1]
    base_vals = [81.5, 91.25, 43.8]
    new_vals  = [59.9, 70.6,  57.3]
    deltas    = [
        r"$-21.6$ pp ($p<10^{-4}$, \$0.46)",
        r"$-20.6$ pp (55–58/80, \$0.19)",
        r"$+13.5$ pp ($p=4.7\times10^{-4}$, \$0 write)",
    ]
    bar_cols  = [COLORS["red"], COLORS["red"], COLORS["teal"]]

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

    # Range band on LoCoMo-Plus (55/80=68.75% to 58/80=72.5%)
    ax1.plot([68.75, 72.5], [y[1], y[1]], color=COLORS["red"], lw=3.0, alpha=0.32, zorder=4)

    ax1.set_yticks(y)
    ax1.set_yticklabels(benchmarks, fontsize=6.4)
    ax1.set_xlim(28, 105)
    ax1.set_ylim(-0.55, 2.75)
    ax1.set_xlabel("QA accuracy / 8 kB cue-in-window recall (%)")
    ax1.set_title("Write-time compression vs. read-time packing", fontsize=7.4, fontweight="bold", pad=18)
    despine(ax1)

    legend_elems = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white",
               markeredgecolor=COLORS["charcoal"], markeredgewidth=1.05, markersize=4.5, label="Raw baseline"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["red"],
               markersize=4.8, label="Write-time LLM"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["teal"],
               markersize=4.8, label="Read-time rdpack"),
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
        1, 2, figsize=(6.75, 2.75),
        gridspec_kw={"width_ratios": [1.0, 1.18], "wspace": 0.52}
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

    # --- Panel b: TC-114 Four-layer Episode-Rule + Pointer-Only Branch ablation (Dumbbell) ---
    abl_arms = [
        "SMASH-Exec (417-stream)*",
        "Pointer-Only Branch",
        "Episode-Rule Clean (no Br.)",
        "SMASH-Exec + Pointer Br.",
        "WikiTrace",
        "BM25+dense",
        "No-Mem",
    ]
    abl_tgc = [93.0, 88.6, 87.7, 86.8, 86.0, 85.1, 83.3]
    abl_sgc = [89.7, 82.1, 71.8, 74.4, 76.9, 66.7, 66.7]
    notes   = [
        "$0 write | 4xx: 90.0%",
        "4xx: 86.7% | late 2.5%",
        "4xx: 80.0% | 482n",
        "4xx: 86.7% | late 1.1%",
        "4xx: 86.7%",
        "4xx: 76.7%",
        "4xx: 66.7% (r2: 83.3%)",
    ]
    row_cols = [
        COLORS["teal"],
        COLORS["blue"],
        COLORS["blue_mid"],
        COLORS["blue"],
        COLORS["ochre"],
        COLORS["slate"],
        COLORS["slate"],
    ]

    y2 = np.arange(len(abl_arms))[::-1]
    ax2.grid(axis="x", color=COLORS["grid"], linewidth=0.55, zorder=0)
    ax2.set_axisbelow(True)

    ax2.axhspan(y2[1] - 0.42, y2[1] + 0.42, color=COLORS["blue_light"], alpha=0.85, zorder=1)
    ax2.axhspan(y2[0] - 0.42, y2[0] + 0.42, color=COLORS["teal_light"], alpha=0.75, zorder=1)

    for yi, tv, sv, col, nt in zip(y2, abl_tgc, abl_sgc, row_cols, notes):
        ax2.plot([sv, tv], [yi, yi], color=col, lw=1.6, alpha=0.75, zorder=3)
        ax2.scatter([sv], [yi], s=30, marker="D", facecolor="white", edgecolor=col, lw=1.1, zorder=4)
        ax2.scatter([tv], [yi], s=36, marker="o", facecolor=col, edgecolor="white", lw=0.6, zorder=5)
        ax2.text(tv + 1.9, yi, f"{tv:.1f}", va="center", ha="left", fontsize=5.85,
                 fontweight="bold" if col in (COLORS["teal"], COLORS["blue"]) else "normal",
                 color=col if col in (COLORS["teal"], COLORS["blue"]) else COLORS["charcoal"])
        ax2.text(sv - 1.8, yi, f"{sv:.1f}", va="center", ha="right", fontsize=5.65,
                 color=COLORS["muted"])
        if nt:
            is_branch = ("late" in nt)
            ax2.text(103.5, yi, nt, va="center", ha="left", fontsize=5.15,
                     color=COLORS["blue"] if is_branch else COLORS["muted"],
                     fontweight="bold" if is_branch else "normal")

    ax2.set_yticks(y2)
    ax2.set_yticklabels(abl_arms, fontsize=6.15)
    ax2.set_xlim(58, 139)
    ax2.set_xticks([65, 75, 85, 95])
    ax2.set_xlabel("Completion rate (%)")
    ax2.set_title("TC-114 four-layer ablation & 4xx recovery", fontsize=7.4, fontweight="bold", pad=18)
    despine(ax2)

    leg_b = [
        Line2D([0], [0], marker="D", color="none", markerfacecolor="white",
               markeredgecolor=COLORS["charcoal"], markeredgewidth=1.0, markersize=4.3, label="SGC (scenario)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLORS["charcoal"],
               markersize=4.6, label="TGC (task)"),
    ]
    ax2.legend(handles=leg_b, loc="lower center", bbox_to_anchor=(0.38, 1.00),
               ncol=2, handletextpad=0.25, columnspacing=0.9, fontsize=5.9)
    panel_label(ax2, "b", x=-0.39, y=1.12)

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

    # --- Panel a: Held-out BEAM 100K / 500K / 1M Monotonic Same-Backbone Scaling ---
    scales = ["100K\n(200p)", "Held-out 500K\n(80p)", "Held-out 1M\n(200p)", "Pooled\n(480p)"]
    x1 = np.arange(len(scales))
    push_ds  = [80.43, 72.78, 76.55, 77.54]
    m0_glm   = [79.22, 73.83, 77.85, 77.75]
    pull_glm = [80.49, 75.80, 81.05, 79.94]
    wd_glm   = [80.49, 75.80, 81.55, 80.15]

    ax1.grid(axis="y", color=COLORS["grid"], linewidth=0.55, zorder=0)
    ax1.set_axisbelow(True)

    w1 = 0.20
    ax1.bar(x1 - 1.5 * w1, push_ds,  width=w1, color=COLORS["slate_mid"], edgecolor="white", lw=0.5,
            label="Prior Push+Branch (DS)", zorder=3)
    ax1.bar(x1 - 0.5 * w1, m0_glm,   width=w1, color=COLORS["ochre"], edgecolor="white", lw=0.5,
            label=r"$\mathcal{M}_0$-FTS5 Pull (GLM)", zorder=3)
    ax1.bar(x1 + 0.5 * w1, pull_glm, width=w1, color=COLORS["blue"], edgecolor="white", lw=0.5,
            label="SMASH Pull (GLM)", zorder=3)
    b_wd = ax1.bar(x1 + 1.5 * w1, wd_glm, width=w1, color=COLORS["teal"], edgecolor="white", lw=0.5,
                   label="Pull + Watchdog (GLM)", zorder=3)

    lift_labels = ["+1.3*", "+2.0*", "+3.7*", "+2.4*"]
    for xi, rect, val, dl in zip(x1, b_wd, wd_glm, lift_labels):
        ax1.text(rect.get_x() + rect.get_width() / 2, val + 0.45, f"{val + 1e-6:.1f}",
                 ha="center", va="bottom", fontsize=5.55, fontweight="bold", color=COLORS["teal"])
        ax1.text(xi + 0.5 * w1, val + 2.35, dl,
                 ha="center", va="bottom", fontsize=5.35, fontweight="bold", color=COLORS["blue"])

    ax1.set_xticks(x1)
    ax1.set_xticklabels(scales, fontsize=6.15)
    ax1.set_ylim(66, 87.2)
    ax1.set_ylabel("Per-Item score (%)")
    ax1.set_title("Held-out BEAM scaling (same-model lift *)", fontsize=7.3, fontweight="bold", pad=22)
    despine(ax1)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.48, 0.99), ncol=2,
               fontsize=5.35, handlelength=0.95, handletextpad=0.3, columnspacing=0.65)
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
                    label="Flat / Sub.-RAG" if i == 0 else "", zorder=3)
            ax2.bar(x2[i],      row_vals[i],  width=w2, color=COLORS["ochre"], edgecolor="white", lw=0.5,
                    label=r"Row-Level (no $\mathrm{Cl}_T$)" if i == 0 else "", zorder=3)
            ax2.bar(x2[i] + w2, sm_vals[i],   width=w2, color=COLORS["teal"], edgecolor="white", lw=0.5,
                    label=r"SMASH ($\mathrm{Cl}_T$ + $W^{\uparrow}_T$ / WD)" if i == 0 else "", zorder=3)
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
    ax2.set_title("External MEME v1.1 (NeurIPS'26) & STALE", fontsize=7.3, fontweight="bold", pad=22)
    despine(ax2)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.48, 0.99), ncol=2,
               fontsize=5.35, handlelength=0.95, handletextpad=0.3, columnspacing=0.65)
    panel_label(ax2, "b", x=-0.18, y=1.14)

    save_fig(fig, "fig6_beam_external")


if __name__ == "__main__":
    setup_nature_style()
    make_fig1_overview()
    make_fig2_architecture()
    make_fig3_index_tradeoff()
    make_fig4_appworld()
    make_fig5_enforcement_scaling()
    make_fig6_beam_external()
    print("All figures generated successfully.")
