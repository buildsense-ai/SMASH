#!/usr/bin/env python3
"""Automated vector-PDF print quality & stray-number checker for SMASH figures.

Inspired by PaperDraw's figcheck.py and round.py:strays():
  - Exact 486.0 pt (6.75 in) width check and single-page enforcement
  - Font embedding & Type 3 glyph ban, plus Helvetica/Arial ban
  - Minimum readable type size floor (default 7.0 pt; flags sub-floor non-subscript spans)
  - Text edge clipping, text-on-text collisions, line-through-text checks, stroke >= 0.4 pt
  - Optional stray-number check against paper/smash.tex + pareto_cost_latency_report.json
"""

from __future__ import annotations

import argparse
import collections
import pathlib
import re
import sys

import pymupdf

HERE = pathlib.Path(__file__).resolve().parent
PAPER_DIR = HERE.parent

# Short mathematical subscript/superscript tokens (e.g., m, T, 0, req, corr, supp, det, llm, Holm, *, ↑)
SUBSCRIPT_RE = re.compile(
    r"^(?:[*⋆↑′0-9]|[-−]\d+|req|corr|supp|det|llm|Holm|Vis|Out|Cl|mand|weak|e2e|index|retrieve|fold|"
    r"[mTijkn]|[a-zA-Z0-9\u2212\u2191\u2032\u22c6\U0001d400-\U0001d7ff]{1,4})$"
)
BANNED_FONTS = ("Helvetica", "Arial", "TeXGyreHeros")
NUMBER_RE = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?|(?<![\w\d])\.\d+")


def ink_box(span: dict) -> pymupdf.Rect:
    x0, y0, x1, y1 = span["bbox"]
    dx, dy = span["dir"]
    if abs(dx) >= abs(dy):
        h = y1 - y0
        return pymupdf.Rect(x0 + 0.3, y0 + 0.22 * h, x1 - 0.3, y1 - 0.20 * h)
    w = x1 - x0
    return pymupdf.Rect(x0 + 0.21 * w, y0 + 0.3, x1 - 0.21 * w, y1 - 0.3)


def seg_hits(p, q, r: pymupdf.Rect) -> bool:
    t0, t1 = 0.0, 1.0
    for d, lo, hi, s in ((q.x - p.x, r.x0, r.x1, p.x), (q.y - p.y, r.y0, r.y1, p.y)):
        if abs(d) < 1e-9:
            if s < lo or s > hi:
                return False
            continue
        a, b = sorted(((lo - s) / d, (hi - s) / d))
        t0, t1 = max(t0, a), min(t1, b)
        if t0 > t1:
            return False
    return True


def is_likely_script(span: dict, line_max_size: float, block_max_size: float) -> bool:
    """True when a span is a true math subscript/superscript (including CSS <sub>/<sup>)."""
    txt = span["text"].strip()
    ref = max(line_max_size, block_max_size)
    if len(txt) <= 5 and SUBSCRIPT_RE.match(txt):
        if ref >= 6.8 and span["size"] <= ref * 0.85:
            return True
        # Chrome flex/inline-block layouts occasionally isolate a <sub>/<sup> glyph into its own block
        if 4.0 <= span["size"] <= 6.0 and len(txt) <= 4:
            return True
    return False


def check_pdf(pdf_path: pathlib.Path, width: float = 486.0, floor: float = 7.0):
    doc = pymupdf.open(pdf_path)
    page = doc[0]
    W, H = page.rect.width, page.rect.height
    facts = [f"page       {W:.1f} x {H:.1f} pt, {len(doc)} page(s)"]
    findings: set[tuple[str, str, str]] = set()

    if abs(W - width) > 0.75:
        findings.add(("ERROR", "page", f"width {W:.1f} pt, expected {width:g} pt"))
    if len(doc) > 1:
        findings.add(("ERROR", "page", f"content overflows onto {len(doc)} pages"))

    type3 = 0
    font_names = set()
    for _, ext, kind, base, *_ in page.get_fonts(full=True):
        if kind == "Type3":
            type3 += 1
            continue
        clean = base.split("+")[-1]
        font_names.add(clean)
        if ext == "n/a":
            findings.add(("ERROR", "fonts", f"{base} is not embedded"))
        if any(b.lower() in clean.lower() for b in BANNED_FONTS):
            findings.add(("ERROR", "fonts", f"banned generic font in use: {clean}"))
    facts.append("fonts      " + ", ".join(sorted(font_names)))
    if type3:
        findings.add(("WARN", "fonts", f"{type3} Type 3 glyph program(s)"))

    spans = []
    for block in page.get_text("dict")["blocks"]:
        b_all = [sp for l in block.get("lines", []) for sp in l["spans"] if sp["text"].strip()]
        if not b_all:
            continue
        b_max = max(sp["size"] for sp in b_all)
        for i, line in enumerate(block.get("lines", [])):
            l_spans = [sp for sp in line["spans"] if sp["text"].strip()]
            if not l_spans:
                continue
            l_max = max(sp["size"] for sp in l_spans)
            for sp in l_spans:
                spans.append(
                    dict(sp, dir=line.get("dir", (1.0, 0.0)), line=(block["number"], i), line_max=l_max, block_max=b_max)
                )

    sizes = collections.Counter(round(sp["size"] * 2) / 2 for sp in spans)
    facts.append(
        "type       "
        + ", ".join(f"{s:g} pt x{n}" for s, n in sorted(sizes.items()))
        + f"  ({sum(len(sp['text'].split()) for sp in spans)} words)"
    )

    for sp in spans:
        if sp["size"] < floor - 0.05:
            if is_likely_script(sp, sp["line_max"], sp["block_max"]):
                continue
            findings.add(("ERROR", "type", f"{sp['size']:.1f} pt < {floor:g}: '{sp['text'].strip()[:44]}'"))

    boxes = [(ink_box(sp), sp) for sp in spans]
    for i, (a, sa) in enumerate(boxes):
        if a.x0 < -0.2 or a.y0 < -0.2 or a.x1 > W + 0.2 or a.y1 > H + 0.2:
            findings.add(("ERROR", "collisions", f"text clipped at page edge: '{sa['text'].strip()[:40]}'"))
        for b, sb in boxes[i + 1 :]:
            over = a & b
            s, r = sa["text"].strip(), sb["text"].strip()
            if sa["line"] != sb["line"] and s not in r and r not in s and not over.is_empty and over.get_area() > 0.6:
                findings.add(("ERROR", "collisions", f"text on text: '{s[:28]}' / '{r[:28]}'"))

    widths = collections.Counter()
    segs = []
    for d in page.get_drawings():
        col = d.get("color")
        w = d.get("width")
        if col is not None and w:
            widths[round(w, 2)] += 1
            # Ignore ultra-pale grid lines (luminance > 0.90) when flagging line-through-text
            lum = 0.299 * col[0] + 0.587 * col[1] + 0.114 * col[2] if len(col) == 3 else (col[0] if col else 0.0)
            if lum < 0.88:
                segs += [(it[1], it[2]) for it in d["items"] if it[0] == "l"]

    for a, sa in boxes:
        t = sa["text"].strip()[:36]
        core = pymupdf.Rect(a.x0 + 0.8, a.y0 + 0.8, a.x1 - 0.8, a.y1 - 0.8)
        if not core.is_empty and any(seg_hits(p, q, core) for p, q in segs):
            findings.add(("WARN", "collisions", f"dark line passes through text: '{t}'"))

    if widths:
        facts.append("strokes    " + ", ".join(f"{w:g} pt x{n}" for w, n in sorted(widths.items())))
        if min(widths) < 0.4:
            findings.add(("WARN", "strokes", f"thinnest stroke {min(widths):g} pt < 0.4 pt"))

    return page, facts, sorted(findings)


def stray_numbers(page: pymupdf.Page, source_texts: list[str]) -> list[str]:
    held = {
        float(n.replace(",", ""))
        for t in source_texts
        for n in re.findall(r"(?<![\w.])\d[\d,]*(?:\.\d+)?|\d+\.\d+(?:[eE]-?\d+)?", t)
        if n.strip(",.")
    }
    # Common axis ticks & round scales (powers of 10, 20, 25, 40, 50, 60, 75, 80, 100, 200, 500, 1000)
    axis_ok = {0, 1, 2, 5, 10, 15, 20, 25, 30, 40, 45, 50, 60, 65, 70, 75, 80, 85, 90, 100, 200, 500, 1000}
    odd = []
    for n in sorted(set(NUMBER_RE.findall(" ".join(page.get_text().split())))):
        v, d = float(n.replace(",", "")), len(n.partition(".")[2])
        if not d and v in axis_ok:
            continue
        if (d or v >= 20) and not any(
            abs(x - v) <= 0.5001 * 10**-d or abs(100 * x - v) <= 0.5001 * 10**-d or abs(1000 * x - v) <= 0.5001 * 10**-d
            for x in held
        ):
            odd.append(n)
    return odd


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pdfs", nargs="*", help="PDFs to check (default: paper/figures/fig*.pdf)")
    ap.add_argument("--width", type=float, default=486.0)
    ap.add_argument("--floor", type=float, default=7.0)
    ap.add_argument("--strays", action="store_true", help="Also run stray-number check against paper/smash.tex")
    args = ap.parse_args()

    targets = [pathlib.Path(p) for p in args.pdfs] if args.pdfs else sorted(HERE.glob("fig*.pdf"))
    sources = []
    if args.strays:
        for src in (
            PAPER_DIR / "smash.tex",
            PAPER_DIR / "reproducibility" / "pareto_cost_latency_report.json",
            PAPER_DIR / "reproducibility" / "real_trace_hypergraph_audit.json",
            PAPER_DIR / "reproducibility" / "session_geometry_1469.json",
        ):
            if src.exists():
                sources.append(src.read_text(encoding="utf-8", errors="replace"))

    total_errors = 0
    for pdf in targets:
        page, facts, findings = check_pdf(pdf, width=args.width, floor=args.floor)
        print(f"=== {pdf.name} ===")
        for f in facts:
            print(" ", f)
        for lvl, grp, msg in findings:
            print(f"  {lvl:5s} {grp}: {msg}")
        if args.strays and sources:
            odd = stray_numbers(page, sources)
            if odd:
                print(f"  INFO  strays: {', '.join(odd)}")
        errs = sum(1 for lvl, *_ in findings if lvl == "ERROR")
        warns = len(findings) - errs
        total_errors += errs
        print(f"  -> {errs} error(s), {warns} warning(s)")
    sys.exit(1 if total_errors else 0)


if __name__ == "__main__":
    main()
