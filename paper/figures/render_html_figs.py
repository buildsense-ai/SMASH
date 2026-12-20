#!/usr/bin/env python3
"""Render HTML/CSS/SVG figures to exact-width vector PDFs and 3x PNG previews via headless Chrome.

Adapted from PaperDraw's printpage.py workflow:
  - Injects @font-face rules for local SIL OFL fonts in paper/figures/fonts/
  - Prints @page { size: 486pt Hpt; margin: 0; } cleanly to vector PDF with embedded TrueType subsets
  - Rasterizes 3x PNG previews beside each PDF for visual inspection
"""

from __future__ import annotations

import argparse
import os
import pathlib
import re
import shutil
import subprocess
import tempfile
import time

import pymupdf
from fontTools.ttLib import TTFont

HERE = pathlib.Path(__file__).resolve().parent
FONTS_DIR = HERE / "fonts"

BROWSER_CANDIDATES = [
    os.environ.get("CHROME", ""),
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    "google-chrome",
    "google-chrome-stable",
    "chromium",
    "chromium-browser",
]


def find_chrome() -> str:
    for cand in BROWSER_CANDIDATES:
        if not cand:
            continue
        if pathlib.Path(cand).is_file():
            return cand
        resolved = shutil.which(cand)
        if resolved:
            return resolved
    raise SystemExit("No Chrome/Chromium binary found. Set CHROME env var.")


def build_font_css(fonts_dir: pathlib.Path) -> str:
    rules = {}
    for f in sorted(fonts_dir.rglob("*")):
        if f.suffix.lower() not in (".ttf", ".otf"):
            continue
        with TTFont(f, lazy=True) as t:
            family = t["name"].getDebugName(16) or t["name"].getDebugName(1)
            weight = t["OS/2"].usWeightClass
            style = "italic" if (t["OS/2"].fsSelection & 1 or t["post"].italicAngle) else "normal"
        rules[(family, weight, style)] = (
            f'@font-face{{font-family:"{family}";font-weight:{weight};'
            f'font-style:{style};src:url("{f.resolve().as_uri()}")}}'
        )
    return "<style>" + "".join(rules.values()) + "</style>"


def chrome_print(chrome_bin: str, html_path: pathlib.Path, pdf_path: pathlib.Path) -> None:
    root_flags = ["--no-sandbox"] if getattr(os, "geteuid", lambda: 1)() == 0 else []
    for attempt in range(3):
        with tempfile.TemporaryDirectory(prefix="smash-fig-chrome-", ignore_cleanup_errors=True) as prof:
            start = time.time()
            try:
                subprocess.run(
                    [
                        chrome_bin,
                        *root_flags,
                        "--headless",
                        "--disable-gpu",
                        "--allow-file-access-from-files",
                        "--hide-scrollbars",
                        f"--user-data-dir={prof}",
                        "--no-first-run",
                        "--no-default-browser-check",
                        "--no-pdf-header-footer",
                        "--virtual-time-budget=8000",
                        "--run-all-compositor-stages-before-draw",
                        f"--print-to-pdf={pdf_path}",
                        html_path.as_uri(),
                    ],
                    check=True,
                    capture_output=True,
                    timeout=90,
                )
                return
            except (subprocess.TimeoutExpired, subprocess.CalledProcessError):
                if pdf_path.is_file() and pdf_path.stat().st_mtime >= start and pdf_path.stat().st_size > 0:
                    return
                if attempt == 2:
                    raise
        time.sleep(1.0)


def render_html(html_path: pathlib.Path, chrome_bin: str, scale: float = 3.0) -> None:
    html_path = html_path.resolve()
    pdf_path = html_path.with_suffix(".pdf")
    png_path = html_path.with_suffix(".png")

    font_css = build_font_css(FONTS_DIR)
    raw = html_path.read_text(encoding="utf-8")
    injected = re.sub(r"(<head[^>]*>)", lambda m: m.group(1) + font_css, raw, count=1) if "<head" in raw else font_css + raw

    tmp_html = html_path.with_name(f".{html_path.stem}.print.html")
    tmp_html.write_text(injected, encoding="utf-8")
    try:
        chrome_print(chrome_bin, tmp_html, pdf_path)
    finally:
        tmp_html.unlink(missing_ok=True)

    with pymupdf.open(pdf_path) as doc:
        rect = doc[0].rect
        pages = len(doc)
        doc[0].get_pixmap(matrix=pymupdf.Matrix(scale, scale)).save(png_path)
    status = f"  WARNING: {pages} pages (overflow!)" if pages > 1 else ""
    print(f"Rendered {pdf_path.name} & {png_path.name} ({rect.width:.1f} x {rect.height:.1f} pt){status}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("files", nargs="*", help="HTML files to render (default: fig*.html in paper/figures)")
    ap.add_argument("--scale", type=float, default=3.0)
    args = ap.parse_args()

    chrome_bin = find_chrome()
    targets = [pathlib.Path(f) for f in args.files] if args.files else sorted(HERE.glob("fig*.html"))
    if not targets:
        raise SystemExit("No fig*.html targets found.")
    for t in targets:
        render_html(t, chrome_bin, scale=args.scale)


if __name__ == "__main__":
    main()
