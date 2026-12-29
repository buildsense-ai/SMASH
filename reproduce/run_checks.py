#!/usr/bin/env python3
"""Single source of truth for offline Python unit suites, Markdown/EN-ZH doc checks, and Lean hygiene gates.

Shared by `mise.toml` and `.github/workflows/check.yml` so local and CI checks cannot drift apart.

Usage:
    python3 -I reproduce/run_checks.py test       # run all offline experiment & reproducibility unit suites
    python3 -I reproduce/run_checks.py docs       # check Markdown links, GFM math/pipes, and 9 EN/ZH README pairs
    python3 -I reproduce/run_checks.py lean-gate  # check 0 sorry / admit / custom axiom across Lean files
"""
from __future__ import annotations

import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]

UNIT_SUITE_COMMANDS: tuple[tuple[str, ...], ...] = (
    (sys.executable, "-I", "experiments/slot-edges/test_slot_index.py"),
    (sys.executable, "-I", "experiments/slot-edges/test_heldout_slot.py"),
    (sys.executable, "-I", "experiments/slot-edges/test_alias_remedy.py"),
    (sys.executable, "-I", "experiments/live-replanning/test_live_replan.py"),
    (sys.executable, "-m", "unittest", "experiments/beam-unified/test_unified.py"),
    (sys.executable, "-m", "unittest", "experiments/beam-unified/test_discriminative_inline.py"),
    (sys.executable, "-m", "unittest", "experiments/beam-unified/test_paged_m0_search.py"),
    (sys.executable, "-I", "experiments/beam-unified/run_independent_det_ablation.py", "dry-check"),
    (sys.executable, "-m", "unittest", "experiments/beam-watchdog/test_watchdog.py"),
    (sys.executable, "-m", "unittest", "discover", "-s", "experiments/beam-10m", "-p", "test_*.py"),
    (sys.executable, "-m", "unittest", "discover", "-s", "experiments/compacted-hypergraph", "-p", "test_*.py"),
    (sys.executable, "-I", "experiments/appworld-contrastive-tc417/test_contrastive_tc417.py"),
    (sys.executable, "-m", "unittest", "discover", "-s", "experiments/external-invalidation", "-p", "test_*.py"),
    (sys.executable, "-m", "unittest", "experiments/cl-bench/test_smash_cl.py"),
    (sys.executable, "-I", "experiments/cl-bench/test_cl_remedy.py"),
    (sys.executable, "-m", "unittest", "experiments/cl-bench/test_discriminative_compaction.py"),
    (sys.executable, "-m", "unittest", "experiments/cl-bench/test_smash_cl_disc.py"),
    (sys.executable, "-m", "unittest", "experiments/appworld-stage2/test_glm_cross_family.py"),
    (sys.executable, "-m", "unittest", "discover", "-s", "paper/reproducibility", "-p", "test_*.py"),
    (sys.executable, "-m", "unittest", "experiments/longmemeval-unified/test_lme_unified.py"),
    (sys.executable, "-m", "unittest", "experiments/longmemeval-m/test_lme_m.py"),
    (sys.executable, "-m", "unittest", "experiments/longmemeval-m/test_matched_4r16k.py"),
    (sys.executable, "-m", "unittest", "experiments/locomo-plus-unified/test_lp_unified.py"),
    (sys.executable, "-m", "unittest", "experiments/locomo-unified/test_locomo_unified.py"),
    (sys.executable, "-m", "unittest", "discover", "-s", "experiments/conformance-slot-guard", "-p", "test_*.py"),
    (sys.executable, "-m", "unittest", "discover", "-s", "experiments/diary-compacted-e2e", "-p", "test_*.py"),
)

README_PAIRS: tuple[tuple[str, str], ...] = (
    ("README.md", "README.zh-CN.md"),
    ("paper/README.md", "paper/README.zh-CN.md"),
    ("core/README.md", "core/README.zh-CN.md"),
    ("pgstore/README.md", "pgstore/README.zh-CN.md"),
    ("formal/README.md", "formal/README.zh-CN.md"),
    ("experiments/README.md", "experiments/README.zh-CN.md"),
    ("reproduce/README.md", "reproduce/README.zh-CN.md"),
    ("reproduce/gateway/README.md", "reproduce/gateway/README.zh-CN.md"),
    ("artifacts/README.md", "artifacts/README.zh-CN.md"),
)


def run_unit_suites() -> int:
    for cmd in UNIT_SUITE_COMMANDS:
        print(f"+ {' '.join(cmd)}", flush=True)
        res = subprocess.run(cmd, cwd=ROOT)
        if res.returncode != 0:
            return res.returncode
    return 0


def check_docs() -> int:
    skip = {".git", "runs", "artifacts", ".pytest_cache", ".lake", ".worktrees", "worktrees"}
    local_scheme = "file:" + "///"
    local_users = "/" + "Users/"
    bad: list[str] = []
    provenance_pinned_md = {
        "paper/reproducibility/README.md",
        "paper/reproducibility/THEOREM_CODE_AUDIT.md",
    }
    for p in sorted(ROOT.rglob("*.md")):
        rel_str = p.relative_to(ROOT).as_posix()
        rel_parts = p.relative_to(ROOT).parts
        if any(s in rel_parts for s in skip):
            continue
        txt = p.read_text(encoding="utf-8")
        if local_scheme in txt or local_users in txt:
            bad.append(f"{rel_str}: contains local path")
        in_fence = False
        for idx, line in enumerate(txt.splitlines(), 1):
            if line.lstrip().startswith("```"):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            no_math_code = re.sub(r"\$`[^`]+`\$", "[MATH]", line)
            no_code = re.sub(r"`[^`]*`", "", no_math_code)
            for m in re.finditer(r"\[[^\]]*\]\(([^)]+)\)", no_code):
                t = m.group(1).strip()
                if t.startswith(("http://", "https://", "mailto:", "#")):
                    continue
                rel = t.split("#")[0]
                if rel and not (p.parent / rel).resolve().exists():
                    bad.append(f"{rel_str}:{idx}: broken link {t}")
            for m in re.finditer(r'\b(?:href|src)="([^"]+)"', no_code):
                t = m.group(1).strip()
                if t.startswith(("http://", "https://", "mailto:", "#", "data:")):
                    continue
                rel = t.split("#")[0]
                if rel and not (p.parent / rel).resolve().exists():
                    bad.append(f"{rel_str}:{idx}: broken HTML link/asset {t}")
            raw_math_spans = list(re.finditer(r"\$([^$\n]+)\$", no_code))
            if line.lstrip().startswith("|"):
                for m in raw_math_spans:
                    if "|" in m.group(1):
                        bad.append(f"{rel_str}:{idx}: unescaped currency $ breaks table pipe: {m.group(0)}")
            if rel_str in provenance_pinned_md:
                continue
            if sum(1 for m in raw_math_spans if "*" in m.group(1)) >= 2:
                bad.append(
                    f"{rel_str}:{idx}: multiple raw $...*...$ spans collide with GFM <em>; wrap with $`...`$"
                )
            if sum(1 for m in raw_math_spans if "_" in m.group(1)) >= 2 and any("_{" in m.group(1) for m in raw_math_spans):
                bad.append(
                    f"{rel_str}:{idx}: multiple raw $..._...$ spans with '_{{' collide with GFM <em>; wrap with $`...`$"
                )
            for m in raw_math_spans:
                s, e = m.span()
                before = no_code[s - 1] if s > 0 else ""
                after = no_code[e] if e < len(no_code) else ""
                if before == "(" and after == ")" and m.group(1).endswith(")"):
                    bad.append(f"{rel_str}:{idx}: ($...)$) breaks GFM inline math; wrap with $`...`$: {m.group(0)}")
                if before and ord(before) >= 0x80:
                    bad.append(
                        f"{rel_str}:{idx}: raw $...$ preceded by non-ASCII char fails GFM math; wrap with $`...`$: {m.group(0)}"
                    )
            if r".\ " in no_code:
                bad.append(f"{rel_str}:{idx}: stray LaTeX '.\\ ' in Markdown")
    for en_rel, zh_rel in README_PAIRS:
        en = (ROOT / en_rel).read_text(encoding="utf-8")
        zh = (ROOT / zh_rel).read_text(encoding="utf-8")
        en_h = [m.group(1) for m in re.finditer(r"^(#+)\s+", en, re.M)]
        zh_h = [m.group(1) for m in re.finditer(r"^(#+)\s+", zh, re.M)]
        en_t = len(re.findall(r"^\|---", en, re.M))
        zh_t = len(re.findall(r"^\|---", zh, re.M))
        en_c = len(re.findall(r"^```", en, re.M))
        zh_c = len(re.findall(r"^```", zh, re.M))
        if (en_h, en_t, en_c) != (zh_h, zh_t, zh_c):
            bad.append(f"EN/ZH structure mismatch: {en_rel} vs {zh_rel}")
    if bad:
        print("\n".join(bad), file=sys.stderr)
        return 1
    print("OK: all 9 EN/ZH README pairs symmetric, all links resolve, 0 GFM table/math collisions")
    return 0


def check_lean_gate() -> int:
    files = sorted((ROOT / "formal/SmashFormal").glob("*.lean")) + [
        ROOT / p
        for p in (
            "formal/SmashFormal.lean",
            "formal/Tests.lean",
            "formal/LeanGuardCli.lean",
            "formal/LeanClosureCli.lean",
        )
    ]
    bad: list[str] = []
    for p in files:
        txt = re.sub(r"/-.*?-/", "", p.read_text(encoding="utf-8"), flags=re.S)
        for idx, line in enumerate(txt.splitlines(), 1):
            code = line.split("--", 1)[0]
            if re.search(r"\b(sorry|admit|axiom)\b", code):
                bad.append(f"{p.relative_to(ROOT)}:{idx}: {line.strip()}")
    if bad:
        print("\n".join(bad), file=sys.stderr)
        return 1
    print(f"OK: 0 sorry/admit/axiom across {len(files)} Lean files")
    return 0


def main() -> int:
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "test":
        return run_unit_suites()
    if mode == "docs":
        return check_docs()
    if mode == "lean-gate":
        return check_lean_gate()
    print("Usage: python3 -I reproduce/run_checks.py {test|docs|lean-gate}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
