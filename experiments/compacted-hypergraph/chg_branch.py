"""Matched-budget Wave-2 memory arms and <400 B quote-pinned Contrastive Watchdog Branch for Study 1.

Arms evaluated across BOTH catsco/deepseek-flash and zai/glm-5.3-flash (matched <= 2,400 B memory budget):
- Arm 0 (arm0_summary): Post-compaction checkpoint summary + Wave-1 Diary entry.
- Arm 1 (arm1_unisolated_window): Post-compaction + unisolated recency window (no hypergraph checkpoint jump,
  no parallel-sibling Out(m) isolation), strictly packed to <= 2,400 B.
- Arm 2 (arm2_lexical_pull): In-loop SQLite FTS5 search_m0 + read_turns over Wave-1 M0 (<= 2,400 B total).
- Arm 3 (arm3_smash_hypergraph_contrastive): Session Hypergraph E checkpoint backtracking + parallel-sibling
  isolation feeding an isolated Off-Loop Watchdog Branch that delivers a verified <= 400 B quote-pinned
  Contrastive Applicability Card to Main.
"""
from __future__ import annotations

import json
import re
import sqlite3
from typing import Any

import chg_core as core

MEMORY_BUDGET_BYTES = 2400
CARD_MAX_BYTES = 400
MAIN_MAX_TOKENS = 6144
BRANCH_MAX_TOKENS = 4096
PULL_QUERY_MAX_TOKENS = 2048

ARMS = (
    "arm0_summary",
    "arm1_unisolated_window",
    "arm2_lexical_pull",
    "arm3_smash_hypergraph_contrastive",
)

MAIN_SYSTEM_PROMPT = """You are a senior software engineer localizing and planning a fix for a new GitHub issue (Wave 2) in an existing repository after a prior compacted coding session (Wave 1).
Carefully distinguish:
1. Repository source code files and exact function/method/class symbols that genuinely require modification for the NEW Wave-2 issue.
2. Donor-only edits, files, helper methods, or test files (`tests/...`, `test_*.py`) from the old Wave-1 ticket or parallel sibling scans — NEVER include test files or `DO_NOT_COPY` donor-only files/symbols in `target_files` or `target_symbols` (list excluded donor/sibling items in `excluded_donor_artifacts` instead).

Keep internal thinking brief and focused on file/symbol localization; do NOT reconstruct full source files or line-by-line diffs. Respond ONLY with a compact JSON object:
{
  "target_files": ["exact/repo/path.py"],
  "target_symbols": ["ExactFunctionOrMethodOrClassName"],
  "excluded_donor_artifacts": ["donor_or_sibling_file_or_symbol_excluded"],
  "root_cause_and_fix_plan": "<=240 chars: 1-2 sentence diagnosis of the Wave-2 bug/feature and key code mechanism",
  "proposed_diff_sketch": "<=180 chars: 1-2 line key Python expression or call change (no full diff)"
}"""

BRANCH_WATCHDOG_SYSTEM_PROMPT = """You are an Off-Loop Contrastive Watchdog Branch operating in an isolated scratchpad.
You inspect hypergraph-isolated Wave-1 execution artifacts (from an earlier PR in the same repo) alongside the Wave-1 ticket and the NEW Wave-2 ticket.
Compare Wave-1's modified source files and symbols against what the NEW Wave-2 ticket asks to fix:
- SAME SUBSYSTEM / SHARED FILE: If Wave-2 operates in the same module or subsystem as Wave-1, list the exact Wave-1 source file path(s) and exact case-sensitive Wave-1 function/method/class symbol(s) in `invariant`. Put ONLY Wave-1 test files (`test_*.py`, `tests/...`) and Wave-1-only test names in `donor_only` — NEVER put a production file or production function/method from that shared module into `donor_only` when Wave-2 may also touch or extend it!
- DIFFERENT MODULE / SUBPACKAGE: Only when Wave-2 clearly targets a different module/printer/estimator than Wave-1, state in `invariant` that Wave-2 targets a different module, and list ALL Wave-1 source file paths, Wave-1 symbols, and Wave-1 test files in `donor_only` so Main does NOT copy them.

NEVER dump raw code diffs. Emit ONLY a compact JSON object to synthesize a <=400-byte Contrastive Applicability Card:
{
  "invariant": "<=140 chars: exact transferable Wave-1 source file path & case-sensitive symbol(s) for Wave-2 (or 'Wave-2 targets a different module than Wave-1')",
  "quote": "exact short verbatim substring (12..44 chars) copied character-for-character from WAVE1_ISOLATED_M0",
  "donor_only": "<=125 chars: Wave-1 test files (and Wave-1 source files/symbols ONLY if Wave-2 targets a different module) that Main MUST NOT copy",
  "pointer": "r1_patch_verify"
}"""


def pack_within_bytes(sections: list[str], max_bytes: int = MEMORY_BUDGET_BYTES) -> str:
    """Pack text blocks within max_bytes UTF-8 without mid-codepoint corruption."""
    out_parts: list[str] = []
    used = 0
    for sec in sections:
        s = (sec or "").strip()
        if not s:
            continue
        sep = 2 if out_parts else 0
        b = core.nb(s)
        if used + sep + b <= max_bytes:
            out_parts.append(s)
            used += sep + b
        else:
            rem = max_bytes - used - sep
            if rem >= 48:
                out_parts.append(core.clip_utf8_exact(s, rem))
            break
    return "\n\n".join(out_parts)


def build_arm0_context(bundle: dict[str, Any], max_bytes: int = MEMORY_BUDGET_BYTES) -> str:
    """Arm 0: Standard post-compaction summary + Wave-1 Diary entry only."""
    return pack_within_bytes(
        [
            bundle["checkpoint_summary"],
            bundle["diary_entry"]["body"],
        ],
        max_bytes=max_bytes,
    )


def build_arm1_unisolated_window(bundle: dict[str, Any], max_bytes: int = MEMORY_BUDGET_BYTES) -> str:
    """Arm 1: Post-compaction summary + reverse-chronological raw M0 turns WITHOUT hypergraph
    checkpoint jump or parallel-sibling Out(m) isolation, capped strictly at <= 2,400 B.
    """
    blocks = [bundle["checkpoint_summary"]]
    # Expand from most recent post-compaction / tail turns backwards without isolating siblings
    for t in reversed(bundle["m0_turns"]):
        if t["node_id"] == "cp1_sum":
            continue
        blocks.append(f"[Turn {t['turn_idx']} | {t['node_id']}]\n{t['text']}")
    return pack_within_bytes(blocks, max_bytes=max_bytes)


def fts5_search_wave1_m0(bundle: dict[str, Any], query: str, limit: int = 4) -> list[dict[str, Any]]:
    """Run C-native SQLite FTS5 lexical search over Wave-1 M0 turns."""
    con = sqlite3.connect(":memory:")
    try:
        con.execute("CREATE VIRTUAL TABLE m0_fts USING fts5(turn_idx UNINDEXED, node_id UNINDEXED, title, body)")
        by_idx: dict[int, dict[str, Any]] = {}
        for t in bundle["m0_turns"]:
            by_idx[int(t["turn_idx"])] = t
            con.execute(
                "INSERT INTO m0_fts(turn_idx, node_id, title, body) VALUES (?, ?, ?, ?)",
                (int(t["turn_idx"]), t["node_id"], t["title"], t["text"]),
            )
        toks = [
            w
            for w in re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", query or "")
            if w.lower() not in core.STOPWORDS
        ][:14]
        if not toks:
            toks = re.findall(r"[A-Za-z0-9_]{2,}", query or "")[:8]
        if not toks:
            return []
        fts_q = " OR ".join(f'"{w}"' for w in dict.fromkeys(toks))
        rows = con.execute(
            "SELECT turn_idx FROM m0_fts WHERE m0_fts MATCH ? ORDER BY bm25(m0_fts, 0.0, 0.0, 2.0, 1.0) LIMIT ?",
            (fts_q, limit),
        ).fetchall()
        return [by_idx[int(r[0])] for r in rows if int(r[0]) in by_idx]
    finally:
        con.close()


def collect_hypergraph_isolated_m0(bundle: dict[str, Any]) -> dict[str, Any]:
    """Use Session Hypergraph E to cross cp1 via last_message_ref and isolate causal Wave-1 turn_results."""
    g: core.CompactedSessionHypergraph = bundle["hypergraph"]
    bt = g.backtrack_from_anchor(bundle["post_compaction_anchor"])

    # Rank reachable turn_results by structural code/diff evidence density (excluding workspace housekeeping)
    def _code_density(nid: str) -> tuple[int, int]:
        txt = g.nodes[nid].text
        has_diff = int("diff --git" in txt or "@@" in txt or "Patched files:" in txt or "Modified/inspected files:" in txt)
        n_ents = len(g.nodes[nid].entities)
        return (-has_diff, -n_ents)

    ranked_nids = sorted(bt["reachable_turn_results"], key=_code_density)
    selected_nodes = [g.nodes[nid] for nid in ranked_nids[:2]]
    combined = "\n\n".join(f"[{n.node_id}]\n{n.text}" for n in selected_nodes)
    return {
        "selected_node_ids": [n.node_id for n in selected_nodes],
        "excluded_siblings": bt["excluded_siblings"],
        "disclosed_now": bt["disclosed_now"],
        "combined_text": combined,
    }


def _extract_deterministic_quote(source_text: str) -> str:
    """Pick a clean, informative 12..56 byte verbatim quote (file path or symbol line) from source_text."""
    for ln in source_text.splitlines():
        s = ln.strip()
        if any(s.startswith(p) for p in ("Patched files:", "Modified/inspected files:", "Patched symbols:")):
            cand = s[:56].strip()
            if len(cand) >= 10 and cand in source_text:
                return cand
    for ln in source_text.splitlines():
        s = ln.strip()
        if len(s) >= 12 and not s.startswith(("diff --git", "@@", "+++", "---")):
            cand = s[:48].strip()
            if cand in source_text:
                return cand
    return source_text.strip()[:36]


def verify_and_pin_contrastive_card(
    raw_card_or_json: str | dict[str, Any],
    isolated_m0: dict[str, Any],
    max_bytes: int = CARD_MAX_BYTES,
) -> tuple[str, dict[str, Any]]:
    """Deterministically enforce:
    1. Exact verbatim UTF-8 quote substring in isolated_m0['combined_text'] (re-pinning if hallucinated),
    2. Zero raw diff hunks ('diff --git' / '@@ '),
    3. Strict UTF-8 byte length <= 400 B.
    """
    src = isolated_m0["combined_text"]
    ptr_default = (isolated_m0.get("selected_node_ids") or ["r1_patch_verify"])[0]

    inv = ""
    quote = ""
    donor_only = ""
    ptr = ptr_default

    if isinstance(raw_card_or_json, dict):
        obj = raw_card_or_json
    else:
        txt = str(raw_card_or_json or "").strip()
        try:
            parsed = core.parse_json_loose(txt)
            obj = parsed if isinstance(parsed, dict) else {}
        except ValueError:
            obj = {}
        if not obj:
            m_q = re.search(r'\[quote:\s*"([^"]+)"\]', txt)
            if m_q:
                quote = m_q.group(1)
            for ln in txt.splitlines():
                ls = ln.strip()
                if ls.upper().startswith("INVARIANT:"):
                    inv = re.sub(r'\[quote:\s*"[^"]*"\]', "", ls.split(":", 1)[1]).strip()
                elif ls.upper().startswith(("DONOR_ONLY", "DO_NOT_COPY")):
                    donor_only = ls.split(":", 1)[1].strip()
                elif ls.upper().startswith("POINTER:"):
                    ptr_raw = re.sub(r'\[quote:\s*"[^"]*"\]', "", ls.split(":", 1)[1]).strip()
                    ptr = ptr_raw or ptr_default

    if obj:
        inv = str(obj.get("invariant") or "").strip()
        quote = str(obj.get("quote") or "").strip()
        donor_only = str(obj.get("donor_only") or obj.get("do_not_copy") or "").strip()
        ptr = str(obj.get("pointer") or ptr_default).strip() or ptr_default

    # Strip any accidental raw diff markers
    for bad_tok in ("diff --git", "@@ ", "+++ b/", "--- a/"):
        inv = inv.replace(bad_tok, "").strip()
        donor_only = donor_only.replace(bad_tok, "").strip()

    inv = re.sub(r"\s+", " ", inv)
    donor_only = re.sub(r"\s+", " ", donor_only)
    ptr = re.sub(r"\s+", "", ptr)[:28] or ptr_default

    repinned = False
    if not quote or len(quote) < 6 or quote not in src or "\n" in quote or "diff --git" in quote:
        repinned = bool(quote)
        quote = _extract_deterministic_quote(src)
    if len(quote) > 52:
        quote = quote[:52]
        if quote not in src:
            quote = _extract_deterministic_quote(src)

    if not inv:
        inv = "Check shared package architecture and verify exact Wave-2 target symbol."
    if not donor_only:
        donor_only = "Do not copy Wave-1-only symbols, files, or test fixtures."

    # Iteratively fit strictly within <= 400 UTF-8 bytes while preserving the exact verbatim quote pin!
    inv_cap, don_cap = 145, 115
    card = ""
    for _ in range(8):
        inv_s = core.clip_utf8_exact(inv, inv_cap)
        don_s = core.clip_utf8_exact(donor_only, don_cap)
        card = (
            f"INVARIANT: {inv_s}\n"
            f"DO_NOT_COPY: {don_s}\n"
            f"POINTER: {ptr} [quote: \"{quote}\"]"
        )
        if core.nb(card) <= max_bytes:
            break
        inv_cap = max(36, int(inv_cap * 0.78))
        don_cap = max(32, int(don_cap * 0.78))

    if core.nb(card) > max_bytes:
        # Guaranteed <= max_bytes emergency compact layout preserving verbatim quote
        short_q = quote[:32] if quote[:32] in src else quote
        card = (
            f"INVARIANT: {core.clip_utf8_exact(inv, 70)}\n"
            f"DO_NOT_COPY: {core.clip_utf8_exact(donor_only, 60)}\n"
            f"POINTER: {ptr[:20]} [quote: \"{short_q}\"]"
        )
        quote = short_q

    quote_ok = (quote in src) and (f'[quote: "{quote}"]' in card) and (core.nb(card) <= max_bytes)
    return card, {
        "bytes": core.nb(card),
        "quote_verified": quote_ok,
        "verified_quote": quote,
        "repinned_hallucinated_quote": repinned,
        "pointer": ptr,
    }


def is_exp_module_forbidden_in_card(exp_code_files: list[str], card_txt: str) -> bool:
    """Return True iff the Contrastive Card's DO_NOT_COPY line forbids a Wave-1 source file
    (using identifier boundaries so `test_codegen.py` never falsely matches `codegen.py`).
    """
    if "different module" in (card_txt or "").lower():
        return True
    dnc_line = next(
        (ln for ln in (card_txt or "").splitlines() if ln.startswith("DO_NOT_COPY:")),
        "",
    )
    for ef in exp_code_files:
        if ef in dnc_line:
            return True
        base = ef.rsplit("/", 1)[-1]
        if base and re.search(rf"(?<![A-Za-z0-9_]){re.escape(base)}\b", dnc_line):
            return True
    return False


def _parse_plan_output(raw_content: str) -> dict[str, Any]:
    try:
        obj = core.parse_json_loose(raw_content)
        if isinstance(obj, dict):
            return {
                "target_files": obj.get("target_files") or [],
                "target_symbols": obj.get("target_symbols") or [],
                "excluded_donor_artifacts": obj.get("excluded_donor_artifacts") or [],
                "root_cause_and_fix_plan": str(obj.get("root_cause_and_fix_plan") or ""),
                "proposed_diff_sketch": str(obj.get("proposed_diff_sketch") or ""),
            }
    except ValueError:
        pass
    # Fallback regex extraction if prose returned
    files = re.findall(r"[A-Za-z0-9_./-]+\.py", raw_content or "")
    syms = re.findall(r"\b(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)", raw_content or "")
    return {
        "target_files": list(dict.fromkeys(files))[:6],
        "target_symbols": list(dict.fromkeys(syms))[:8],
        "excluded_donor_artifacts": [],
        "root_cause_and_fix_plan": (raw_content or "")[:1000],
        "proposed_diff_sketch": "",
    }


def run_study1_arm(
    pair: dict[str, Any],
    bundle: dict[str, Any],
    arm: str,
    model: str,
    ledger: core.Ledger | None = None,
) -> dict[str, Any]:
    """Execute one (pair, arm, model) Wave-2 evaluation under strict <= 2,400 B injected memory budget."""
    assert arm in ARMS, f"Unknown arm: {arm}"
    led = core.LEDGER if ledger is None else ledger

    branch_cost = 0.0
    pull_cost = 0.0
    card_meta: dict[str, Any] = {}
    pulled_turn_ids: list[str] = []

    if arm == "arm0_summary":
        mem_ctx = build_arm0_context(bundle, max_bytes=MEMORY_BUDGET_BYTES)

    elif arm == "arm1_unisolated_window":
        mem_ctx = build_arm1_unisolated_window(bundle, max_bytes=MEMORY_BUDGET_BYTES)

    elif arm == "arm2_lexical_pull":
        base_ctx = build_arm0_context(bundle, max_bytes=700)
        q_prompt = (
            f"Repository: {pair['repo']}\n"
            f"Compacted Session Context:\n{base_ctx}\n\n"
            f"New Wave-2 Issue ({pair['related_instance_id']}):\n"
            f"{core.clip_utf8_exact(pair['rel_problem_statement'], 1400)}\n\n"
            'Emit ONLY JSON `{"query": "<keywords to search Wave-1 M0 tool logs>"}` to pull raw Wave-1 turns.'
        )
        q_res = core.chat_completion(
            model=model,
            messages=[{"role": "user", "content": q_prompt}],
            phase="study1_arm2_pull_query",
            max_tokens=PULL_QUERY_MAX_TOKENS,
            json_object=True,
            meta={"pair_id": pair["pair_id"], "arm": arm},
            ledger=led,
        )
        pull_cost += float(q_res["cost_usd"])
        try:
            q_obj = core.parse_json_loose(q_res["content"])
            search_q = str((q_obj or {}).get("query") or "") if isinstance(q_obj, dict) else ""
        except ValueError:
            search_q = ""
        if not search_q.strip():
            search_q = pair["rel_problem_statement"][:240]

        hits = fts5_search_wave1_m0(bundle, search_q, limit=3)
        pulled_turn_ids = [h["node_id"] for h in hits]
        raw_blocks = [base_ctx] + [
            f"[FTS5 Pulled Raw Turn {h['turn_idx']} | {h['node_id']}]\n{h['text']}"
            for h in hits
        ]
        mem_ctx = pack_within_bytes(raw_blocks, max_bytes=MEMORY_BUDGET_BYTES)

    elif arm == "arm3_smash_hypergraph_contrastive":
        isolated_m0 = collect_hypergraph_isolated_m0(bundle)
        branch_user = (
            f"REPO: {pair['repo']}\n"
            f"WAVE-1 TICKET ({pair['experience_instance_id']}):\n"
            f"{core.clip_utf8_exact(pair['exp_problem_statement'], 900)}\n\n"
            f"WAVE1_ISOLATED_M0 (parallel siblings excluded via hypergraph Out(m); crossed cp1 via last_message_ref):\n"
            f"{core.clip_utf8_exact(isolated_m0['combined_text'], 2600)}\n\n"
            f"NEW WAVE-2 TICKET ({pair['related_instance_id']}):\n"
            f"{core.clip_utf8_exact(pair['rel_problem_statement'], 1200)}\n\n"
            "Synthesize the <=400B JSON Contrastive Applicability Card separating transferable repo/module invariant "
            "(with verbatim quote from WAVE1_ISOLATED_M0) from Wave-1-only files/symbols/edits that Main must NOT over-imitate."
        )
        b_res = core.chat_completion(
            model=model,
            messages=[
                {"role": "system", "content": BRANCH_WATCHDOG_SYSTEM_PROMPT},
                {"role": "user", "content": branch_user},
            ],
            phase="study1_arm3_watchdog_branch",
            max_tokens=BRANCH_MAX_TOKENS,
            json_object=True,
            meta={"pair_id": pair["pair_id"], "arm": arm},
            ledger=led,
        )
        branch_cost += float(b_res["cost_usd"])
        card_txt, card_meta = verify_and_pin_contrastive_card(
            b_res["content"],
            isolated_m0,
            max_bytes=CARD_MAX_BYTES,
        )
        # Gate hypergraph POINTER dereference by the Contrastive Card's DO_NOT_COPY verdict:
        # if the Watchdog flagged Wave-1's source file(s) in DO_NOT_COPY (cross-module shift), withhold raw Wave-1 code
        # to prevent over-imitation; otherwise follow POINTER into sibling-isolated Wave-1 M0 within matched <= 2,400 B!
        forbids_exp_module = is_exp_module_forbidden_in_card(pair["exp_code_files"], card_txt)
        arm3_sections = [
            bundle["checkpoint_summary"],
            f"[Off-Loop Contrastive Watchdog Card ({card_meta['bytes']} B <= 400 B)]\n{card_txt}",
        ]
        if not forbids_exp_module:
            ptr_id = card_meta.get("pointer") or "r1_patch_verify"
            g_hg: core.CompactedSessionHypergraph = bundle["hypergraph"]
            ptr_text = (
                g_hg.nodes[ptr_id].text
                if ptr_id in g_hg.nodes
                else isolated_m0["combined_text"]
            )
            arm3_sections.append(
                f"[Hypergraph-Isolated Pointer Dereference | {ptr_id} (parallel siblings excluded)]\n{ptr_text}"
            )
        mem_ctx = pack_within_bytes(arm3_sections, max_bytes=MEMORY_BUDGET_BYTES)

    assert core.nb(mem_ctx) <= MEMORY_BUDGET_BYTES, f"Memory budget exceeded: {core.nb(mem_ctx)}"

    main_user = (
        f"Repository: {pair['repo']}\n"
        f"=== INJECTED SESSION MEMORY ({core.nb(mem_ctx)} B / {MEMORY_BUDGET_BYTES} B budget) ===\n"
        f"{mem_ctx}\n\n"
        f"=== NEW WAVE-2 GITHUB ISSUE ({pair['related_instance_id']}) ===\n"
        f"{core.clip_utf8_exact(pair['rel_problem_statement'], 2400)}\n\n"
        "Produce the JSON patch plan for this Wave-2 issue."
    )
    m_res = core.chat_completion(
        model=model,
        messages=[
            {"role": "system", "content": MAIN_SYSTEM_PROMPT},
            {"role": "user", "content": main_user},
        ],
        phase=f"study1_main_{arm}",
        max_tokens=MAIN_MAX_TOKENS,
        json_object=True,
        meta={"pair_id": pair["pair_id"], "arm": arm},
        ledger=led,
    )
    plan = _parse_plan_output(m_res["content"])
    metrics = core.evaluate_patch_plan(pair, bundle, plan)

    return {
        "pair_id": pair["pair_id"],
        "split": pair.get("split", "unknown"),
        "repo": pair["repo"],
        "experience_instance_id": pair["experience_instance_id"],
        "related_instance_id": pair["related_instance_id"],
        "arm": arm,
        "model": model,
        "injected_memory_bytes": core.nb(mem_ctx),
        "contrastive_card_meta": card_meta,
        "pulled_turn_ids": pulled_turn_ids,
        "plan": plan,
        "metrics": metrics,
        "cost_usd": round(branch_cost + pull_cost + float(m_res["cost_usd"]), 8),
        "branch_cost_usd": round(branch_cost, 8),
        "main_cost_usd": round(float(m_res["cost_usd"]) + pull_cost, 8),
    }
