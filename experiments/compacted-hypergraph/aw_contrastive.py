"""Study 2: AppWorld Live Execution — Curing R56's Over-Imitation with <400 B Contrastive Watchdog Cards.

Architecture (`ContrastiveWatchdogArm`):
- Operates over the exact frozen leak-free bank `m0sup_bank_r1` (`train_90 + tc_hold_279` = 369 episodes,
  1,511 unique bank secrets union-masked, 0 `*.eval.json` / `ground_truth/` opens enforced via sys.addaudithook).
- Silence-by-Default:
  - Step-0 (`begin`): emits ONLY the verified `cc21` completion convention note (zero SPINE FRAME /
    QUESTION FRAME / uncontrasted donor write chains).
  - Mid-episode (`after_step`): emits 0 bytes whenever no login auth convention, live page-boundary hit,
    4xx failure, or bank-contrasted mutating API/workflow is active.
- Triggered Off-Loop Contrastive Watchdog Branch:
  - Inspects matched donor prompt + donor M0 Turn #k + donor write chain vs current task prompt inside
    Branch's isolated scratchpad (NEVER injecting raw donor Python code into Main!).
  - Delivers a verified <= 400 B quote-pinned Contrastive Applicability Card:
      INVARIANT: verified API/optional-arg contract [quote: "<exact substring of masked donor M0 Turn #k>"]
      DO_NOT_COPY: donor-only API calls/args serving donor-specific instructions absent from current prompt
      POINTER: Turn <k>
"""
from __future__ import annotations

import collections
import json
import os
import re
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import chg_core as core

AW_U_DIR = core.ROOT / "experiments" / "appworld-unified"
S1_DIR = core.ROOT / "experiments" / "appworld-stage1"
S2_DIR = core.ROOT / "experiments" / "appworld-stage2"
BEAM_U_DIR = core.ROOT / "experiments" / "beam-unified"

DATA_SRC = core.ROOT / "runs" / "bench-recon" / "appworld-check" / "data"
AW_RUN_DIR = core.RUN_DIR / "study2"
AW_ROOT_CHG = core.RUN_DIR / "aw_root"
OUTPUTS_CHG = AW_ROOT_CHG / "experiments" / "outputs"

M0SUP_RESULTS = core.ROOT / "runs" / "appworld-m0sup" / "results"
M0SUP_OUTPUTS = core.ROOT / "runs" / "appworld-m0sup" / "aw_root" / "experiments" / "outputs"
R56_RESULTS = core.ROOT / "runs" / "appworld-unified" / "results"
R56_OUTPUTS = core.ROOT / "runs" / "appworld-unified" / "aw_root" / "experiments" / "outputs"

EXP_NAME = "awc_pilot24"
CARD_MAX_BYTES = 400
HARD_STEP_NOTE_BYTES = 1200
WATCHDOG_MAX_TOKENS = 4096

FAIL_ENRICHED_SCENARIOS = ("ce73d68", "fddb6b6", "7b97e6d", "6474048")
CONTROL_SCENARIOS = ("b6d1f70", "96bf160", "5238afc", "9bf2c8a")
PILOT_TASKS = tuple(
    f"{sc}_{i}"
    for sc in (*FAIL_ENRICHED_SCENARIOS, *CONTROL_SCENARIOS)
    for i in (1, 2, 3)
)

AW_STOPWORDS = frozenset(
    {
        "a", "an", "the", "to", "of", "in", "on", "for", "with", "my", "me", "and",
        "or", "from", "all", "that", "is", "are", "it", "its", "be", "as", "at",
        "by", "have", "has", "i", "please", "can", "you", "will", "this", "those",
        "them", "they", "their", "our", "out", "over", "into", "any", "some",
    }
)

WATCHDOG_SYSTEM_PROMPT = """You are an Off-Loop Contrastive Watchdog Branch for a tool-using coding agent.
You inspect a verified past donor episode's prompt, full write-API list, and masked M0 Turn #k in an isolated scratchpad, comparing them against the CURRENT task prompt and target API schema.
Follow three strict contrastive rules:
1. NEVER place an API or argument required by the CURRENT task prompt into `do_not_copy` (e.g., if the current task asks to buy/make an order, NEVER forbid `amazon.place_order`).
2. For `gmail.reply_to_email` when following up on sent/outbox threads that the user originally sent, passing explicit `email_addresses=[recipient_email]` is required so the reply is addressed to the recipient instead of back to the sender — keep `email_addresses=[...]` in `invariant`, NEVER in `do_not_copy`.
3. For `gmail.forward_email_thread`, `draft_not_send=True` + `update_draft` + `send_email_from_draft` preserves the original thread's attachments automatically when prefixing/editing a body note; put `upload_attachments_to_draft` in `do_not_copy` whenever the current task adds no new external file from `file_system` (and if the current task needs no body edit at all, keep `draft_not_send=False` and put `draft_not_send=True`, `update_draft`, `upload_attachments_to_draft` in `do_not_copy`).
4. For `amazon.move_product_from_wish_list_to_cart` when ordering exclusively from wishlist items within a budget, check/clear any pre-existing unrelated cart items before moving wishlist quantities and placing the order.

NEVER emit raw Python code blocks. Return ONLY a JSON object for a <=400-byte Contrastive Applicability Card:
{
  "invariant": "<=145 chars: exact API & required/optional argument contract that applies to the CURRENT task (e.g. email_addresses=[...], draft_not_send=True + update_draft, move_product_from_wish_list_to_cart(quantity=...), clear_cart_first=True)",
  "quote": "exact short verbatim substring (10..44 chars) copied character-for-character from DONOR_M0_TURN",
  "do_not_copy": "<=125 chars: donor write APIs or optional args that served ONLY donor-specific prompt clauses ABSENT from the current task",
  "pointer": "Turn <k>"
}"""

_ENV_READY = False


def setup_appworld_chg_env(dry: bool = True) -> None:
    """Configure read-only imports from existing AppWorld modules while isolating all writes
    and APPWORLD_ROOT strictly under runs/compacted-hypergraph/ and routing all LLM billing
    through chg_core.LEDGER (CODE_CAP = $2.60).
    """
    global _ENV_READY
    core.LEDGER.dry = bool(dry)

    for p in (str(AW_U_DIR), str(BEAM_U_DIR), str(S2_DIR), str(S1_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)

    for d in (core.RUN_DIR, AW_RUN_DIR, AW_ROOT_CHG, OUTPUTS_CHG):
        d.mkdir(parents=True, exist_ok=True)
    data_link = AW_ROOT_CHG / "data"
    if not data_link.exists():
        data_link.symlink_to(DATA_SRC)

    os.environ["APPWORLD_ROOT"] = str(AW_ROOT_CHG)
    import aw_u_core as awc_u
    awc_u.setup(dry=True)

    # Re-override APPWORLD_ROOT & path_store strictly to runs/compacted-hypergraph/aw_root!
    os.environ["APPWORLD_ROOT"] = str(AW_ROOT_CHG)
    if "appworld" in sys.modules:
        from appworld.common.path_store import path_store
        path_store.update_root(str(AW_ROOT_CHG))

    import index as ix
    s1_outputs = core.ROOT / "runs" / "appworld-stage1" / "aw_root" / "experiments" / "outputs"
    s2_outputs = core.ROOT / "runs" / "appworld-stage2" / "aw_root" / "experiments" / "outputs"

    def chg_task_dir(episode: str) -> Path:
        exp, tid = episode.split("/")
        if exp.startswith("awc_"):
            return OUTPUTS_CHG / exp / "tasks" / tid
        if exp.startswith("awu_"):
            return R56_OUTPUTS / exp / "tasks" / tid
        if exp.startswith("m0sup_"):
            return M0SUP_OUTPUTS / exp / "tasks" / tid
        if exp.startswith("s2_"):
            return s2_outputs / exp / "tasks" / tid
        return s1_outputs / exp / "tasks" / tid

    ix.task_dir = chg_task_dir

    # Route AppWorld ReAct agent's llm.chat strictly through chg_core.chat_completion & chg_core.LEDGER!
    import llm

    def chg_routed_chat(messages: list[dict], tag: dict, extra: dict | None = None, max_retries: int = 5) -> dict:
        if core.LEDGER.dry:
            raise core.DryRunCall(f"LLM call blocked in dry mode (tag={tag})")
        max_toks = int((extra or {}).get("max_tokens") or 4096)
        temp = float((extra or {}).get("temperature") or 0.0)
        seed = int((extra or {}).get("seed") or 0)
        try:
            res = core.chat_completion(
                model="catsco/deepseek-flash",
                messages=messages,
                phase="study2_appworld_main",
                max_tokens=max_toks,
                temperature=temp,
                seed=seed,
                meta=tag,
                ledger=core.LEDGER,
                max_retries=max_retries,
            )
        except core.BudgetStop as exc:
            raise llm.BudgetExceeded(str(exc)) from exc
        return {
            "content": res["content"],
            "reasoning_content": res.get("reasoning_content") or "",
            "usage": res.get("usage") or {},
            "finish_reason": res.get("finish_reason"),
            "cost_usd": res["cost_usd"],
            "upstream_model": res["model"],
            "latency_s": res["latency_s"],
        }

    llm.chat = chg_routed_chat
    _ENV_READY = True


def load_frozen_bank_store():
    """Load the exact 369-episode leak-free frozen bank (train_90 + m0sup_bank_r1 tc_hold_279)."""
    if not _ENV_READY:
        setup_appworld_chg_env(dry=core.LEDGER.dry)
    import aw_u_store as S
    return S.build_store(include_tc_hold=True)


def _content_toks(text: str) -> set[str]:
    return {
        w
        for w in re.findall(r"[a-z0-9_]+", (text or "").lower())
        if len(w) >= 3 and w not in AW_STOPWORDS
    }


def _intent_overlap(query_instr: str, donor_instr: str) -> float:
    qt = _content_toks(query_instr)
    dt = _content_toks(donor_instr)
    if not qt or not dt:
        return 0.0
    return (2.0 * len(qt & dt)) / (len(qt) + len(dt))


def _find_exact_turn_for_nondefault(store, coord: dict[str, Any]) -> int:
    """Select the exact turn_idx within coord['turns'] where the non-default optional arg appears."""
    nd_keys = [s.split("=", 1)[0] for s in (coord.get("nondefault") or [])]
    if nd_keys:
        for ti in coord.get("turns") or [coord["turn_idx"]]:
            blob = store.rt.turns[ti]["user_text"] + "\n" + store.rt.turns[ti]["asst_text"]
            if all(f"{k}=" in blob or f"{k})" in blob or f"'{k}'" in blob for k in nd_keys):
                return int(ti)
        for ti in coord.get("turns") or [coord["turn_idx"]]:
            blob = store.rt.turns[ti]["user_text"] + "\n" + store.rt.turns[ti]["asst_text"]
            if any(k in blob for k in nd_keys):
                return int(ti)
    return int(coord["turn_idx"])


def _extract_turn_quote(turn_blob: str, preferred_tokens: list[str]) -> str:
    """Pick a verified 10..44 char verbatim substring from masked M0 turn_blob."""
    for tok in preferred_tokens:
        if not tok:
            continue
        for ln in turn_blob.splitlines():
            s = ln.strip()
            if tok in s and "<secret>" not in s:
                idx = s.find(tok)
                cand = s[max(0, idx - 4) : idx + max(len(tok), 22)].strip()
                cand = cand[:44].strip()
                if len(cand) >= 8 and cand in turn_blob:
                    return cand
        if len(tok) >= 8 and tok in turn_blob:
            return tok[:44]
    for ln in turn_blob.splitlines():
        s = ln.strip()
        if len(s) >= 12 and not s.startswith(("[Episode", "Task:", "output:")):
            cand = s[:38].strip()
            if cand in turn_blob:
                return cand
    return turn_blob.strip()[:30]


def verify_appworld_contrastive_card(
    raw_card: str | dict[str, Any],
    turn_k: int,
    turn_blob: str,
    secret_re: re.Pattern | None,
    preferred_tokens: list[str] | None = None,
    max_bytes: int = CARD_MAX_BYTES,
) -> tuple[str, dict[str, Any]]:
    """Enforce <= 400 B, exact verbatim substring quote in masked donor M0 Turn #k, and 0 bank secrets."""
    import aw_u_store as S

    if isinstance(raw_card, dict):
        obj = raw_card
    else:
        try:
            parsed = core.parse_json_loose(str(raw_card or ""))
            obj = parsed if isinstance(parsed, dict) else {}
        except ValueError:
            obj = {}

    inv = re.sub(r"\s+", " ", str(obj.get("invariant") or "").strip())
    quote = str(obj.get("quote") or "").strip()
    dnc = re.sub(r"\s+", " ", str(obj.get("do_not_copy") or obj.get("donor_only") or "none").strip())
    ptr = f"Turn {turn_k}"

    # Mask any secret before formatting
    inv, _ = S.mask_with_re(secret_re, inv)
    dnc, _ = S.mask_with_re(secret_re, dnc)
    quote, _ = S.mask_with_re(secret_re, quote)

    # Strip multi-line code fences if any
    inv = inv.replace("```", "").strip()
    dnc = dnc.replace("```", "").strip()

    repinned = False
    if not quote or len(quote) < 6 or quote not in turn_blob or "\n" in quote:
        repinned = bool(quote)
        quote = _extract_turn_quote(turn_blob, preferred_tokens or [])
    if len(quote) > 46:
        short = quote[:46]
        quote = short if short in turn_blob else _extract_turn_quote(turn_blob, preferred_tokens or [])

    if not inv:
        inv = f"Check verified optional arguments in {ptr} before mutating."
    if not dnc:
        dnc = "none"

    inv_cap, dnc_cap = 150, 125
    card = ""
    for _ in range(8):
        card = (
            f"INVARIANT: {core.clip_utf8_exact(inv, inv_cap)} [quote: \"{quote}\"]\n"
            f"DO_NOT_COPY: {core.clip_utf8_exact(dnc, dnc_cap)}\n"
            f"POINTER: {ptr}"
        )
        card, _ = S.mask_with_re(secret_re, card)
        if core.nb(card) <= max_bytes:
            break
        inv_cap = max(40, int(inv_cap * 0.78))
        dnc_cap = max(32, int(dnc_cap * 0.78))

    if core.nb(card) > max_bytes:
        sq = quote[:28] if quote[:28] in turn_blob else quote
        card = (
            f"INVARIANT: {core.clip_utf8_exact(inv, 72)} [quote: \"{sq}\"]\n"
            f"DO_NOT_COPY: {core.clip_utf8_exact(dnc, 64)}\n"
            f"POINTER: {ptr}"
        )
        card, _ = S.mask_with_re(secret_re, card)
        quote = sq

    quote_ok = (quote in turn_blob) and (f'[quote: "{quote}"]' in card) and (core.nb(card) <= max_bytes)
    return card, {
        "turn_idx": turn_k,
        "bytes": core.nb(card),
        "quote_verified": quote_ok,
        "verified_quote": quote,
        "repinned": repinned,
    }


class ContrastiveWatchdogArm:
    """Silence-by-Default + Triggered Off-Loop <400 B Quote-Pinned Contrastive Watchdog Arm for AppWorld."""

    name = "smash_contrastive_watchdog"

    def __init__(self, store, dry_fallback: bool = False) -> None:
        self.store = store
        self.rt = store.rt
        self.dry_fallback = bool(dry_fallback)
        self.reset_task()

    def reset_task(self) -> None:
        self._pull_st: dict[str, Any] = {"cursors": {}, "n_cursor": 0, "question": ""}
        self._shown: set[Any] = set()
        self._forbidden_apis: set[str] = set()
        self._active_apps: set[str] = set()
        self._current_instruction: str = ""
        self._current_task_id: str = ""
        self._current_allowed_apps: list[str] = []
        self.log: dict[str, Any] = {
            "arm": self.name,
            "bank_name": self.store.bank_name,
            "begin_bytes": 0,
            "cc_decision": None,
            "cc_support": None,
            "step_notes": 0,
            "step_note_bytes_total": 0,
            "step_note_bytes_max": 0,
            "silent_steps": 0,
            "watchdog_cards_emitted": 0,
            "watchdog_branch_llm_calls": 0,
            "watchdog_cards": [],
            "pagination_alerts": 0,
            "backtraces_4xx": 0,
            "pull_calls": {"read_turns": 0},
            "stale_secret_reuse": 0,
            "mask_placeholder_reuse": 0,
        }

    def tool_read_turns(self, turn_indices: list[int] | int | None = None, cursor: str | None = None) -> str:
        import aw_u_store as S

        if isinstance(turn_indices, int):
            idxs: list[int] | None = [turn_indices]
        elif isinstance(turn_indices, tuple):
            idxs = list(turn_indices)
        else:
            idxs = turn_indices
        txt, _ = self.rt.read_turns(idxs, cursor, self._pull_st)
        safe_out, _ = S.mask_with_re(self.store.secret_re, txt)
        self.log["pull_calls"]["read_turns"] += 1
        return safe_out

    def namespace(self) -> dict[str, Any]:
        # Bind read_turns silently in user_ns if Main chooses to follow a card's POINTER: Turn <k>
        return {"read_turns": self.tool_read_turns}

    def begin(self, ctx: dict[str, Any]) -> str:
        """Silence-by-Default Step-0: ONLY verified cc21 completion convention (0 uncontrasted donor dumps)."""
        import aw_u_store as S

        instr = str(ctx.get("instruction") or "")
        self._current_instruction = instr
        self._current_task_id = str(ctx.get("task_id") or "")
        self._current_allowed_apps = list(ctx.get("allowed_apps") or [])
        self._pull_st["question"] = instr

        cc_txt, cc_dec = self.store.cc21_note(instr)
        self.log["cc_decision"] = cc_dec.get("decision")
        self.log["cc_support"] = cc_dec.get("support")
        if not cc_txt:
            self.log["begin_bytes"] = 0
            return ""
        out = "\n\n" + cc_txt
        out, _ = S.mask_with_re(self.store.secret_re, out)
        self.log["begin_bytes"] = core.nb(out)
        return out

    def _audit_code_for_leaks(self, code: str, rec: Any) -> None:
        import aw_u_store as S
        import index as ix

        if not code:
            return
        self.log["mask_placeholder_reuse"] += code.count(S.MASK)
        if not self.store.secret_re:
            return
        hits = set(self.store.secret_re.findall(code))
        if not hits:
            return
        live_vals: set[str] = set()
        for c in getattr(rec, "calls", ()):
            for _, v in ix.leaves(c.get("response_body")):
                if isinstance(v, str) and len(v) >= S.MIN_SECRET_LEN:
                    live_vals.add(v)
        stale = hits - live_vals
        if stale:
            self.log["stale_secret_reuse"] += len(stale)

    def _select_contrasted_donor(self, app: str, write_api: str) -> dict[str, Any] | None:
        """Return a verified bank donor exemplar iff (app, write_api) has a genuine historical contrast
        applicable to the current task; otherwise return None (100% Silence-by-Default).
        """
        cands = self.store.write_api_coords.get((app, write_api)) or []
        if not cands:
            return None

        # Enrich each candidate with intent overlap & donor-only extra write calls
        enriched: list[tuple[tuple, dict[str, Any]]] = []
        for ex in cands:
            d = self.store.d_by_ep.get(ex["episode"]) or {}
            w_sum = d.get("write_ops_summary") or {}
            donor_writes = sorted(
                {
                    k.split(":", 1)[0]
                    for k in w_sum
                    if k.endswith(":200") and not k.startswith("supervisor.complete_task")
                }
            )
            extra_writes = [w for w in donor_writes if w != f"{app}.{write_api}"]
            nd = list(ex.get("nondefault") or [])
            # Mere scalar count arguments (`quantity=4`) are task-instance literals, not hidden API contracts;
            # keep Silence-by-Default unless a semantic optional flag/recipient arg exists (or wishlist->cart workflow).
            semantic_nd = [x for x in nd if not x.startswith("quantity=")]
            is_wishlist_move = (app, write_api) == ("amazon", "move_product_from_wish_list_to_cart")
            if not semantic_nd and not (is_wishlist_move and nd):
                continue
            ov = _intent_overlap(self._current_instruction, ex["instruction"])
            is_pass = 0 if ex["status"] == "official_pass" else 1
            has_sem = 0 if semantic_nd else 1
            enriched.append(
                (
                    (has_sem, -ov, is_pass, -len(extra_writes), ex["nid"]),
                    {
                        **ex,
                        "intent_overlap": ov,
                        "donor_writes": donor_writes,
                        "extra_writes": extra_writes,
                    },
                )
            )

        if not enriched:
            return None

        # High-frequency generic endpoints (> 15 bank exemplars, e.g. amazon.add_product_to_cart with 66)
        # fire ONLY when the current prompt shares high symmetric domain-intent overlap (>= 0.52) with a verified donor!
        enriched.sort(key=lambda x: x[0])
        best = enriched[0][1]
        if len(cands) > 15 and best["intent_overlap"] < 0.52:
            return None
        return best

    def _offline_deterministic_card_payload(
        self,
        app: str,
        write_api: str,
        donor: dict[str, Any],
        turn_k: int,
    ) -> dict[str, str]:
        """Deterministic schema+prompt-contrast synthesizer used ONLY when dry_fallback=True in $0 unit tests."""
        q_low = self._current_instruction.lower()
        d_low = donor["instruction"].lower()
        nd_list = donor.get("nondefault") or []
        nd_keys = [s.split("=", 1)[0] for s in nd_list]
        extra_w = list(donor.get("extra_writes") or [])

        # Determine which donor extra write calls correspond to donor-only prompt clauses absent in current task
        forbid_extras: list[str] = []
        keep_extras: list[str] = []
        for ew in extra_w:
            api_short = ew.split(".", 1)[-1]
            if "upload_attachment" in api_short:
                has_new_file = ("file system" in q_low or "file_system" in q_low or "additional attachment" in q_low or "~/" in q_low)
                (keep_extras if has_new_file else forbid_extras).append(ew)
            elif api_short in ("update_draft", "send_email_from_draft"):
                needs_body_edit = any(w in q_low for w in ("note", "prefix", "body", "saying", "draft"))
                (keep_extras if needs_body_edit else forbid_extras).append(ew)
            elif "unread" in api_short or "starred" in api_short:
                wants_flag = ("unread" in q_low or "star" in q_low)
                (keep_extras if wants_flag else forbid_extras).append(ew)
            elif "promo_code" in api_short:
                wants_promo = "promo" in q_low
                (keep_extras if wants_promo else forbid_extras).append(ew)
            else:
                if api_short.replace("_", " ") not in q_low and api_short.replace("_", " ") in d_low:
                    forbid_extras.append(ew)

        if (app, write_api) == ("gmail", "forward_email_thread"):
            needs_body_edit = any(w in q_low for w in ("note", "prefix", "body", "saying", "draft"))
            if needs_body_edit:
                inv = (
                    "Use gmail.forward_email_thread(..., draft_not_send=True) (preserves original attachments), "
                    "then update_draft + send_email_from_draft."
                )
            else:
                inv = "Call gmail.forward_email_thread(..., draft_not_send=False) to forward directly."
                forbid_extras = ["draft_not_send=True"] + [x for x in extra_w if x not in forbid_extras] + forbid_extras
        elif (app, write_api) == ("gmail", "reply_to_email") and "email_addresses" in nd_keys:
            inv = "Pass explicit email_addresses=[...] (recipient addresses from thread) to gmail.reply_to_email."
        elif (app, write_api) == ("amazon", "move_product_from_wish_list_to_cart"):
            inv = (
                "Clear pre-existing cart first and use amazon.move_product_from_wish_list_to_cart(product_id=..., quantity=...) "
                "so items leave wish_list."
            )
        else:
            nd_str = ", ".join(nd_list) if nd_list else "verified args"
            chain_str = f" + {', '.join(keep_extras[:2])}" if keep_extras else ""
            inv = f"Verified {app}.{write_api} contract uses ({nd_str}){chain_str}."

        dnc = ", ".join(dict.fromkeys(forbid_extras)) + " (donor-only)" if forbid_extras else "none (avoid unrequested donor mutations)"
        pref_q = nd_keys[0] if nd_keys else write_api
        return {
            "invariant": inv,
            "quote": pref_q,
            "do_not_copy": dnc,
            "pointer": f"Turn {turn_k}",
        }

    def _synthesize_watchdog_card(self, app: str, write_api: str, donor: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        """Run Off-Loop Watchdog Branch in isolated scratchpad and deterministically verify <= 400 B + quote pin."""
        import index as ix

        turn_k = _find_exact_turn_for_nondefault(self.store, donor)
        t_rec = self.store.rt.turns[turn_k]
        turn_blob = t_rec["user_text"] + "\n" + t_rec["asst_text"]
        nd_keys = [s.split("=", 1)[0] for s in (donor.get("nondefault") or [])]
        pref_tokens = nd_keys + [write_api, f"{app}.{write_api}"]

        if core.LEDGER.dry and self.dry_fallback:
            raw_payload: str | dict[str, Any] = self._offline_deterministic_card_payload(app, write_api, donor, turn_k)
        else:
            doc = (ix.api_docs(app) or {}).get(write_api) or {}
            param_summary = [
                f"{p['name']}({'req' if p.get('required') else 'opt, default=' + repr(p.get('default'))})"
                for p in (doc.get("parameters") or [])
                if p.get("name") != "access_token"
            ]
            branch_prompt = (
                f"CURRENT TASK PROMPT:\n{self._current_instruction}\n\n"
                f"TARGET MUTATING API: {app}.{write_api}({', '.join(param_summary)})\n\n"
                f"MATCHED DONOR EPISODE ({donor['episode']}, {donor['status']}):\n"
                f"Donor Prompt: {donor['instruction']}\n"
                f"Donor Full Write Calls: {donor['donor_writes']}\n"
                f"Donor Non-Default Optional Args on {app}.{write_api}: {donor['nondefault']}\n\n"
                f"DONOR_M0_TURN (Turn {turn_k}, secrets masked):\n"
                f"{core.clip_utf8_exact(turn_blob, 2200)}\n\n"
                "Emit ONLY the JSON Contrastive Applicability Card (<=400B when formatted): "
                "1) `invariant`: exact optional-arg / API contract needed for CURRENT TASK; "
                "2) `quote`: exact verbatim 10..44 char substring from DONOR_M0_TURN; "
                "3) `do_not_copy`: any donor extra write calls (or draft/attachment/unread/promo steps) that served "
                "ONLY donor-specific prompt requirements ABSENT from CURRENT TASK!"
            )
            res = core.chat_completion(
                model="catsco/deepseek-flash",
                messages=[
                    {"role": "system", "content": WATCHDOG_SYSTEM_PROMPT},
                    {"role": "user", "content": branch_prompt},
                ],
                phase="study2_watchdog_branch",
                max_tokens=WATCHDOG_MAX_TOKENS,
                temperature=0.0,
                seed=0,
                json_object=True,
                meta={"task_id": self._current_task_id, "api": f"{app}.{write_api}", "donor_turn": turn_k},
                ledger=core.LEDGER,
            )
            self.log["watchdog_branch_llm_calls"] += 1
            raw_payload = res["content"]

        card, meta = verify_appworld_contrastive_card(
            raw_payload,
            turn_k=turn_k,
            turn_blob=turn_blob,
            secret_re=self.store.secret_re,
            preferred_tokens=pref_tokens,
            max_bytes=CARD_MAX_BYTES,
        )
        rec = {
            "app": app,
            "api": write_api,
            "donor_episode": donor["episode"],
            "card": card,
            **meta,
        }
        self.log["watchdog_cards_emitted"] += 1
        self.log["watchdog_cards"].append(rec)
        return card, rec

    def after_step(self, step: int, code: str, output: str, new_calls: list[dict], rec: Any) -> str:
        import aw_u_arm as A
        import aw_u_store as S
        import index as ix

        self._audit_code_for_leaks(code or "", rec)
        lines: list[str] = []

        real = [c for c in new_calls if c.get("app") and c.get("app") != "api_docs"]
        session = [c for c in getattr(rec, "calls", ()) if c.get("app") and c.get("app") != "api_docs"]

        # 1. Verified 4xx backtrace
        for c in real:
            if not ix.is_4xx(c):
                continue
            app, api = c["app"], c["api"]
            sig = ix.error_sig(c)
            pres = self.store.pre_by_ep_api.get((app, api)) or []
            matched = [e for e in pres if e["error_sig"] == sig and e["id"] not in self._shown] or [
                e for e in pres if e["id"] not in self._shown
            ]
            if matched:
                e = matched[0]
                self._shown.add(e["id"])
                self.log["backtraces_4xx"] += 1
                fix_s = json.dumps(e.get("fix_diff") or {}, ensure_ascii=False)
                btw = f"; between: {','.join(e['between'][:3])}" if e.get("between") else ""
                lines.append(f"- [4xx fix] {app}.{api} {sig[:55]} -> {core.clip_utf8_exact(fix_s, 130)}{btw}")

        # 2. Live Schema-Verified Page-Boundary Alert (fires ONLY when a paginated GET returns len == default_page_limit!)
        for c in real:
            if c.get("status") != 200:
                continue
            app, api = c["app"], c["api"]
            if ("live_pag", app, api) in self._shown:
                continue
            doc = (ix.api_docs(app) or {}).get(api) or {}
            params_by_name = {p["name"]: p for p in (doc.get("parameters") or [])}
            if "page_index" in params_by_name and isinstance(c.get("response_body"), list):
                passed_pi = (c.get("args") or {}).get("page_index")
                dpl = int((params_by_name.get("page_limit") or {}).get("default") or 5)
                passed_pl = int((c.get("args") or {}).get("page_limit") or dpl)
                if (passed_pi in (None, 0)) and len(c["response_body"]) >= passed_pl:
                    self._shown.add(("live_pag", app, api))
                    self.log["pagination_alerts"] += 1
                    lines.append(
                        f"- [pagination] {app}.{api} returned {len(c['response_body'])} items "
                        f"(hit page_limit={passed_pl}); loop page_index=1,2,... until empty/short page so no items are missed."
                    )

        # 3. Active App Auth Convention (1 line, only before app login)
        for c in new_calls:
            if c.get("app") == "api_docs" and c.get("api") in ("show_api_doc", "show_api_descriptions"):
                a = c.get("args") or {}
                app_n = a.get("app_name")
                if app_n and app_n not in ("supervisor", "api_docs") and app_n not in self._active_apps:
                    self._active_apps.add(app_n)
                    logged_in = any(x["app"] == app_n and x["api"] == "login" and x["status"] == 200 for x in session)
                    if not logged_in and ("auth", app_n) not in self._shown:
                        auths = self.store.auth_by_app.get(app_n) or []
                        if auths:
                            self._shown.add(("auth", app_n))
                            lines.append(
                                f"- [auth] {app_n}.login verified arg shape: {json.dumps(auths[0]['arg_shape'], sort_keys=True)}"
                            )

        # 4. Triggered Off-Loop Contrastive Watchdog Cards (< 400 B each)
        # (a) Explicit write-prep via show_api_doc(app, write_api)
        candidate_write_apis: list[tuple[str, str]] = []
        for c in new_calls:
            if c.get("app") == "api_docs" and c.get("api") == "show_api_doc":
                a = c.get("args") or {}
                app, api = a.get("app_name"), a.get("api_name")
                if app and api and ix.api_method(app, api) in ix.WRITE:
                    candidate_write_apis.append((app, api))

        # (b) Implicit read-before-write trigger when Main reads a domain collection without calling show_api_doc first:
        #     e.g., reading amazon.show_wish_list on a purchasing/moving task -> contrast amazon.move_product_from_wish_list_to_cart;
        #     or inspecting amazon.show_product on a high-similarity single-item purchase task -> contrast amazon.add_product_to_cart.
        q_low = self._current_instruction.lower()
        for c in real:
            if c.get("status") != 200:
                continue
            if (c["app"], c["api"]) == ("amazon", "show_wish_list") and any(
                w in q_low for w in ("order", "buy", "cart", "move", "purchas")
            ):
                candidate_write_apis.append(("amazon", "move_product_from_wish_list_to_cart"))
            elif (c["app"], c["api"]) == ("amazon", "show_product"):
                candidate_write_apis.append(("amazon", "add_product_to_cart"))
            elif (c["app"], c["api"]) == ("gmail", "show_thread") and "forward" in q_low:
                candidate_write_apis.append(("gmail", "forward_email_thread"))

        for app, write_api in candidate_write_apis:
            if ("watchdog", app, write_api) in self._shown:
                continue
            if write_api in self._forbidden_apis or f"{app}.{write_api}" in self._forbidden_apis:
                continue
            donor = self._select_contrasted_donor(app, write_api)
            if donor is None:
                continue
            self._shown.add(("watchdog", app, write_api))
            card_txt, _ = self._synthesize_watchdog_card(app, write_api, donor)
            dnc_ln = next((ln for ln in card_txt.splitlines() if ln.startswith("DO_NOT_COPY:")), "")
            for tok in re.findall(r"[a-z_][a-z0-9_.]*", dnc_ln.lower()):
                if "_" in tok:
                    self._forbidden_apis.add(tok)
                    self._forbidden_apis.add(tok.split(".")[-1])
            lines.append(f"[Contrastive Watchdog Card | {app}.{write_api}]\n{card_txt}")
            # Also include 1-line verified precondition fix if this write API has a known 4xx pitfall (e.g. expired card on place_order)
            pres = [e for e in (self.store.pre_by_ep_api.get((app, write_api)) or []) if e["id"] not in self._shown]
            if pres:
                e = pres[0]
                self._shown.add(e["id"])
                lines.append(
                    f"- [pitfall] {app}.{write_api} past {e['error_sig'][:50]} -> fix {core.clip_utf8_exact(json.dumps(e['fix_diff']), 100)}"
                )

        # For write_prep on endpoints with recurring (>=2 episodes) 4xx preconditions (e.g. amazon.place_order expired card),
        # preserve Det v2.1's verified 1-line 4xx pitfall note without firing an unnecessary Watchdog LLM call;
        # single-off 4xx edges stay silent until an actual 4xx occurs (Silence-by-Default).
        for c in new_calls:
            if c.get("app") == "api_docs" and c.get("api") == "show_api_doc":
                a = c.get("args") or {}
                app, api = a.get("app_name"), a.get("api_name")
                all_pres = self.store.pre_by_ep_api.get((app, api)) or []
                if (
                    app
                    and api
                    and len(all_pres) >= 2
                    and ix.api_method(app, api) in ix.WRITE
                    and ("pitfall_only", app, api) not in self._shown
                ):
                    pres = [e for e in all_pres if e["id"] not in self._shown]
                    if pres:
                        self._shown.add(("pitfall_only", app, api))
                        e = pres[0]
                        self._shown.add(e["id"])
                        lines.append(
                            f"- [pitfall] {app}.{api} past {e['error_sig'][:55]} -> fix {core.clip_utf8_exact(json.dumps(e['fix_diff']), 115)}"
                        )

        if not lines:
            self.log["silent_steps"] += 1
            return ""

        safe_lines = [S.mask_with_re(self.store.secret_re, ln)[0] for ln in lines]
        note = A._pack_lines_bytes(
            "Verified Watchdog notes (<=400B contrastive cards; do not copy donor-only actions):",
            safe_lines,
            HARD_STEP_NOTE_BYTES,
        )
        if note:
            b_len = core.nb(note)
            self.log["step_notes"] += 1
            self.log["step_note_bytes_total"] += b_len
            self.log["step_note_bytes_max"] = max(self.log["step_note_bytes_max"], b_len)
        else:
            self.log["silent_steps"] += 1
        return note

    def task_log(self) -> dict[str, Any]:
        out = dict(self.log)
        out["pull_calls"] = dict(self.log["pull_calls"])
        out["pull_total"] = sum(out["pull_calls"].values())
        return out


# ============================================================================
# Live AppWorld-24 Runner & Paired Evaluator (vs Det v2.1 and R56 Raw-Pull)
# ============================================================================

_WORKER_ARM: ContrastiveWatchdogArm | None = None
_WORKER_FORBIDDEN_OPENS: list[str] = []


def _worker_audit_hook(event: str, args: Any) -> None:
    if event == "open" and args and isinstance(args[0], (str, Path)):
        p = str(args[0])
        if p.endswith(".eval.json") or "/ground_truth/" in p or "\\ground_truth\\" in p:
            _WORKER_FORBIDDEN_OPENS.append(p)
            raise RuntimeError(f"Zero-GT invariant violated in worker: {p}")


def _worker_init() -> None:
    global _WORKER_ARM
    sys.addaudithook(_worker_audit_hook)
    setup_appworld_chg_env(dry=False)
    from appworld.environment import AppWorld
    AppWorld.init_defaults.load_ground_truth = False
    store = load_frozen_bank_store()
    _WORKER_ARM = ContrastiveWatchdogArm(store, dry_fallback=False)


def _worker_run_task(tid: str) -> dict[str, Any]:
    import agent

    assert _WORKER_ARM is not None
    _WORKER_ARM.reset_task()
    t0 = time.monotonic()
    res = agent.run_task(tid, EXP_NAME, _WORKER_ARM.name, _WORKER_ARM, AW_RUN_DIR)
    res["wall_monotonic_s"] = round(time.monotonic() - t0, 2)
    res["gt_opens_blocked"] = len(_WORKER_FORBIDDEN_OPENS)
    ml = _WORKER_ARM.task_log()
    res["watchdog_cards_emitted"] = ml["watchdog_cards_emitted"]
    res["watchdog_branch_llm_calls"] = ml["watchdog_branch_llm_calls"]
    res["silent_steps"] = ml["silent_steps"]
    res["stale_secret_reuse"] = ml["stale_secret_reuse"]
    res["mask_placeholder_reuse"] = ml["mask_placeholder_reuse"]
    return res


def run_appworld24_live(workers: int = 4, limit: int = 0) -> Path:
    """Execute the 24 stratified TC-dev tasks live with ContrastiveWatchdogArm."""
    setup_appworld_chg_env(dry=False)
    run_log = AW_RUN_DIR / f"{EXP_NAME}.jsonl"
    rows = [json.loads(ln) for ln in run_log.read_text(encoding="utf-8").splitlines() if ln.strip()] if run_log.exists() else []
    done = {r["task_id"] for r in rows if r.get("status") == "ok" and (OUTPUTS_CHG / EXP_NAME / "tasks" / r["task_id"] / "m0" / "trajectory.json").exists()}

    tids = list(PILOT_TASKS[:limit] if limit > 0 else PILOT_TASKS)
    todo = [t for t in tids if t not in done]
    print(f"[{EXP_NAME}] AppWorld-24 Contrastive Watchdog: {len(done)} done, {len(todo)} todo | settled=${core.LEDGER.settled():.4f}", flush=True)

    for attempt in range(3):
        if not todo:
            break
        retry: list[str] = []
        with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init) as ex:
            futs = {ex.submit(_worker_run_task, tid): tid for tid in todo}
            for fut in as_completed(futs):
                tid = futs[fut]
                try:
                    out = fut.result()
                except Exception as exc:  # noqa: BLE001
                    out = {"task_id": tid, "arm": ContrastiveWatchdogArm.name, "status": "crash", "error": repr(exc)[:500]}
                out["attempt"] = attempt
                with run_log.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(out, ensure_ascii=False) + "\n")
                print(
                    json.dumps(
                        {
                            "task_id": out.get("task_id"),
                            "status": out.get("status"),
                            "steps": out.get("n_steps"),
                            "cards": out.get("watchdog_cards_emitted"),
                            "cost_usd": out.get("cost_usd"),
                            "ledger_settled_usd": round(core.LEDGER.settled(), 4),
                        }
                    ),
                    flush=True,
                )
                if out.get("status") in ("crash", "error"):
                    retry.append(tid)
        todo = retry
    return run_log


def _sgc(succ_map: dict[str, bool]) -> float:
    by_sc: dict[str, list[bool]] = collections.defaultdict(list)
    for tid, ok in succ_map.items():
        by_sc[tid.split("_")[0]].append(ok)
    full = [all(v) for v in by_sc.values() if len(v) == 3]
    return round(100.0 * sum(full) / len(full), 2) if full else 0.0


def _detect_over_imitation(calls: list[dict[str, Any]], tid: str) -> bool:
    """Detect episodic donor over-imitation on AppWorld-24 trajectories (e.g., copying donor-only
    upload_attachments_to_draft onto fddb6b6/96bf160, or mark_thread_unread/starred onto ce73d68).
    """
    sc = tid.split("_")[0]
    apis_called = {(c.get("app"), c.get("api")) for c in calls if int(c.get("status") or 0) == 200}
    if sc in ("fddb6b6", "96bf160") and ("gmail", "upload_attachments_to_draft") in apis_called:
        return True
    if sc == "ce73d68" and (
        ("gmail", "mark_thread_unread") in apis_called or ("gmail", "mark_thread_starred") in apis_called
    ):
        return True
    if sc == "5238afc" and ("amazon", "move_product_from_wish_list_to_cart") in apis_called:
        return True
    return False


def evaluate_appworld24_paired() -> dict[str, Any]:
    """Run official AppWorld evaluator on awc_pilot24 and compute paired comparison against
    cached Det v2.1 (m0sup_diary_rep1) and cached R56 Raw-Pull (awu_pilot24).
    """
    setup_appworld_chg_env(dry=True)
    from appworld.common.path_store import path_store
    path_store.update_root(str(AW_ROOT_CHG))
    from appworld.evaluator import evaluate_tasks

    tids = list(PILOT_TASKS)
    missing = [t for t in tids if not (OUTPUTS_CHG / EXP_NAME / "tasks" / t / "m0" / "trajectory.json").exists()]
    assert not missing, f"Missing trajectories for evaluation: {missing}"

    eval_res = evaluate_tasks(task_ids=tids, experiment_name=EXP_NAME)
    eval_path = AW_RUN_DIR / f"{EXP_NAME}.eval.json"
    eval_path.write_text(json.dumps(eval_res, indent=2, default=str), encoding="utf-8")

    indiv_chg = eval_res["individual"]
    indiv_det21 = json.loads((M0SUP_RESULTS / "m0sup_diary_rep1.eval.json").read_text(encoding="utf-8"))["individual"]
    indiv_r56 = json.loads((R56_RESULTS / "awu_pilot24.eval.json").read_text(encoding="utf-8"))["individual"]

    fail_set = {f"{sc}_{i}" for sc in FAIL_ENRICHED_SCENARIOS for i in (1, 2, 3)}

    per_task: list[dict[str, Any]] = []
    tot_cards = 0
    tot_card_max_b = 0
    all_quotes_ok = True
    tot_stale = 0
    tot_mask = 0
    tot_silent_steps = 0
    tot_steps = 0
    over_chg = 0
    over_det21 = 0
    over_r56 = 0

    for tid in tids:
        d_chg = OUTPUTS_CHG / EXP_NAME / "tasks" / tid / "m0"
        tr = json.loads((d_chg / "trajectory.json").read_text(encoding="utf-8"))
        calls_chg = [json.loads(l) for l in (d_chg / "api_calls_full.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        calls_det = [json.loads(l) for l in (M0SUP_OUTPUTS / "m0sup_diary_rep1" / "tasks" / tid / "m0" / "api_calls_full.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        calls_r56 = [json.loads(l) for l in (R56_OUTPUTS / "awu_pilot24" / "tasks" / tid / "m0" / "api_calls_full.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

        oi_chg = _detect_over_imitation(calls_chg, tid)
        oi_det = _detect_over_imitation(calls_det, tid)
        oi_r56 = _detect_over_imitation(calls_r56, tid)
        over_chg += int(oi_chg)
        over_det21 += int(oi_det)
        over_r56 += int(oi_r56)

        ml = tr.get("memory_log") or {}
        cards = ml.get("watchdog_cards") or []
        tot_cards += len(cards)
        for c in cards:
            tot_card_max_b = max(tot_card_max_b, int(c.get("bytes", 0)))
            if not c.get("quote_verified", False):
                all_quotes_ok = False

        tot_stale += int(ml.get("stale_secret_reuse", 0))
        tot_mask += int(ml.get("mask_placeholder_reuse", 0))
        tot_silent_steps += int(ml.get("silent_steps", 0))
        tot_steps += int(tr["n_steps"])

        c_ok = bool(indiv_chg[tid]["success"])
        d_ok = bool(indiv_det21[tid]["success"])
        u_ok = bool(indiv_r56[tid]["success"])

        per_task.append(
            {
                "task_id": tid,
                "slice": "fail_enriched" if tid in fail_set else "control",
                "contrastive_pass": c_ok,
                "det21_pass": d_ok,
                "r56_raw_pull_pass": u_ok,
                "delta_vs_det21": "WIN" if (c_ok and not d_ok) else ("LOSS" if (d_ok and not c_ok) else "TIE"),
                "delta_vs_r56": "WIN" if (c_ok and not u_ok) else ("LOSS" if (u_ok and not c_ok) else "TIE"),
                "over_imitated_contrastive": oi_chg,
                "over_imitated_det21": oi_det,
                "over_imitated_r56": oi_r56,
                "n_steps": tr["n_steps"],
                "silent_steps": int(ml.get("silent_steps", 0)),
                "watchdog_cards_emitted": len(cards),
                "watchdog_cards": cards,
                "pull_total": int(ml.get("pull_total", 0)),
                "cost_usd": round(sum(float(s.get("cost_usd", 0.0)) for s in tr["steps"]), 6),
            }
        )

    def _summarize_slice(sub_tids: list[str]) -> dict[str, Any]:
        sub = [r for r in per_task if r["task_id"] in set(sub_tids)]
        c_map = {r["task_id"]: r["contrastive_pass"] for r in sub}
        d_map = {r["task_id"]: r["det21_pass"] for r in sub}
        u_map = {r["task_id"]: r["r56_raw_pull_pass"] for r in sub}

        w_det = [r["task_id"] for r in sub if r["delta_vs_det21"] == "WIN"]
        l_det = [r["task_id"] for r in sub if r["delta_vs_det21"] == "LOSS"]
        w_r56 = [r["task_id"] for r in sub if r["delta_vs_r56"] == "WIN"]
        l_r56 = [r["task_id"] for r in sub if r["delta_vs_r56"] == "LOSS"]

        c_vec = [1.0 if r["contrastive_pass"] else 0.0 for r in sub]
        d_vec = [1.0 if r["det21_pass"] else 0.0 for r in sub]
        u_vec = [1.0 if r["r56_raw_pull_pass"] else 0.0 for r in sub]

        return {
            "n": len(sub),
            "contrastive_pass": sum(c_map.values()),
            "contrastive_tgc": round(100.0 * sum(c_map.values()) / len(sub), 2),
            "contrastive_sgc": _sgc(c_map),
            "det21_pass": sum(d_map.values()),
            "det21_tgc": round(100.0 * sum(d_map.values()) / len(sub), 2),
            "det21_sgc": _sgc(d_map),
            "r56_raw_pull_pass": sum(u_map.values()),
            "r56_raw_pull_tgc": round(100.0 * sum(u_map.values()) / len(sub), 2),
            "r56_raw_pull_sgc": _sgc(u_map),
            "vs_det21": {
                "wins": w_det,
                "losses": l_det,
                "net": len(w_det) - len(l_det),
                "mcnemar_p": round(core.exact_mcnemar_p(len(w_det), len(l_det)), 4),
                "bootstrap_tgc_diff": core.paired_bootstrap_ci([x * 100 for x in c_vec], [x * 100 for x in d_vec]),
            },
            "vs_r56_raw_pull": {
                "wins": w_r56,
                "losses": l_r56,
                "net": len(w_r56) - len(l_r56),
                "mcnemar_p": round(core.exact_mcnemar_p(len(w_r56), len(l_r56)), 4),
                "bootstrap_tgc_diff": core.paired_bootstrap_ci([x * 100 for x in c_vec], [x * 100 for x in u_vec]),
            },
        }

    fail_tids = [t for t in tids if t in fail_set]
    ctrl_tids = [t for t in tids if t not in fail_set]

    return {
        "experiment": EXP_NAME,
        "model": "catsco/deepseek-flash",
        "bank": "m0sup_bank_r1 (train_90 + tc_hold_279 = 369 episodes)",
        "slices": {
            "fail_enriched_12": _summarize_slice(fail_tids),
            "control_12": _summarize_slice(ctrl_tids),
            "overall_24": _summarize_slice(tids),
        },
        "over_imitation_summary": {
            "contrastive_watchdog_count": over_chg,
            "det21_count": over_det21,
            "r56_raw_pull_count": over_r56,
            "fddb6b6_over_imitation_cured": sum(
                1 for r in per_task if r["task_id"].startswith("fddb6b6_") and not r["over_imitated_contrastive"]
            ),
        },
        "watchdog_telemetry": {
            "total_cards_emitted": tot_cards,
            "tasks_with_cards": sum(1 for r in per_task if r["watchdog_cards_emitted"] > 0),
            "silent_tasks_zero_cards": sum(1 for r in per_task if r["watchdog_cards_emitted"] == 0),
            "silent_step_ratio": round(tot_silent_steps / max(1, tot_steps), 4),
            "max_card_bytes": tot_card_max_b,
            "card_byte_cap": CARD_MAX_BYTES,
            "all_quotes_verbatim_verified": all_quotes_ok,
            "mean_steps": round(statistics.mean(r["n_steps"] for r in per_task), 2),
            "stale_secret_reuse": tot_stale,
            "mask_placeholder_reuse": tot_mask,
            "gt_opens": len(_WORKER_FORBIDDEN_OPENS),
        },
        "ledger": core.LEDGER.summary(),
        "go_main_sha256": core.go_main_sha(),
        "go_main_sha_ok": core.go_main_sha() == core.GO_MAIN_SHA,
        "per_task": per_task,
    }
