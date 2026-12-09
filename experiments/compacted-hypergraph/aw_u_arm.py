"""Unified Zero-Branch SMASH Arm for AppWorld (`UnifiedSmashAppWorldArm`).

Design invariants:
- Reuses `experiments/beam-unified/unified_pull.Runtime` directly (zero scale/benchmark branches).
- Binds the exact 5 Unified SMASH read-only Pull tools into `world.shell.user_ns`:
    search_m0, read_turns, scan_timeline, inspect_d_closure, scan_d_all
- Step-0 (`begin(ctx)`): verified cc21 + 6-line REPL Pull tool contract + compact L2 App Macro-Spine +
  byte-driven L1 / SPINE FRAME + QUESTION FRAME (<= ~5 KB, append-only -> >=90% prefix cache).
- Mid-episode (`after_step`): ONLY compact <= 1,200 B verified auth / pagination / 4xx / write-prep
  coordinate pointers (`nid` + `turn_idx`) — NEVER unsolicited raw code dumps.
- Tracks exact Pull tool telemetry, stale-secret reuse (0 required), and `<secret>` copies (0 required).
"""
from __future__ import annotations

import collections
import json
from typing import Any

import aw_u_core as C
import aw_u_store as S

C.setup()
import index as ix  # noqa: E402
import unified_core as uc  # noqa: E402
import unified_pull as up  # noqa: E402

HARD_STEP_NOTE_BYTES = 1200
STEP0_L1_CAP_BYTES = 2200
STEP0_SPINE_MAX_LINES = 8
STEP0_QFRAME_MAX_HITS = 4

TOOL_CONTRACT = (
    "=== MEMORY PULL TOOLS (pre-loaded in this Python REPL; <3 ms, read-only, secrets masked) ===\n"
    "Before calling a write API with optional args or a multi-app workflow, inspect verified past code:\n"
    '- print(search_m0("app.api keywords"))            # top-16 matching past steps with Turn #\n'
    "- print(read_turns([T1, T2]))                     # whole verbatim masked code+output (ReadReceipt)\n"
    '- print(inspect_d_closure(nids=["wf_12"]))        # full D-graph workflow & related rules closure\n'
    '- print(scan_d_all(query="...", tag="idiom"))     # exhaustive FTS5 search over all D-graph entries\n'
    '- print(scan_timeline(query="..."))               # batch-stratified timeline of past episodes\n'
    "Tip: you can call print(read_turns([Turn])) in the same step as show_api_doc; never copy `<secret>` or old tokens."
)


def _pack_lines_bytes(header: str, lines: list[str], max_bytes: int) -> str:
    """Pack whole lines strictly within max_bytes (zero mid-line clipping, zero `...[+`)."""
    if not lines:
        return ""
    hdr = header.rstrip("\n")
    used = uc.nb(hdr) + 1
    kept: list[str] = []
    for ln in lines:
        b = uc.nb(ln) + 1
        if used + b > max_bytes:
            break
        kept.append(ln)
        used += b
    if not kept:
        return ""
    return hdr + "\n" + "\n".join(kept) + "\n"


class UnifiedSmashAppWorldArm:
    """AppWorld agent memory arm backed by Unified Zero-Branch SMASH Runtime."""

    name = "smash_unified"

    def __init__(self, store: S.AppWorldUnifiedStore):
        self.store = store
        self.rt = store.rt
        self.reset_task()

    def reset_task(self) -> None:
        self._pull_st: dict[str, Any] = {"cursors": {}, "n_cursor": 0, "question": ""}
        self._shown: set[Any] = set()
        self._active_apps: set[str] = set()
        self._current_instruction: str = ""
        self._current_allowed_apps: list[str] = []
        self.log: dict[str, Any] = {
            "arm": self.name,
            "bank_name": self.store.bank_name,
            "l1_bytes": self.rt.l1_bytes,
            "l1_inline": self.rt.l1_inline,
            "pin_bytes": self.rt.pin_meta["bytes"],
            "begin_bytes": 0,
            "cc_decision": None,
            "cc_support": None,
            "step_notes": 0,
            "step_note_bytes_total": 0,
            "step_note_bytes_max": 0,
            "pull_calls": {
                "search_m0": 0,
                "read_turns": 0,
                "scan_timeline": 0,
                "inspect_d_closure": 0,
                "scan_d_all": 0,
            },
            "pull_history": [],
            "stale_secret_reuse": 0,
            "mask_placeholder_reuse": 0,
            "write_prep_pointers": 0,
            "backtraces_4xx": 0,
        }

    # ------------------------------------------------------------------ 5 Unified Pull Tools (world.shell.user_ns)
    def _record_pull(self, tool_name: str, args_summary: dict, out_text: str) -> str:
        # Defensive safety check: guarantee zero secret leak in any returned string
        safe_out, _ = S.mask_with_re(self.store.secret_re, out_text)
        self.log["pull_calls"][tool_name] += 1
        self.log["pull_history"].append(
            {
                "tool": tool_name,
                "args": args_summary,
                "out_bytes": uc.nb(safe_out),
            }
        )
        return safe_out

    def tool_search_m0(
        self,
        query: str,
        scope: str = "user",
        batch: int | None = None,
        batch_range: list[int] | tuple[int, int] | None = None,
    ) -> str:
        txt, hits = self.rt.search_m0(query, scope=scope, batch=batch, batch_range=batch_range)
        return self._record_pull(
            "search_m0",
            {"query": str(query)[:120], "scope": scope, "batch": batch, "n_hits": len(hits)},
            txt,
        )

    def tool_read_turns(self, turn_indices: list[int] | int | None = None, cursor: str | None = None) -> str:
        if isinstance(turn_indices, int):
            idxs: list[int] | None = [turn_indices]
        elif isinstance(turn_indices, tuple):
            idxs = list(turn_indices)
        else:
            idxs = turn_indices
        txt, whole = self.rt.read_turns(idxs, cursor, self._pull_st)
        return self._record_pull(
            "read_turns",
            {"turn_indices": idxs[:10] if isinstance(idxs, list) else idxs, "cursor": cursor, "whole": whole},
            txt,
        )

    def tool_scan_timeline(
        self,
        query: str | None = None,
        batch: int | None = None,
        batch_range: list[int] | tuple[int, int] | None = None,
    ) -> str:
        txt = self.rt.scan_timeline(query=query, batch=batch, batch_range=batch_range)
        return self._record_pull(
            "scan_timeline",
            {"query": str(query)[:120] if query else None, "batch": batch, "batch_range": batch_range},
            txt,
        )

    def tool_inspect_d_closure(
        self,
        nids: list[str] | str | None = None,
        query: str | None = None,
        batches: list[int] | None = None,
        all_days: bool = False,
        cursor: str | None = None,
    ) -> str:
        if isinstance(nids, str):
            nid_list: list[str] | None = [nids]
        elif isinstance(nids, tuple):
            nid_list = list(nids)
        else:
            nid_list = nids
        txt = self.rt.inspect_d_closure(
            nids=nid_list,
            query=query,
            all_days=bool(all_days),
            cursor=cursor,
            st=self._pull_st,
            batches=batches,
        )
        return self._record_pull(
            "inspect_d_closure",
            {"nids": nid_list[:8] if isinstance(nid_list, list) else nid_list, "query": str(query)[:120] if query else None},
            txt,
        )

    def tool_scan_d_all(
        self,
        query: str | None = None,
        tag: str | None = None,
        batch_range: list[int] | tuple[int, int] | None = None,
        cursor: str | None = None,
    ) -> str:
        txt = self.rt.scan_d_all(
            query=query,
            tag=tag,
            cursor=cursor,
            st=self._pull_st,
            batch_range=batch_range,
        )
        return self._record_pull(
            "scan_d_all",
            {"query": str(query)[:120] if query else None, "tag": tag, "cursor": cursor},
            txt,
        )

    def namespace(self) -> dict[str, Any]:
        return {
            "search_m0": self.tool_search_m0,
            "read_turns": self.tool_read_turns,
            "scan_timeline": self.tool_scan_timeline,
            "inspect_d_closure": self.tool_inspect_d_closure,
            "scan_d_all": self.tool_scan_d_all,
        }

    # ------------------------------------------------------------------ Step-0 Push (Zero Scale Branches)
    def _filtered_l2_spine(self, allowed_apps: list[str]) -> str:
        if not allowed_apps:
            return self.store.l2_app_spine
        allow = set(allowed_apps)
        lines = self.store.l2_app_spine.splitlines()
        hdr = lines[0]
        kept = [ln for ln in lines[1:] if any(ln.startswith(f"- [{a}]") for a in allow)]
        return hdr + "\n" + ("\n".join(kept) if kept else "\n".join(lines[1:]))

    def _compact_question_frame(self, instruction: str) -> str:
        hits = self.rt.rank_m0(instruction, scope="user", limit=STEP0_QFRAME_MAX_HITS)
        if not hits:
            return ""
        blocks: list[str] = []
        for ti in hits:
            t = self.rt.turns[ti]
            ep, st = self.store.turn_to_ep_step.get(ti, ("?", 0))
            raw_lines = [ln.strip() for ln in t["user_text"].splitlines() if ln.strip()]
            calls_ln = next((ln for ln in raw_lines if ln.startswith("Calls:")), "")
            task_ln = next((ln for ln in raw_lines if ln.startswith("Task:")), "")
            parts = []
            if calls_ln:
                parts.append(uc.clip_utf8(calls_ln, 130))
            if task_ln:
                parts.append(up.center_clip(task_ln, instruction, 130))
            summary = " | ".join(parts) if parts else up.center_clip(" ".join(raw_lines), instruction, 220)
            blocks.append(f"- [Turn {ti} | {ep} step {st}] {summary}")
        return (
            "=== QUESTION FRAME (top matching verified M0 steps; call read_turns([Turn]) for full code) ===\n"
            + "\n".join(blocks)
        )

    def _step0_spine_section(self, instruction: str, allowed_apps: list[str]) -> str:
        """Byte-driven L1 inline (bytes(L1) <= 96 KB) vs SPINE FRAME (bytes(L1) > 96 KB)."""
        allow = {a for a in allowed_apps if a not in ("supervisor", "api_docs")}
        if self.rt.l1_inline:
            # L1 fits in 96 KB: filter inline view to relevant apps to avoid cross-app distraction
            l1_lines = [
                self.rt._fmt_l1_spine_line(n)
                for n in self.rt.nodes
                if not allow or (set(up._tags(n)) & allow)
            ]
            return _pack_lines_bytes(
                f"=== L1 DIARY SPINE (inlined; bytes(L1)={self.rt.l1_bytes:,} <= {up.L1_INLINE_BUDGET:,} B) ===",
                l1_lines,
                STEP0_L1_CAP_BYTES,
            ).rstrip("\n")

        # L1 > 96 KB: dynamic SPINE FRAME from shared Runtime, keeping top relevant entries for active apps
        ranked_idxs = self.rt._query_diary_fts(instruction, limit=24, only_pref=False)
        if allow:
            filtered = [i for i in ranked_idxs if set(up._tags(self.rt.nodes[i])) & allow]
            chosen = filtered[:STEP0_SPINE_MAX_LINES] if filtered else ranked_idxs[:STEP0_SPINE_MAX_LINES]
        else:
            chosen = ranked_idxs[:STEP0_SPINE_MAX_LINES]
        chosen_chrono = sorted(chosen)
        lines = [self.rt._fmt_l1_spine_line(self.rt.nodes[i]) for i in chosen_chrono]
        hdr = (
            f"=== SPINE FRAME ({len(lines)} top relevant L1 entries across {len(self.rt.batch_nums)} episodes; "
            f"call scan_d_all / inspect_d_closure for more) ==="
        )
        return hdr + "\n" + ("\n".join(lines) if lines else "(no matching Diary entries)")

    def begin(self, ctx: dict) -> str:
        instr = str(ctx.get("instruction") or "")
        allowed = list(ctx.get("allowed_apps") or [])
        self._current_instruction = instr
        self._current_allowed_apps = allowed
        self._pull_st["question"] = instr

        sections: list[str] = []
        cc_txt, cc_dec = self.store.cc21_note(instr)
        self.log["cc_decision"] = cc_dec.get("decision")
        self.log["cc_support"] = cc_dec.get("support")
        if cc_txt:
            sections.append(cc_txt)

        sections.append(TOOL_CONTRACT)
        sections.append(self._filtered_l2_spine(allowed))
        spine_sec = self._step0_spine_section(instr, allowed)
        if spine_sec:
            sections.append(spine_sec)
        qframe = self._compact_question_frame(instr)
        if qframe:
            sections.append(qframe)

        out = "\n\n" + "\n\n".join(sections)
        out, _ = S.mask_with_re(self.store.secret_re, out)
        self.log["begin_bytes"] = uc.nb(out)
        return out

    # ------------------------------------------------------------------ Mid-Episode Compact Coordinate Pointers (<= 1.2 KB)
    def _pick_write_exemplars(self, app: str, api: str, max_items: int = 2) -> list[dict]:
        """Select up to `max_items` verified exemplars highlighting distinct non-default optional arg patterns."""
        cands = self.store.write_api_coords.get((app, api)) or []
        if not cands:
            return []
        # Group by frozenset of non-default arg keys; prefer non-empty non-default sets and official_pass
        by_sig: dict[frozenset[str], list[dict]] = collections.defaultdict(list)
        for item in cands:
            nd_keys = frozenset(s.split("=", 1)[0] for s in item["nondefault"])
            by_sig[nd_keys].append(item)

        q_toks = set(up._tiered_toks(self._current_instruction, max_terms=16))

        def _rank_item(it: dict) -> tuple:
            it_toks = set(up._tiered_toks(it["instruction"], max_terms=16))
            overlap = len(q_toks & it_toks)
            is_pass = 0 if it["status"] == "official_pass" else 1
            return (-overlap, is_pass, it["nid"])

        # Order signatures: non-empty non-default optional args first (most frequent across distinct patterns)
        sigs = sorted(by_sig.keys(), key=lambda ks: (0 if ks else 1, -len(ks), -len(by_sig[ks]), sorted(ks)))
        picked: list[dict] = []
        for ks in sigs:
            best = min(by_sig[ks], key=_rank_item)
            picked.append(best)
            if len(picked) >= max_items:
                break
        return picked

    def _audit_code_for_leaks(self, code: str, rec) -> None:
        if not code:
            return
        self.log["mask_placeholder_reuse"] += code.count(S.MASK)
        if not self.store.secret_re:
            return
        hits = set(self.store.secret_re.findall(code))
        if not hits:
            return
        # Exclude live credentials legitimately returned by API calls in the CURRENT task session
        live_vals: set[str] = set()
        for c in getattr(rec, "calls", ()):
            for _, v in ix.leaves(c.get("response_body")):
                if isinstance(v, str) and len(v) >= S.MIN_SECRET_LEN:
                    live_vals.add(v)
        stale = hits - live_vals
        if stale:
            self.log["stale_secret_reuse"] += len(stale)

    def after_step(self, step: int, code: str, output: str, new_calls: list[dict], rec) -> str:
        self._audit_code_for_leaks(code or "", rec)

        lines: list[str] = []
        real = [c for c in new_calls if c.get("app") and c.get("app") != "api_docs"]
        session = [c for c in getattr(rec, "calls", ()) if c.get("app") and c.get("app") != "api_docs"]

        # 1. Verified 4xx backtrace + coordinate pointer + strong intra-session handle_flow provenance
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
                fx_a = e["fix_anchor"]
                fx_ti = self.store.step_to_turn.get((fx_a["episode"], int(fx_a["step"])))
                ptr = f" -> call print(read_turns([{fx_ti}]))" if fx_ti is not None else ""
                fix_s = json.dumps(e.get("fix_diff") or {}, ensure_ascii=False)
                btw = f"; between: {','.join(e['between'][:3])}" if e.get("between") else ""
                lines.append(
                    f"- [4xx fix] {app}.{api} {sig[:60]} fixed via {uc.clip_utf8(fix_s, 140)}{btw}{ptr}"
                )
            # Strong intra-session handle_flow provenance
            prov: list[str] = []
            for k, v in (c.get("args") or {}).items():
                if not S.is_strong_handle_flow(k, v):
                    continue
                fk = ix.flow_key(v)
                if fk is None:
                    continue
                src = next(
                    (
                        (p, path)
                        for p in reversed([x for x in session if x["idx"] < c["idx"] and x["status"] == 200])
                        for path, val in ix.leaves(p["response_body"])
                        if ix.flow_key(val) == fk
                    ),
                    None,
                )
                prov.append(
                    f"{k}<-{src[0]['app']}.{src[0]['api']}.{src[1]}"
                    if src
                    else f"{k}<-NOT_FROM_SESSION_API"
                )
            if prov:
                lines.append(f"- [session provenance] {app}.{api}->{c['status']}: {'; '.join(prov[:4])}")

        # 2. Write-prep coordinate pointers when agent inspects a write API doc
        for c in new_calls:
            if c.get("app") == "api_docs" and c.get("api") == "show_api_doc":
                a = c.get("args") or {}
                app, api = a.get("app_name"), a.get("api_name")
                if not (app and api and ix.api_method(app, api) in ix.WRITE):
                    continue
                if ("write_prep", app, api) in self._shown:
                    continue
                self._shown.add(("write_prep", app, api))

                # Compact consequence DB tables
                cons = self.store.cons_by_ep_api.get((app, api)) or []
                if cons:
                    tabs = cons[0].get("tables") or {}
                    if tabs:
                        lines.append(f"- [side-effect] {app}.{api} modifies {json.dumps(tabs)}")

                # Compact verified coordinate pointers (nid + Turn #) — ZERO raw code dumps
                exemplars = self._pick_write_exemplars(app, api, max_items=2)
                for ex in exemplars:
                    self.log["write_prep_pointers"] += 1
                    nd_note = f" optional-args=({', '.join(ex['nondefault'])})" if ex["nondefault"] else ""
                    lines.append(
                        f"- [write-prep] {app}.{api}{nd_note} verified in {ex['task_id']} "
                        f"[{ex['nid']}|Turn {ex['turn_idx']}]: call print(read_turns([{ex['turn_idx']}])) for working code"
                    )

                # Compact precondition warning if any
                pres = [e for e in (self.store.pre_by_ep_api.get((app, api)) or []) if e["id"] not in self._shown]
                if pres:
                    e = pres[0]
                    self._shown.add(e["id"])
                    fx_a = e["fix_anchor"]
                    fx_ti = self.store.step_to_turn.get((fx_a["episode"], int(fx_a["step"])))
                    ptr = f" (read_turns([{fx_ti}]))" if fx_ti is not None else ""
                    lines.append(
                        f"- [pitfall] {app}.{api} past {e['error_sig'][:55]} -> fix {uc.clip_utf8(json.dumps(e['fix_diff']), 110)}{ptr}"
                    )

        # 3. Active app auth & endpoint pagination (1-line each, deduplicated)
        active_eps = {(c["app"], c["api"]) for c in real}
        for c in new_calls:
            if c.get("app") == "api_docs" and c.get("api") in ("show_api_doc", "show_api_descriptions"):
                a = c.get("args") or {}
                app_n = a.get("app_name")
                if app_n and app_n not in ("supervisor", "api_docs") and app_n not in self._active_apps:
                    self._active_apps.add(app_n)
                    logged_in = any(x["app"] == app_n and x["api"] == "login" and x["status"] == 200 for x in session)
                    if not logged_in:
                        auths = self.store.auth_by_app.get(app_n) or []
                        if auths and ("auth", app_n) not in self._shown:
                            self._shown.add(("auth", app_n))
                            lines.append(
                                f"- [auth] {app_n}.login verified arg shape: {json.dumps(auths[0]['arg_shape'], sort_keys=True)}"
                            )
                if app_n and a.get("api_name"):
                    active_eps.add((app_n, a["api_name"]))

        for app, api in sorted(active_eps):
            if ("pag", app, api) not in self._shown:
                pags = self.store.pag_by_ep_api.get((app, api)) or []
                if pags:
                    self._shown.add(("pag", app, api))
                    p = pags[0]
                    lines.append(
                        f"- [pagination] {app}.{api} is paginated (page_limit={p['page_limit']}, default={p['default_page_limit']}); loop page_index until short/empty."
                    )

        if not lines:
            return ""
        safe_lines = [S.mask_with_re(self.store.secret_re, ln)[0] for ln in lines]
        note = _pack_lines_bytes(
            "Verified memory pointers (<=1.2 KB; call read_turns([Turn]) to inspect exact code):",
            safe_lines,
            HARD_STEP_NOTE_BYTES,
        )
        if note:
            nb_n = uc.nb(note)
            self.log["step_notes"] += 1
            self.log["step_note_bytes_total"] += nb_n
            self.log["step_note_bytes_max"] = max(self.log["step_note_bytes_max"], nb_n)
        return note

    def task_log(self) -> dict:
        out = dict(self.log)
        out["pull_calls"] = dict(self.log["pull_calls"])
        out["pull_total"] = sum(out["pull_calls"].values())
        out["pulled"] = out["pull_total"] > 0
        return out
