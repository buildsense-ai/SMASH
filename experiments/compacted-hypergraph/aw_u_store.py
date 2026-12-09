"""Deterministic $0 M0 + D-graph projector feeding the shared Unified Zero-Branch SMASH Runtime.

Zero embeddings, zero write-time LLM calls, zero scale/benchmark branches.
Projects AppWorld episodes (M0 steps + api_calls_full + db_diffs + call_sha/api_docs verification)
directly into the exact `(conv, diary)` schema consumed by `experiments/beam-unified/unified_pull.Runtime`.
"""
from __future__ import annotations

import collections
import datetime as dt
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import aw_u_core as C

C.setup()
import cc21  # noqa: E402
import index as ix  # noqa: E402
import unified_core as uc  # noqa: E402
import unified_pull as up  # noqa: E402

MASK = "<secret>"
MIN_SECRET_LEN = 5
ADMITTED_STATUSES = frozenset({"official_pass", "self_reported_success"})
STAGE1_INDEX = C.ROOT / "runs" / "appworld-stage1" / "index"
M0SUP_INDEX = C.ROOT / "runs" / "appworld-m0sup" / "index"
M0SUP_SPLIT = C.ROOT / "runs" / "appworld-m0sup" / "split.json"

SKIP_DEFAULT_ARGS = frozenset({"access_token", "page_index", "page_limit"})


def load_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


@lru_cache(maxsize=2048)
def episode_steps(episode: str) -> tuple[dict, ...]:
    p = ix.task_dir(episode) / "m0" / "trajectory.json"
    if not p.exists():
        return ()
    tr = json.loads(p.read_text(encoding="utf-8"))
    return tuple(tr.get("steps") or ())


@lru_cache(maxsize=2048)
def episode_db_diffs(episode: str) -> dict[int, list[str]]:
    """Map step -> sorted list of SQL table changes (e.g. 'INSERT orders')."""
    p = ix.task_dir(episode) / "m0" / "db_diffs.jsonl"
    if not p.exists():
        return {}
    by_step: dict[int, set[str]] = collections.defaultdict(set)
    for ln in p.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        d = json.loads(ln)
        st = int(d["step"])
        app = d.get("app", "")
        for add_ln in d.get("added") or ():
            m = ix.SQL_TABLE.match(add_ln)
            if m:
                by_step[st].add(f"{app}:{m.group(1).split()[0]} {m.group(2)}")
    return {k: sorted(v) for k, v in by_step.items()}


@lru_cache(maxsize=2048)
def episode_secrets(episode: str) -> tuple[str, ...]:
    """Extract all secret strings (len >= 5) from args and response leaves of an episode's M0 calls."""
    vals: set[str] = set()
    for c in ix.m0_calls(episode):
        for k, v in (c.get("args") or {}).items():
            if ix.SECRET.search(str(k)) and isinstance(v, str) and len(v) >= MIN_SECRET_LEN:
                vals.add(v)
        for path, v in ix.leaves(c.get("response_body")):
            leaf_k = path.split(".")[-1]
            if ix.SECRET.search(leaf_k) and isinstance(v, str) and len(v) >= MIN_SECRET_LEN:
                vals.add(v)
    return tuple(sorted(vals, key=lambda s: (-len(s), s)))


def bank_secrets_union(episodes: Iterable[str]) -> tuple[str, ...]:
    """Union of secret strings across ALL episodes in the bank (longest first)."""
    vals: set[str] = set()
    for ep in episodes:
        vals.update(episode_secrets(ep))
    return tuple(sorted(vals, key=lambda s: (-len(s), s)))


def compile_secret_regex(vals: tuple[str, ...]) -> re.Pattern | None:
    """Compile a prefix-factored trie regex (~25x faster than flat alternation, longest-match first)."""
    if not vals:
        return None
    root: dict = {}
    for w in vals:
        node = root
        for ch in w:
            node = node.setdefault(ch, {})
        node[""] = True

    def _emit(node: dict) -> str:
        if "" in node and len(node) == 1:
            return ""
        alts = []
        for ch in sorted(k for k in node if k != ""):
            alts.append(re.escape(ch) + _emit(node[ch]))
        if "" in node:
            if len(alts) == 1:
                return f"(?:{alts[0]})?"
            return f"(?:{'|'.join(alts)})?"
        if len(alts) == 1:
            return alts[0]
        return f"(?:{'|'.join(alts)})"

    return re.compile(_emit(root))


def mask_with_re(pat: re.Pattern | None, text: str) -> tuple[str, int]:
    if not pat or not text:
        return text, 0
    return pat.subn(MASK, text)


def verify_call_schema(c: dict) -> bool:
    """Verify a raw M0 call record against current api_docs schema (replayable under current docs)."""
    app, api = c.get("app"), c.get("api")
    if not app or not api or app == "api_docs":
        return False
    doc = ix.api_docs(app).get(api)
    if doc is None:
        return False
    if int(c.get("status") or 0) == 200:
        params = {p["name"] for p in doc.get("parameters", [])}
        req = {p["name"] for p in doc.get("parameters", []) if p.get("required")}
        args = set(c.get("args") or {})
        if not (args <= params and req <= args):
            return False
    return True


def verify_edge_anchor(e: dict, calls_by_ep: dict[str, dict[int, dict]]) -> bool:
    """Strict call_sha + api_docs verification for a PledgeMem D/E edge."""
    anchor_checks: list[tuple[dict, str, str, str]] = []
    et = e.get("type")
    if et == "precondition":
        anchor_checks.append((e["anchor"], e["app"], e["api"], "4xx"))
        anchor_checks.append((e["fix_anchor"], e["app"], e["api"], "200"))
    elif et == "auth_convention":
        anchor_checks.append((e["anchor"], e["app"], "login", "200"))
    elif et == "pagination":
        anchor_checks.append((e["anchor"], e["app"], e["api"], "200"))
        anchor_checks.append((e["next_anchor"], e["app"], e["api"], "200"))
    elif et == "handle_flow":
        anchor_checks.append((e["anchor"], e["app"], e["api"], "any"))
        anchor_checks.append((e["src_anchor"], e["src_app"], e["src_api"], "200"))
    elif et == "consequence":
        anchor_checks.append((e["anchor"], e["app"], e["api"], "200"))
    elif et == "completion_convention":
        anchor_checks.append((e["anchor"], "supervisor", "complete_task", "200"))
    else:
        return False

    for a, app, api, want in anchor_checks:
        ep = a.get("episode")
        c = (calls_by_ep.get(ep) or {}).get(a.get("call_idx"))
        if c is None or c.get("step") != a.get("step"):
            return False
        if c.get("app") != app or c.get("api") != api:
            return False
        if "sha" in a and ix.call_sha(c) != a["sha"]:
            return False
        if want == "200" and c.get("status") != 200:
            return False
        if want == "4xx" and not ix.is_4xx(c):
            return False
        if not verify_call_schema(c):
            return False
    return True


def nondefault_optional_args(c: dict) -> dict[str, object]:
    """Extract optional parameters explicitly passed with non-default values (excluding secrets/paging)."""
    app, api = c.get("app"), c.get("api")
    doc = ix.api_docs(app).get(api) if (app and api) else None
    if not doc:
        return {}
    opt_defaults = {
        p["name"]: p.get("default")
        for p in doc.get("parameters", [])
        if not p.get("required") and p["name"] not in SKIP_DEFAULT_ARGS
    }
    out: dict[str, object] = {}
    for k, v in (c.get("args") or {}).items():
        if k not in opt_defaults:
            continue
        if ix.SECRET.search(str(k)):
            continue
        if v != opt_defaults[k] and v is not None and v != "":
            out[k] = v
    return out


def format_nondefault_val(k: str, v: object) -> str:
    if isinstance(v, bool):
        return f"{k}={v}"
    if isinstance(v, (int, float)):
        return f"{k}={v}"
    if isinstance(v, list):
        return f"{k}=[...{len(v)}]"
    return f"{k}=..."


def is_strong_handle_flow(arg_name: str, val: object) -> bool:
    """R55b handle_flow |v|>=100 or *_id precision filter (eliminates noisy tiny-int matches like 0, 1, 2)."""
    if arg_name in ix.SKIP_FLOW_ARGS:
        return False
    if arg_name.endswith("_id") or arg_name.endswith("_ids") or arg_name.endswith("email") or arg_name.endswith("emails"):
        return True
    if isinstance(val, bool) or val is None:
        return False
    if isinstance(val, int):
        return abs(val) >= 100
    if isinstance(val, str):
        return len(val) >= 8
    return False


def format_call_summary(c: dict) -> str:
    """Compact schema-aware call signature for M0 user_text & D-graph indexing (no raw secrets)."""
    app, api = c.get("app", ""), c.get("api", "")
    args = c.get("args") or {}
    nd = nondefault_optional_args(c)
    arg_parts: list[str] = []
    for k in sorted(args):
        if k == "access_token":
            continue
        if k in nd:
            arg_parts.append(format_nondefault_val(k, nd[k]))
        else:
            arg_parts.append(k)
    sig = f"{app}.{api}({', '.join(arg_parts)})->{c.get('status')}"
    if ix.is_4xx(c):
        sig += f"[{ix.norm_msg(c.get('response_body'))[:80]}]"
    return sig


def load_bank_records(include_tc_hold: bool = True) -> tuple[list[dict], list[dict]]:
    """Load frozen bank D and E records (train_90, optionally + m0sup_bank_r1 tc_hold_279). Zero GT reads."""
    D = load_jsonl(STAGE1_INDEX / "D_train_v2.jsonl")
    E = load_jsonl(STAGE1_INDEX / "E_train_v2.jsonl")
    if include_tc_hold:
        D += load_jsonl(M0SUP_INDEX / "D_m0sup_bank_r1.jsonl")
        E += load_jsonl(M0SUP_INDEX / "E_m0sup_bank_r1.jsonl")
    return D, E


class AppWorldUnifiedStore:
    """Deterministic $0 AppWorld -> Unified Zero-Branch SMASH Runtime store."""

    def __init__(self, bank_name: str, D: list[dict], E: list[dict]):
        self.bank_name = bank_name
        self.D = list(D)
        self.E = list(E)
        self.episodes = [d["episode"] for d in self.D]
        self.d_by_ep = {d["episode"]: d for d in self.D}

        # Union secret masking across ALL episodes in bank (len >= 5)
        self.secret_vals = bank_secrets_union(self.episodes)
        self.secret_re = compile_secret_regex(self.secret_vals)
        self.total_secrets_masked = 0

        # Pre-index raw calls per episode for O(1) call_sha verification
        self.calls_by_ep: dict[str, dict[int, dict]] = {}
        for ep in self.episodes:
            self.calls_by_ep[ep] = {c["idx"]: c for c in ix.m0_calls(ep)}

        # Verified edges grouped for fast lookup
        self.verified_E: list[dict] = []
        self.withheld_E: int = 0
        for e in self.E:
            if verify_edge_anchor(e, self.calls_by_ep):
                self.verified_E.append(e)
            else:
                self.withheld_E += 1

        self.cc_edges = [e for e in self.verified_E if e["type"] == "completion_convention"]
        self.auth_by_app: dict[str, list[dict]] = collections.defaultdict(list)
        self.pag_by_ep_api: dict[tuple[str, str], list[dict]] = collections.defaultdict(list)
        self.pre_by_ep_api: dict[tuple[str, str], list[dict]] = collections.defaultdict(list)
        self.cons_by_ep_api: dict[tuple[str, str], list[dict]] = collections.defaultdict(list)
        for e in self.verified_E:
            t = e["type"]
            if t == "auth_convention":
                self.auth_by_app[e["app"]].append(e)
            elif t == "pagination":
                self.pag_by_ep_api[(e["app"], e["api"])].append(e)
            elif t == "precondition":
                self.pre_by_ep_api[(e["app"], e["api"])].append(e)
            elif t == "consequence":
                self.cons_by_ep_api[(e["app"], e["api"])].append(e)

        # Build Unified SMASH conv + diary and instantiate the exact shared Runtime
        self.step_to_turn: dict[tuple[str, int], int] = {}
        self.turn_to_ep_step: dict[int, tuple[str, int]] = {}
        self.write_api_coords: dict[tuple[str, str], list[dict]] = collections.defaultdict(list)
        self.app_macro_stats: dict[str, dict] = {}
        self.conv, self.diary = self._project()
        self.rt = up.Runtime(self.conv, self.diary)
        self.l2_app_spine = self._render_app_macro_spine()

    def _mask(self, text: str) -> str:
        masked, n = mask_with_re(self.secret_re, str(text or ""))
        self.total_secrets_masked += n
        return masked

    def _project(self) -> tuple[dict, dict]:
        chat: list[list[dict]] = []
        nodes: list[dict] = []
        edges: list[dict] = []

        msg_id = 1
        turn_idx = 0
        base_day = dt.date(2024, 1, 1)

        app_eps: dict[str, set[str]] = collections.defaultdict(set)
        app_writes: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
        app_nondefault: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)

        # Track latest standing rule nid per key to emit same-tier `corrects` edges
        latest_auth_nid: dict[str, str] = {}
        latest_pag_nid: dict[tuple[str, str], str] = {}
        latest_pre_nid: dict[tuple[str, str, str], str] = {}

        # Group verified edges by episode for clean deterministic projection
        e_by_ep: dict[str, list[dict]] = collections.defaultdict(list)
        for e in self.verified_E:
            a = e.get("anchor") or {}
            ep = a.get("episode")
            if ep:
                e_by_ep[ep].append(e)

        for ep_idx, d in enumerate(self.D):
            b_num = ep_idx + 1
            ep = d["episode"]
            tid = d["task_id"]
            status = d["status"]
            admitted = status in ADMITTED_STATUSES
            iso_day = (base_day + dt.timedelta(days=ep_idx)).isoformat()
            ta_label = f"{ep}|{status}"
            instr_masked = self._mask(d["instruction"])
            apps = [a for a in (d.get("apps") or []) if a not in ("api_docs",)]
            for a in apps:
                app_eps[a].add(ep)

            steps = episode_steps(ep)
            all_calls = list(ix.m0_calls(ep))
            calls_by_step: dict[int, list[dict]] = collections.defaultdict(list)
            for c in all_calls:
                calls_by_step[int(c["step"])].append(c)
            diffs_by_step = episode_db_diffs(ep)

            batch_msgs: list[dict] = []
            ep_real_turns: list[int] = []
            ep_turn_mids: dict[int, list[int]] = {}
            step_turn_map: dict[int, int] = {}

            # Track verified write operations in this episode
            write_ops: collections.OrderedDict[tuple[str, str], dict] = collections.OrderedDict()
            read_ops: list[str] = []

            # Determine whether this episode has any non-auth/non-complete write calls
            ep_has_writes = any(
                c.get("app") and c.get("app") != "api_docs"
                and c.get("method") in ix.WRITE
                and c.get("api") not in ("login", "logout", "complete_task")
                for c in all_calls
            )
            ro_anchor_emitted = False

            for s in steps:
                st_num = int(s["step"])
                st_calls = calls_by_step.get(st_num, [])
                real_calls = [c for c in st_calls if c.get("app") and c.get("app") != "api_docs"]
                doc_calls = [c for c in st_calls if c.get("app") == "api_docs"]

                write_calls = [
                    c for c in real_calls
                    if c.get("method") in ix.WRITE and c.get("api") not in ("login", "logout", "complete_task")
                ]
                sub_reads = [
                    c for c in real_calls
                    if c.get("api") not in ("login", "logout", "complete_task", "show_account_passwords", "show_profile")
                ]

                if write_calls:
                    call_sigs = [format_call_summary(c) for c in real_calls]
                    db_str = ", ".join(diffs_by_step.get(st_num, []))
                    u_parts = [
                        f"[Episode {ep} | {status} | Step {st_num} | WRITE | apps={','.join(apps)}]",
                        f"Calls: {'; '.join(call_sigs)}",
                        f"Task: {instr_masked}",
                    ]
                    if db_str:
                        u_parts.append(f"DB: {db_str}")
                    u_txt = self._mask("\n".join(u_parts))
                    ep_real_turns.append(turn_idx)
                elif sub_reads:
                    call_sigs = [format_call_summary(c) for c in real_calls]
                    u_parts = [
                        f"[Episode {ep} | {status} | Step {st_num} | READ | apps={','.join(apps)}]",
                        f"Calls: {'; '.join(call_sigs)}",
                    ]
                    if not ep_has_writes and not ro_anchor_emitted:
                        u_parts.append(f"Task: {instr_masked}")
                        ro_anchor_emitted = True
                    u_txt = self._mask("\n".join(u_parts))
                    ep_real_turns.append(turn_idx)
                elif real_calls:
                    call_sigs = [format_call_summary(c) for c in real_calls]
                    kind = "COMPLETE" if any(c.get("api") == "complete_task" for c in real_calls) else "AUTH"
                    u_txt = self._mask(
                        f"[Episode {ep} | {status} | Step {st_num} | {kind}] Calls: {'; '.join(call_sigs)}"
                    )
                else:
                    doc_sigs = [
                        f"{c.get('api')}({(c.get('args') or {}).get('app_name', '')}.{(c.get('args') or {}).get('api_name', '')})"
                        for c in doc_calls
                    ]
                    u_txt = self._mask(
                        f"[Episode {ep} | {status} | Step {st_num} | api_docs] "
                        + (", ".join(doc_sigs) if doc_sigs else "python_eval")
                    )

                code_m = self._mask(s.get("code") or "")
                out_m = self._mask(s.get("output") or "")
                a_txt = f"code:\n{code_m}\noutput:\n{out_m}"

                u_id, a_id = msg_id, msg_id + 1
                msg_id += 2
                batch_msgs.append({"id": u_id, "role": "user", "content": u_txt, "time_anchor": ta_label})
                batch_msgs.append({"id": a_id, "role": "assistant", "content": a_txt, "time_anchor": ta_label})

                self.step_to_turn[(ep, st_num)] = turn_idx
                self.turn_to_ep_step[turn_idx] = (ep, st_num)
                step_turn_map[st_num] = turn_idx
                ep_turn_mids[turn_idx] = [u_id, a_id]

                if admitted:
                    for c in real_calls:
                        app, api = c.get("app", ""), c.get("api", "")
                        if not verify_call_schema(c):
                            continue
                        if c.get("status") == 200 and c.get("method") in ix.WRITE and api not in ("login", "logout", "complete_task"):
                            nd = nondefault_optional_args(c)
                            key = (app, api)
                            rec = write_ops.setdefault(
                                key,
                                {"turns": [], "arg_keys": set(), "nondefault": {}, "db": set(), "step": st_num},
                            )
                            if turn_idx not in rec["turns"]:
                                rec["turns"].append(turn_idx)
                            rec["arg_keys"].update(k for k in (c.get("args") or {}) if k != "access_token")
                            for nk, nv in nd.items():
                                rec["nondefault"][nk] = format_nondefault_val(nk, nv)
                                app_nondefault[app][f"{api}({format_nondefault_val(nk, nv)})"] += 1
                            rec["db"].update(diffs_by_step.get(st_num, []))
                            app_writes[app][api] += 1
                        elif c.get("status") == 200 and c.get("method") == "get":
                            sig = f"{app}.{api}"
                            if sig not in read_ops:
                                read_ops.append(sig)

                turn_idx += 1

            if not batch_msgs:
                u_id = msg_id
                msg_id += 1
                batch_msgs.append({"id": u_id, "role": "user", "content": f"[Episode {ep} | empty]", "time_anchor": ta_label})
                turn_idx += 1

            chat.append(batch_msgs)

            # ---- (a) Workflow node for this episode
            wf_nid = f"wf_{b_num}"
            wf_turns = ep_real_turns if ep_real_turns else [step_turn_map[min(step_turn_map)]] if step_turn_map else []
            wf_mids = [m for ti in wf_turns[:8] for m in ep_turn_mids.get(ti, [])]
            chain_parts: list[str] = []
            for (app, api), info in write_ops.items():
                nd_s = ",".join(sorted(info["nondefault"].values()))
                chain_parts.append(f"{app}.{api}({nd_s})" if nd_s else f"{app}.{api}")
            chain_str = " -> ".join(chain_parts[:6]) if chain_parts else "read-only"
            wf_title = self._mask(
                f"{tid} [{','.join(apps)}]: {uc.clip_utf8(instr_masked, 72)} | {chain_str}"
            )
            wf_text_lines = [
                f"[User] Episode {ep} ({status}). Task: {instr_masked}",
                f"Apps: {', '.join(apps)}. Verified write chain: {chain_str}.",
            ]
            if read_ops:
                wf_text_lines.append(f"Key reads: {', '.join(read_ops[:10])}.")
            for (app, api), info in write_ops.items():
                t_str = ",".join(f"T{t}" for t in info["turns"][:4])
                nd_s = ", ".join(sorted(info["nondefault"].values()))
                wf_text_lines.append(
                    f"- {app}.{api} at {t_str} (args={','.join(sorted(info['arg_keys']))}"
                    + (f"; non-default: {nd_s}" if nd_s else "")
                    + ")"
                )
            nodes.append(
                {
                    "nid": wf_nid,
                    "day": iso_day,
                    "real_day": iso_day,
                    "batch_num": b_num,
                    "turn_indices": wf_turns,
                    "msg_ids": wf_mids,
                    "tags": ["workflow", status] + apps,
                    "title": wf_title,
                    "text": self._mask("\n".join(wf_text_lines)),
                }
            )

            # ---- (b) Per-episode verified write-op idiom nodes + supplements/requires edges
            op_nids_for_ep: dict[tuple[str, str], str] = {}
            for op_i, ((app, api), info) in enumerate(write_ops.items(), start=1):
                op_nid = f"op_{b_num}_{op_i}"
                op_nids_for_ep[(app, api)] = op_nid
                nd_vals = sorted(info["nondefault"].values())
                sig_args = ", ".join(nd_vals) if nd_vals else ", ".join(sorted(info["arg_keys"])[:5])
                op_title = self._mask(f"{app}.{api}({sig_args}) in {tid}")
                op_mids = [m for ti in info["turns"] for m in ep_turn_mids.get(ti, [])]
                op_text = self._mask(
                    f"[User] Verified 200-OK call {app}.{api} in {ep} ({status}) at turns {info['turns']}.\n"
                    f"Task: {instr_masked}\n"
                    f"Arg keys: {', '.join(sorted(info['arg_keys']))}."
                    + (f" Non-default optional args: {', '.join(nd_vals)}." if nd_vals else "")
                    + (f" DB effects: {', '.join(sorted(info['db']))}." if info["db"] else "")
                )
                tags = ["idiom", app, api] + (["nondefault_args"] if nd_vals else [])
                nodes.append(
                    {
                        "nid": op_nid,
                        "day": iso_day,
                        "real_day": iso_day,
                        "batch_num": b_num,
                        "turn_indices": info["turns"],
                        "msg_ids": op_mids,
                        "tags": tags,
                        "title": op_title,
                        "text": op_text,
                    }
                )
                edges.append({"source_nid": wf_nid, "target_nid": op_nid, "kind": "supplements"})

                # Record coordinate pointer for write-prep lookup
                self.write_api_coords[(app, api)].append(
                    {
                        "nid": op_nid,
                        "wf_nid": wf_nid,
                        "episode": ep,
                        "task_id": tid,
                        "status": status,
                        "turn_idx": info["turns"][0],
                        "turns": list(info["turns"]),
                        "nondefault": nd_vals,
                        "arg_keys": sorted(info["arg_keys"]),
                        "instruction": instr_masked,
                    }
                )

                if app in latest_auth_nid:
                    edges.append({"source_nid": op_nid, "target_nid": latest_auth_nid[app], "kind": "requires"})

            # ---- (c) Standing rule nodes (auth / pagination / precondition) + strong handle_flow requires
            if admitted:
                for e in e_by_ep.get(ep, []):
                    et = e["type"]
                    a = e["anchor"]
                    ti = step_turn_map.get(int(a["step"]))
                    tis = [ti] if ti is not None else []
                    mids = ep_turn_mids.get(ti, []) if ti is not None else []

                    if et == "auth_convention":
                        app = e["app"]
                        shape = json.dumps(e["arg_shape"], sort_keys=True)
                        prev = latest_auth_nid.get(app)
                        # Only add new auth node if first time or official_pass upgrades earlier shape
                        if prev is None:
                            nid = f"pin_auth_{app}"
                            nodes.append(
                                {
                                    "nid": nid,
                                    "day": iso_day,
                                    "real_day": iso_day,
                                    "batch_num": b_num,
                                    "turn_indices": tis,
                                    "msg_ids": mids,
                                    "tags": ["convention", "auth", app],
                                    "title": f"{app}.login auth convention",
                                    "text": self._mask(
                                        f"Always login to {app} with verified arg shape {shape} (from {ep} step {a['step']})."
                                    ),
                                }
                            )
                            latest_auth_nid[app] = nid
                            for (oa, _), onid in op_nids_for_ep.items():
                                if oa == app:
                                    edges.append({"source_nid": onid, "target_nid": nid, "kind": "requires"})

                    elif et == "pagination":
                        key = (e["app"], e["api"])
                        if key not in latest_pag_nid:
                            nid = f"pin_pag_{e['app']}_{e['api']}"
                            nodes.append(
                                {
                                    "nid": nid,
                                    "day": iso_day,
                                    "real_day": iso_day,
                                    "batch_num": b_num,
                                    "turn_indices": tis,
                                    "msg_ids": mids,
                                    "tags": ["convention", "pagination", e["app"]],
                                    "title": f"{e['app']}.{e['api']} pagination rule",
                                    "text": self._mask(
                                        f"Always loop page_index on {e['app']}.{e['api']} (page_limit={e['page_limit']}, "
                                        f"default={e['default_page_limit']}) until a short/empty page (verified at {ep})."
                                    ),
                                }
                            )
                            latest_pag_nid[key] = nid

                    elif et == "precondition":
                        pkey = (e["app"], e["api"], e["error_sig"])
                        fx_a = e["fix_anchor"]
                        fx_ti = step_turn_map.get(int(fx_a["step"]))
                        ptis = sorted({x for x in (ti, fx_ti) if x is not None})
                        pmids = [m for t_i in ptis for m in ep_turn_mids.get(t_i, [])]
                        prev = latest_pre_nid.get(pkey)
                        if prev is None:
                            nid = f"pin_pre_{b_num}_{len(latest_pre_nid) + 1}"
                            fix_s = json.dumps(e.get("fix_diff") or {}, sort_keys=True)
                            btw = f" between={','.join(e['between'])}" if e.get("between") else ""
                            nodes.append(
                                {
                                    "nid": nid,
                                    "day": iso_day,
                                    "real_day": iso_day,
                                    "batch_num": b_num,
                                    "turn_indices": ptis,
                                    "msg_ids": pmids,
                                    "tags": ["convention", "precondition", e["app"], e["api"]],
                                    "title": self._mask(f"Fix {e['app']}.{e['api']} {e['error_sig'][:48]}"),
                                    "text": self._mask(
                                        f"When {e['app']}.{e['api']} returns {e['error_sig']}, apply fix {fix_s}{btw} "
                                        f"(verified {ep} step {a['step']}->{fx_a['step']})."
                                    ),
                                }
                            )
                            latest_pre_nid[pkey] = nid
                            edges.append({"source_nid": wf_nid, "target_nid": nid, "kind": "supplements"})
                        else:
                            # If current episode is official_pass or has a richer fix_diff, link as same-tier corrects
                            edges.append({"source_nid": wf_nid, "target_nid": prev, "kind": "supplements"})

                    elif et == "handle_flow":
                        c_target = self.calls_by_ep[ep].get(a["call_idx"])
                        val = (c_target.get("args") or {}).get(e["arg"]) if c_target else None
                        if is_strong_handle_flow(e["arg"], val):
                            dst_nid = op_nids_for_ep.get((e["app"], e["api"]))
                            src_nid = op_nids_for_ep.get((e["src_app"], e["src_api"]))
                            if dst_nid and src_nid and dst_nid != src_nid:
                                edges.append({"source_nid": dst_nid, "target_nid": src_nid, "kind": "requires"})

        # Deduplicate edges deterministically
        seen_e: set[tuple[str, str, str]] = set()
        dedup_edges: list[dict] = []
        for e in edges:
            k = (e["source_nid"], e["target_nid"], e["kind"])
            if k not in seen_e:
                seen_e.add(k)
                dedup_edges.append(e)

        # Save per-app macro summary stats
        for app in sorted(app_eps):
            top_w = [f"{api}({cnt})" for api, cnt in app_writes[app].most_common(4)]
            top_nd = [sig for sig, _ in app_nondefault[app].most_common(4)]
            n_pre = sum(1 for (a, _) in self.pre_by_ep_api if a == app)
            n_pag = sum(1 for (a, _) in self.pag_by_ep_api if a == app)
            self.app_macro_stats[app] = {
                "episodes": len(app_eps[app]),
                "auth": app in latest_auth_nid,
                "pag_rules": n_pag,
                "pre_rules": n_pre,
                "top_writes": top_w,
                "nondefault_idioms": top_nd,
            }

        conv = {"conversation_id": self.bank_name, "chat": chat}
        diary = {"nodes": nodes, "edges": dedup_edges}
        return conv, diary

    def _render_app_macro_spine(self) -> str:
        """Compact L2 App/Workflow Macro-Spine (1 line/app, ~1.2 KB)."""
        lines = [
            f"=== L2 APP/WORKFLOW MACRO-SPINE ({len(self.D)} verified episodes, {len(self.rt.nodes)} D-nodes, "
            f"{len(self.rt.turns)} M0 steps; 1 line/app) ==="
        ]
        for app, st in self.app_macro_stats.items():
            idioms = f" | optional-arg idioms: {', '.join(st['nondefault_idioms'])}" if st["nondefault_idioms"] else ""
            writes = f" | top writes: {', '.join(st['top_writes'])}" if st["top_writes"] else ""
            lines.append(
                f"- [{app}] {st['episodes']} eps | auth={'Y' if st['auth'] else 'N'} | "
                f"{st['pag_rules']} pag | {st['pre_rules']} 4xx-fixes{writes}{idioms}"
            )
        return "\n".join(lines)

    def cc21_note(self, instruction: str) -> tuple[str, dict]:
        """Exact verified cc21 completion convention note (preserving Det v2.1's cc precision)."""
        form = cc21.form_key(instruction)
        passed = [e for e in self.cc_edges if e["source_status"] == "official_pass"]
        dec = cc21.decide(form, passed)
        good = ("official_pass", "self_reported_success")

        # Rank nearest verified cc examples via token overlap (deterministic, $0)
        q_toks = set(up._tiered_toks(instruction, max_terms=16))

        def _score(e: dict) -> tuple[int, str]:
            e_toks = set(up._tiered_toks(e["instruction"], max_terms=16))
            return (-len(q_toks & e_toks), e["id"])

        ordered = sorted(self.cc_edges, key=_score)

        def _ex(e: dict, pref: str = "- ") -> str:
            call = f"complete_task(answer={e['answer_preview']})" if e["answer_given"] else "complete_task()"
            a = e["anchor"]
            return self._mask(
                f"{pref}[{a['episode']} | {e['source_status']}] \"{uc.clip_utf8(e['instruction'], 100)}\" -> {call}"
            )

        if dec["decision"] == "abstain":
            ex = [e for e in ordered if e["source_status"] in good and len(q_toks & set(up._tiered_toks(e["instruction"]))) > 0][:2]
            if not ex:
                return "", dec
            lines = [
                "Completion convention: no rule given (too few verified past tasks share this surface form). Nearest verified cases:"
            ] + [_ex(e) for e in ex]
            return "\n".join(lines), dec

        na, nq = dec["stat"].get("action", 0), dec["stat"].get("query", 0)
        verdict = (
            "called apis.supervisor.complete_task() with NO answer argument"
            if na > nq
            else "called apis.supervisor.complete_task(answer=<minimal value>)"
        )
        lines = [
            f"Completion convention (verified): this instruction is {form}-form; of {nq + na} verified past {form}-form tasks "
            f"graded correct, {max(na, nq)} {verdict}"
            + (f" and {min(na, nq)} did the opposite." if min(na, nq) else ".")
            + (" Passing an answer on a do-something task is graded as a failure." if na > nq else "")
        ]
        shown = 0
        for e in ordered:
            if cc21.form_key(e["instruction"]) == form and e["source_status"] in good:
                lines.append(_ex(e))
                shown += 1
                if shown >= 2:
                    break
        for e in self.cc_edges:
            if e["source_status"] == "official_fail" and cc21.form_key(e["instruction"]) == form and e["answer_given"] == (na > nq):
                lines.append(_ex(e, "- counter-example "))
                break
        return "\n".join(lines), dec


def build_store(include_tc_hold: bool = True) -> AppWorldUnifiedStore:
    D, E = load_bank_records(include_tc_hold=include_tc_hold)
    name = "appworld-bank369" if include_tc_hold else "appworld-train90"
    return AppWorldUnifiedStore(name, D, E)
