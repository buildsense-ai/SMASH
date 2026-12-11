"""Domain-agnostic Online Bank & Silence-by-Default Contrastive Watchdog Arm for AppWorld 417-TC.

Key properties:
1. Zero-GT Online Streaming:
   - Seeded ONLY by official train (90 tasks, official eval allowed on train only).
   - Online test_challenge rounds r = 1..5 ingest ONLY episodes from rounds < r using
     self-reported completion status (NEVER reading eval.json or ground_truth/).
2. 100% Domain-Agnostic Contrastive Watchdog:
   - ZERO hardcoded app/endpoint rules (no Gmail/Amazon/Venmo hints in prompt or triggers).
   - Triggers ONLY on explicit `api_docs.show_api_doc(app, write_api)` when the verified bank
     holds a donor with semantic non-default optional arguments and sufficient intent overlap.
   - Delivers a deterministically verified <=400-byte quote-pinned Contrastive Applicability Card:
       INVARIANT: ... [quote: "<verbatim substring of masked donor M0 Turn #k>"]
       DO_NOT_COPY: ...
       POINTER: Turn <k>
3. Strict Silence-by-Default & Anti-Leakage:
   - Step-0 (`begin`) emits ONLY verified `cc21` completion convention (0 uncontrasted donor dumps).
   - Mid-episode (`after_step`) emits 0 bytes on quiet steps; union-masks all bank secrets (<secret>).
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

HERE = Path(__file__).resolve().parent
S2_DIR = HERE.parent / "appworld-stage2"
if str(S2_DIR) not in sys.path:
    sys.path.insert(0, str(S2_DIR))

import cc21  # noqa: E402

WRITE_METHODS = frozenset({"post", "put", "patch", "delete"})
SKIP_FLOW_ARGS = frozenset({"access_token", "page_index", "page_limit", "page_size"})
SKIP_NONDEFAULT_KEYS = frozenset({"access_token", "page_index", "page_limit", "page_size", "quantity"})
SQL_TABLE = re.compile(r'^\["(INSERT INTO|UPDATE|DELETE FROM)\s+(\w+)')
SECRET_LEAF_RE = re.compile(
    r"(?:^|_)(?:pass(?:word|code|phrase)?|token|secret|auth(?:orization)?|cvv|card_number|account_number|pin|ssn)(?:$|_)",
    re.I,
)
MASK = "<secret>"
MIN_SECRET_LEN = 6

CARD_MAX_BYTES = 400
HARD_STEP_NOTE_BYTES = 1200

AW_STOPWORDS = frozenset(
    {
        "a", "an", "the", "to", "of", "in", "on", "for", "with", "my", "me", "and",
        "or", "from", "all", "that", "is", "are", "it", "its", "be", "as", "at",
        "by", "have", "has", "i", "please", "can", "you", "will", "this", "those",
        "them", "they", "their", "our", "out", "over", "into", "any", "some",
    }
)

# 100% domain-agnostic system prompt (zero app-specific or endpoint-specific rules).
WATCHDOG_SYSTEM_PROMPT = """You are an Off-Loop Contrastive Watchdog Branch for a tool-using coding agent.
You inspect a verified past donor episode's prompt, full write-API list, and masked M0 Turn #k in an isolated scratchpad, comparing them against the CURRENT task prompt and target API schema.

Follow these strict domain-agnostic contrastive rules:
1. NEVER place an API or argument required by the CURRENT task prompt into `do_not_copy`.
2. In `invariant`, state ONLY the verified API contract, non-default optional argument usage, or precondition/sequencing rule evidenced by DONOR_M0_TURN that genuinely applies to the CURRENT task prompt.
3. In `do_not_copy`, list ONLY donor extra write APIs or optional arguments that served donor-specific prompt clauses ABSENT from the CURRENT task prompt (write "none" if no donor-only extra mutation applies).
4. In `quote`, copy an exact verbatim 10..44-character substring from DONOR_M0_TURN (no ellipses, no paraphrasing, no newlines).
5. NEVER emit raw Python code blocks or markdown fences.

Return ONLY a valid JSON object for a <=400-byte Contrastive Applicability Card:
{
  "invariant": "<=145 chars: verified API / optional-arg contract applicable to the CURRENT task",
  "quote": "exact verbatim 10..44 char substring copied character-for-character from DONOR_M0_TURN",
  "do_not_copy": "<=125 chars: donor write APIs or optional args serving ONLY donor-specific clauses absent from CURRENT task",
  "pointer": "Turn <k>"
}"""


def nb(text: str) -> int:
    return len(text.encode("utf-8"))


def clip_utf8_exact(text: str, max_bytes: int) -> str:
    b = text.encode("utf-8")
    if len(b) <= max_bytes:
        return text
    if max_bytes <= 3:
        return b[:max_bytes].decode("utf-8", errors="ignore")
    cut = b[: max_bytes - 3].decode("utf-8", errors="ignore")
    return cut + "..."


def trunc(s: str, n: int) -> str:
    s = str(s)
    return s if len(s) <= n else s[:n] + f"...[+{len(s) - n} chars]"


def short(v: Any, n: int = 80) -> str:
    s = json.dumps(v, ensure_ascii=False, default=str)
    return s if len(s) <= n else s[: n - 3] + "..."


def is_4xx(c: dict[str, Any]) -> bool:
    return 400 <= int(c.get("status") or 0) < 500


def norm_msg(body: Any) -> str:
    msg = body.get("message", "") if isinstance(body, dict) else str(body)
    msg = re.sub(r"\d+", "#", str(msg))
    msg = re.sub(r"'[^']*'|\"[^\"]*\"", "'*'", msg)
    return msg[:160]


def error_sig(c: dict[str, Any]) -> str:
    return f"{c.get('status')}:{norm_msg(c.get('response_body'))}"


def is_secret_key(key_or_path: Any) -> bool:
    leaf = str(key_or_path or "").rsplit(".", 1)[-1].replace("[]", "")
    return bool(SECRET_LEAF_RE.search(leaf))


def mask_val(k: Any, v: Any) -> Any:
    return MASK if is_secret_key(k) else v


def arg_diff(a: dict | None, b: dict | None) -> dict[str, Any]:
    a, b = a or {}, b or {}
    return {
        "added": {k: short(mask_val(k, b[k])) for k in b if k not in a},
        "removed": {k: short(mask_val(k, a[k])) for k in a if k not in b},
        "changed": {k: [short(mask_val(k, a[k])), short(mask_val(k, b[k]))] for k in a if k in b and a[k] != b[k]},
    }


def leaves(obj: Any, path: str = "", depth: int = 0):
    if depth > 6:
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from leaves(v, f"{path}.{k}" if path else str(k), depth + 1)
    elif isinstance(obj, list):
        for x in obj[:200]:
            yield from leaves(x, f"{path}[]", depth + 1)
    else:
        yield path, obj


def flow_key(v: Any):
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, int):
        return ("i", v)
    if isinstance(v, str) and len(v) >= 4:
        return ("s", v)
    return None


def call_sha(c: dict[str, Any]) -> str:
    keep = {k: c.get(k) for k in ("idx", "step", "method", "url", "app", "api", "args", "data", "status", "response_body")}
    return hashlib.sha256(json.dumps(keep, sort_keys=True, default=str, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


def _content_toks(text: str) -> set[str]:
    return {
        w
        for w in re.findall(r"[a-z0-9_]+", (text or "").lower())
        if len(w) >= 3 and w not in AW_STOPWORDS
    }


def intent_overlap(query_instr: str, donor_instr: str) -> float:
    qt = _content_toks(query_instr)
    dt = _content_toks(donor_instr)
    if not qt or not dt:
        return 0.0
    return (2.0 * len(qt & dt)) / (len(qt) + len(dt))


def parse_json_loose(text: str) -> Any:
    s = (text or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s).strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", s, flags=re.DOTALL)
        if not m:
            raise ValueError("No JSON object found")
        return json.loads(m.group(0))


def mask_with_re(secret_re: re.Pattern | None, text: str) -> tuple[str, int]:
    if not secret_re or not text:
        return text, 0
    return secret_re.subn(MASK, text)


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.docs = [re.findall(r"[a-z0-9_]+", d.lower()) for d in docs]
        self.N = len(docs)
        self.avg = sum(map(len, self.docs)) / max(1, self.N)
        df = Counter(t for d in self.docs for t in set(d))
        self.idf = {t: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for t, n in df.items()}
        self.tf = [Counter(d) for d in self.docs]
        self.k1, self.b = k1, b

    def scores(self, q: str) -> list[float]:
        qt = re.findall(r"[a-z0-9_]+", q.lower())
        out = []
        for d, tf in zip(self.docs, self.tf):
            s = 0.0
            for t in qt:
                if t in tf:
                    f = tf[t]
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * len(d) / self.avg))
            out.append(s)
        return out


class MetaStore:
    """Read-only task specs + API docs cache (never touches ground_truth/)."""

    def __init__(self, meta_dir: Path):
        self.meta_dir = Path(meta_dir)
        self._docs: dict[str, dict[str, Any]] = {}
        self._specs: dict[str, dict[str, Any]] = {}

    def task_ids(self, split: str) -> list[str]:
        p = self.meta_dir / "datasets" / f"{split}.txt"
        return [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]

    def schedule(self, split: str, n_rounds: int = 6) -> list[list[str]]:
        ids = self.task_ids(split)
        return [ids[i * len(ids) // n_rounds : (i + 1) * len(ids) // n_rounds] for i in range(n_rounds)]

    def api_docs(self, app: str) -> dict[str, Any]:
        if app not in self._docs:
            p = self.meta_dir / "api_docs" / "standard" / f"{app}.json"
            self._docs[app] = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
        return self._docs[app]

    def api_params(self, app: str, api: str) -> set[str] | None:
        d = self.api_docs(app).get(api)
        return None if d is None else {p["name"] for p in d.get("parameters", [])}

    def api_method(self, app: str, api: str) -> str | None:
        d = self.api_docs(app).get(api)
        return None if d is None else str(d.get("method") or "").lower()

    def page_limit_default(self, app: str, api: str) -> int | None:
        d = self.api_docs(app).get(api) or {}
        for p in d.get("parameters", []):
            if p.get("name") == "page_limit":
                return p.get("default")
        return None

    def specs(self, task_id: str) -> dict[str, Any]:
        if task_id not in self._specs:
            p = self.meta_dir / "tasks" / task_id / "specs.json"
            self._specs[task_id] = json.loads(p.read_text(encoding="utf-8"))
        return self._specs[task_id]


class OnlineBank:
    """$0-LLM leak-free memory bank built from train seed (official eval) + earlier online rounds (no GT)."""

    def __init__(self, meta: MetaStore, bank_name: str = "online_bank"):
        self.meta = meta
        self.bank_name = bank_name
        self.D: list[dict[str, Any]] = []
        self.d_by_ep: dict[str, dict[str, Any]] = {}
        self.E: list[dict[str, Any]] = []
        self.m0_calls_by_ep: dict[str, dict[int, dict[str, Any]]] = {}
        self.pre_by_ep_api: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        self.auth_by_app: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.cc_edges: list[dict[str, Any]] = []
        self.write_api_coords: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        self.turns: list[dict[str, Any]] = []
        self._secrets: set[str] = set()
        self.secret_re: re.Pattern | None = None
        self.ccbm: BM25 | None = None
        self._edge_seq = 0

    def _collect_secrets(self, ep: dict[str, Any]) -> None:
        sup = ep["specs"].get("supervisor") or {}
        for k in ("email", "phone_number"):
            v = sup.get(k)
            if isinstance(v, str) and len(v) >= MIN_SECRET_LEN:
                self._secrets.add(v)
        for c in ep["calls"]:
            for container in (c.get("args"), c.get("response_body")):
                for path, v in leaves(container):
                    if isinstance(v, str) and len(v) >= MIN_SECRET_LEN and is_secret_key(path):
                        self._secrets.add(v)

    def add_episode(self, exp: str, task_id: str, m0_dir: Path, official_pass: bool | None) -> bool:
        """Ingest one completed episode. official_pass must be None for online test_challenge rounds."""
        tp = m0_dir / "trajectory.json"
        cp = m0_dir / "api_calls_full.jsonl"
        if not tp.exists() or not cp.exists():
            return False
        traj = json.loads(tp.read_text(encoding="utf-8"))
        calls = [json.loads(ln) for ln in cp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        dp = m0_dir / "db_diffs.jsonl"
        db_diffs = [json.loads(ln) for ln in dp.read_text(encoding="utf-8").splitlines() if ln.strip()] if dp.exists() else []
        specs = self.meta.specs(task_id)
        ep_name = f"{exp}/{task_id}"
        ep = {
            "episode": ep_name,
            "task_id": task_id,
            "traj": traj,
            "calls": calls,
            "db_diffs": db_diffs,
            "specs": specs,
        }
        self._collect_secrets(ep)
        call_map = {int(c["idx"]): c for c in calls if "idx" in c}
        self.m0_calls_by_ep[ep_name] = call_map

        # Build D
        ct = [c for c in calls if c.get("app") == "supervisor" and c.get("api") == "complete_task" and c.get("status") == 200]
        ct_status = (ct[-1].get("args") or {}).get("status") if ct else None
        if official_pass is not None:
            status = "official_pass" if official_pass else "official_fail"
        else:
            status = {"success": "self_reported_success", "fail": "self_reported_fail"}.get(
                ct_status or ("success" if ct else None), "incomplete"
            )
        writes = [
            c
            for c in calls
            if c.get("method") in WRITE_METHODS
            and c.get("app") not in (None, "api_docs")
            and c.get("api") not in ("login", "logout")
        ]
        w_sum = dict(Counter(f"{c.get('app')}.{c.get('api')}:{c.get('status')}" for c in writes))
        d_rec = {
            "task_id": task_id,
            "episode": ep_name,
            "instruction": specs["instruction"],
            "apps": sorted({c.get("app") for c in calls if c.get("app") and c.get("app") != "api_docs"}),
            "status": status,
            "write_ops_summary": w_sum,
        }
        self.D.append(d_rec)
        self.d_by_ep[ep_name] = d_rec

        # Index M0 turns for this episode
        step_to_turn_idx: dict[int, int] = {}
        ep_turn_indices: list[int] = []
        calls_by_step: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for c in calls:
            calls_by_step[int(c.get("step") or 0)].append(c)

        for st in traj.get("steps") or []:
            s_num = int(st.get("step") or 0)
            t_idx = len(self.turns)
            step_to_turn_idx[s_num] = t_idx
            ep_turn_indices.append(t_idx)
            step_calls_txt = []
            for c in calls_by_step.get(s_num, []):
                if c.get("app") and c.get("api"):
                    safe_args = {k: mask_val(k, v) for k, v in (c.get("args") or {}).items()}
                    step_calls_txt.append(f"{c['app']}.{c['api']}({short(safe_args, 200)}) -> {c.get('status')}")
            user_txt = (
                f"[Episode {ep_name} | {status} | step {s_num}]\n"
                f"Task: {specs['instruction']}\n"
                f"code:\n{trunc(st.get('code') or '', 1200)}"
            )
            asst_txt = (
                f"api_calls:\n" + ("\n".join(step_calls_txt) if step_calls_txt else "(none)") + "\n"
                f"output:\n{trunc(st.get('output') or '', 600)}"
            )
            self.turns.append({"turn_idx": t_idx, "episode": ep_name, "step": s_num, "user_text": user_txt, "asst_text": asst_txt})

        # Build E (precondition, auth_convention, completion_convention)
        real = [c for c in calls if c.get("app") and c.get("api") and c.get("app") != "api_docs"]
        sup = specs.get("supervisor") or {}

        def _pin(a: dict[str, Any]) -> dict[str, Any] | None:
            c = call_map.get(int(a["call_idx"]))
            if c is None:
                return None
            return {**a, "sha": call_sha(c)}

        def _add_edge(e: dict[str, Any]) -> None:
            for k in ("anchor", "fix_anchor"):
                if k in e:
                    pinned = _pin(e[k])
                    if pinned is None:
                        return
                    e[k] = pinned
            self._edge_seq += 1
            e["id"] = f"E{self._edge_seq}"
            e["source_status"] = status
            self.E.append(e)
            if e["type"] == "precondition":
                self.pre_by_ep_api[(e["app"], e["api"])].append(e)
            elif e["type"] == "auth_convention":
                self.auth_by_app[e["app"]].append(e)
            elif e["type"] == "completion_convention":
                self.cc_edges.append(e)

        # precondition: 4xx followed by 200 on same endpoint
        for i, c in enumerate(real):
            if not is_4xx(c):
                continue
            for j in range(i + 1, len(real)):
                c2 = real[j]
                if (c2["app"], c2["api"]) == (c["app"], c["api"]) and c2.get("status") == 200:
                    between = [f"{x['app']}.{x['api']}" for x in real[i + 1 : j]][:6]
                    _add_edge(
                        {
                            "type": "precondition",
                            "app": c["app"],
                            "api": c["api"],
                            "error_sig": error_sig(c),
                            "fix_diff": arg_diff(c.get("args"), c2.get("args")),
                            "between": between,
                            "anchor": {"episode": ep_name, "step": c["step"], "call_idx": c["idx"]},
                            "fix_anchor": {"episode": ep_name, "step": c2["step"], "call_idx": c2["idx"]},
                        }
                    )
                    break

        # auth_convention: successful login arg shape
        for c in real:
            if c["api"] == "login" and c.get("status") == 200:
                shape = {}
                for k, v in (c.get("args") or {}).items():
                    if v == sup.get("email"):
                        shape[k] = "<supervisor.email>"
                    elif v == sup.get("phone_number"):
                        shape[k] = "<supervisor.phone_number>"
                    else:
                        src = None
                        for p in reversed([x for x in real if x["idx"] < c["idx"] and x.get("status") == 200]):
                            if any(val == v for _, val in leaves(p.get("response_body"))):
                                src = f"{p['app']}.{p['api']}"
                                break
                        shape[k] = f"<from {src}>" if src else "<literal>"
                _add_edge(
                    {
                        "type": "auth_convention",
                        "app": c["app"],
                        "api": "login",
                        "arg_shape": shape,
                        "anchor": {"episode": ep_name, "step": c["step"], "call_idx": c["idx"]},
                    }
                )

        # completion_convention
        if ct:
            c = ct[-1]
            ans = (c.get("args") or {}).get("answer")
            _add_edge(
                {
                    "type": "completion_convention",
                    "app": "supervisor",
                    "api": "complete_task",
                    "answer_given": ans is not None,
                    "kind": "query" if ans is not None else "action",
                    "answer_preview": short(ans, 60) if ans is not None else None,
                    "instruction": specs["instruction"],
                    "anchor": {"episode": ep_name, "step": c["step"], "call_idx": c["idx"]},
                }
            )

        # write_api_coords: non-default optional arguments on successful write calls
        donor_writes = sorted(
            {
                k.split(":", 1)[0]
                for k in w_sum
                if k.endswith(":200") and not k.startswith("supervisor.complete_task")
            }
        )
        seen_coord: set[tuple[str, str]] = set()
        for c in real:
            if c.get("status") != 200 or c.get("method") not in WRITE_METHODS:
                continue
            app, api = c["app"], c["api"]
            if api in ("login", "logout") or (app, api) == ("supervisor", "complete_task"):
                continue
            doc = self.meta.api_docs(app).get(api)
            if not doc:
                continue
            params = {p["name"]: p for p in doc.get("parameters", [])}
            args = c.get("args") or {}
            nondefault: list[str] = []
            for k, v in args.items():
                p = params.get(k)
                if not p or p.get("required") or k in SKIP_NONDEFAULT_KEYS:
                    continue
                if v != p.get("default") and v is not None:
                    nondefault.append(f"{k}={short(mask_val(k, v), 40)}")
            if (app, api) in seen_coord and not nondefault:
                continue
            seen_coord.add((app, api))
            t_idx = step_to_turn_idx.get(int(c.get("step") or 0), ep_turn_indices[0] if ep_turn_indices else 0)
            self.write_api_coords[(app, api)].append(
                {
                    "nid": f"{ep_name}:{c['idx']}",
                    "episode": ep_name,
                    "task_id": task_id,
                    "instruction": specs["instruction"],
                    "status": status,
                    "app": app,
                    "api": api,
                    "nondefault": nondefault,
                    "turn_idx": t_idx,
                    "turns": list(ep_turn_indices),
                    "donor_writes": donor_writes,
                }
            )
        return True

    def finalize(self) -> None:
        """Compile union secret regex, mask stored M0 turns, and build BM25 over cc edges."""
        if self._secrets:
            # Sort longest-first so compound secrets match before substrings
            pats = [re.escape(s) for s in sorted(self._secrets, key=len, reverse=True)]
            self.secret_re = re.compile("|".join(pats))
        else:
            self.secret_re = None

        if self.secret_re:
            for t in self.turns:
                t["user_text"], _ = mask_with_re(self.secret_re, t["user_text"])
                t["asst_text"], _ = mask_with_re(self.secret_re, t["asst_text"])

        # Prefer official_pass / self_reported_success edges first
        for key in list(self.pre_by_ep_api):
            self.pre_by_ep_api[key].sort(
                key=lambda e: (e["source_status"] not in ("official_pass", "self_reported_success"), e["id"])
            )
        for key in list(self.auth_by_app):
            self.auth_by_app[key].sort(
                key=lambda e: (e["source_status"] not in ("official_pass", "self_reported_success"), e["id"])
            )
        self.ccbm = BM25([e["instruction"] for e in self.cc_edges]) if self.cc_edges else None

    def verify_edge(self, e: dict[str, Any]) -> bool:
        app, api = e["app"], e["api"]
        doc = self.meta.api_docs(app).get(api)
        if doc is None:
            return False
        params = {p["name"] for p in doc.get("parameters", [])}
        req = {p["name"] for p in doc.get("parameters", []) if p.get("required")}
        a = e["anchor"]
        c = self.m0_calls_by_ep.get(a["episode"], {}).get(int(a["call_idx"]))
        if c is None or call_sha(c) != a.get("sha"):
            return False
        if c.get("status") == 200:
            c_args = set(c.get("args") or {})
            if not (c_args <= params and req <= c_args):
                return False
        if e["type"] == "precondition":
            fa = e["fix_anchor"]
            c2 = self.m0_calls_by_ep.get(fa["episode"], {}).get(int(fa["call_idx"]))
            if c2 is None or call_sha(c2) != fa.get("sha") or c2.get("status") != 200:
                return False
            c2_args = set(c2.get("args") or {})
            if not (c2_args <= params and req <= c2_args):
                return False
            if error_sig(c) != e["error_sig"]:
                return False
        elif e["type"] == "completion_convention":
            if "answer" not in params:
                return False
            if ((c.get("args") or {}).get("answer") is not None) != e["answer_given"]:
                return False
        return True

    def cc21_note(self, instruction: str) -> tuple[str, dict[str, Any]]:
        """Exact cc v2.1 note using verified official_pass train cc edges."""
        form = cc21.form_key(instruction)
        ok = [e for e in self.cc_edges if self.verify_edge(e)]
        passed = [e for e in ok if e["source_status"] == "official_pass"]
        dec = cc21.decide(form, passed)
        if not ok:
            return "", dec

        sc = self.ccbm.scores(instruction) if self.ccbm else [0.0] * len(self.cc_edges)
        order = sorted(range(len(self.cc_edges)), key=lambda i: (-sc[i], self.cc_edges[i]["id"]))
        okid = {e["id"] for e in ok}
        good = ("official_pass", "self_reported_success")

        def _ex_line(e: dict[str, Any], prefix: str = "- ") -> str:
            call = f"complete_task(answer={e['answer_preview']})" if e["answer_given"] else "complete_task()"
            a = e["anchor"]
            return f'{prefix}[{a["episode"]} call#{a["call_idx"]} | {e["source_status"]}] "{trunc(e["instruction"], 110)}" -> {call}'

        if dec["decision"] == "abstain":
            ex = [self.cc_edges[i] for i in order if self.cc_edges[i]["id"] in okid and self.cc_edges[i]["source_status"] in good and sc[i] > 0][:2]
            if not ex:
                return "", dec
            lines = [
                "Completion convention: no rule given - too few verified past tasks share this instruction's surface form. "
                "Nearest verified past cases (each traced to its raw complete_task log line):"
            ]
            lines.extend(_ex_line(e) for e in ex)
            return "\n".join(lines), dec

        na, nq = dec["stat"].get("action", 0), dec["stat"].get("query", 0)
        verdict = (
            "called apis.supervisor.complete_task() with NO answer argument"
            if na > nq
            else "called apis.supervisor.complete_task(answer=<minimal value>)"
        )
        lines = [
            f"Completion convention (verified: each case traced to its raw past complete_task log line): "
            f"this instruction is {form}-form; of {nq + na} verified past {form}-form tasks graded correct, "
            f"{max(na, nq)} {verdict}"
            + (f" and {min(na, nq)} did the opposite." if min(na, nq) else ".")
            + (" Passing an answer on a do-something task is graded as a failure." if na > nq else "")
        ]
        shown = 0
        for i in order:
            e = self.cc_edges[i]
            if e["id"] not in okid or cc21.form_key(e["instruction"]) != form or e["source_status"] not in good:
                continue
            lines.append(_ex_line(e))
            shown += 1
            if shown >= 2:
                break
        for e in ok:
            if e["source_status"] == "official_fail" and cc21.form_key(e["instruction"]) == form and e["answer_given"] == (na > nq):
                lines.append(_ex_line(e, "- counter-example "))
                break
        return "\n".join(lines), dec

    def read_turns(self, turn_indices: list[int] | int | None) -> str:
        if isinstance(turn_indices, int):
            idxs = [turn_indices]
        elif isinstance(turn_indices, (list, tuple)):
            idxs = [int(x) for x in turn_indices[:4]]
        else:
            return "Pass turn_indices=[<turn_number>] to inspect a masked past turn."
        parts = []
        for idx in idxs:
            if 0 <= idx < len(self.turns):
                t = self.turns[idx]
                parts.append(f"=== Turn {idx} ===\n{t['user_text']}\n{t['asst_text']}")
        txt = "\n\n".join(parts) if parts else "No matching turn indices."
        safe, _ = mask_with_re(self.secret_re, clip_utf8_exact(txt, 3200))
        return safe


def _extract_turn_quote(turn_blob: str, preferred_tokens: list[str]) -> str:
    for tok in preferred_tokens:
        if not tok:
            continue
        for ln in turn_blob.splitlines():
            s = ln.strip()
            if tok in s and MASK not in s:
                idx = s.find(tok)
                cand = s[max(0, idx - 4) : idx + max(len(tok), 22)].strip()[:44].strip()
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


def verify_contrastive_card(
    raw_card: str | dict[str, Any],
    turn_k: int,
    turn_blob: str,
    secret_re: re.Pattern | None,
    preferred_tokens: list[str] | None = None,
    max_bytes: int = CARD_MAX_BYTES,
) -> tuple[str, dict[str, Any]]:
    """Enforce <= 400 B, exact verbatim substring quote in masked donor M0 Turn #k, and 0 bank secrets."""
    if isinstance(raw_card, dict):
        obj = raw_card
    else:
        try:
            parsed = parse_json_loose(str(raw_card or ""))
            obj = parsed if isinstance(parsed, dict) else {}
        except ValueError:
            obj = {}

    inv = re.sub(r"\s+", " ", str(obj.get("invariant") or "").strip()).replace("```", "").strip()
    quote = str(obj.get("quote") or "").strip()
    dnc = re.sub(r"\s+", " ", str(obj.get("do_not_copy") or obj.get("donor_only") or "none").strip()).replace("```", "").strip()
    ptr = f"Turn {turn_k}"

    inv, _ = mask_with_re(secret_re, inv)
    dnc, _ = mask_with_re(secret_re, dnc)
    quote, _ = mask_with_re(secret_re, quote)

    repinned = False
    if not quote or len(quote) < 6 or quote not in turn_blob or "\n" in quote or MASK in quote:
        repinned = bool(quote)
        quote = _extract_turn_quote(turn_blob, preferred_tokens or [])
    if len(quote) > 46:
        sh = quote[:46]
        quote = sh if sh in turn_blob else _extract_turn_quote(turn_blob, preferred_tokens or [])

    if not inv:
        inv = f"Check verified optional arguments in {ptr} before mutating."
    if not dnc:
        dnc = "none"

    inv_cap, dnc_cap = 150, 125
    card = ""
    for _ in range(8):
        card = (
            f'INVARIANT: {clip_utf8_exact(inv, inv_cap)} [quote: "{quote}"]\n'
            f"DO_NOT_COPY: {clip_utf8_exact(dnc, dnc_cap)}\n"
            f"POINTER: {ptr}"
        )
        card, _ = mask_with_re(secret_re, card)
        if nb(card) <= max_bytes:
            break
        inv_cap = max(40, int(inv_cap * 0.78))
        dnc_cap = max(32, int(dnc_cap * 0.78))

    if nb(card) > max_bytes:
        sq = quote[:28] if quote[:28] in turn_blob else quote
        card = (
            f'INVARIANT: {clip_utf8_exact(inv, 72)} [quote: "{sq}"]\n'
            f"DO_NOT_COPY: {clip_utf8_exact(dnc, 64)}\n"
            f"POINTER: {ptr}"
        )
        card, _ = mask_with_re(secret_re, card)
        quote = sq

    quote_ok = (quote in turn_blob) and (f'[quote: "{quote}"]' in card) and (nb(card) <= max_bytes)
    return card, {
        "turn_idx": turn_k,
        "bytes": nb(card),
        "quote_verified": quote_ok,
        "verified_quote": quote,
        "repinned": repinned,
    }


def _pack_lines_bytes(header: str, lines: list[str], budget_bytes: int) -> str:
    out: list[str] = []
    used = nb(header) + 1
    for ln in lines:
        need = nb(ln) + 1
        if used + need > budget_bytes:
            continue
        out.append(ln)
        used += need
    return (header + "\n" + "\n".join(out) + "\n") if out else ""


class ContrastiveTC417Arm:
    """Domain-agnostic Silence-by-Default + Off-Loop <=400B Contrastive Watchdog Arm for 417-TC."""

    name = "smash_contrastive_tc417"

    def __init__(
        self,
        bank: OnlineBank,
        watchdog_llm_fn: Callable[[str, str, dict[str, Any]], dict[str, Any]] | None = None,
    ) -> None:
        self.bank = bank
        self.watchdog_llm_fn = watchdog_llm_fn
        self.reset_task()

    def reset_task(self) -> None:
        self._shown: set[Any] = set()
        self._forbidden_apis: set[str] = set()
        self._active_apps: set[str] = set()
        self._session_calls: list[dict[str, Any]] = []
        self._current_instruction = ""
        self._current_task_id = ""
        self.log: dict[str, Any] = {
            "arm": self.name,
            "bank_name": self.bank.bank_name,
            "bank_episodes": len(self.bank.D),
            "bank_secrets_masked": len(self.bank._secrets),
            "begin_bytes": 0,
            "cc_decision": None,
            "cc_support": None,
            "step_notes": 0,
            "step_note_bytes_total": 0,
            "step_note_bytes_max": 0,
            "silent_steps": 0,
            "total_steps": 0,
            "watchdog_cards_emitted": 0,
            "watchdog_branch_llm_calls": 0,
            "watchdog_cards": [],
            "pagination_alerts": 0,
            "backtraces_4xx": 0,
            "auth_notes": 0,
            "pitfall_notes": 0,
            "read_turns_calls": 0,
            "stale_secret_reuse": 0,
            "mask_placeholder_reuse": 0,
        }

    def begin(self, ctx: dict[str, Any]) -> str:
        instr = str(ctx.get("instruction") or "")
        self._current_instruction = instr
        self._current_task_id = str(ctx.get("task_id") or "")
        cc_txt, cc_dec = self.bank.cc21_note(instr)
        self.log["cc_decision"] = cc_dec.get("decision")
        self.log["cc_support"] = cc_dec.get("support")
        if not cc_txt:
            self.log["begin_bytes"] = 0
            return ""
        out, _ = mask_with_re(self.bank.secret_re, "\n\n" + cc_txt)
        self.log["begin_bytes"] = nb(out)
        return out

    def handle_read_turns(self, turn_indices: Any) -> str:
        self.log["read_turns_calls"] += 1
        return self.bank.read_turns(turn_indices)

    def _audit_code_for_leaks(self, code: str) -> None:
        if not code:
            return
        self.log["mask_placeholder_reuse"] += code.count(MASK)
        if not self.bank.secret_re:
            return
        hits = set(self.bank.secret_re.findall(code))
        if not hits:
            return
        live_vals: set[str] = set()
        for c in self._session_calls:
            for _, v in leaves(c.get("response_body")):
                if isinstance(v, str) and len(v) >= MIN_SECRET_LEN:
                    live_vals.add(v)
        stale = hits - live_vals
        if stale:
            self.log["stale_secret_reuse"] += len(stale)

    def _select_contrasted_donor(self, app: str, write_api: str) -> dict[str, Any] | None:
        """Domain-agnostic donor selector: requires semantic non-default optional args & intent overlap."""
        cands = self.bank.write_api_coords.get((app, write_api)) or []
        if not cands:
            return None
        enriched: list[tuple[tuple, dict[str, Any]]] = []
        for ex in cands:
            nd = list(ex.get("nondefault") or [])
            if not nd:
                continue
            ov = intent_overlap(self._current_instruction, ex["instruction"])
            is_pass = 0 if ex["status"] == "official_pass" else (1 if ex["status"] == "self_reported_success" else 2)
            extra_writes = [w for w in (ex.get("donor_writes") or []) if w != f"{app}.{write_api}"]
            enriched.append(
                (
                    (-ov, is_pass, -len(extra_writes), ex["nid"]),
                    {**ex, "intent_overlap": ov, "extra_writes": extra_writes},
                )
            )
        if not enriched:
            return None
        enriched.sort(key=lambda x: x[0])
        best = enriched[0][1]
        # Domain-agnostic Silence-by-Default overlap gate scaled by endpoint frequency
        if len(cands) > 15 and best["intent_overlap"] < 0.52:
            return None
        if 5 < len(cands) <= 15 and best["intent_overlap"] < 0.25:
            return None
        if len(cands) <= 5 and best["intent_overlap"] < 0.15:
            return None
        return best

    def _find_exact_turn(self, donor: dict[str, Any]) -> int:
        nd_keys = [s.split("=", 1)[0] for s in (donor.get("nondefault") or [])]
        if nd_keys:
            for ti in donor.get("turns") or [donor["turn_idx"]]:
                t = self.bank.turns[ti]
                blob = t["user_text"] + "\n" + t["asst_text"]
                if all(f"{k}=" in blob or f"'{k}'" in blob or f'"{k}"' in blob for k in nd_keys):
                    return int(ti)
        return int(donor["turn_idx"])

    def _synthesize_watchdog_card(self, app: str, write_api: str, donor: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        turn_k = self._find_exact_turn(donor)
        t_rec = self.bank.turns[turn_k]
        turn_blob = t_rec["user_text"] + "\n" + t_rec["asst_text"]
        nd_keys = [s.split("=", 1)[0] for s in (donor.get("nondefault") or [])]
        pref_tokens = nd_keys + [write_api, f"{app}.{write_api}"]

        if self.watchdog_llm_fn is None:
            # Offline deterministic fallback for unit tests only
            nd_str = ", ".join(donor.get("nondefault") or [])
            extra_w = [w for w in (donor.get("extra_writes") or []) if w.split(".")[-1].replace("_", " ") not in self._current_instruction.lower()]
            raw_payload: str | dict[str, Any] = {
                "invariant": f"Verified {app}.{write_api} uses non-default optional args ({nd_str}).",
                "quote": nd_keys[0] if nd_keys else write_api,
                "do_not_copy": ", ".join(extra_w[:3]) if extra_w else "none",
                "pointer": f"Turn {turn_k}",
            }
        else:
            doc = self.bank.meta.api_docs(app).get(write_api) or {}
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
                f"{clip_utf8_exact(turn_blob, 2200)}\n\n"
                "Emit ONLY the JSON Contrastive Applicability Card (<=400B when formatted)."
            )
            res = self.watchdog_llm_fn(
                WATCHDOG_SYSTEM_PROMPT,
                branch_prompt,
                {"task_id": self._current_task_id, "api": f"{app}.{write_api}", "donor_turn": turn_k},
            )
            self.log["watchdog_branch_llm_calls"] += 1
            raw_payload = res.get("content") or ""

        card, meta = verify_contrastive_card(
            raw_payload,
            turn_k=turn_k,
            turn_blob=turn_blob,
            secret_re=self.bank.secret_re,
            preferred_tokens=pref_tokens,
            max_bytes=CARD_MAX_BYTES,
        )
        rec = {
            "app": app,
            "api": write_api,
            "donor_episode": donor["episode"],
            "intent_overlap": round(float(donor.get("intent_overlap") or 0.0), 3),
            "card": card,
            **meta,
        }
        self.log["watchdog_cards_emitted"] += 1
        self.log["watchdog_cards"].append(rec)
        return card, rec

    def after_step(self, step: int, code: str, output: str, new_calls: list[dict[str, Any]]) -> str:
        self.log["total_steps"] += 1
        self._session_calls.extend(new_calls)
        self._audit_code_for_leaks(code or "")
        lines: list[str] = []

        real = [c for c in new_calls if c.get("app") and c.get("app") != "api_docs"]
        session_real = [c for c in self._session_calls if c.get("app") and c.get("app") != "api_docs"]

        # 1. Verified 4xx backtrace
        for c in real:
            if not is_4xx(c):
                continue
            app, api = c["app"], c["api"]
            sig = error_sig(c)
            pres = [e for e in (self.bank.pre_by_ep_api.get((app, api)) or []) if e["id"] not in self._shown and self.bank.verify_edge(e)]
            matched = [e for e in pres if e["error_sig"] == sig] or pres
            if matched:
                e = matched[0]
                self._shown.add(e["id"])
                self.log["backtraces_4xx"] += 1
                fix_s = json.dumps(e.get("fix_diff") or {}, ensure_ascii=False)
                btw = f"; between: {','.join(e['between'][:3])}" if e.get("between") else ""
                lines.append(f"- [4xx fix] {app}.{api} {sig[:55]} -> {clip_utf8_exact(fix_s, 130)}{btw}")

        # 2. Live Schema-Verified Page-Boundary Alert
        for c in real:
            if c.get("status") != 200:
                continue
            app, api = c["app"], c["api"]
            if ("live_pag", app, api) in self._shown:
                continue
            doc = self.bank.meta.api_docs(app).get(api) or {}
            params_by_name = {p["name"]: p for p in (doc.get("parameters") or [])}
            if "page_index" in params_by_name and isinstance(c.get("response_body"), list):
                passed_pi = (c.get("args") or {}).get("page_index")
                dpl = int((params_by_name.get("page_limit") or {}).get("default") or 5)
                passed_pl = int((c.get("args") or {}).get("page_limit") or dpl)
                if passed_pi in (None, 0) and len(c["response_body"]) >= passed_pl:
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
                    logged_in = any(x["app"] == app_n and x["api"] == "login" and x.get("status") == 200 for x in session_real)
                    if not logged_in and ("auth", app_n) not in self._shown:
                        auths = [e for e in (self.bank.auth_by_app.get(app_n) or []) if self.bank.verify_edge(e)]
                        if auths:
                            self._shown.add(("auth", app_n))
                            self.log["auth_notes"] += 1
                            lines.append(
                                f"- [auth] {app_n}.login verified arg shape: {json.dumps(auths[0]['arg_shape'], sort_keys=True)}"
                            )

        # 4. Domain-Agnostic Triggered Off-Loop Contrastive Watchdog Card (explicit show_api_doc on WRITE APIs only)
        for c in new_calls:
            if c.get("app") == "api_docs" and c.get("api") == "show_api_doc":
                a = c.get("args") or {}
                app, write_api = a.get("app_name"), a.get("api_name")
                if not (app and write_api and self.bank.meta.api_method(app, write_api) in WRITE_METHODS):
                    continue
                if ("watchdog", app, write_api) in self._shown:
                    continue
                if f"{app}.{write_api}" in self._forbidden_apis:
                    continue
                donor = self._select_contrasted_donor(app, write_api)
                if donor is not None:
                    self._shown.add(("watchdog", app, write_api))
                    card_txt, _ = self._synthesize_watchdog_card(app, write_api, donor)
                    dnc_ln = next((ln for ln in card_txt.splitlines() if ln.startswith("DO_NOT_COPY:")), "")
                    for tok in re.findall(r"[a-z_][a-z0-9_.]*", dnc_ln.lower()):
                        if "." in tok:
                            cand_app, cand_api = tok.split(".", 1)
                        else:
                            cand_app, cand_api = app, tok
                        if (cand_app, cand_api) != (app, write_api) and self.bank.meta.api_method(cand_app, cand_api) in WRITE_METHODS:
                            self._forbidden_apis.add(f"{cand_app}.{cand_api}")
                    lines.append(f"[Contrastive Watchdog Card | {app}.{write_api}]\n{card_txt}")
                    pres = [
                        e
                        for e in (self.bank.pre_by_ep_api.get((app, write_api)) or [])
                        if e["id"] not in self._shown and self.bank.verify_edge(e)
                    ]
                    if pres:
                        e = pres[0]
                        self._shown.add(e["id"])
                        self.log["pitfall_notes"] += 1
                        lines.append(
                            f"- [pitfall] {app}.{write_api} past {e['error_sig'][:50]} -> fix {clip_utf8_exact(json.dumps(e['fix_diff']), 100)}"
                        )
                else:
                    # Recurring (>=2 episodes) 4xx precondition pitfall note without Watchdog LLM call
                    all_pres = [e for e in (self.bank.pre_by_ep_api.get((app, write_api)) or []) if self.bank.verify_edge(e)]
                    if len(all_pres) >= 2 and ("pitfall_only", app, write_api) not in self._shown:
                        pres = [e for e in all_pres if e["id"] not in self._shown]
                        if pres:
                            self._shown.add(("pitfall_only", app, write_api))
                            e = pres[0]
                            self._shown.add(e["id"])
                            self.log["pitfall_notes"] += 1
                            lines.append(
                                f"- [pitfall] {app}.{write_api} past {e['error_sig'][:55]} -> fix {clip_utf8_exact(json.dumps(e['fix_diff']), 115)}"
                            )

        if not lines:
            self.log["silent_steps"] += 1
            return ""

        safe_lines = [mask_with_re(self.bank.secret_re, ln)[0] for ln in lines]
        note = _pack_lines_bytes(
            "Verified Watchdog notes (<=400B contrastive cards; do not copy donor-only actions):",
            safe_lines,
            HARD_STEP_NOTE_BYTES,
        )
        if note:
            b_len = nb(note)
            self.log["step_notes"] += 1
            self.log["step_note_bytes_total"] += b_len
            self.log["step_note_bytes_max"] = max(self.log["step_note_bytes_max"], b_len)
        else:
            self.log["silent_steps"] += 1
        return note

    def task_log(self) -> dict[str, Any]:
        return dict(self.log)
