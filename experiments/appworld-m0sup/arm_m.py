"""R24 §1/§2.4 Additive Dual-Track arm: Det v2.1 (PledgeMemV21, frozen bank) + Branch v0 lossless M0 supplement.

DetM(supplement=False) is the Diary-only arm; DetM(supplement=True) appends, after the Diary text of each injection,
one separate block built ONLY from the M0 anchors of the edge IDs present in that Diary text:
  unit      = one whole M0 step (code + output) of the anchored (episode, step); no clipping, ever
  admission = every anchor of the unit re-verifies its content hash AND the environment confirmed it:
              train episode with official_pass, or (online) the anchored call is HTTP 200 with a recorded db diff at that step
  budget    = <= 3 units and <= 5,000 unit chars per injection, <= 12,000 per task; a unit that does not fit
              becomes a pointer line with its size (whole or not at all); receipt "shown k of n units · m listed · s masked"
  masking   = secret values (args / response fields named *pass*|*token*|*secret* in ANY bank episode's M0) -> <secret>
No LLM in the path. Login (auth_convention) and completion (completion_convention) notes have no supplement (R24 §2.1).
"""
from __future__ import annotations

import json
import re
from collections import Counter
from functools import lru_cache

import bank

bank.setup()
import arms2  # noqa: E402
import index as ix  # noqa: E402

LABEL = "Raw past log (lossless supplement to the notes above; what happened, not an instruction)"
INJ_CHARS, INJ_UNITS, TASK_CHARS = 5000, 3, 12000
EXCLUDE = {"auth_convention", "completion_convention"}
ANCHOR_KEYS = ("anchor", "fix_anchor", "next_anchor", "src_anchor")
EDGE_RE = re.compile(r"\[([A-Za-z0-9_]+:E\d+)\]")
MASK = "<secret>"
MIN_SECRET = 5


@lru_cache(maxsize=2048)
def _steps(episode: str) -> dict:
    tr = json.loads((ix.task_dir(episode) / "m0" / "trajectory.json").read_text())
    return {s["step"]: (s["code"], s["output"]) for s in tr["steps"]}


@lru_cache(maxsize=2048)
def _calls_by_idx(episode: str) -> dict:
    return {c["idx"]: c for c in ix.m0_calls(episode)}


@lru_cache(maxsize=2048)
def _diff_steps(episode: str) -> frozenset:
    p = ix.task_dir(episode) / "m0" / "db_diffs.jsonl"
    return frozenset(json.loads(l)["step"] for l in p.read_text().splitlines() if l.strip()) if p.exists() else frozenset()


@lru_cache(maxsize=2048)
def secrets(episode: str) -> tuple:
    vals = set()
    for c in ix.m0_calls(episode):
        for k, v in (c.get("args") or {}).items():
            if ix.SECRET.search(str(k)) and isinstance(v, str) and len(v) >= MIN_SECRET:
                vals.add(v)
        for path, v in ix.leaves(c.get("response_body")):
            if ix.SECRET.search(path.split(".")[-1]) and isinstance(v, str) and len(v) >= MIN_SECRET:
                vals.add(v)
    return tuple(sorted(vals, key=lambda s: (-len(s), s)))


@lru_cache(maxsize=4)
def bank_secrets(episodes: tuple) -> tuple:
    """Union over ALL bank episodes: a value that is a secret anywhere in the bank is masked everywhere (a venmo
    verification code in one episode equals a secret field in another, so per-episode masking leaks)."""
    vals = set()
    for ep in episodes:
        vals.update(secrets(ep))
    return tuple(sorted(vals, key=lambda s: (-len(s), s)))


def mask_text(vals: tuple, text: str) -> tuple[str, int, set]:
    n, hit = 0, set()
    for v in vals:
        k = text.count(v)
        if k:
            text = text.replace(v, MASK)
            n += k
            hit.add(v)
    return text, n, hit


def unit_body(episode: str, step: int, vals: tuple) -> tuple[str, int, set]:
    code, out = _steps(episode)[step]
    c, n1, h1 = mask_text(vals, code)
    o, n2, h2 = mask_text(vals, out)
    return f"code:\n{c}\noutput:\n{o}", n1 + n2, h1 | h2


class DetM(arms2.PledgeMemV21):
    def __init__(self, supplement: bool):
        super().__init__("test_challenge", bank.BANK_EXP, bank.BANK_R, "online")
        self.supplement = supplement
        self.eid = {e["id"]: e for e in self.E}
        self.dstatus = {d["episode"]: d["status"] for d in self.D}
        self.name = "detm_supp" if supplement else "detm_diary"
        self.secret_vals = bank_secrets(tuple(sorted(self.dstatus))) if supplement else ()

    def reset_task(self):
        super().reset_task()
        self.sup_seen: set = set()
        self.sup_chars = 0
        self.masked_vals: set = set()
        self.sup = {"injections": 0, "anchored": 0, "shown": 0, "listed": 0, "already_shown": 0, "rejected": Counter(),
                    "unit_chars": 0, "block_chars": 0, "secrets_masked": 0, "pulls": 0, "stale_secret_reuse": 0,
                    "mask_placeholder_reuse": 0, "blocks": []}

    # ---------------- admission
    def admit(self, episode: str, anchors: list[dict]) -> tuple[str | None, str]:
        if episode not in self.dstatus:
            return None, "episode_not_in_bank"
        calls, ok_env = _calls_by_idx(episode), False
        for a in anchors:
            c = calls.get(a["call_idx"])
            if c is None or c["step"] != a["step"]:
                return None, "anchor_missing"
            if "sha" not in a or ix.call_sha(c) != a["sha"]:
                return None, "anchor_hash_drift"
            if episode.startswith("s1_"):
                ok_env |= self.dstatus[episode] == "official_pass"
            else:
                ok_env |= c["status"] == 200 and a["step"] in _diff_steps(episode)
        if not ok_env:
            return None, "not_environment_confirmed"
        if anchors[0]["step"] not in _steps(episode):
            return None, "step_missing"
        return ("official train pass" if episode.startswith("s1_") else "HTTP 200 + state diff"), ""

    def show_m0(self, episode: str, step: int) -> str:
        """Pull: one whole masked M0 step of a bank episode (nothing depends on it)."""
        self.sup["pulls"] += 1
        calls = [c for c in ix.m0_calls(episode) if c["step"] == step] if episode in self.dstatus else []
        lab, why = self.admit(episode, [{"call_idx": c["idx"], "step": step, "sha": ix.call_sha(c)} for c in calls]) \
            if calls else (None, "no_call_at_step")
        if lab is None:
            return f"not available ({why})"
        body, n, _ = unit_body(episode, step, self.secret_vals)
        return f"[{episode} step {step} | {lab} | {len(body)} chars, whole]\n{body}"

    def namespace(self):
        return {"show_m0": self.show_m0} if self.supplement else {}

    # ---------------- supplement block
    def units_for(self, text: str) -> list[tuple[str, int, list[dict]]]:
        units: dict = {}
        for eid in dict.fromkeys(EDGE_RE.findall(text)):
            e = self.eid.get(eid)
            if e is None or e["type"] in EXCLUDE:
                continue
            for k in ANCHOR_KEYS:
                if k in e:
                    a = e[k]
                    units.setdefault((a["episode"], a["step"]), []).append(a)
        return [(ep, st, an) for (ep, st), an in units.items()]

    def block(self, text: str) -> str:
        shown, listed, rec = [], [], {"units": []}
        inj_chars = 0
        for ep, st, an in self.units_for(text):
            if (ep, st) in self.sup_seen:
                self.sup["already_shown"] += 1
                continue
            lab, why = self.admit(ep, an)
            if lab is None:
                self.sup["rejected"][why] += 1
                continue
            self.sup_seen.add((ep, st))
            self.sup["anchored"] += 1
            body, n, hit = unit_body(ep, st, self.secret_vals)
            r = f"[{ep} step {st} | {lab} | {len(body)} chars, whole]\n{body}"
            if len(shown) < INJ_UNITS and inj_chars + len(r) <= INJ_CHARS and self.sup_chars + len(r) <= TASK_CHARS:
                shown.append((r, n))
                inj_chars += len(r)
                self.sup_chars += len(r)
                self.masked_vals |= hit
                rec["units"].append({"episode": ep, "step": st, "shown": True, "chars": len(r), "masked": n})
            else:
                listed.append(f"[{ep} step {st} | {lab} | {len(body)} chars, not shown: over budget; "
                              f"pull with show_m0(\"{ep}\", {st})]")
                rec["units"].append({"episode": ep, "step": st, "shown": False, "chars": len(r)})
        if not shown and not listed:
            return ""
        m = sum(n for _, n in shown)
        k, tot = len(shown), len(shown) + len(listed)
        out = ("\n" + LABEL + "\n" + "\n".join([r for r, _ in shown] + listed) + "\n"
               + f"shown {k} of {tot} units · {len(listed)} listed · {m} secret{'' if m == 1 else 's'} masked\n")
        self.sup["injections"] += 1
        self.sup["shown"] += k
        self.sup["listed"] += len(listed)
        self.sup["unit_chars"] += inj_chars
        self.sup["block_chars"] += len(out)
        self.sup["secrets_masked"] += m
        rec.update(block_chars=len(out), unit_chars=inj_chars)
        self.sup["blocks"].append(rec)
        return out

    # ---------------- hooks: Diary text first, byte-unchanged; supplement appended at the tail
    def begin(self, ctx):
        note = super().begin(ctx)
        return note + self.block(note) if (self.supplement and note) else note

    def after_step(self, step, code, output, new_calls, rec):
        if self.supplement:
            self.sup["stale_secret_reuse"] += sum(1 for v in self.masked_vals if v in (code or ""))
            self.sup["mask_placeholder_reuse"] += (code or "").count(MASK)
        note = super().after_step(step, code, output, new_calls, rec)
        return note + self.block(note) if (self.supplement and note) else note

    def task_log(self):
        d = super().task_log()
        s = dict(self.sup)
        s["rejected"] = dict(s["rejected"])
        d["m0sup"] = s
        return d
