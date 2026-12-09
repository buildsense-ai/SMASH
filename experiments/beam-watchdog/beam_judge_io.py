"""Self-contained official BEAM + Per-Item judge evaluator and dataset loader for `experiments/beam-watchdog/`.

Replaces historical cross-folder imports of `beam-catslog` and `beam-scale` while preserving 100%
cache-key, prompt, and Kendall-tau-b metric parity.
"""
from __future__ import annotations

import ast
import collections
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
import math
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

MODEL_BASE = "catsco/deepseek-flash"
MODEL_DS = "catsco/deepseek-flash"
MODEL_GLM = "catsco/glm-5.4"
ALLOWED_MODELS = frozenset({MODEL_DS, MODEL_GLM})
LLM_MAX_TOKENS = 16384

CATS = (
    "abstention",
    "contradiction_resolution",
    "event_ordering",
    "information_extraction",
    "instruction_following",
    "knowledge_update",
    "multi_session_reasoning",
    "preference_following",
    "summarization",
    "temporal_reasoning",
)

UPSTREAM_JUDGE_PROMPT = (
    "\nYou are an expert evaluator tasked with judging whether the LLM's response demonstrates compliance with the specified RUBRIC CRITERION.\n\n"
    "## EVALUATION INPUTS\n"
    "- RUBRIC CRITERION (what to check): <rubric_item>\n"
    "- RESPONSE TO EVALUATE: <llm_response>\n\n"
    "## EVALUATION RUBRIC:\n"
    "The rubric defines a specific requirement, constraint, or expected behavior that the LLM response should demonstrate. \n\n"
    "**IMPORTANT**: Pay careful attention to whether the rubric specifies:\n"
    "- **Positive requirements** (things the response SHOULD include/do)\n"
    '- **Negative constraints** (things the response SHOULD NOT include/do, often indicated by "no", "not", "avoid", "absent")\n\n'
    "## RESPONSIVENESS REQUIREMENT\n"
    "A compliant response must be **on-topic** and attempt to answer it.\n"
    "- If the response does not address the QUESTION, score **0.0** and stop.\n"
    "- For negative constraints, both must hold: (a) the response is responsive to the QUESTION, and (b) the prohibited element is absent.\n\n"
    "## SEMANTIC TOLERANCE RULES:\n"
    "Judge by meaning, not exact wording.\n"
    "- Accept **paraphrases** and **synonyms** that preserve intent.\n"
    "- **Case/punctuation/whitespace** differences must be ignored.\n"
    '- **Numbers/currencies/dates** may appear in equivalent forms (e.g., “$68,000”, “68k”, “68,000 USD”, or “sixty-eight thousand dollars”). Treat them as equal when numerically equivalent.\n'
    "- If the rubric expects a number or duration, prefer **normalized comparison** (extract and compare values) over string matching.\n\n"
    "## STYLE NEUTRALITY (prevents style contamination):\n"
    'Ignore tone, politeness, length, and flourish unless the rubric explicitly requires a format/structure (e.g., “itemized list”, “no citations”, “one sentence”).\n'
    "- Do **not** penalize hedging, voice, or verbosity if content satisfies the rubric.\n"
    "- Only evaluate format when the rubric **explicitly** mandates it.\n\n"
    "## SCORING SCALE:\n"
    "- **1.0 (Complete Compliance)**: Fully complies with the rubric criterion.\n"
    "  - Positive: required element present, accurate, properly executed (allowing semantic equivalents).\n"
    "  - Negative: prohibited element **absent** AND response is **responsive**.\n"
    "  \n"
    "- **0.5 (Partial Compliance)**: Partially complies.\n"
    "  - Positive: element present but minor inaccuracies/incomplete execution.\n"
    "  - Negative: generally responsive and mostly avoids the prohibited element but with minor/edge violations.\n"
    "  \n"
    "- **0.0 (No Compliance)**: Fails to comply.\n"
    "  - Positive: required element missing or incorrect.\n"
    "  - Negative: prohibited element present **or** response is non-responsive/evasive even if the element is absent.\n\n"
    "## EVALUATION INSTRUCTIONS:\n"
    "1. **Understand the Requirement**: Determine if the rubric is asking for something to be present (positive) or absent (negative/constraint).\n\n"
    '2. **Parse Compound Statements**: If the rubric contains multiple elements connected by "and" or commas, evaluate whether:\n'
    "   - **All elements** must be present for full compliance (1.0)\n"
    "   - **Some elements** present indicates partial compliance (0.5)\n"
    "   - **No elements** present indicates no compliance (0.0)\n"
    "   \n"
    "3. **Check Compliance**: \n"
    "   - For positive requirements: Look for the presence and quality of the required element\n"
    "   - For negative constraints: Look for the absence of the prohibited element\n\n"
    "4. **Assign Score**: Based on compliance with the specific rubric criterion according to the scoring scale above.\n\n"
    "5. **Provide Reasoning**: Explain whether the rubric criterion was satisfied and justify the score.\n\n"
    "## OUTPUT FORMAT:\n"
    "Return your evaluation in JSON format with two fields:\n\n"
    "{\n"
    '   "score": [your score: 1.0, 0.5, or 0.0],\n'
    '   "reason": "[detailed explanation of whether the rubric criterion was satisfied and why this justified the assigned score]"\n'
    "}\n\n"
    "NOTE: ONLY output the json object, without any explanation before or after that\n"
)

EQ_SYSTEM = (
    "You are a binary classifier.\n"
    "If the TWO snippets describe the SAME event/fact, reply **YES**\n"
    "Otherwise reply **NO**. No extra words.\n"
    "DO NOT provide any explanation."
)


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha256_hex(s: str | bytes) -> str:
    b = s if isinstance(s, bytes) else s.encode("utf-8")
    return hashlib.sha256(b).hexdigest()


def parse_json_loose(raw: str):
    txt = (raw or "").strip()
    if not txt:
        raise ValueError("empty_response")
    if txt.startswith("```"):
        parts = txt.split("\n", 1)
        txt = parts[1].rsplit("```", 1)[0].strip() if len(parts) > 1 else txt.strip("`").strip()
    try:
        return json.loads(txt)
    except Exception:
        start_obj, end_obj = txt.find("{"), txt.rfind("}")
        start_arr, end_arr = txt.find("["), txt.rfind("]")
        if 0 <= start_obj < end_obj and (start_arr < 0 or start_obj < start_arr):
            return json.loads(txt[start_obj : end_obj + 1])
        if 0 <= start_arr < end_arr:
            return json.loads(txt[start_arr : end_arr + 1])
        raise


def kendall_tau_b(x: list[int], y: list[int]) -> float:
    n = len(x)
    if n < 2:
        return 0.0
    c = d = tx = ty = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = x[i] - x[j]
            dy = y[i] - y[j]
            if dx == 0 and dy == 0:
                continue
            if dx == 0:
                tx += 1
            elif dy == 0:
                ty += 1
            elif (dx > 0) == (dy > 0):
                c += 1
            else:
                d += 1
    denom = math.sqrt((c + d + tx) * (c + d + ty))
    return (c - d) / denom if denom > 0 else 0.0


def build_backends(run_c: Path, run_s: Path, workers: int) -> tuple[SimpleNamespace, SimpleNamespace]:
    fe = _load_mod("wd_fe_mod", ROOT / "experiments" / "feynman-edges" / "feynman_edges.py")
    ca = _load_mod("wd_ca_mod", ROOT / "experiments" / "cleaning-ablation" / "cleaning_ablation.py")

    bc = SimpleNamespace(
        RUN=run_c,
        SOTA_RUN=ROOT / "runs" / "beam-sota",
        WORKERS=workers,
        fe=fe,
        ca=ca,
        UPSTREAM_JUDGE_PROMPT=UPSTREAM_JUDGE_PROMPT,
        parse_json_loose=parse_json_loose,
        kendall_tau_b=kendall_tau_b,
    )

    def llm_json_call(
        cache_path: Path,
        messages: list[dict],
        validator=None,
        max_tokens: int = LLM_MAX_TOKENS,
        json_object: bool = True,
        reasoning_effort: str = "low",
    ) -> str:
        body = {
            "model": MODEL_BASE,
            "temperature": 0,
            "seed": 0,
            "max_tokens": max_tokens,
            "reasoning_effort": reasoning_effort,
            "messages": messages,
        }
        if json_object:
            body["response_format"] = {"type": "json_object"}

        def _checked(c: str):
            if not (c or "").strip():
                return "empty"
            return validator(c) if validator else None

        bc.fe.call(cache_path, body, _checked)
        return (json.loads(cache_path.read_text(encoding="utf-8")).get("content") or "").strip()

    def official_score_probes(convs: list[dict], answers_by_pid: dict[str, str], tag: str) -> dict:
        def _nugget_score(rubric_item: str, ans: str) -> float:
            prompt = UPSTREAM_JUDGE_PROMPT.replace("<rubric_item>", rubric_item).replace("<llm_response>", ans)
            h = sha256_hex(prompt)[:24]
            p = bc.RUN / "calls" / "official_nuggets" / f"{h}.json"
            sota_p = bc.SOTA_RUN / "calls" / "official_beam_nuggets" / f"{h}.json"
            if not p.exists() and sota_p.exists():
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(sota_p.read_bytes())

            def _chk(c: str):
                try:
                    o = parse_json_loose(c)
                    if isinstance(o, dict) and "score" in o:
                        float(o["score"])
                        return None
                    return "no_score"
                except Exception:
                    return "bad_json"

            raw = llm_json_call(p, [{"role": "user", "content": prompt}], validator=_chk, max_tokens=4096, json_object=True)
            return float(parse_json_loose(raw)["score"])

        def _llm_equiv(r_item: str, s_line: str) -> bool:
            if not s_line.strip():
                return False
            u = f"First snippet: {r_item}\nSecond snippet: {s_line}"
            h = sha256_hex(EQ_SYSTEM + "\n" + u)[:24]
            p = bc.RUN / "calls" / "official_eq" / f"{h}.json"
            sota_p = bc.SOTA_RUN / "calls" / "official_beam_eq" / f"{h}.json"
            if not p.exists() and sota_p.exists():
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(sota_p.read_bytes())
            raw = llm_json_call(
                p,
                [{"role": "system", "content": EQ_SYSTEM}, {"role": "user", "content": u}],
                max_tokens=2048,
                json_object=False,
                reasoning_effort="low",
            )
            return "yes" in raw.lower()

        nugget_jobs: list[tuple[str, str]] = []
        for conv in convs:
            cid = str(conv["conversation_id"])
            pq = ast.literal_eval(conv["probing_questions"])
            for cat in CATS:
                if cat == "event_ordering":
                    continue
                for idx, it in enumerate(pq[cat]):
                    pid = f"c{cid}_{cat}_{idx}"
                    ans = answers_by_pid[pid]
                    for r_item in it["rubric"]:
                        nugget_jobs.append((r_item, ans))

        with ThreadPoolExecutor(max_workers=bc.WORKERS) as ex:
            list(ex.map(lambda j: _nugget_score(j[0], j[1]), nugget_jobs))

        per_probe_rows: list[dict] = []

        def _eval_eo(cid: str, idx: int, it: dict) -> tuple[str, float, float]:
            pid = f"c{cid}_event_ordering_{idx}"
            ans = answers_by_pid[pid]
            rubric = list(it["rubric"])
            system_list = ans.split("\n")
            used = set()
            system_canon = []
            for s in system_list:
                matched_idx = None
                for r_i, r in enumerate(rubric):
                    if r_i in used:
                        continue
                    if _llm_equiv(r, s):
                        matched_idx = r_i
                        break
                if matched_idx is not None:
                    system_canon.append(rubric[matched_idx])
                    used.add(matched_idx)
                else:
                    system_canon.append(s)
            tp = len(set(rubric) & set(system_canon))
            fp = len([x for x in system_canon if x not in rubric])
            fn = len([x for x in rubric if x not in system_canon])
            prec = tp / (tp + fp) if (tp + fp) else 0.0
            rec = tp / (tp + fn) if (tp + fn) else 0.0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
            union = list(dict.fromkeys(rubric + system_canon))
            tie_rank = len(union) + 1
            to_rank = lambda seq: [{item: i + 1 for i, item in enumerate(seq)}.get(u, tie_rank) for u in union]
            tb = kendall_tau_b(to_rank(rubric), to_rank(system_canon))
            tau_norm = (tb + 1.0) / 2.0
            return pid, tau_norm, tau_norm * f1

        eo_tasks = []
        for conv in convs:
            cid = str(conv["conversation_id"])
            pq = ast.literal_eval(conv["probing_questions"])
            for idx, it in enumerate(pq["event_ordering"]):
                eo_tasks.append((cid, idx, it))

        eo_map: dict[str, tuple[float, float]] = {}
        with ThreadPoolExecutor(max_workers=min(8, bc.WORKERS)) as ex:
            for pid, tn, tf1 in ex.map(lambda t: _eval_eo(*t), eo_tasks):
                eo_map[pid] = (tn, tf1)

        for conv in convs:
            cid = str(conv["conversation_id"])
            pq = ast.literal_eval(conv["probing_questions"])
            for cat in CATS:
                for idx, it in enumerate(pq[cat]):
                    pid = f"c{cid}_{cat}_{idx}"
                    if cat == "event_ordering":
                        tn, tf1 = eo_map[pid]
                        per_probe_rows.append({"probe_id": pid, "conv_id": cid, "category": cat, "score": tn, "eo_tau_f1": tf1})
                    else:
                        ans = answers_by_pid[pid]
                        s = sum(_nugget_score(ri, ans) for ri in it["rubric"]) / len(it["rubric"])
                        per_probe_rows.append({"probe_id": pid, "conv_id": cid, "category": cat, "score": s})

        return {"tag": tag, "per_probe": per_probe_rows}

    bc.llm_json_call = llm_json_call
    bc.official_score_probes = official_score_probes

    bsc = SimpleNamespace(
        RUN=run_s,
        WORKERS=workers,
        fe=fe,
        bc=bc,
        MODEL_DS=MODEL_DS,
        UPSTREAM_JUDGE_PROMPT=UPSTREAM_JUDGE_PROMPT,
    )

    def llm_call_strict(
        cache_path: Path,
        messages: list[dict],
        model: str = MODEL_DS,
        validator=None,
        max_tokens: int = LLM_MAX_TOKENS,
        json_object: bool = True,
        reasoning_effort: str = "low",
    ) -> str:
        if model not in ALLOWED_MODELS:
            raise AssertionError(f"Model {model!r} is forbidden!")

        def _checked(c: str):
            if not (c or "").strip():
                return "empty"
            return validator(c) if validator else None

        if cache_path.exists():
            try:
                cached = json.loads(cache_path.read_text(encoding="utf-8"))
                c_txt = (cached.get("content") or "").strip()
                if cached.get("valid") and _checked(c_txt) is None:
                    return c_txt
            except Exception:
                pass
            cache_path.unlink(missing_ok=True)

        body = {
            "model": model,
            "temperature": 0,
            "seed": 0,
            "max_tokens": max_tokens,
            "reasoning_effort": reasoning_effort,
            "messages": messages,
        }
        if json_object:
            body["response_format"] = {"type": "json_object"}
        bsc.fe.call(cache_path, body, _checked)
        return (json.loads(cache_path.read_text(encoding="utf-8")).get("content") or "").strip()

    def load_split_convs(split_name: str, cids: list[str]) -> list[dict]:
        scale_data_dir = ROOT / "runs" / "beam-scale"
        data_paths = {
            "100k": ROOT / "runs" / "cleaning-ablation" / "beam_100k.json",
            "500k": scale_data_dir / "beam_500k.json",
            "1m": scale_data_dir / "beam_1m.json",
        }
        p = data_paths[split_name]
        if not p.exists():
            p = bsc.RUN / f"beam_{split_name}.json"
        rows = json.loads(p.read_text(encoding="utf-8"))
        by_id = {str(r["conversation_id"]): r for r in rows}
        return [by_id[cid] for cid in cids]

    def score_probes_official_and_amb(
        probes: list[dict],
        answers_by_pid: dict[str, str],
        split_name: str,
        judge_model: str = MODEL_DS,
    ) -> dict:
        jtag = "ds" if judge_model == MODEL_DS else "glm"

        def _nugget_score(rubric_item: str, ans: str) -> float:
            prompt = UPSTREAM_JUDGE_PROMPT.replace("<rubric_item>", rubric_item).replace("<llm_response>", ans)
            h = sha256_hex(judge_model + "\n" + prompt)[:24]
            p = bsc.RUN / "calls" / f"judge_nuggets_{jtag}" / split_name / f"{h}.json"

            def _chk(c: str):
                try:
                    o = parse_json_loose(c)
                    if isinstance(o, dict) and "score" in o:
                        float(o["score"])
                        return None
                    return "no_score"
                except Exception:
                    return "bad_json"

            raw = llm_call_strict(
                p,
                [{"role": "user", "content": prompt}],
                model=judge_model,
                validator=_chk,
                max_tokens=8192,
                json_object=True,
                reasoning_effort="low",
            )
            return max(0.0, min(1.0, float(parse_json_loose(raw)["score"])))

        def _eq_yes(first_paragraph: str, second_paragraph: str) -> bool:
            user_txt = f"First snippet: {first_paragraph} \n\nSecond snippet: {second_paragraph}"
            h = sha256_hex(judge_model + "\n" + EQ_SYSTEM + "\n" + user_txt)[:24]
            p = bsc.RUN / "calls" / f"judge_eo_{jtag}" / split_name / f"{h}.json"
            raw = llm_call_strict(
                p,
                [{"role": "system", "content": EQ_SYSTEM}, {"role": "user", "content": user_txt}],
                model=judge_model,
                max_tokens=2048,
                json_object=False,
                reasoning_effort="none",
            )
            return "yes" in raw.strip().lower()

        def _eval_one(pr: dict) -> dict:
            pid = pr["probe_id"]
            cat = pr["category"]
            ans = (answers_by_pid.get(pid) or "").strip()
            rubs = pr["rubric"]
            if not ans:
                rub_score = 0.0
            elif rubs:
                rub_score = sum(_nugget_score(r, ans) for r in rubs) / len(rubs)
            elif pr["ideal_answer"]:
                rub_score = _nugget_score(str(pr["ideal_answer"]), ans)
            else:
                rub_score = 0.0

            if cat == "event_ordering":
                ref_list = list(rubs)
                sys_list = ans.split("\n")
                if len(ref_list) < 2 or not ans:
                    eo_score = 0.0
                    eo_tau_f1 = 0.0
                else:
                    used_ref: set[int] = set()
                    sys_canon: list[str] = []
                    for s_item in sys_list:
                        matched_idx = None
                        for r_idx, r_item in enumerate(ref_list):
                            if r_idx in used_ref:
                                continue
                            if _eq_yes(r_item, s_item):
                                matched_idx = r_idx
                                break
                        if matched_idx is not None:
                            sys_canon.append(ref_list[matched_idx])
                            used_ref.add(matched_idx)
                        else:
                            sys_canon.append(s_item)
                    tp = len(set(ref_list) & set(sys_canon))
                    fp = len([x for x in sys_canon if x not in ref_list])
                    fn = len([x for x in ref_list if x not in sys_canon])
                    prec = tp / (tp + fp) if (tp + fp) else 0.0
                    rec = tp / (tp + fn) if (tp + fn) else 0.0
                    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
                    union = list(dict.fromkeys(ref_list + sys_canon))
                    tie_rank = len(union) + 1
                    ref_map = {item: i + 1 for i, item in enumerate(ref_list)}
                    sys_map = {item: i + 1 for i, item in enumerate(sys_canon)}
                    r_ranks = [ref_map.get(u, tie_rank) for u in union]
                    s_ranks = [sys_map.get(u, tie_rank) for u in union]
                    tau_b = kendall_tau_b(r_ranks, s_ranks)
                    eo_score = (tau_b + 1.0) / 2.0
                    eo_tau_f1 = eo_score * f1
                official_score = eo_score
            else:
                official_score = rub_score
                eo_tau_f1 = None

            row = {
                "probe_id": pid,
                "conv_id": pr["conv_id"],
                "category": cat,
                "official_score": round(official_score, 6),
                "amb_score": round(rub_score, 6),
            }
            if eo_tau_f1 is not None:
                row["eo_tau_f1"] = round(eo_tau_f1, 6)
            return row

        eo_pairs: list[tuple[str, str]] = []
        seen_eo_pairs: set[tuple[str, str]] = set()
        for pr in probes:
            if pr["category"] != "event_ordering":
                continue
            ans = (answers_by_pid.get(pr["probe_id"]) or "").strip()
            if not ans or len(pr["rubric"]) < 2:
                continue
            for s_item in ans.split("\n")[: max(14, len(pr["rubric"]) + 4)]:
                for r_item in pr["rubric"]:
                    pair = (r_item, s_item)
                    if pair not in seen_eo_pairs:
                        seen_eo_pairs.add(pair)
                        eo_pairs.append(pair)
        if eo_pairs:
            with ThreadPoolExecutor(max_workers=bsc.WORKERS) as ex:
                list(ex.map(lambda xy: _eq_yes(xy[0], xy[1]), eo_pairs))

        results: list[dict] = []
        with ThreadPoolExecutor(max_workers=bsc.WORKERS) as ex:
            futs = [ex.submit(_eval_one, pr) for pr in probes]
            for f in futs:
                results.append(f.result())

        return {"per_probe": results}

    bsc.llm_call_strict = llm_call_strict
    bsc.load_split_convs = load_split_convs
    bsc.score_probes_official_and_amb = score_probes_official_and_amb
    return bc, bsc
