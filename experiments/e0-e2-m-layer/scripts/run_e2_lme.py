#!/usr/bin/env python3
"""E2 M-layer Hybrid Retrieval on LongMemEval-S (heldout100, 16 kB budget).

Pipeline per question:
  1. Turn-level M-layer units: every user/assistant turn tagged with its session date and session id.
  2. Contextualized dense embeddings (openrouter/qwen/qwen3-embedding-8b), cached per question on disk.
  3. BM25 + Dense + date-aware time-window probe fused with RRF; +/-1 same-session neighbor
     expansion, chronological packing up to 16,384 bytes.
  4. Answer with jintao/group/deepseek-v4-1-flash-1017 (reasoning_effort=low), abstaining when
     evidence is insufficient (_abs questions).
  5. Grade with the official LongMemEval evaluate_qa.py judge prompt (per question type,
     abstention-aware) via openrouter/qwen/qwen4-max (temperature 0, max_tokens 1000).

Resumable: JSONL append caches for predictions and grades; per-question npz embedding caches.
"""
from __future__ import annotations

import argparse
import collections
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import json
import math
import pathlib
import re
import sys
import threading
import time
import urllib.request

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = pathlib.Path(__file__).resolve().parent
DATA = ROOT / "runs" / "longmemeval-data" / "longmemeval_s_cleaned.json"
HELDOUT = ROOT / "artifacts" / "p1-live-eval" / "longmemeval" / "heldout_subset.json"

sys.path.insert(0, str(ROOT / "runs" / "e2-m-hybrid"))
import run_e2 as e2  # noqa: E402  tokenize, BM25Index, wilson_ci, MONTHS, embed_texts, call_chat

ANSWER_SYSTEM = (
    "You are an AI assistant with memory of past conversations with the user. "
    "Use ONLY the provided timestamped conversation excerpts to answer. "
    "Pay careful attention to the exact session dates and times to resolve temporal references. "
    "Answer concisely and directly. "
    "If the excerpts do not contain enough information to answer, say that you don't have that information "
    "rather than guessing."
)


def get_anscheck_prompt(task, question, answer, response, abstention=False):
    """Verbatim port of the official LongMemEval evaluate_qa.py judge prompts."""
    if not abstention:
        if task in ['single-session-user', 'single-session-assistant', 'multi-session']:
            template = "I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response is equivalent to the correct answer or contains all the intermediate steps to get the correct answer, you should also answer yes. If the response only contains a subset of the information required by the answer, answer no. \n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."
            prompt = template.format(question, answer, response)
        elif task == 'temporal-reasoning':
            template = "I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response is equivalent to the correct answer or contains all the intermediate steps to get the correct answer, you should also answer yes. If the response only contains a subset of the information required by the answer, answer no. In addition, do not penalize off-by-one errors for the number of days. If the question asks for the number of days/weeks/months, etc., and the model makes off-by-one errors (e.g., predicting 19 days when the answer is 18), the model's response is still correct. \n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."
            prompt = template.format(question, answer, response)
        elif task == 'knowledge-update':
            template = "I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response contains some previous information along with an updated answer, the response should be considered as correct as long as the updated answer is the required answer.\n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."
            prompt = template.format(question, answer, response)
        elif task == 'single-session-preference':
            template = "I will give you a question, a rubric for desired personalized response, and a response from a model. Please answer yes if the response satisfies the desired response. Otherwise, answer no. The model does not need to reflect all the points in the rubric. The response is correct as long as it recalls and utilizes the user's personal information correctly.\n\nQuestion: {}\n\nRubric: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."
            prompt = template.format(question, answer, response)
        else:
            raise NotImplementedError
    else:
        template = "I will give you an unanswerable question, an explanation, and a response from a model. Please answer yes if the model correctly identifies the question as unanswerable. The model could say that the information is incomplete, or some other information is given but the asked information is not.\n\nQuestion: {}\n\nExplanation: {}\n\nModel Response: {}\n\nDoes the model correctly identify the question as unanswerable? Answer yes or no only."
        prompt = template.format(question, answer, response)
    return prompt


def parse_session_date(raw: str) -> datetime:
    return datetime.strptime(raw, '%Y/%m/%d (%a) %H:%M')


def build_units(case: dict) -> list[dict]:
    """Turn-level M-layer units in chronological order (stable on ties)."""
    rows = [(i, parse_session_date(d), s) for i, (d, s) in enumerate(zip(case['haystack_dates'], case['haystack_sessions'], strict=True))]
    rows.sort(key=lambda r: (r[1], r[0]))
    units: list[dict] = []
    for sess_idx, dt, sess in rows:
        date_str = dt.strftime('%Y-%m-%d %H:%M')
        sid = case['haystack_session_ids'][sess_idx] if case.get('haystack_session_ids') else f's{sess_idx}'
        for pos, turn in enumerate(sess):
            role = turn['role']
            content = (turn.get('content') or '').strip()
            units.append({
                'session_idx': sess_idx,
                'session_id': sid,
                'pos': pos,
                'ts': dt.timestamp(),
                'date_time': date_str,
                'role': role,
                'text': content,
                'speaker': 'User' if role == 'user' else 'Assistant',
            })
    for i, u in enumerate(units):
        parts = [f"Date: {u['date_time']}"]
        if i > 0 and units[i - 1]['session_idx'] == u['session_idx']:
            parts.append(f"Prev - {units[i - 1]['speaker']}: {units[i - 1]['text'][:180]}")
        parts.append(f"{u['speaker']}: {u['text']}")
        if i + 1 < len(units) and units[i + 1]['session_idx'] == u['session_idx']:
            parts.append(f"Next - {units[i + 1]['speaker']}: {units[i + 1]['text'][:180]}")
        u['embed_text'] = '\n'.join(parts)
        u['render'] = f"[{u['date_time']} | session {u['session_id']}] {u['speaker']}: {u['text']}"
    return units


def date_window_probe(question: str, qdate: datetime, units: list[dict]) -> np.ndarray:
    """Date-aware probe: exact date matches, month/year mentions, and relative window anchors."""
    n = len(units)
    probe = np.zeros(n, dtype=np.float32)
    q_low = question.lower()
    q_months = {e2.MONTHS[w] for w in re.findall(r"[a-z]+", q_low) if w in e2.MONTHS}
    q_years = set(re.findall(r"\b20\d{2}\b", q_low))

    month_names = ['january', 'february', 'march', 'april', 'may', 'june',
                   'july', 'august', 'september', 'october', 'november', 'december']

    hit_any = False
    for i, u in enumerate(units):
        dt = datetime.fromtimestamp(u['ts'])
        # explicit month + year in question vs session date
        month_hit = q_months and month_names[dt.month - 1] in q_months
        year_hit = q_years and str(dt.year) in q_years
        if month_hit and year_hit:
            probe[i] += 1.5
            hit_any = True
        elif month_hit:
            probe[i] += 1.0
            hit_any = True
        elif year_hit:
            probe[i] += 0.5
            hit_any = True

    # relative time anchors: "last week/month", "X days/weeks ago", "yesterday", "recently"
    now = qdate
    window = None
    m = re.search(r"(\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten)\s+(day|days|week|weeks|month|months)\s+ago", q_low)
    if m:
        num = {'a': 1, 'an': 1, 'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5,
               'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10}.get(m.group(1), None)
        if num is None:
            num = int(m.group(1))
        mult = 1 if 'day' in m.group(2) else (7 if 'week' in m.group(2) else 30)
        center = now.timestamp() - num * mult * 86400
        window = (center, num * mult * 86400 * 0.75 + 3 * 86400)
    elif 'last week' in q_low:
        window = (now.timestamp() - 7 * 86400, 4.5 * 86400)
    elif 'last month' in q_low:
        window = (now.timestamp() - 30 * 86400, 15 * 86400)
    elif 'yesterday' in q_low:
        window = (now.timestamp() - 86400, 86400)

    if window:
        center, half_width = window
        for i, u in enumerate(units):
            if abs(u['ts'] - center) <= half_width:
                probe[i] += 1.0
                hit_any = True

    if not hit_any:
        return np.zeros(n, dtype=np.float32)
    return probe


def retrieve_lme(question: str, q_vec: np.ndarray, qdate: datetime, units: list[dict],
                 unit_vecs: np.ndarray, bm25: e2.BM25Index, budget_bytes: int,
                 neighbor_radius: int = 1) -> tuple[str, int]:
    n = len(units)
    dense_scores = unit_vecs @ q_vec
    bm25_scores = bm25.score(e2.tokenize(question))

    dense_rank = np.empty(n, dtype=np.int32)
    dense_rank[np.argsort(-dense_scores)] = np.arange(n)
    bm25_rank = np.empty(n, dtype=np.int32)
    bm25_rank[np.argsort(-bm25_scores)] = np.arange(n)

    k_rrf = 40.0
    rrf = 1.0 / (k_rrf + dense_rank) + 0.85 / (k_rrf + bm25_rank)

    probe = date_window_probe(question, qdate, units)
    if np.any(probe > 0):
        rrf = rrf + 0.008 * probe

    ranked_indices = np.argsort(-rrf).tolist()

    selected: set[int] = set()
    used_bytes = 0
    for idx in ranked_indices:
        block = [idx]
        if neighbor_radius > 0:
            sidx = units[idx]['session_idx']
            for d in range(1, neighbor_radius + 1):
                if idx - d >= 0 and units[idx - d]['session_idx'] == sidx:
                    block.append(idx - d)
                if idx + d < n and units[idx + d]['session_idx'] == sidx:
                    block.append(idx + d)
        new_items = [b for b in block if b not in selected]
        if not new_items:
            continue
        add = sum(len((units[b]['render'] + '\n').encode('utf-8')) for b in new_items)
        if used_bytes + add <= budget_bytes:
            selected.update(new_items)
            used_bytes += add
        else:
            if idx not in selected:
                c = len((units[idx]['render'] + '\n').encode('utf-8'))
                if used_bytes + c <= budget_bytes:
                    selected.add(idx)
                    used_bytes += c
            if budget_bytes - used_bytes < 120:
                break

    ordered = sorted(selected, key=lambda i: (units[i]['ts'], units[i]['pos']))
    lines = []
    last_key = None
    for idx in ordered:
        u = units[idx]
        if (u['session_idx'], u['date_time']) != last_key:
            if lines:
                lines.append('')
            lines.append(f"=== Session {u['session_id']} ({u['date_time']}) ===")
            last_key = (u['session_idx'], u['date_time'])
        lines.append(f"{u['speaker']}: {u['text']}")
    ctx = '\n'.join(lines)
    assert len(ctx.encode('utf-8')) <= budget_bytes + 64  # session headers can push marginally over; verify below
    return ctx, used_bytes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base-url', default='http://127.0.0.1:3425/v1')
    ap.add_argument('--embed-model', default='openrouter/qwen/qwen3-embedding-8b')
    ap.add_argument('--answer-model', default='jintao/group/deepseek-v4-1-flash-1017')
    ap.add_argument('--judge-model', default='openrouter/qwen/qwen4-max')
    ap.add_argument('--budget-bytes', type=int, default=16384)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--judge-workers', type=int, default=16)
    ap.add_argument('--split', choices=['heldout100', 'full500'], default='heldout100')
    ap.add_argument('--stage', choices=['generate', 'grade', 'full'], default='full')
    args = ap.parse_args()
    model_tag = args.answer_model.replace("/", "_").replace(":", "_")

    OUT.mkdir(parents=True, exist_ok=True)
    print('loading dataset...', flush=True)
    dataset = json.loads(DATA.read_text())
    by_id = {x['question_id']: x for x in dataset}
    if args.split == 'heldout100':
        held = json.loads(HELDOUT.read_text())
        qids = [q['question_id'] for q in held['questions']]
    else:
        qids = [x['question_id'] for x in dataset]
    print(f'{len(qids)} questions in split {args.split}', flush=True)

    emb_dir = OUT / 'emb_cache'
    emb_dir.mkdir(exist_ok=True)

    def get_units_vecs(qid: str):
        case = by_id[qid]
        units = build_units(case)
        p = emb_dir / f'{qid}.npz'
        if p.exists():
            vecs = np.load(p)['vecs']
            if len(vecs) == len(units):
                return units, vecs
        vecs = e2.embed_texts(args.base_url, args.embed_model, [u['embed_text'] for u in units], workers=4)
        np.savez_compressed(p, vecs=vecs)
        return units, vecs

    pred_path = OUT / f'preds_{args.split}_{model_tag}.jsonl'
    preds: dict[str, dict] = {}
    if pred_path.exists():
        for line in pred_path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                preds[r['question_id']] = r

    lock = threading.Lock()
    t0 = time.monotonic()

    def run_case(qid: str) -> dict:
        case = by_id[qid]
        qdate = parse_session_date(case['question_date'])
        units, vecs = get_units_vecs(qid)
        bm25 = e2.BM25Index([e2.tokenize(u['embed_text']) for u in units])
        qvecs = e2.embed_texts(args.base_url, args.embed_model, [case['question']], batch_size=1, workers=1)
        ctx, used = retrieve_lme(case['question'], qvecs[0], qdate, units, vecs, bm25, args.budget_bytes)
        if len(ctx.encode('utf-8')) > args.budget_bytes:
            # hard trim: drop trailing lines
            lines = ctx.split('\n')
            while len('\n'.join(lines).encode('utf-8')) > args.budget_bytes and lines:
                lines.pop()
            ctx = '\n'.join(lines)
        user_msg = (
            f"Conversation history excerpts (chronological):\n{ctx}\n\n"
            f"---\nCurrent date: {qdate.strftime('%Y-%m-%d %H:%M')}\n"
            f"Question: {case['question']}\nAnswer:"
        )
        ans, usage = e2.call_chat(
            args.base_url, args.answer_model,
            [{'role': 'system', 'content': ANSWER_SYSTEM}, {'role': 'user', 'content': user_msg}],
            max_tokens=1024, reasoning_effort='low', timeout=90,
        )
        return {
            'question_id': qid, 'question_type': case['question_type'],
            'question': case['question'], 'answer': ans,
            'ctx_bytes': len(ctx.encode('utf-8')), 'usage': usage,
        }

    if args.stage in ('generate', 'full'):
        pending = [q for q in qids if q not in preds]
        print(f'generate: {len(preds)} cached, {len(pending)} pending', flush=True)
        done = 0
        if pending:
            with pred_path.open('a', encoding='utf-8') as fout, ThreadPoolExecutor(max_workers=args.workers) as pool:
                futs = {pool.submit(run_case, q): q for q in pending}
                for f in as_completed(futs):
                    try:
                        rec = f.result()
                        with lock:
                            preds[rec['question_id']] = rec
                            fout.write(json.dumps(rec, ensure_ascii=False) + '\n')
                            fout.flush()
                            done += 1
                            print(f"[gen] {done}/{len(pending)} {rec['question_id']} ({time.monotonic()-t0:.0f}s)", flush=True)
                    except Exception as exc:
                        print(f"[gen ERROR] {futs[f]}: {exc}", flush=True)

    if args.stage == 'generate':
        return

    # ---- grading ----
    grade_path = OUT / f'grades_{args.split}_{model_tag}_3pass.jsonl'
    grades: dict[str, dict] = {}
    if grade_path.exists():
        for line in grade_path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                grades[r['question_id']] = r

    def judge_once(prompt: str) -> tuple[bool, str]:
        raw, _ = e2.call_chat(
            args.base_url, args.judge_model,
            [{'role': 'user', 'content': prompt}],
            max_tokens=1000, timeout=90,
        )
        low = raw.strip().lower()
        yes_m = re.search(r'\byes\b', low)
        no_m = re.search(r'\bno\b', low)
        if yes_m and (not no_m or yes_m.start() < no_m.start()):
            return True, raw.strip()[:200]
        if no_m:
            return False, raw.strip()[:200]
        raise ValueError(f'unparseable judge output: {raw[:200]!r}')

    def grade_case(qid: str) -> dict:
        case = by_id[qid]
        pred = preds[qid]['answer']
        is_abs = '_abs' in qid
        qtype = case['question_type']
        gold = str(case['answer'])
        prompt = get_anscheck_prompt(qtype, case['question'], gold, pred, abstention=is_abs)
        # Exact archived protocol: 3 independent qwen4-max passes, majority (>=2/3) is correct.
        votes, raws = [], []
        last_err = None
        for pass_no in range(3):
            for attempt in range(4):
                try:
                    label, raw = judge_once(prompt)
                    votes.append(int(label))
                    raws.append(raw)
                    last_err = None
                    break
                except Exception as exc:
                    last_err = exc
                    time.sleep(min(2 ** attempt, 8))
            if last_err is not None:
                raise RuntimeError(f'grade {qid} pass{pass_no + 1} failed: {last_err}')
        return {
            'question_id': qid, 'question_type': qtype,
            'score': int(sum(votes) >= 2), 'votes': votes,
            'judge_raw': raws, 'judge_passes': 3,
            'judge_model': args.judge_model, 'abstention': is_abs,
        }

    missing = [q for q in qids if q not in preds]
    if missing:
        print(f'WARNING: {len(missing)} predictions missing', flush=True)
    to_grade = [q for q in qids if q in preds and q not in grades]
    print(f'grade: {len(grades)} cached, {len(to_grade)} pending', flush=True)
    if to_grade:
        done = 0
        with grade_path.open('a', encoding='utf-8') as fout, ThreadPoolExecutor(max_workers=args.judge_workers) as pool:
            futs = {pool.submit(grade_case, q): q for q in to_grade}
            for f in as_completed(futs):
                try:
                    rec = f.result()
                    with lock:
                        grades[rec['question_id']] = rec
                        fout.write(json.dumps(rec, ensure_ascii=False) + '\n')
                        fout.flush()
                        done += 1
                        if done % 10 == 0:
                            print(f'[grade] {done}/{len(to_grade)}', flush=True)
                except Exception as exc:
                    print(f"[grade ERROR] {futs[f]}: {exc}", flush=True)

    # ---- report: KU / TR / MS / abstention breakdown ----
    def strata_of(qid: str) -> str:
        if '_abs' in qid:
            return 'abstention'
        return by_id[qid]['question_type']

    rows = [(q, grades[q]) for q in qids if q in grades]
    k = sum(r['score'] for _, r in rows)
    n = len(rows)

    groups = collections.defaultdict(list)
    for q, r in rows:
        groups[strata_of(q)].append(r)

    by_group = {}
    for name in ('knowledge-update', 'temporal-reasoning', 'multi-session', 'abstention',
                 'single-session-user', 'single-session-assistant', 'single-session-preference'):
        sub = groups.get(name, [])
        kc = sum(r['score'] for r in sub)
        if sub:
            by_group[name] = {
                'n': len(sub), 'correct': kc,
                'accuracy': round(kc / len(sub), 4),
                'wilson95': list(e2.wilson_ci(kc, len(sub))),
            }

    answerable = [r for q, r in rows if '_abs' not in q]
    ka = sum(r['score'] for r in answerable)
    report = {
        'experiment': f'E2 M-layer lossless hybrid ({args.budget_bytes} B) on LongMemEval-S {args.split}',
        'answer_model': args.answer_model, 'reasoning_effort': 'low',
        'embed_model': args.embed_model, 'judge_model': args.judge_model,
        'budget_bytes': args.budget_bytes, 'split': args.split,
        'n': n, 'correct': k,
        'accuracy': round(k / n, 4) if n else 0.0,
        'wilson95': list(e2.wilson_ci(k, n)),
        'answerable': {'n': len(answerable), 'correct': ka,
                       'accuracy': round(ka / len(answerable), 4) if answerable else 0.0},
        'by_group': by_group,
        'missing_predictions': missing,
        'ungraded': [q for q in qids if q not in grades],
        'reference_scores': {'flat_rag': 0.74, 'topic_wiki': 0.82, 'branch_only': 0.82, 'dual': 0.84, 'diary_only': 0.53},
    }
    out_path = OUT / f'report_{args.split}_{model_tag}_3pass.json'
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
