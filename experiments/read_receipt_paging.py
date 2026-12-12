"""Unified UTF-8-safe ReadReceipt pagination shared across BEAM, LongMemEval, and LoCoMo runtimes.

Guarantees:
1. Total page output (`"\\n\\n".join(blocks + [receipt])`) NEVER exceeds `page_bytes`
   (e.g. `24,000 B` or `16,000 B`), whether for single `24–48 KB` turns, `>48 KB` chunks,
   hundreds of short turns (where `delivered=[...]` grows long), or un-prechunked oversized items.
2. Multi-byte UTF-8 sequences (2-, 3-, and 4-byte code points) are never split mid-character.
3. `whole=W/N` in `ReadReceipt` counts only genuinely complete units (atomic turns, final `n/n`
   chunks, or atomic diary entries), reporting `whole=0/1` on non-final chunks `k/n` (`k < n`).
"""
from __future__ import annotations

import json
from typing import Any, Callable


def nb(s: str) -> int:
    return len(s.encode("utf-8"))


def chunk_utf8(s: str, max_bytes: int) -> list[str]:
    if max_bytes <= 0:
        raise ValueError(f"max_bytes must be positive, got {max_bytes}")
    raw = s.encode("utf-8")
    if len(raw) <= max_bytes:
        return [s]
    out: list[str] = []
    pos = 0
    n = len(raw)
    while pos < n:
        end = min(pos + max_bytes, n)
        if end < n:
            while end > pos and (raw[end] & 0xC0) == 0x80:
                end -= 1
            if end == pos:
                end = min(pos + max_bytes, n)
        out.append(raw[pos:end].decode("utf-8"))
        pos = end
    return out


def _receipt_reserve(page_bytes: int) -> int:
    return min(240, max(112, page_bytes // 6))


def turn_units(
    ti: int,
    full_rendered: str,
    chunks_cache: dict[int, list[str]],
    page_bytes: int = 24_000,
) -> list[int | str]:
    reserve = _receipt_reserve(page_bytes)
    if nb(full_rendered) + 2 + reserve <= page_bytes:
        return [ti]
    header_reserve = 96
    chunk_body_max = max(64, page_bytes - reserve - header_reserve)
    ch = chunks_cache.get(ti)
    if ch is None or any(nb(part) > chunk_body_max for part in ch):
        ch = chunk_utf8(full_rendered, chunk_body_max)
        chunks_cache[ti] = ch
    return [f"{ti}#{k + 1}/{len(ch)}" for k in range(len(ch))]


def render_turn_unit(
    u: int | str,
    render_full: Callable[[int], str],
    chunks_cache: dict[int, list[str]],
) -> str:
    if isinstance(u, int):
        return render_full(u)
    ti_s, kk = u.split("#", 1)
    ti = int(ti_s)
    k, n = map(int, kk.split("/", 1))
    full = render_full(ti)
    return f"[Turn {ti} chunk {k}/{n} (turn is {nb(full):,} B; byte-exact)]\n{chunks_cache[ti][k - 1]}"


def is_whole_unit(u: Any) -> bool:
    if isinstance(u, str) and "#" in u:
        tail = u.rsplit("#", 1)[1]
        parts = tail.split("/")
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            return int(parts[0]) == int(parts[1])
    return True


def whole_turns(shown: list[Any]) -> list[int]:
    out: list[int] = []
    for u in shown:
        if isinstance(u, int):
            out.append(u)
        elif isinstance(u, str) and "#" in u:
            ti_s, kk = u.split("#", 1)
            k_s, n_s = kk.split("/", 1)
            if k_s == n_s and ti_s.lstrip("-").isdigit():
                out.append(int(ti_s))
    return out


def _format_receipt(
    shown: list[Any],
    used: int,
    pending: int,
    cur: str | None,
    format_delivered: Callable[[Any], Any] | None = None,
) -> str:
    delivered_view = [format_delivered(u) for u in shown] if format_delivered is not None else shown
    whole_cnt = sum(1 for u in shown if is_whole_unit(u))
    return (
        f"[ReadReceipt delivered={json.dumps(delivered_view)} whole={whole_cnt}/{len(shown)} "
        f"bytes={used} pending={pending} cursor={json.dumps(cur)}]"
    )


def paginate_with_receipt(
    kind: str,
    items: list[Any],
    render: Callable[[Any], str],
    st: dict[str, Any],
    page_bytes: int = 24_000,
    format_delivered: Callable[[Any], Any] | None = None,
) -> tuple[str, list[Any]]:
    raw_cache: dict[str, tuple[int, list[str]]] = st.setdefault("_raw_chunks", {})
    work = list(items)
    blocks: list[str] = []
    shown: list[Any] = []
    used = 0
    next_cur_preview = f"{kind}{st.get('n_cursor', 0) + 1}"

    idx = 0
    while idx < len(work):
        it = work[idx]
        if isinstance(it, str) and "#" in it and it.rsplit("#", 1)[0] in raw_cache:
            base_key, kk = it.rsplit("#", 1)
            k_s, n_s = kk.split("/", 1)
            if k_s.isdigit() and n_s.isdigit():
                total_b, parts = raw_cache[base_key]
                b = f"[Item {base_key} chunk {int(k_s)}/{int(n_s)} ({total_b:,} B; byte-exact)]\n{parts[int(k_s) - 1]}"
            else:
                b = render(it)
        else:
            b = render(it)

        cand_shown = shown + [it]
        cand_used = used + nb(b) + 2
        cand_pending = len(work) - (idx + 1)
        cand_cur = next_cur_preview if cand_pending > 0 else None
        cand_receipt = _format_receipt(cand_shown, cand_used, cand_pending, cand_cur, format_delivered)

        if cand_used + nb(cand_receipt) > page_bytes:
            if blocks:
                break
            # Single un-prechunked item exceeds page_bytes on its own: split UTF-8 safely into chunks.
            base_key = str(it)
            total_b = nb(b)
            reserve = _receipt_reserve(page_bytes) + nb(json.dumps(base_key)) + 96
            chunk_max = max(64, page_bytes - reserve)
            parts = chunk_utf8(b, chunk_max)
            if len(parts) <= 1:
                blocks.append(b)
                shown.append(it)
                used = cand_used
                idx += 1
                break
            raw_cache[base_key] = (total_b, parts)
            chunk_ids = [f"{base_key}#{k + 1}/{len(parts)}" for k in range(len(parts))]
            work = work[:idx] + chunk_ids + work[idx + 1 :]
            continue

        blocks.append(b)
        shown.append(it)
        used = cand_used
        idx += 1

    rest = work[idx:]
    cur = None
    if rest:
        st["n_cursor"] = st.get("n_cursor", 0) + 1
        cur = f"{kind}{st['n_cursor']}"
        st.setdefault("cursors", {})[cur] = (kind, rest)
    receipt = _format_receipt(shown, used, len(rest), cur, format_delivered)
    return "\n\n".join(blocks + [receipt]), shown
