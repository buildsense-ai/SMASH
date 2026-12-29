"""Authorized M0 Snapshot, Paged Role-Scoped Search Operator, and Typed Result-Handle Reduction.

Implements Astra + SMASH P0/P1 read-path invariants ($0 offline, Python stdlib only):
- AuthorizedM0Snapshot (sigma): binds conversation, turn cutoff, store revision, policy, regime epoch,
  and withheld turns (W^up_T). Resolves prerequisite-propagated Diary (D) closure BEFORE supersession
  so invalid/withheld/cyclic correctors never supersede valid entries or leak into hints, and projects
  only authorized visible turns A_sigma so withheld/future turns have zero observable side effect on
  DF, BM25 rankings, match totals, facets, result handles, or pagination cursors.
- Versioned Unicode + exact-identifier analyzer ("analyzer/unicode_exact.v1") and optional explicit
  English Porter stemmer ("analyzer/porter_en.v1"), with zero English intent-routing regexes.
- Exact ReadExcerpt vs ReadVerbatim delivery accounting and scope-bound tamper-evident cursors.
- Optional typed reduction (reduce_result_handle) over full unpaged match sets with explicit unit
  compatibility checking and deduplication keys (turn_idx, batch_num, event_key).
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import datetime as dt
import decimal
from decimal import Decimal, InvalidOperation
import hashlib
import importlib
import importlib.util
import json
import math
from pathlib import Path
import re
from typing import Any, Literal

RoleScope = Literal["user", "assistant", "all"]
SearchMode = Literal["exact_conjunction", "ranked"]
AnalyzerName = Literal["unicode_exact", "porter_en"]
SortOrder = Literal["relevance", "chronological"]
ReductionOp = Literal["count_turns", "count_batches", "count_distinct_entities", "sum_quantity"]
DedupKey = Literal["turn_idx", "batch_num", "event_key", "mention"]

ANALYZER_VERSIONS: dict[str, str] = {
    "unicode_exact": "analyzer/unicode_exact.v1",
    "porter_en": "analyzer/porter_en.v1",
}

READ_RECEIPT_VERSION = "read-receipt/1"
SEARCH_CURSOR_PREFIX = "pm0c1"
VERBATIM_CURSOR_PREFIX = "vm0c1"
RESULT_HANDLE_PREFIX = "rh1"

_SYNTH_MARKER_RE = re.compile(r"\s*->->\s*\d+\s*,\s*\d+\s*$")
_THOUSANDS_COMMA_RE = re.compile(r"(?<=\d),(?=\d{3}\b)")

_MONTHS: dict[str, int] = {
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}

# Contiguous CJK (Hiragana, Katakana, CJK Unified Ideographs + Extensions A / Compatibility)
_CJK_CLASS = r"\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
_NON_CJK_WORD = rf"(?:(?![{_CJK_CLASS}])\w)"
_UNICODE_SCAN_RE = re.compile(
    rf"(?P<currency>(?<![\w.])(?:US\$|CA\$|AU\$|[\$€£¥])-?\d+(?:\.\d+)?)"
    rf"|(?P<negnum>(?<![\w.])-\d+(?:\.\d+)?)"
    rf"|(?P<cjk>[{_CJK_CLASS}]+)"
    rf"|(?P<ident>{_NON_CJK_WORD}+(?:[._]{_NON_CJK_WORD}+)*)",
    re.UNICODE,
)
_ASCII_ALPHA_RE = re.compile(r"^[a-z]{3,}$")

_ALLOWED_RAW_DIARY_STATUSES = frozenset({"", "active", "draft"})
_DISALLOWED_DIARY_TAGS = frozenset(
    {
        "falsified",
        "invalid",
        "broken_prereq",
        "rejected",
        "contradicted",
        "withheld",
        "quarantined",
        "superseded",
        "retired",
        "inaccessible_lineage",
        "cycle_quarantined",
        "unanchored_lineage",
        "conflicting_anchor_fields",
    }
)

# Canonical unit mapping for typed quantity extraction and compatibility checks.
_UNIT_ALIASES: dict[str, str] = {
    "$": "USD",
    "us$": "USD",
    "usd": "USD",
    "dollar": "USD",
    "dollars": "USD",
    "ca$": "CAD",
    "cad": "CAD",
    "au$": "AUD",
    "aud": "AUD",
    "€": "EUR",
    "eur": "EUR",
    "euro": "EUR",
    "euros": "EUR",
    "£": "GBP",
    "gbp": "GBP",
    "pound": "GBP",
    "pounds": "GBP",
    "¥": "JPY",
    "jpy": "JPY",
    "yen": "JPY",
    "chf": "CHF",
    "cny": "CNY",
    "%": "%",
    "percent": "%",
    "mg": "mg",
    "milligram": "mg",
    "milligrams": "mg",
    "g": "g",
    "gram": "g",
    "grams": "g",
    "kg": "kg",
    "kilogram": "kg",
    "kilograms": "kg",
    "lb": "lb",
    "lbs": "lb",
    "oz": "oz",
    "mm": "mm",
    "cm": "cm",
    "m": "m",
    "meter": "m",
    "meters": "m",
    "km": "km",
    "kilometer": "km",
    "kilometers": "km",
    "mi": "mi",
    "mile": "mi",
    "miles": "mi",
    "ml": "ml",
    "milliliter": "ml",
    "milliliters": "ml",
    "l": "L",
    "liter": "L",
    "liters": "L",
    "ms": "ms",
    "s": "s",
    "sec": "s",
    "second": "s",
    "seconds": "s",
    "min": "min",
    "mins": "min",
    "minute": "min",
    "minutes": "min",
    "hr": "hr",
    "hrs": "hr",
    "hour": "hr",
    "hours": "hr",
    "day": "day",
    "days": "day",
    "week": "week",
    "weeks": "week",
    "month": "month",
    "months": "month",
    "year": "year",
    "years": "year",
    "kb": "KB",
    "kib": "KiB",
    "mb": "MB",
    "mib": "MiB",
    "gb": "GB",
    "gib": "GiB",
    "tb": "TB",
    "db": "dB",
    "pts": "pts",
    "point": "pts",
    "points": "pts",
}

_DATE_OR_LABEL_MASK_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b\d{4}-\d{1,2}-\d{1,2}(?:[T ]\d{1,2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:?\d{2})?)?\b"),
    re.compile(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b"),
    re.compile(
        r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
        r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?"
        r"\s+\d{1,2}(?:st|nd|rd|th)?(?:,?\s+\d{4})?\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b\d{1,2}(?:st|nd|rd|th)?\s+(?:of\s+)?(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|"
        r"apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|"
        r"nov(?:ember)?|dec(?:ember)?)\.?(?:,?\s+\d{4})?\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\s*(?:am|pm)?\b", re.IGNORECASE),
    re.compile(r"\b\d+(?:st|nd|rd|th)\b", re.IGNORECASE),
    re.compile(r"\b[A-Za-z_][A-Za-z0-9_.]*\d[A-Za-z0-9_.]*\b"),
    re.compile(r"\b(?:session|batch|turn|step|phase|episode|page|chapter|part)\s+#?\d+\b", re.IGNORECASE),
)

_ATTACHED_ALNUM_RE = re.compile(r"\b(\d+(?:\.\d+)?)([A-Za-z_]+)\b")
_UNIT_SUFFIX_ALTERNATION = "|".join(
    sorted((re.escape(k) for k in _UNIT_ALIASES if k not in {"$", "us$", "ca$", "au$", "€", "£", "¥", "%"}), key=len, reverse=True)
)
_DECIMAL_MAGNITUDE_PAT = r"(?:(?:\d{1,3}(?:,\d{3})+)|\d+)(?:\.\d+)?"
_QUANTITY_SCAN_RE = re.compile(
    rf"(?P<pref_sym>US\$|CA\$|AU\$|[\$€£¥])\s*(?P<pref_val>-?{_DECIMAL_MAGNITUDE_PAT})"
    rf"|(?P<pref_code>\b(?:USD|EUR|GBP|JPY|CAD|AUD|CHF|CNY))\s+(?P<pref_cval>-?{_DECIMAL_MAGNITUDE_PAT})"
    rf"|(?P<num>(?:(?<![\w.)])-)?{_DECIMAL_MAGNITUDE_PAT})(?:\s*(?P<suf>%|(?:{_UNIT_SUFFIX_ALTERNATION})\b))?",
    re.IGNORECASE,
)
_ALT_BETWEEN_RE = re.compile(
    r"(?:^\s*[/~–—-]\s*$|\b(?:or|nor|versus|to)\b|\bvs\.?(?!\w))",
    re.IGNORECASE,
)
_BETWEEN_PREFIX_RE = re.compile(r"\bbetween\s*$", re.IGNORECASE)
_BETWEEN_CONJ_RE = re.compile(r"^\s*(?:and|to|[-–—~])\s*$", re.IGNORECASE)
_EITHER_PREFIX_RE = re.compile(r"\beither\s*$", re.IGNORECASE)

_PROPER_ENTITY_RE = re.compile(r"\b[A-Z][a-zA-Z0-9_-]+(?:\s+[A-Z][a-zA-Z0-9_-]+)*\b")
_STOP_ENTITY_WORDS = frozenset(
    {
        "A",
        "An",
        "And",
        "As",
        "At",
        "Back",
        "Before",
        "After",
        "But",
        "By",
        "For",
        "From",
        "I",
        "If",
        "In",
        "It",
        "Just",
        "My",
        "New",
        "No",
        "Not",
        "Noted",
        "On",
        "Or",
        "Our",
        "Paid",
        "Recorded",
        "Logged",
        "Confirmed",
        "Set",
        "Session",
        "So",
        "That",
        "The",
        "Then",
        "There",
        "These",
        "This",
        "Those",
        "To",
        "Took",
        "Bought",
        "Use",
        "We",
        "When",
        "With",
        "Yes",
        "You",
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
        "Jan",
        "Feb",
        "Mar",
        "Apr",
        "Jun",
        "Jul",
        "Aug",
        "Sep",
        "Sept",
        "Oct",
        "Nov",
        "Dec",
    }
)


def sha256_hex(data: str | bytes) -> str:
    raw = data if isinstance(data, bytes) else data.encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _utf8_len(text: str) -> int:
    return len(text.encode("utf-8"))


def _format_exact_decimal(val: Decimal) -> str:
    """Format an exact finite Decimal without scientific notation or trailing fractional zeros."""
    if not val.is_finite():
        raise ValueError("non_finite_decimal")
    if val == 0:
        return "0"
    s = format(val, "f")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return "0" if s in ("", "-0") else s


def _load_unified_core() -> Any:
    for mod_name in ("unified_core", "experiments.beam-unified.unified_core"):
        try:
            return importlib.import_module(mod_name)
        except ModuleNotFoundError:
            continue
    uc_path = Path(__file__).resolve().with_name("unified_core.py")
    spec = importlib.util.spec_from_file_location("beam_unified_core", uc_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load unified_core from {uc_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _split_utf8_chunks(raw_bytes: bytes, max_chunk_bytes: int) -> list[tuple[int, bytes]]:
    """Split UTF-8 bytes on valid codepoint boundaries into (byte_offset, slice_bytes) chunks."""
    if max_chunk_bytes < 4:
        raise ValueError("max_chunk_bytes must be >= 4")
    if len(raw_bytes) <= max_chunk_bytes:
        return [(0, raw_bytes)]
    chunks: list[tuple[int, bytes]] = []
    pos = 0
    total = len(raw_bytes)
    while pos < total:
        end = min(pos + max_chunk_bytes, total)
        if end < total:
            while end > pos and (raw_bytes[end] & 0xC0) == 0x80:
                end -= 1
            if end == pos:
                end = min(pos + max_chunk_bytes, total)
        chunks.append((pos, raw_bytes[pos:end]))
        pos = end
    return chunks


def _normalize_date(raw: Any) -> str:
    """Normalize ISO or 'Month D, YYYY' date strings to YYYY-MM-DD when parseable."""
    s = str(raw or "").strip()
    if not s:
        return ""
    if len(s) >= 10:
        try:
            return dt.date.fromisoformat(s[:10]).isoformat()
        except ValueError:
            pass
    cleaned = s.replace(",", " ").replace("/", " ").replace("-", " ")
    parts = [p for p in cleaned.split() if p]
    if len(parts) >= 3:
        m_num = _MONTHS.get(parts[0].lower().rstrip("."))
        if m_num is not None:
            digits_day = re.sub(r"\D", "", parts[1])
            digits_year = re.sub(r"\D", "", parts[2])
            if digits_day and len(digits_year) == 4:
                try:
                    return dt.date(int(digits_year), m_num, int(digits_day)).isoformat()
                except ValueError:
                    pass
    return s


# --------------------------------------------------------------------------- Porter (1980) English Stemmer
def _is_consonant(word: str, i: int) -> bool:
    ch = word[i]
    if ch in "aeiou":
        return False
    if ch == "y":
        return True if i == 0 else (not _is_consonant(word, i - 1))
    return True


def _measure(stem: str) -> int:
    n = len(stem)
    i = 0
    while i < n and _is_consonant(stem, i):
        i += 1
    m = 0
    while i < n:
        while i < n and not _is_consonant(stem, i):
            i += 1
        if i >= n:
            break
        m += 1
        while i < n and _is_consonant(stem, i):
            i += 1
    return m


def _contains_vowel(stem: str) -> bool:
    return any(not _is_consonant(stem, i) for i in range(len(stem)))


def _ends_double_consonant(word: str) -> bool:
    return len(word) >= 2 and word[-1] == word[-2] and _is_consonant(word, len(word) - 1)


def _cvc(word: str) -> bool:
    if len(word) < 3:
        return False
    n = len(word)
    return (
        _is_consonant(word, n - 3)
        and not _is_consonant(word, n - 2)
        and _is_consonant(word, n - 1)
        and word[-1] not in "wxy"
    )


def porter_stem_en(word: str) -> str:
    """Deterministic Martin Porter (1980) stemmer for lowercase ASCII English words."""
    w = word.lower()
    if len(w) <= 2 or not _ASCII_ALPHA_RE.match(w):
        return w

    # Step 1a
    if w.endswith("sses"):
        w = w[:-2]
    elif w.endswith("ies"):
        w = w[:-2]
    elif not w.endswith("ss") and w.endswith("s"):
        w = w[:-1]

    # Step 1b
    step1b_second = False
    if w.endswith("eed"):
        base = w[:-3]
        if _measure(base) > 0:
            w = w[:-1]
    elif w.endswith("ed") and _contains_vowel(w[:-2]):
        w = w[:-2]
        step1b_second = True
    elif w.endswith("ing") and _contains_vowel(w[:-3]):
        w = w[:-3]
        step1b_second = True

    if step1b_second:
        if w.endswith(("at", "bl", "iz")):
            w += "e"
        elif _ends_double_consonant(w) and w[-1] not in "lsz":
            w = w[:-1]
        elif _measure(w) == 1 and _cvc(w):
            w += "e"

    # Step 1c
    if w.endswith("y") and _contains_vowel(w[:-1]):
        w = w[:-1] + "i"

    # Step 2
    step2_map = (
        ("ational", "ate"),
        ("tional", "tion"),
        ("enci", "ence"),
        ("anci", "ance"),
        ("izer", "ize"),
        ("abli", "able"),
        ("alli", "al"),
        ("entli", "ent"),
        ("eli", "e"),
        ("ousli", "ous"),
        ("ization", "ize"),
        ("ation", "ate"),
        ("ator", "ate"),
        ("alism", "al"),
        ("iveness", "ive"),
        ("fulness", "ful"),
        ("ousness", "ous"),
        ("aliti", "al"),
        ("iviti", "ive"),
        ("biliti", "ble"),
    )
    for suf, rep in step2_map:
        if w.endswith(suf):
            base = w[: -len(suf)]
            if _measure(base) > 0:
                w = base + rep
            break

    # Step 3
    step3_map = (
        ("icate", "ic"),
        ("ative", ""),
        ("alize", "al"),
        ("iciti", "ic"),
        ("ical", "ic"),
        ("ful", ""),
        ("ness", ""),
    )
    for suf, rep in step3_map:
        if w.endswith(suf):
            base = w[: -len(suf)]
            if _measure(base) > 0:
                w = base + rep
            break

    # Step 4
    step4_suffixes = (
        "al",
        "ance",
        "ence",
        "er",
        "ic",
        "able",
        "ible",
        "ant",
        "ement",
        "ment",
        "ent",
        "ion",
        "ou",
        "ism",
        "ate",
        "iti",
        "ous",
        "ive",
        "ize",
    )
    for suf in step4_suffixes:
        if w.endswith(suf):
            base = w[: -len(suf)]
            if suf == "ion":
                if base.endswith(("s", "t")) and _measure(base) > 1:
                    w = base
            elif _measure(base) > 1:
                w = base
            break

    # Step 5a & 5b
    if w.endswith("e"):
        base = w[:-1]
        m = _measure(base)
        if m > 1 or (m == 1 and not _cvc(base)):
            w = base
    if _measure(w) > 1 and _ends_double_consonant(w) and w.endswith("l"):
        w = w[:-1]
    return w


# --------------------------------------------------------------------------- Versioned Analyzer
def analyze_text_with_offsets(
    text: str,
    *,
    analyzer: AnalyzerName = "unicode_exact",
    for_query: bool = False,
) -> list[tuple[str, int, int]]:
    """Tokenize text into (canonical_token, char_start, char_end) triples."""
    if analyzer not in ANALYZER_VERSIONS:
        raise ValueError(f"unsupported_analyzer:{analyzer}")
    normalized = _THOUSANDS_COMMA_RE.sub("", text or "")
    # Note: _THOUSANDS_COMMA_RE may shift offsets slightly on numbers with commas; to preserve exact
    # character spans on the original string, inspect matches directly on original text while stripping
    # internal thousand commas from numeric tokens.
    src = text or ""
    scan_pattern = re.compile(
        rf"(?P<currency>(?<![\w.])(?:US\$|CA\$|AU\$|[\$€£¥])-?\d[\d,]*(?:\.\d+)?)"
        rf"|(?P<negnum>(?<![\w.])-\d[\d,]*(?:\.\d+)?)"
        rf"|(?P<cjk>[{_CJK_CLASS}]+)"
        rf"|(?P<ident>{_NON_CJK_WORD}+(?:[._,]{_NON_CJK_WORD}+)*)",
        re.UNICODE,
    )
    del normalized
    out: list[tuple[str, int, int]] = []
    for m in scan_pattern.finditer(src):
        s_idx, e_idx = m.start(), m.end()
        raw = m.group(0)
        kind = m.lastgroup
        if kind == "currency":
            tok = _THOUSANDS_COMMA_RE.sub("", raw).casefold()
            # Normalize US$/CA$/AU$ prefix casefolded -> canonical lowercase prefix
            out.append((tok, s_idx, e_idx))
        elif kind == "negnum":
            tok = _THOUSANDS_COMMA_RE.sub("", raw)
            out.append((tok, s_idx, e_idx))
        elif kind == "cjk":
            run = raw
            if len(run) == 1:
                out.append((run, s_idx, e_idx))
            elif for_query:
                for i in range(len(run) - 1):
                    out.append((run[i : i + 2], s_idx + i, s_idx + i + 2))
            else:
                for i, ch in enumerate(run):
                    out.append((ch, s_idx + i, s_idx + i + 1))
                for i in range(len(run) - 1):
                    out.append((run[i : i + 2], s_idx + i, s_idx + i + 2))
        else:
            # Split non-thousand commas while keeping thousand commas inside pure numbers
            cleaned = _THOUSANDS_COMMA_RE.sub("", raw)
            for sub_m in re.finditer(r"[^,]+", cleaned):
                part = sub_m.group(0).strip("._")
                if not part:
                    continue
                tok = part.casefold()
                if analyzer == "porter_en" and _ASCII_ALPHA_RE.match(tok):
                    tok = porter_stem_en(tok)
                out.append((tok, s_idx, e_idx))
    return out


def canonicalize_query(
    query: str | Sequence[str],
    *,
    analyzer: AnalyzerName = "unicode_exact",
) -> tuple[str, ...]:
    if isinstance(query, str):
        pieces: Sequence[str] = (query,)
    elif isinstance(query, Sequence):
        pieces = tuple(str(x) for x in query)
    else:
        raise TypeError("query must be str or Sequence[str]")

    seen: dict[str, None] = {}
    for piece in pieces:
        for tok, _, _ in analyze_text_with_offsets(piece, analyzer=analyzer, for_query=True):
            seen.setdefault(tok, None)
    tokens = tuple(seen.keys())
    if not tokens:
        raise ValueError("empty_query")
    return tokens


# --------------------------------------------------------------------------- Data Models
@dataclass(frozen=True)
class AuthorizedTurn:
    turn_idx: int
    batch_num: int
    user_text: str
    asst_text: str
    effective_date: str
    recorded_date: str
    event_key: str | None = None
    entities: tuple[str, ...] = ()
    effective_dates: tuple[str, ...] = ()
    msg_ids: tuple[int, ...] = ()

    def digest(self) -> str:
        payload = {
            "turn_idx": self.turn_idx,
            "batch_num": self.batch_num,
            "user_text": self.user_text,
            "asst_text": self.asst_text,
            "effective_date": self.effective_date,
            "effective_dates": list(self.effective_dates),
            "recorded_date": self.recorded_date,
            "event_key": self.event_key,
            "entities": list(self.entities),
            "msg_ids": list(self.msg_ids),
        }
        return sha256_hex(json.dumps(payload, sort_keys=True, ensure_ascii=False))

    def render_verbatim(self) -> str:
        header = (
            f"[Turn {self.turn_idx} | Batch {self.batch_num} | "
            f"effective={self.effective_date or 'unknown'} | recorded={self.recorded_date or 'unknown'}]"
        )
        lines = [header]
        if self.user_text != "":
            lines.append(f"user: {self.user_text}")
        if self.asst_text != "":
            lines.append(f"assistant: {self.asst_text}")
        return "\n".join(lines)


@dataclass(frozen=True)
class SearchMatchItem:
    turn_idx: int
    batch_num: int
    effective_date: str
    recorded_date: str
    score: float
    matched_roles: tuple[str, ...]
    delivery_kind: Literal["ReadExcerpt"]
    excerpt: str
    excerpt_span: tuple[int, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_idx": self.turn_idx,
            "batch_num": self.batch_num,
            "effective_date": self.effective_date,
            "recorded_date": self.recorded_date,
            "score": self.score,
            "matched_roles": list(self.matched_roles),
            "delivery_kind": self.delivery_kind,
            "excerpt": self.excerpt,
            "excerpt_span": list(self.excerpt_span),
        }


@dataclass(frozen=True)
class SearchReceipt:
    scope_role: RoleScope
    mode: SearchMode
    analyzer: str
    exact_total_matches: int
    returned_count: int
    remaining_page_matches: int
    remaining_unread_turn_count: int
    remaining_unread_batches: tuple[int, ...]
    completeness: Literal["exact", "paginated"]
    next_cursor: str | None
    result_handle: str
    facets: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "scope_role": self.scope_role,
            "mode": self.mode,
            "analyzer": self.analyzer,
            "exact_total_matches": self.exact_total_matches,
            "returned_count": self.returned_count,
            "remaining_page_matches": self.remaining_page_matches,
            "remaining_unread_turn_count": self.remaining_unread_turn_count,
            "remaining_unread_batches": list(self.remaining_unread_batches),
            "completeness": self.completeness,
            "next_cursor": self.next_cursor,
            "result_handle": self.result_handle,
        }
        if self.facets is not None:
            d["facets"] = self.facets
        return d

    def render_line(self) -> str:
        parts = [
            f"scope_role={json.dumps(self.scope_role)}",
            f"mode={json.dumps(self.mode)}",
            f"analyzer={json.dumps(self.analyzer)}",
            f"exact_total_matches={self.exact_total_matches}",
            f"returned_count={self.returned_count}",
            f"remaining_page_matches={self.remaining_page_matches}",
            f"remaining_unread_turn_count={self.remaining_unread_turn_count}",
            f"remaining_unread_batches={json.dumps(list(self.remaining_unread_batches))}",
            f"completeness={json.dumps(self.completeness)}",
            f"next_cursor={json.dumps(self.next_cursor)}",
            f"result_handle={json.dumps(self.result_handle)}",
        ]
        if self.facets is not None:
            parts.append(f"facets={json.dumps(self.facets, sort_keys=True)}")
        return f"[SearchReceipt {' '.join(parts)}]"


@dataclass(frozen=True)
class PagedSearchResponse:
    matches: tuple[SearchMatchItem, ...]
    next_cursor: str | None
    result_handle: str
    receipt: SearchReceipt | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "matches": [m.to_dict() for m in self.matches],
            "next_cursor": self.next_cursor,
            "result_handle": self.result_handle,
            "receipt": self.receipt.to_dict() if self.receipt is not None else None,
        }

    def render_for_prompt(self) -> str:
        blocks: list[str] = []
        for m in self.matches:
            roles_tag = ",".join(m.matched_roles)
            blocks.append(
                f"[T{m.turn_idx} | B{m.batch_num} | eff={m.effective_date or 'unknown'} | "
                f"rec={m.recorded_date or 'unknown'} | roles={roles_tag} | kind={m.delivery_kind} | "
                f"score={m.score:.4f}]\n{m.excerpt}"
            )
        if not blocks:
            blocks.append("[No matching turns in authorized scope]")
        if self.receipt is not None:
            blocks.append(self.receipt.render_line())
        return "\n\n".join(blocks)


@dataclass(frozen=True)
class VerbatimTurnDelivery:
    turn_idx: int
    batch_num: int
    delivery_kind: Literal["ReadVerbatim"]
    body: str
    offset: int
    byte_length: int
    turn_bytes: int
    whole: bool
    final_chunk: bool
    sha256: str


@dataclass(frozen=True)
class WithheldTurnRecord:
    turn_idx: int
    reason: Literal["budget_exceeded", "not_found", "withheld_policy"]
    byte_length: int
    from_offset: int = 0


@dataclass(frozen=True)
class VerbatimReadReceipt:
    version: str
    snapshot_digest: str
    delivered_turn_ids: tuple[int, ...]
    whole_turn_ids: tuple[int, ...]
    withheld_turns: tuple[WithheldTurnRecord, ...]
    total_bytes: int
    withheld_bytes: int
    requested_bytes: int
    next_cursor: str | None


@dataclass(frozen=True)
class VerbatimReadResponse:
    delivered_turns: tuple[VerbatimTurnDelivery, ...]
    receipt: VerbatimReadReceipt


@dataclass(frozen=True)
class ExtractedQuantity:
    value: Decimal
    unit: str
    turn_idx: int
    batch_num: int
    event_key: str | None
    span: tuple[int, int]
    raw_text: str

    def to_dict(self) -> dict[str, Any]:
        exact_str = _format_exact_decimal(self.value)
        try:
            num_val: float | int = float(self.value)
            if not math.isfinite(num_val) and self.value == self.value.to_integral_value():
                num_val = int(self.value)
        except OverflowError:
            num_val = int(self.value) if self.value == self.value.to_integral_value() else float("inf")
        return {
            "value": num_val,
            "exact_decimal": exact_str,
            "unit": self.unit,
            "turn_idx": self.turn_idx,
            "batch_num": self.batch_num,
            "event_key": self.event_key,
            "span": list(self.span),
            "raw_text": self.raw_text,
        }


@dataclass(frozen=True)
class ReductionResult:
    status: Literal[
        "exact",
        "ambiguous_or_incompatible_units",
        "ambiguous_alternative_values",
        "ambiguous_missing_dedup_key",
        "ambiguous_dedup_conflict",
        "no_quantities_found",
    ]
    op: ReductionOp
    value: int | float | None
    unit: str | None
    dedup_key: DedupKey
    matched_turn_count: int
    source_turn_ids: tuple[int, ...]
    conflicting_turn_ids: tuple[int, ...] = ()
    observed_units: tuple[str, ...] = ()
    exact_decimal: str | None = None
    distinct_entities: tuple[str, ...] = ()
    extracted_quantities: tuple[ExtractedQuantity, ...] = ()


# --------------------------------------------------------------------------- Diary Prerequisite & Supersession Closure
def _extract_edge_endpoints(edge: Mapping[str, Any]) -> tuple[str, str, str]:
    src = str(edge.get("src") or edge.get("source_nid") or edge.get("from") or "").strip()
    dst = str(edge.get("dst") or edge.get("target_nid") or edge.get("to") or "").strip()
    kind = str(edge.get("kind") or "").strip().lower()
    return src, dst, kind


def _extract_node_tags(node: Mapping[str, Any]) -> tuple[str, ...]:
    raw = node.get("tags")
    if isinstance(raw, str):
        return tuple(t.strip().lower() for t in raw.split(",") if t.strip())
    if isinstance(raw, Iterable) and not isinstance(raw, (bytes, Mapping)):
        return tuple(str(t).strip().lower() for t in raw if str(t).strip())
    return ()


def _parse_anchor_sequence(raw_val: Any) -> tuple[bool, tuple[int, ...]]:
    if raw_val is None or isinstance(raw_val, (str, bytes, Mapping, bool)) or not isinstance(raw_val, Iterable):
        return False, ()
    parsed: list[int] = []
    for item in raw_val:
        if isinstance(item, bool):
            return False, ()
        try:
            ti = int(item)
        except (TypeError, ValueError):
            return False, ()
        if str(item).strip() != str(ti) and not isinstance(item, int):
            return False, ()
        parsed.append(ti)
    return True, tuple(parsed)


def _validate_node_anchors(node: Mapping[str, Any]) -> tuple[str, tuple[int, ...]]:
    """Validate explicit complete lineage and reject conflicting `turns` vs `turn_indices` aliases."""
    has_turns = "turns" in node
    has_turn_indices = "turn_indices" in node
    if not has_turns and not has_turn_indices:
        return "unanchored_lineage", ()
    if has_turns and has_turn_indices:
        ok1, seq1 = _parse_anchor_sequence(node["turns"])
        ok2, seq2 = _parse_anchor_sequence(node["turn_indices"])
        if not ok1 or not ok2 or set(seq1) != set(seq2):
            return "conflicting_anchor_fields", ()
        if not seq1:
            return "unanchored_lineage", ()
        return "ok", tuple(dict.fromkeys(seq1))

    raw_field = node["turns"] if has_turns else node["turn_indices"]
    ok, seq = _parse_anchor_sequence(raw_field)
    if not ok or not seq:
        return "unanchored_lineage", ()
    return "ok", tuple(dict.fromkeys(seq))


def _tarjan_sccs(
    vertices: Sequence[str],
    adj: Mapping[str, Sequence[str]],
) -> tuple[list[list[str]], set[str]]:
    """Compute Tarjan SCCs (returned in topological upstream -> downstream order) and cycle vertices."""
    vertex_set = set(vertices)
    idx_counter = 0
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    sccs_rev: list[list[str]] = []
    cycle_members: set[str] = set()

    def _visit(v: str) -> None:
        nonlocal idx_counter
        indices[v] = idx_counter
        lowlink[v] = idx_counter
        idx_counter += 1
        stack.append(v)
        on_stack.add(v)

        for w in adj.get(v, ()):
            if w not in vertex_set:
                continue
            if w == v:
                cycle_members.add(v)
            if w not in indices:
                _visit(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif w in on_stack:
                lowlink[v] = min(lowlink[v], indices[w])

        if lowlink[v] == indices[v]:
            comp: list[str] = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                comp.append(w)
                if w == v:
                    break
            comp.reverse()
            if len(comp) > 1:
                cycle_members.update(comp)
            sccs_rev.append(comp)

    for v in vertices:
        if v not in indices:
            _visit(v)

    sccs_topo = list(reversed(sccs_rev))
    return sccs_topo, cycle_members


def _compute_eligible_diary_closure(
    diary_nodes: Sequence[Mapping[str, Any]],
    diary_edges: Sequence[Mapping[str, Any]],
    authorized_turn_ids: frozenset[int],
) -> tuple[
    tuple[dict[str, Any], ...],
    dict[str, str],
    dict[str, tuple[str, ...]],
    dict[str, tuple[int, ...]],
]:
    """Solve joint `requires` + `corrects` diary eligibility via stratified Well-Founded fixed point."""
    ordered_nodes: list[dict[str, Any]] = []
    by_nid: dict[str, dict[str, Any]] = {}
    for raw_n in diary_nodes:
        if not isinstance(raw_n, Mapping):
            raise ValueError("invalid_diary_node")
        nid = str(raw_n.get("nid") or "").strip()
        if not nid:
            raise ValueError("empty_diary_nid")
        if nid in by_nid:
            raise ValueError(f"duplicate_diary_nid:{nid}")
        copy_n = dict(raw_n)
        copy_n["nid"] = nid
        ordered_nodes.append(copy_n)
        by_nid[nid] = copy_n

    status: dict[str, str] = {}
    validated_anchors: dict[str, tuple[int, ...]] = {}
    phase1_ok: list[str] = []

    # Phase 1: Strict status allowlist ("", "active", "draft") + explicit complete lineage L(r) <= A_sigma
    for n in ordered_nodes:
        nid = n["nid"]
        if n.get("valid") is False or n.get("falsified") is True:
            status[nid] = "falsified"
            validated_anchors[nid] = ()
            continue

        rejected_status: str | None = None
        for st_key in ("status", "state", "validity"):
            if st_key in n and n[st_key] is not None:
                raw_st = n[st_key]
                if isinstance(raw_st, bool) or not isinstance(raw_st, str):
                    rejected_status = "invalid_status"
                    break
                norm_st = raw_st.strip().lower()
                if norm_st not in _ALLOWED_RAW_DIARY_STATUSES:
                    rejected_status = norm_st
                    break
        if rejected_status is not None:
            status[nid] = rejected_status
            validated_anchors[nid] = ()
            continue

        bad_tags = [tg for tg in _extract_node_tags(n) if tg in _DISALLOWED_DIARY_TAGS]
        if bad_tags:
            status[nid] = "falsified" if "falsified" in bad_tags else bad_tags[0]
            validated_anchors[nid] = ()
            continue

        anchor_state, anchors = _validate_node_anchors(n)
        if anchor_state != "ok":
            status[nid] = anchor_state
            validated_anchors[nid] = ()
            continue
        if any(ti not in authorized_turn_ids for ti in anchors):
            status[nid] = "inaccessible_lineage"
            validated_anchors[nid] = ()
            continue

        validated_anchors[nid] = anchors
        phase1_ok.append(nid)

    # Collect `requires` edges on all nodes in by_nid
    req_targets: dict[str, list[str]] = {n["nid"]: [] for n in ordered_nodes}
    for e in diary_edges:
        if not isinstance(e, Mapping):
            raise ValueError("invalid_diary_edge")
        src, dst, kind = _extract_edge_endpoints(e)
        if kind in ("requires", "depends_on") and src in by_nid:
            if dst not in req_targets[src]:
                req_targets[src].append(dst)

    # Reject nodes with missing prerequisite targets outside by_nid
    eligible_ordered: list[str] = []
    for nid in phase1_ok:
        if any(not dst or dst not in by_nid for dst in req_targets[nid]):
            status[nid] = "missing_prereq_target"
        else:
            eligible_ordered.append(nid)
    eligible_set = set(eligible_ordered)

    # Detect pure `requires` cycles for clean diagnostic classification ("cycle_quarantined" vs "broken_prereq")
    _, req_cycle_nodes = _tarjan_sccs([n["nid"] for n in ordered_nodes], req_targets)

    # Collect candidate `corrects` edges among eligible nodes (including self-corrections, which self-quarantine)
    corr_out: dict[str, list[str]] = {nid: [] for nid in eligible_ordered}
    corr_in: dict[str, list[str]] = {nid: [] for nid in eligible_ordered}
    for e in diary_edges:
        src, dst, kind = _extract_edge_endpoints(e)
        if kind in ("corrects", "supersedes") and src in eligible_set and dst in eligible_set:
            if "contradiction_claim" not in _extract_node_tags(by_nid[src]):
                if dst not in corr_out[src]:
                    corr_out[src].append(dst)
                if src not in corr_in[dst]:
                    corr_in[dst].append(src)

    # Build influence graph (prerequisite -> dependent, corrector -> target) and stratify by condensation DAG SCCs
    influence_out: dict[str, list[str]] = {nid: [] for nid in eligible_ordered}
    for nid in eligible_ordered:
        for req in req_targets[nid]:
            if req in eligible_set and nid not in influence_out[req]:
                influence_out[req].append(nid)
        for dst in corr_out[nid]:
            if dst not in influence_out[nid]:
                influence_out[nid].append(dst)

    sccs_topo, _ = _tarjan_sccs(eligible_ordered, influence_out)
    scc_rank = {nid: rank for rank, comp in enumerate(sccs_topo) for nid in comp}
    for u, outs in influence_out.items():
        for v in outs:
            assert scc_rank[u] <= scc_rank[v]

    # Solve Well-Founded alternating fixed point within each SCC from upstream to downstream
    active_set: set[str] = set()
    undecided_cycle_nodes: set[str] = set()

    for scc in sccs_topo:
        scc_set = set(scc)

        def _grounded_in_scc(assumed_correctors: set[str]) -> set[str]:
            blocked: set[str] = set()
            for nid in scc:
                if any((c in active_set or c in assumed_correctors) for c in corr_in[nid]):
                    blocked.add(nid)
                    continue
                if any((req not in scc_set and req not in active_set) for req in req_targets[nid]):
                    blocked.add(nid)

            grounded: set[str] = set()
            progressed = True
            while progressed:
                progressed = False
                for nid in scc:
                    if nid in grounded or nid in blocked:
                        continue
                    if all((req in active_set or req in grounded) for req in req_targets[nid]):
                        grounded.add(nid)
                        progressed = True
            return grounded

        low: set[str] = set()
        high: set[str] = _grounded_in_scc(low)
        while True:
            next_low = _grounded_in_scc(high)
            next_high = _grounded_in_scc(next_low)
            if next_low == low and next_high == high:
                break
            low, high = next_low, next_high

        active_set.update(low)
        undecided_cycle_nodes.update(high - low)

    for nid in eligible_ordered:
        if nid in active_set:
            status[nid] = "active"
        elif any(c in active_set for c in corr_in[nid]):
            status[nid] = "superseded"
        elif nid in undecided_cycle_nodes or nid in req_cycle_nodes:
            status[nid] = "cycle_quarantined"
        else:
            status[nid] = "broken_prereq"

    replacements: dict[str, tuple[str, ...]] = {}
    for n in ordered_nodes:
        nid = n["nid"]
        if nid in eligible_set and status[nid] == "superseded":
            replacements[nid] = tuple(c for c in corr_in[nid] if c in active_set)
        else:
            replacements[nid] = ()

    active_nodes = tuple(n for n in ordered_nodes if n["nid"] in active_set)

    # Hard post-condition invariants: complete transitive grounding & zero active-corrector conflicts
    for n in active_nodes:
        nid = n["nid"]
        assert status.get(nid) == "active"
        assert validated_anchors.get(nid) and all(ti in authorized_turn_ids for ti in validated_anchors[nid])
        assert all(req in active_set for req in req_targets[nid])
        assert not any(c in active_set for c in corr_in[nid])
    for nid, repls in replacements.items():
        assert all(r in active_set for r in repls)
        if nid in active_set:
            assert repls == ()

    return active_nodes, status, replacements, validated_anchors


# --------------------------------------------------------------------------- Authorized Snapshot (sigma)
class AuthorizedM0Snapshot:
    """Immutable authorized snapshot sigma projecting visible M0 turns (A_sigma) and eligible active D."""

    def __init__(
        self,
        conv_id: str,
        turns: Sequence[Mapping[str, Any]],
        *,
        turn_cutoff: int | None = None,
        store_revision: int = 1,
        policy_id: str = "default",
        regime_epoch: int = 0,
        withheld_turn_ids: Iterable[int] = frozenset(),
        diary_nodes: Sequence[Mapping[str, Any]] = (),
        diary_edges: Sequence[Mapping[str, Any]] = (),
    ) -> None:
        self.conv_id: str = str(conv_id)
        self._raw_turns: tuple[dict[str, Any], ...] = tuple(dict(t) for t in turns)
        self._raw_diary_nodes: tuple[dict[str, Any], ...] = tuple(dict(n) for n in diary_nodes)
        self._raw_diary_edges: tuple[dict[str, Any], ...] = tuple(dict(e) for e in diary_edges)

        normalized_all = [self._normalize_turn(t, idx) for idx, t in enumerate(self._raw_turns)]
        seen_turn_ids: set[int] = set()
        for t in normalized_all:
            if t.turn_idx < 0:
                raise ValueError(f"negative_turn_idx:{t.turn_idx}")
            if t.turn_idx in seen_turn_ids:
                raise ValueError(f"duplicate_turn_idx:{t.turn_idx}")
            seen_turn_ids.add(t.turn_idx)

        if turn_cutoff is None:
            self.turn_cutoff: int | None = None
        else:
            if isinstance(turn_cutoff, bool):
                raise ValueError("invalid_turn_cutoff")
            self.turn_cutoff = int(turn_cutoff)

        self.store_revision: int = int(store_revision)
        self.policy_id: str = str(policy_id)
        self.regime_epoch: int = int(regime_epoch)
        self.withheld_turn_ids: frozenset[int] = frozenset(int(x) for x in withheld_turn_ids)

        # Project ONLY authorized visible turns A_sigma BEFORE indexing, ranking, counting, or diary supersession.
        visible = sorted(
            (
                t
                for t in normalized_all
                if (self.turn_cutoff is None or t.turn_idx <= self.turn_cutoff)
                and t.turn_idx not in self.withheld_turn_ids
            ),
            key=lambda t: t.turn_idx,
        )
        self.authorized_turns: tuple[AuthorizedTurn, ...] = tuple(visible)
        self._turns_by_id: dict[int, AuthorizedTurn] = {t.turn_idx: t for t in self.authorized_turns}
        self.authorized_turn_ids: frozenset[int] = frozenset(self._turns_by_id.keys())

        # Compute prerequisite-propagated eligible D closure BEFORE any hint/projection/index step.
        active_d, d_status, d_repl, d_anchors = _compute_eligible_diary_closure(
            self._raw_diary_nodes,
            self._raw_diary_edges,
            self.authorized_turn_ids,
        )
        self.active_diary_nodes: tuple[dict[str, Any], ...] = active_d
        self.diary_node_status: Mapping[str, str] = d_status
        self.diary_replacements: Mapping[str, tuple[str, ...]] = d_repl

        # Snapshot digest binds ONLY explicit public scope parameters and authorized visible projections (A_sigma, D_sigma)
        # — NEVER max(all_raw_turns) or withheld_turn_ids — so hidden/withheld tail rows leave zero side-channel trace.
        active_d_digests = [
            sha256_hex(
                json.dumps(
                    {
                        "nid": n["nid"],
                        "batch_num": int(n.get("batch_num") or 0),
                        "title": str(n.get("title") or ""),
                        "text": str(n.get("text") or ""),
                        "turns": sorted(d_anchors[n["nid"]]),
                    },
                    sort_keys=True,
                    ensure_ascii=False,
                )
            )
            for n in self.active_diary_nodes
        ]
        digest_payload = {
            "conv_id": self.conv_id,
            "turn_cutoff": self.turn_cutoff,
            "store_revision": self.store_revision,
            "policy_id": self.policy_id,
            "regime_epoch": self.regime_epoch,
            "authorized_turn_digests": [t.digest() for t in self.authorized_turns],
            "active_diary_digests": active_d_digests,
        }
        self.snapshot_digest: str = sha256_hex(json.dumps(digest_payload, sort_keys=True, ensure_ascii=False))
        self._index_cache: dict[tuple[AnalyzerName, RoleScope], _ScopedBM25Index] = {}

    @staticmethod
    def _normalize_turn(raw: Mapping[str, Any], fallback_idx: int) -> AuthorizedTurn:
        raw_ti = raw.get("turn_idx", fallback_idx)
        if isinstance(raw_ti, bool):
            raise ValueError("invalid_turn_idx")
        ti = int(raw_ti)
        bn = int(raw.get("batch_num", raw.get("batch", 0)) or 0)

        # Preserve exact raw source bytes (newlines, indentation, spacing) in AuthorizedTurn.
        u_val = raw.get("user_text")
        u_raw = "" if u_val is None else str(u_val)
        a_val = raw.get("asst_text", raw.get("assistant_text", ""))
        a_raw = "" if a_val is None else str(a_val)

        # Effective dates and recorded dates are strictly independent axes: NEVER infer one from the other.
        eff_candidates: list[str] = []
        for seq_key in ("effective_dates", "event_dates"):
            seq_val = raw.get(seq_key)
            if isinstance(seq_val, Sequence) and not isinstance(seq_val, (str, bytes)):
                for item in seq_val:
                    nd = _normalize_date(item)
                    if nd and nd not in eff_candidates:
                        eff_candidates.append(nd)
        for single_key in ("effective_date", "event_date"):
            sv = raw.get(single_key)
            if sv is not None:
                nd = _normalize_date(sv)
                if nd and nd not in eff_candidates:
                    eff_candidates.append(nd)
        effective_dates = tuple(eff_candidates)
        eff_date = effective_dates[0] if effective_dates else ""

        rec_raw = (
            raw.get("recorded_date")
            or raw.get("recorded_at")
            or raw.get("session_date")
            or raw.get("time_anchor")
            or ""
        )
        rec_date = _normalize_date(rec_raw)

        ev_key_raw = raw.get("event_key")
        event_key = str(ev_key_raw).strip() if ev_key_raw is not None and str(ev_key_raw).strip() else None

        raw_entities = raw.get("entities")
        entities: tuple[str, ...] = ()
        if isinstance(raw_entities, Sequence) and not isinstance(raw_entities, (str, bytes)):
            entities = tuple(str(e).strip() for e in raw_entities if str(e).strip())

        raw_mids = raw.get("msg_ids")
        msg_ids: tuple[int, ...] = ()
        if isinstance(raw_mids, Sequence) and not isinstance(raw_mids, (str, bytes)):
            msg_ids = tuple(int(x) for x in raw_mids)

        return AuthorizedTurn(
            turn_idx=ti,
            batch_num=bn,
            user_text=u_raw,
            asst_text=a_raw,
            effective_date=eff_date,
            recorded_date=rec_date,
            event_key=event_key,
            entities=entities,
            effective_dates=effective_dates,
            msg_ids=msg_ids,
        )

    @classmethod
    def from_beam_conversation(
        cls,
        conv: Mapping[str, Any],
        diary: Mapping[str, Any] | None = None,
        *,
        turn_cutoff: int | None = None,
        store_revision: int = 1,
        policy_id: str = "default",
        regime_epoch: int = 0,
        withheld_turn_ids: Iterable[int] = frozenset(),
    ) -> AuthorizedM0Snapshot:
        """Build an AuthorizedM0Snapshot from a BEAM conversation dict via canonical unified_core.build_m0_store."""
        if not isinstance(conv, Mapping):
            raise TypeError("conv must be a Mapping")
        if "chat" in conv and conv["chat"] is None:
            raise ValueError("invalid_chat_batches")
        raw_chat = conv.get("chat", ())
        if isinstance(raw_chat, (str, bytes, Mapping)) or not isinstance(raw_chat, Sequence):
            raise ValueError("invalid_chat_batches")

        conv_id = str(conv.get("conversation_id") or conv.get("conv_id") or "beam_conv")
        canonical_batches: list[list[dict[str, Any]]] = []
        msg_meta_by_id: dict[int, tuple[bool, Mapping[str, Any]]] = {}
        seen_explicit_ids: set[int] = set()
        synth_next_id = -1

        # Validate every batch and message role BEFORE applying any index-based policy.
        for batch in raw_chat:
            if isinstance(batch, (str, bytes, Mapping)) or not isinstance(batch, Sequence):
                raise ValueError("invalid_chat_batch")
            c_batch: list[dict[str, Any]] = []
            for msg in batch:
                if not isinstance(msg, Mapping):
                    raise ValueError("invalid_chat_message")
                role = msg.get("role")
                if not isinstance(role, str) or role not in ("user", "assistant"):
                    raise ValueError(f"unsupported_message_role:{role!r}")
                content = msg.get("content")
                if not isinstance(content, str):
                    raise ValueError("invalid_message_content")

                has_explicit_id = "id" in msg and msg["id"] is not None
                if has_explicit_id:
                    if isinstance(msg["id"], bool):
                        raise ValueError("invalid_message_id")
                    try:
                        mid = int(msg["id"])
                    except (TypeError, ValueError) as exc:
                        raise ValueError("invalid_message_id") from exc
                    if mid in seen_explicit_ids:
                        raise ValueError(f"duplicate_message_id:{mid}")
                    seen_explicit_ids.add(mid)
                else:
                    mid = synth_next_id
                    synth_next_id -= 1

                msg_meta_by_id[mid] = (has_explicit_id, msg)
                c_batch.append(
                    {
                        "id": mid,
                        "role": role,
                        "content": content,
                        "time_anchor": msg.get("time_anchor"),
                    }
                )
            canonical_batches.append(c_batch)

        uc = _load_unified_core()
        m0_store = uc.build_m0_store({"conversation_id": conv_id, "chat": canonical_batches})

        turns: list[dict[str, Any]] = []
        for expected_ti, ct in enumerate(m0_store["turns"]):
            assert ct["turn_idx"] == expected_ti
            raw_mids = list(ct["msg_ids"])
            src_msgs = [msg_meta_by_id[mid][1] for mid in raw_mids]
            explicit_mids = [mid for mid in raw_mids if msg_meta_by_id[mid][0]]

            # Preserve explicit recorded/time_anchor dates without fabricating dates when absent,
            # and never infer effective_date from recorded/time_anchor timestamps.
            batch_msgs = raw_chat[ct["batch_num"] - 1]
            rec_anchor = next(
                (
                    m.get("recorded_date") or m.get("recorded_at") or m.get("session_date") or m.get("time_anchor")
                    for m in (*src_msgs, *batch_msgs)
                    if m.get("recorded_date") or m.get("recorded_at") or m.get("session_date") or m.get("time_anchor")
                ),
                None,
            )
            eff_dates: list[Any] = []
            for sm in src_msgs:
                for sk in ("effective_dates", "event_dates"):
                    sv = sm.get(sk)
                    if isinstance(sv, Sequence) and not isinstance(sv, (str, bytes)):
                        eff_dates.extend(sv)
                for sk in ("effective_date", "event_date"):
                    if sm.get(sk) is not None:
                        eff_dates.append(sm[sk])

            turns.append(
                {
                    "turn_idx": ct["turn_idx"],
                    "batch_num": ct["batch_num"],
                    "user_text": ct["user_text"],
                    "asst_text": ct["asst_text"],
                    "recorded_date": rec_anchor,
                    "event_dates": eff_dates,
                    "msg_ids": explicit_mids,
                }
            )

        d_nodes = tuple((diary or {}).get("nodes") or ())
        d_edges = tuple((diary or {}).get("edges") or ())
        return cls(
            conv_id=conv_id,
            turns=turns,
            turn_cutoff=turn_cutoff,
            store_revision=store_revision,
            policy_id=policy_id,
            regime_epoch=regime_epoch,
            withheld_turn_ids=withheld_turn_ids,
            diary_nodes=d_nodes,
            diary_edges=d_edges,
        )

    def get_turn(self, turn_idx: int) -> AuthorizedTurn | None:
        return self._turns_by_id.get(int(turn_idx))

    def is_known_raw_turn(self, turn_idx: int) -> bool:
        ti = int(turn_idx)
        return any(int(r.get("turn_idx", i)) == ti for i, r in enumerate(self._raw_turns))

    def is_policy_withheld(self, turn_idx: int) -> bool:
        ti = int(turn_idx)
        return ti in self.withheld_turn_ids or (self.turn_cutoff is not None and ti > self.turn_cutoff)

    def with_revoked_turns(
        self,
        turn_ids: Iterable[int],
        *,
        bump_revision: bool = True,
    ) -> AuthorizedM0Snapshot:
        added = frozenset(int(x) for x in turn_ids)
        next_rev = self.store_revision + (1 if bump_revision else 0)
        return AuthorizedM0Snapshot(
            conv_id=self.conv_id,
            turns=self._raw_turns,
            turn_cutoff=self.turn_cutoff,
            store_revision=next_rev,
            policy_id=self.policy_id,
            regime_epoch=self.regime_epoch,
            withheld_turn_ids=self.withheld_turn_ids | added,
            diary_nodes=self._raw_diary_nodes,
            diary_edges=self._raw_diary_edges,
        )

    def with_advanced_epoch(self, new_epoch: int | None = None) -> AuthorizedM0Snapshot:
        target_epoch = (self.regime_epoch + 1) if new_epoch is None else int(new_epoch)
        if target_epoch <= self.regime_epoch:
            raise ValueError("regime_epoch must advance monotonically")
        return AuthorizedM0Snapshot(
            conv_id=self.conv_id,
            turns=self._raw_turns,
            turn_cutoff=self.turn_cutoff,
            store_revision=self.store_revision + 1,
            policy_id=self.policy_id,
            regime_epoch=target_epoch,
            withheld_turn_ids=self.withheld_turn_ids,
            diary_nodes=self._raw_diary_nodes,
            diary_edges=self._raw_diary_edges,
        )

    def render_active_diary_hints(self) -> str:
        """Render ONLY active prerequisite-validated Diary entries; zero invalid correctors can leak."""
        lines: list[str] = []
        for n in self.active_diary_nodes:
            nid = n["nid"]
            bn = int(n.get("batch_num") or 0)
            title = str(n.get("title") or "").strip()
            text = str(n.get("text") or "").strip()
            lines.append(f"[{nid}|B{bn}] {title}: {text}".rstrip(": "))
        return "\n".join(lines)

    def _get_index(self, analyzer: AnalyzerName, role: RoleScope) -> _ScopedBM25Index:
        key = (analyzer, role)
        idx = self._index_cache.get(key)
        if idx is None:
            idx = _ScopedBM25Index(self.authorized_turns, analyzer=analyzer, role=role)
            self._index_cache[key] = idx
        return idx


# --------------------------------------------------------------------------- Exclusive A_sigma Scoped BM25 Index
class _ScopedBM25Index:
    """In-memory inverted index and BM25 scorer built exclusively over A_sigma for (analyzer, role)."""

    K1 = 1.2
    B = 0.75

    def __init__(
        self,
        turns: Sequence[AuthorizedTurn],
        *,
        analyzer: AnalyzerName,
        role: RoleScope,
    ) -> None:
        self.turns = tuple(turns)
        self.analyzer = analyzer
        self.role = role
        self.n_docs = len(self.turns)

        self.doc_tf: dict[int, dict[str, int]] = {}
        self.doc_len: dict[int, int] = {}
        self.df: dict[str, int] = {}
        self.user_tok_sets: dict[int, frozenset[str]] = {}
        self.asst_tok_sets: dict[int, frozenset[str]] = {}
        self.scoped_text: dict[int, str] = {}
        self.token_offsets: dict[int, dict[str, int]] = {}

        total_len = 0
        for t in self.turns:
            u_triples = analyze_text_with_offsets(t.user_text, analyzer=analyzer, for_query=False)
            a_triples = analyze_text_with_offsets(t.asst_text, analyzer=analyzer, for_query=False)
            self.user_tok_sets[t.turn_idx] = frozenset(tok for tok, _, _ in u_triples)
            self.asst_tok_sets[t.turn_idx] = frozenset(tok for tok, _, _ in a_triples)

            if role == "user":
                s_txt = t.user_text
                triples = u_triples
            elif role == "assistant":
                s_txt = t.asst_text
                triples = a_triples
            elif role == "all":
                # Index raw message tokens directly without injecting synthetic "user:" / "assistant:" labels.
                if t.user_text and t.asst_text:
                    s_txt = f"{t.user_text}\n{t.asst_text}"
                    shift = len(t.user_text) + 1
                    triples = u_triples + [(tok, s + shift, e + shift) for tok, s, e in a_triples]
                elif t.user_text:
                    s_txt = t.user_text
                    triples = u_triples
                elif t.asst_text:
                    s_txt = t.asst_text
                    triples = a_triples
                else:
                    s_txt = ""
                    triples = []
            else:
                raise ValueError(f"unsupported_role:{role}")

            self.scoped_text[t.turn_idx] = s_txt
            tf_map: dict[str, int] = {}
            first_pos: dict[str, int] = {}
            for tok, s_pos, _ in triples:
                tf_map[tok] = tf_map.get(tok, 0) + 1
                if tok not in first_pos:
                    first_pos[tok] = s_pos

            self.doc_tf[t.turn_idx] = tf_map
            self.token_offsets[t.turn_idx] = first_pos
            dl = len(triples)
            self.doc_len[t.turn_idx] = dl
            total_len += dl
            for tok in tf_map:
                self.df[tok] = self.df.get(tok, 0) + 1

        self.avgdl: float = max(1.0, (total_len / self.n_docs) if self.n_docs > 0 else 1.0)

    def bm25_score(self, turn_idx: int, query_tokens: Sequence[str]) -> float:
        if self.n_docs == 0:
            return 0.0
        tf_map = self.doc_tf.get(turn_idx)
        if not tf_map:
            return 0.0
        dl = self.doc_len.get(turn_idx, 0)
        norm = self.K1 * (1.0 - self.B + self.B * (dl / self.avgdl))
        score = 0.0
        for q in query_tokens:
            tf = tf_map.get(q, 0)
            if tf <= 0:
                continue
            df_q = self.df.get(q, 0)
            idf = math.log(1.0 + (self.n_docs - df_q + 0.5) / (df_q + 0.5))
            score += idf * ((tf * (self.K1 + 1.0)) / (tf + norm))
        return round(score, 8)

    def matched_roles_for(self, turn_idx: int, query_tokens: Sequence[str]) -> tuple[str, ...]:
        qset = set(query_tokens)
        u_hit = bool(self.user_tok_sets.get(turn_idx, frozenset()) & qset)
        a_hit = bool(self.asst_tok_sets.get(turn_idx, frozenset()) & qset)
        if self.role == "user":
            return ("user",) if u_hit else ()
        if self.role == "assistant":
            return ("assistant",) if a_hit else ()
        roles: list[str] = []
        if u_hit:
            roles.append("user")
        if a_hit:
            roles.append("assistant")
        return tuple(roles)

    def build_excerpt(
        self,
        turn_idx: int,
        query_tokens: Sequence[str],
        excerpt_chars: int,
    ) -> tuple[str, tuple[int, int]]:
        if excerpt_chars <= 0:
            raise ValueError("excerpt_chars must be positive")
        text = self.scoped_text.get(turn_idx, "")
        if not text:
            return "", (0, 0)
        if len(text) <= excerpt_chars:
            compact = " ".join(text.split())
            return compact, (0, len(text))

        pos_map = self.token_offsets.get(turn_idx, {})
        hit_positions = [pos_map[q] for q in query_tokens if q in pos_map]
        anchor = min(hit_positions) if hit_positions else 0

        # Reserve up to 3 chars on each clipped side for "..." so len(excerpt) <= excerpt_chars strictly holds.
        if excerpt_chars <= 8:
            lo = min(anchor, max(0, len(text) - excerpt_chars))
            hi = min(len(text), lo + excerpt_chars)
            return " ".join(text[lo:hi].split()), (lo, hi)

        # Provisional centered window to determine whether left/right clipping occurs.
        half = excerpt_chars // 2
        prov_lo = max(0, min(len(text) - excerpt_chars, anchor - half))
        need_prefix = prov_lo > 0
        inner_for_prefix = excerpt_chars - (3 if need_prefix else 0)
        need_suffix = (prov_lo + inner_for_prefix) < len(text)
        inner_budget = max(1, excerpt_chars - (3 if need_prefix else 0) - (3 if need_suffix else 0))

        lo = max(0, min(len(text) - inner_budget, anchor - inner_budget // 2))
        hi = min(len(text), lo + inner_budget)
        need_prefix = lo > 0
        need_suffix = hi < len(text)
        # Re-trim by at most 3 chars if shifting introduced a new ellipsis side
        while (len(text[lo:hi]) + (3 if need_prefix else 0) + (3 if need_suffix else 0)) > excerpt_chars and hi > lo + 1:
            hi -= 1
            need_suffix = hi < len(text)

        snippet = " ".join(text[lo:hi].split())
        excerpt = ("..." if need_prefix else "") + snippet + ("..." if need_suffix else "")
        return excerpt, (lo, hi)


# --------------------------------------------------------------------------- Quantity & Entity Extraction Helpers
def canonicalize_unit(unit: str | None) -> str | None:
    if unit is None:
        return None
    raw = str(unit).strip()
    if not raw:
        return ""
    low = raw.lower()
    return _UNIT_ALIASES.get(low, raw)


def _mask_non_quantity_spans(text: str) -> str:
    buf = list(text)
    for pat in _DATE_OR_LABEL_MASK_PATTERNS:
        for m in pat.finditer(text):
            for i in range(m.start(), m.end()):
                buf[i] = " "
    intermediate = "".join(buf)
    for m in _ATTACHED_ALNUM_RE.finditer(intermediate):
        suffix = m.group(2).lower()
        if suffix not in _UNIT_ALIASES:
            for i in range(m.start(), m.end()):
                buf[i] = " "
    return "".join(buf)


def extract_typed_quantities(
    turn: AuthorizedTurn,
    scoped_text: str,
) -> list[ExtractedQuantity]:
    masked = _mask_non_quantity_spans(scoped_text)
    results: list[ExtractedQuantity] = []
    for m in _QUANTITY_SCAN_RE.finditer(masked):
        s_pos, e_pos = m.start(), m.end()
        if m.group("pref_sym") is not None:
            raw_unit = m.group("pref_sym")
            raw_num = m.group("pref_val")
        elif m.group("pref_code") is not None:
            raw_unit = m.group("pref_code")
            raw_num = m.group("pref_cval")
        else:
            raw_num = m.group("num")
            raw_unit = m.group("suf") or ""

        canon_u = canonicalize_unit(raw_unit) or ""
        try:
            dec_val = Decimal(raw_num.replace(",", ""))
        except InvalidOperation:
            continue
        results.append(
            ExtractedQuantity(
                value=dec_val,
                unit=canon_u,
                turn_idx=turn.turn_idx,
                batch_num=turn.batch_num,
                event_key=turn.event_key,
                span=(s_pos, e_pos),
                raw_text=scoped_text[s_pos:e_pos].strip(),
            )
        )
    return results


def _has_alternative_quantity_phrasing(
    scoped_text: str,
    turn_quantities: Sequence[ExtractedQuantity],
) -> bool:
    """Detect disjunctive / alternative / range phrasing between extracted quantities in a turn."""
    if len(turn_quantities) < 2:
        return False
    ordered = sorted(turn_quantities, key=lambda q: q.span[0])
    for q1, q2 in zip(ordered, ordered[1:]):
        between = scoped_text[q1.span[1] : q2.span[0]]
        prefix = scoped_text[max(0, q1.span[0] - 32) : q1.span[0]]
        if len(between) <= 48 and _ALT_BETWEEN_RE.search(between):
            return True
        if _BETWEEN_PREFIX_RE.search(prefix) and _BETWEEN_CONJ_RE.match(between):
            return True
        if _EITHER_PREFIX_RE.search(prefix) and len(between) <= 48:
            return True
    return False


def _extract_turn_entities(
    turn: AuthorizedTurn,
    scoped_text: str,
    entity_candidates: Sequence[str] | None = None,
) -> set[str]:
    if entity_candidates is not None:
        low_txt = scoped_text.casefold()
        return {c.strip().casefold() for c in entity_candidates if c.strip() and c.strip().casefold() in low_txt}
    if turn.entities:
        return {e.strip().casefold() for e in turn.entities if e.strip()}

    found: set[str] = set()
    for m in _PROPER_ENTITY_RE.finditer(scoped_text):
        phrase = m.group(0).strip()
        words = phrase.split()
        while words and words[0] in _STOP_ENTITY_WORDS:
            words.pop(0)
        if words:
            cleaned = " ".join(words)
            if cleaned not in _STOP_ENTITY_WORDS:
                found.add(cleaned.casefold())
    return found


# --------------------------------------------------------------------------- Stored Result Handle Entry
@dataclass(frozen=True)
class _StoredResultHandle:
    handle_id: str
    snapshot_digest: str
    role: RoleScope
    mode: SearchMode
    analyzer: AnalyzerName
    canonical_query: tuple[str, ...]
    matched_turns: tuple[AuthorizedTurn, ...]


# --------------------------------------------------------------------------- Paged M0 Search & Delivery Engine
class PagedM0SearchEngine:
    """Stateful delivery-accounting wrapper over an AuthorizedM0Snapshot (sigma)."""

    def __init__(self, snapshot: AuthorizedM0Snapshot) -> None:
        self._snapshot: AuthorizedM0Snapshot = snapshot
        self._previewed_by_digest: dict[str, set[tuple[int, tuple[int, int]]]] = {}
        self._verbatim_whole_by_digest: dict[str, set[int]] = {}
        self._verbatim_ranges_by_digest: dict[str, dict[int, set[tuple[int, int]]]] = {}
        self._handles: dict[str, _StoredResultHandle] = {}

    @property
    def snapshot(self) -> AuthorizedM0Snapshot:
        return self._snapshot

    @property
    def previewed_spans(self) -> frozenset[tuple[int, tuple[int, int]]]:
        """Set P of (turn_idx, (char_start, char_end)) previewed via ReadExcerpt under current snapshot."""
        return frozenset(self._previewed_by_digest.get(self._snapshot.snapshot_digest, set()))

    @property
    def verbatim_delivered_turns(self) -> frozenset[int]:
        """Set F of whole turn_idx values delivered via ReadVerbatim under current snapshot."""
        return frozenset(self._verbatim_whole_by_digest.get(self._snapshot.snapshot_digest, set()))

    def revoke_turns(self, turn_ids: Iterable[int], *, bump_revision: bool = True) -> AuthorizedM0Snapshot:
        """Revoke turn_ids into W^up_T, rebuilding A_sigma and invalidating prior cursors & handles."""
        self._snapshot = self._snapshot.with_revoked_turns(turn_ids, bump_revision=bump_revision)
        return self._snapshot

    def advance_epoch(self, new_epoch: int | None = None) -> AuthorizedM0Snapshot:
        """Advance regime_epoch, rebuilding snapshot_digest and invalidating prior cursors & handles."""
        self._snapshot = self._snapshot.with_advanced_epoch(new_epoch=new_epoch)
        return self._snapshot

    def render_verbatim_turn(self, turn_idx: int) -> str:
        t = self._snapshot.get_turn(turn_idx)
        if t is None:
            raise KeyError(f"unauthorized_or_missing_turn:{turn_idx}")
        return t.render_verbatim()

    @staticmethod
    def _validate_range_pair(name: str, pair: tuple[Any, Any] | None) -> list[Any] | None:
        if pair is None:
            return None
        if len(pair) != 2:
            raise ValueError(f"invalid_{name}:expected_pair")
        lo, hi = pair
        if lo > hi:
            raise ValueError(f"invalid_{name}:lo_gt_hi")
        return [lo, hi]

    def _mint_search_cursor(self, predicate_spec: Mapping[str, Any], next_offset: int) -> str:
        mac = sha256_hex(json.dumps({**predicate_spec, "offset": next_offset}, sort_keys=True, ensure_ascii=False))
        return f"{SEARCH_CURSOR_PREFIX}:{next_offset}:{mac}"

    def _verify_search_cursor(
        self,
        cursor: str,
        predicate_spec: Mapping[str, Any],
        total_matches: int,
    ) -> int:
        parts = str(cursor).split(":")
        if len(parts) != 3 or parts[0] != SEARCH_CURSOR_PREFIX or not parts[1].isdigit():
            raise ValueError("stale_or_invalid_cursor")
        offset = int(parts[1])
        mac = parts[2]
        expected_mac = sha256_hex(json.dumps({**predicate_spec, "offset": offset}, sort_keys=True, ensure_ascii=False))
        if mac != expected_mac or offset <= 0 or (total_matches > 0 and offset >= total_matches) or total_matches == 0:
            raise ValueError("stale_or_invalid_cursor")
        return offset

    def search_m0_paged(
        self,
        query: str | Sequence[str],
        *,
        role: RoleScope = "user",
        batch_range: tuple[int, int] | None = None,
        effective_date_range: tuple[str, str] | None = None,
        recorded_date_range: tuple[str, str] | None = None,
        mode: SearchMode = "ranked",
        analyzer: AnalyzerName = "unicode_exact",
        order: SortOrder = "relevance",
        page_size: int = 6,
        cursor: str | None = None,
        include_facets: bool = False,
        excerpt_chars: int = 240,
        emit_receipt: bool = True,
    ) -> PagedSearchResponse:
        if role not in ("user", "assistant", "all"):
            raise ValueError(f"unsupported_role:{role}")
        if mode not in ("exact_conjunction", "ranked"):
            raise ValueError(f"unsupported_mode:{mode}")
        if analyzer not in ANALYZER_VERSIONS:
            raise ValueError(f"unsupported_analyzer:{analyzer}")
        if order not in ("relevance", "chronological"):
            raise ValueError(f"unsupported_order:{order}")
        if page_size <= 0:
            raise ValueError("page_size must be >= 1")
        if excerpt_chars <= 0:
            raise ValueError("excerpt_chars must be >= 1")

        b_pair = self._validate_range_pair(
            "batch_range",
            (int(batch_range[0]), int(batch_range[1])) if batch_range is not None else None,
        )
        eff_pair = self._validate_range_pair(
            "effective_date_range",
            (_normalize_date(effective_date_range[0]), _normalize_date(effective_date_range[1]))
            if effective_date_range is not None
            else None,
        )
        rec_pair = self._validate_range_pair(
            "recorded_date_range",
            (_normalize_date(recorded_date_range[0]), _normalize_date(recorded_date_range[1]))
            if recorded_date_range is not None
            else None,
        )

        canonical_q = canonicalize_query(query, analyzer=analyzer)
        analyzer_version = ANALYZER_VERSIONS[analyzer]
        snap = self._snapshot

        predicate_spec: dict[str, Any] = {
            "snapshot_digest": snap.snapshot_digest,
            "role": role,
            "mode": mode,
            "analyzer": analyzer_version,
            "order": order,
            "batch_range": b_pair,
            "effective_date_range": eff_pair,
            "recorded_date_range": rec_pair,
            "canonical_query": list(canonical_q),
        }

        idx = snap._get_index(analyzer, role)
        scored_matches: list[tuple[float, AuthorizedTurn]] = []
        for t in snap.authorized_turns:
            if b_pair is not None and not (b_pair[0] <= t.batch_num <= b_pair[1]):
                continue
            if eff_pair is not None:
                eff_pool = t.effective_dates if t.effective_dates else ((t.effective_date,) if t.effective_date else ())
                if not any(eff_pair[0] <= d <= eff_pair[1] for d in eff_pool):
                    continue
            if rec_pair is not None and (not t.recorded_date or not (rec_pair[0] <= t.recorded_date <= rec_pair[1])):
                continue

            tf_map = idx.doc_tf.get(t.turn_idx, {})
            if mode == "exact_conjunction":
                # Strict predicate: NEVER silently relax to k-of-N pairs or OR.
                if not all(q in tf_map for q in canonical_q):
                    continue
            else:
                if not any(q in tf_map for q in canonical_q):
                    continue

            sc = idx.bm25_score(t.turn_idx, canonical_q)
            scored_matches.append((sc, t))

        if order == "relevance":
            scored_matches.sort(key=lambda pair: (-pair[0], pair[1].turn_idx))
        else:
            scored_matches.sort(key=lambda pair: pair[1].turn_idx)

        total_matches = len(scored_matches)
        offset = 0
        if cursor is not None:
            offset = self._verify_search_cursor(cursor, predicate_spec, total_matches)

        page_slice = scored_matches[offset : offset + page_size]
        next_offset = offset + len(page_slice)
        next_cursor = (
            self._mint_search_cursor(predicate_spec, next_offset)
            if next_offset < total_matches
            else None
        )

        # Register result handle over full unpaged eligible match set M <= A_sigma
        handle_spec = {k: v for k, v in predicate_spec.items() if k != "order"}
        handle_id = f"{RESULT_HANDLE_PREFIX}:{sha256_hex(json.dumps(handle_spec, sort_keys=True, ensure_ascii=False))[:32]}"
        full_turns = tuple(t for _, t in scored_matches)
        self._handles[handle_id] = _StoredResultHandle(
            handle_id=handle_id,
            snapshot_digest=snap.snapshot_digest,
            role=role,
            mode=mode,
            analyzer=analyzer,
            canonical_query=canonical_q,
            matched_turns=full_turns,
        )

        preview_bucket = self._previewed_by_digest.setdefault(snap.snapshot_digest, set())
        page_items: list[SearchMatchItem] = []
        for sc, t in page_slice:
            excerpt, span = idx.build_excerpt(t.turn_idx, canonical_q, excerpt_chars=excerpt_chars)
            preview_bucket.add((t.turn_idx, span))
            page_items.append(
                SearchMatchItem(
                    turn_idx=t.turn_idx,
                    batch_num=t.batch_num,
                    effective_date=t.effective_date,
                    recorded_date=t.recorded_date,
                    score=sc,
                    matched_roles=idx.matched_roles_for(t.turn_idx, canonical_q),
                    delivery_kind="ReadExcerpt",
                    excerpt=excerpt,
                    excerpt_span=span,
                )
            )

        verbatim_f = self._verbatim_whole_by_digest.get(snap.snapshot_digest, set())
        unread_turns = [t for t in full_turns if t.turn_idx not in verbatim_f]
        unread_batches = tuple(sorted({t.batch_num for t in unread_turns}))
        remaining_page_matches = max(0, total_matches - next_offset)
        completeness: Literal["exact", "paginated"] = (
            "exact" if (offset == 0 and next_cursor is None) else "paginated"
        )

        facets_payload: dict[str, Any] | None = None
        if include_facets:
            batch_counts: dict[str, int] = {}
            eff_date_counts: dict[str, int] = {}
            rec_date_counts: dict[str, int] = {}
            for _, t in scored_matches:
                b_key = str(t.batch_num)
                batch_counts[b_key] = batch_counts.get(b_key, 0) + 1
                eff_pool = t.effective_dates if t.effective_dates else ((t.effective_date,) if t.effective_date else ())
                for eff_d in eff_pool:
                    eff_date_counts[eff_d] = eff_date_counts.get(eff_d, 0) + 1
                if t.recorded_date:
                    rec_date_counts[t.recorded_date] = rec_date_counts.get(t.recorded_date, 0) + 1
            facets_payload = {
                "batch_match_counts": batch_counts,
                "effective_date_match_counts": eff_date_counts,
                "recorded_date_match_counts": rec_date_counts,
            }

        receipt: SearchReceipt | None = None
        if emit_receipt:
            receipt = SearchReceipt(
                scope_role=role,
                mode=mode,
                analyzer=analyzer_version,
                exact_total_matches=total_matches,
                returned_count=len(page_items),
                remaining_page_matches=remaining_page_matches,
                remaining_unread_turn_count=len(unread_turns),
                remaining_unread_batches=unread_batches,
                completeness=completeness,
                next_cursor=next_cursor,
                result_handle=handle_id,
                facets=facets_payload,
            )

        return PagedSearchResponse(
            matches=tuple(page_items),
            next_cursor=next_cursor,
            result_handle=handle_id,
            receipt=receipt,
        )

    def _mint_verbatim_cursor(
        self,
        req_turn_ids: tuple[int, ...],
        item_index: int,
        byte_offset: int,
    ) -> str:
        payload = {
            "snapshot_digest": self._snapshot.snapshot_digest,
            "turn_ids": list(req_turn_ids),
            "item_index": item_index,
            "byte_offset": byte_offset,
        }
        mac = sha256_hex(json.dumps(payload, sort_keys=True))
        return f"{VERBATIM_CURSOR_PREFIX}:{item_index}:{byte_offset}:{mac}"

    def _verify_verbatim_cursor(
        self,
        cursor: str,
        req_turn_ids: tuple[int, ...],
    ) -> tuple[int, int]:
        parts = str(cursor).split(":")
        if len(parts) != 4 or parts[0] != VERBATIM_CURSOR_PREFIX or not parts[1].isdigit() or not parts[2].isdigit():
            raise ValueError("stale_or_invalid_cursor")
        item_index = int(parts[1])
        byte_offset = int(parts[2])
        mac = parts[3]
        payload = {
            "snapshot_digest": self._snapshot.snapshot_digest,
            "turn_ids": list(req_turn_ids),
            "item_index": item_index,
            "byte_offset": byte_offset,
        }
        if mac != sha256_hex(json.dumps(payload, sort_keys=True)) or item_index >= len(req_turn_ids):
            raise ValueError("stale_or_invalid_cursor")
        return item_index, byte_offset

    def _record_verbatim_range(self, turn_idx: int, start: int, end: int, turn_bytes: int) -> None:
        digest = self._snapshot.snapshot_digest
        ranges_by_turn = self._verbatim_ranges_by_digest.setdefault(digest, {})
        spans = ranges_by_turn.setdefault(turn_idx, set())
        spans.add((start, end))

        # Coalesce intervals to test whether [0, turn_bytes) has been completely delivered under sigma
        merged: list[list[int]] = []
        for lo, hi in sorted(spans):
            if not merged or lo > merged[-1][1]:
                merged.append([lo, hi])
            else:
                merged[-1][1] = max(merged[-1][1], hi)
        if len(merged) == 1 and merged[0][0] == 0 and merged[0][1] >= turn_bytes:
            self._verbatim_whole_by_digest.setdefault(digest, set()).add(turn_idx)

    def read_turns_verbatim(
        self,
        turn_ids: Sequence[int],
        max_bytes: int = 24_000,
        *,
        cursor: str | None = None,
    ) -> VerbatimReadResponse:
        """Deliver turn-atomic ReadVerbatim pages over A_sigma and update cumulative F."""
        if max_bytes < 4:
            raise ValueError("max_bytes must be >= 4")
        req_ids = tuple(int(x) for x in turn_ids)
        start_idx = 0
        start_byte_offset = 0
        if cursor is not None:
            start_idx, start_byte_offset = self._verify_verbatim_cursor(cursor, req_ids)

        snap = self._snapshot
        delivered: list[VerbatimTurnDelivery] = []
        withheld: list[WithheldTurnRecord] = []
        used_bytes = 0
        withheld_bytes = 0
        requested_bytes = 0
        next_cursor: str | None = None
        budget_exhausted_at: tuple[int, int] | None = None

        for pos in range(start_idx, len(req_ids)):
            ti = req_ids[pos]
            cur_offset = start_byte_offset if pos == start_idx else 0
            turn = snap.get_turn(ti)
            if turn is None:
                # Policy withhold or non-existent turn: never reveal body or byte size (byte_length=0),
                # and never probe unprojected _raw_turns beyond explicit policy rules.
                reason: Literal["withheld_policy", "not_found"] = (
                    "withheld_policy" if snap.is_policy_withheld(ti) else "not_found"
                )
                withheld.append(WithheldTurnRecord(turn_idx=ti, reason=reason, byte_length=0, from_offset=0))
                continue

            full_str = turn.render_verbatim()
            full_bytes = full_str.encode("utf-8")
            turn_total = len(full_bytes)
            rem_bytes = full_bytes[cur_offset:]
            rem_len = len(rem_bytes)
            requested_bytes += rem_len

            if budget_exhausted_at is not None:
                withheld.append(
                    WithheldTurnRecord(
                        turn_idx=ti,
                        reason="budget_exceeded",
                        byte_length=rem_len,
                        from_offset=cur_offset,
                    )
                )
                withheld_bytes += rem_len
                continue

            if used_bytes + rem_len <= max_bytes:
                body_str = rem_bytes.decode("utf-8")
                is_whole = cur_offset == 0 and rem_len == turn_total
                delivered.append(
                    VerbatimTurnDelivery(
                        turn_idx=ti,
                        batch_num=turn.batch_num,
                        delivery_kind="ReadVerbatim",
                        body=body_str,
                        offset=cur_offset,
                        byte_length=rem_len,
                        turn_bytes=turn_total,
                        whole=is_whole,
                        final_chunk=True,
                        sha256=sha256_hex(rem_bytes),
                    )
                )
                used_bytes += rem_len
                self._record_verbatim_range(ti, cur_offset, turn_total, turn_total)
                continue

            if not delivered:
                # First item on an empty page exceeds max_bytes: split UTF-8 cleanly to guarantee progress.
                pieces = _split_utf8_chunks(rem_bytes, max_bytes)
                _, first_piece = pieces[0]
                piece_len = len(first_piece)
                new_offset = cur_offset + piece_len
                is_final = new_offset == turn_total
                delivered.append(
                    VerbatimTurnDelivery(
                        turn_idx=ti,
                        batch_num=turn.batch_num,
                        delivery_kind="ReadVerbatim",
                        body=first_piece.decode("utf-8"),
                        offset=cur_offset,
                        byte_length=piece_len,
                        turn_bytes=turn_total,
                        whole=(cur_offset == 0 and is_final),
                        final_chunk=is_final,
                        sha256=sha256_hex(first_piece),
                    )
                )
                used_bytes += piece_len
                self._record_verbatim_range(ti, cur_offset, new_offset, turn_total)
                if not is_final:
                    tail_len = turn_total - new_offset
                    withheld.append(
                        WithheldTurnRecord(
                            turn_idx=ti,
                            reason="budget_exceeded",
                            byte_length=tail_len,
                            from_offset=new_offset,
                        )
                    )
                    withheld_bytes += tail_len
                    budget_exhausted_at = (pos, new_offset)
                elif pos + 1 < len(req_ids):
                    budget_exhausted_at = (pos + 1, 0)
            else:
                # Turn-atomic stop: do not start a turn that does not fit on a non-empty page.
                withheld.append(
                    WithheldTurnRecord(
                        turn_idx=ti,
                        reason="budget_exceeded",
                        byte_length=rem_len,
                        from_offset=cur_offset,
                    )
                )
                withheld_bytes += rem_len
                budget_exhausted_at = (pos, cur_offset)

        if budget_exhausted_at is not None and any(w.reason == "budget_exceeded" for w in withheld):
            next_cursor = self._mint_verbatim_cursor(req_ids, budget_exhausted_at[0], budget_exhausted_at[1])

        receipt = VerbatimReadReceipt(
            version=READ_RECEIPT_VERSION,
            snapshot_digest=snap.snapshot_digest,
            delivered_turn_ids=tuple(d.turn_idx for d in delivered),
            whole_turn_ids=tuple(d.turn_idx for d in delivered if d.whole),
            withheld_turns=tuple(withheld),
            total_bytes=used_bytes,
            withheld_bytes=withheld_bytes,
            requested_bytes=requested_bytes,
            next_cursor=next_cursor,
        )
        return VerbatimReadResponse(delivered_turns=tuple(delivered), receipt=receipt)

    def reduce_result_handle(
        self,
        result_handle: str,
        *,
        op: ReductionOp,
        unit: str | None = None,
        dedup_key: DedupKey = "turn_idx",
        entity_candidates: Sequence[str] | None = None,
    ) -> ReductionResult:
        """Execute typed exact reduction over a stored result_handle's full unpaged match set M <= A_sigma."""
        if op not in ("count_turns", "count_batches", "count_distinct_entities", "sum_quantity"):
            raise ValueError(f"unsupported_reduction_op:{op}")
        if dedup_key not in ("turn_idx", "batch_num", "event_key", "mention"):
            raise ValueError(f"unsupported_dedup_key:{dedup_key}")

        stored = self._handles.get(str(result_handle))
        if stored is None or stored.snapshot_digest != self._snapshot.snapshot_digest:
            raise ValueError("stale_or_invalid_result_handle")

        turns = stored.matched_turns
        source_ids = tuple(t.turn_idx for t in turns)
        canon_req_unit = canonicalize_unit(unit)

        if op == "count_batches":
            batches = {t.batch_num for t in turns}
            return ReductionResult(
                status="exact",
                op=op,
                value=len(batches),
                unit=None,
                dedup_key="batch_num",
                matched_turn_count=len(turns),
                source_turn_ids=source_ids,
            )

        if op == "count_turns":
            if dedup_key in ("turn_idx", "mention"):
                return ReductionResult(
                    status="exact",
                    op=op,
                    value=len(turns),
                    unit=None,
                    dedup_key=dedup_key,
                    matched_turn_count=len(turns),
                    source_turn_ids=source_ids,
                )
            if dedup_key == "batch_num":
                return ReductionResult(
                    status="exact",
                    op=op,
                    value=len({t.batch_num for t in turns}),
                    unit=None,
                    dedup_key=dedup_key,
                    matched_turn_count=len(turns),
                    source_turn_ids=source_ids,
                )
            missing = tuple(t.turn_idx for t in turns if not t.event_key)
            if missing:
                return ReductionResult(
                    status="ambiguous_missing_dedup_key",
                    op=op,
                    value=None,
                    unit=None,
                    dedup_key=dedup_key,
                    matched_turn_count=len(turns),
                    source_turn_ids=source_ids,
                    conflicting_turn_ids=missing,
                )
            return ReductionResult(
                status="exact",
                op=op,
                value=len({t.event_key for t in turns}),
                unit=None,
                dedup_key=dedup_key,
                matched_turn_count=len(turns),
                source_turn_ids=source_ids,
            )

        idx = self._snapshot._get_index(stored.analyzer, stored.role)

        if op == "count_distinct_entities":
            entities: set[str] = set()
            for t in turns:
                s_txt = idx.scoped_text.get(t.turn_idx, "")
                entities.update(_extract_turn_entities(t, s_txt, entity_candidates=entity_candidates))
            sorted_ents = tuple(sorted(entities))
            return ReductionResult(
                status="exact",
                op=op,
                value=len(sorted_ents),
                unit=None,
                dedup_key=dedup_key,
                matched_turn_count=len(turns),
                source_turn_ids=source_ids,
                distinct_entities=sorted_ents,
            )

        # op == "sum_quantity"
        # Refuse blank/empty requested unit upfront.
        if canon_req_unit == "":
            return ReductionResult(
                status="ambiguous_or_incompatible_units",
                op=op,
                value=None,
                unit="",
                dedup_key=dedup_key,
                matched_turn_count=len(turns),
                source_turn_ids=source_ids,
                conflicting_turn_ids=source_ids,
            )

        if not turns:
            return ReductionResult(
                status="exact",
                op=op,
                value=0.0,
                unit=canon_req_unit,
                dedup_key=dedup_key,
                matched_turn_count=0,
                source_turn_ids=(),
                exact_decimal="0",
            )

        all_quantities: list[ExtractedQuantity] = []
        quants_by_turn: dict[int, list[ExtractedQuantity]] = {}
        alt_turn_ids: list[int] = []
        for t in turns:
            s_txt = idx.scoped_text.get(t.turn_idx, "")
            t_quants = extract_typed_quantities(t, s_txt)
            if t_quants:
                quants_by_turn[t.turn_idx] = t_quants
                all_quantities.extend(t_quants)
                if _has_alternative_quantity_phrasing(s_txt, t_quants):
                    alt_turn_ids.append(t.turn_idx)

        if not all_quantities:
            return ReductionResult(
                status="no_quantities_found",
                op=op,
                value=None,
                unit=canon_req_unit,
                dedup_key=dedup_key,
                matched_turn_count=len(turns),
                source_turn_ids=source_ids,
            )

        observed_units = tuple(sorted({q.unit for q in all_quantities}))

        # Disjunctive / alternative / range phrasing ("$100 or $100", "$100/$120", "between $100 and $150")
        if alt_turn_ids:
            return ReductionResult(
                status="ambiguous_alternative_values",
                op=op,
                value=None,
                unit=canon_req_unit,
                dedup_key=dedup_key,
                matched_turn_count=len(turns),
                source_turn_ids=source_ids,
                conflicting_turn_ids=tuple(sorted(set(alt_turn_ids))),
                observed_units=observed_units,
                extracted_quantities=tuple(all_quantities),
            )

        # Refuse untyped/blank-unit numbers ("fee 12") even when unit=None, and refuse incompatible units.
        if "" in observed_units:
            conflict_ids = (
                tuple(sorted({q.turn_idx for q in all_quantities if not q.unit}))
                if len(observed_units) == 1
                else tuple(sorted({q.turn_idx for q in all_quantities}))
            )
            return ReductionResult(
                status="ambiguous_or_incompatible_units",
                op=op,
                value=None,
                unit=canon_req_unit,
                dedup_key=dedup_key,
                matched_turn_count=len(turns),
                source_turn_ids=source_ids,
                conflicting_turn_ids=conflict_ids,
                observed_units=observed_units,
                extracted_quantities=tuple(all_quantities),
            )

        if len(observed_units) > 1:
            conflict_ids = tuple(sorted({q.turn_idx for q in all_quantities}))
            return ReductionResult(
                status="ambiguous_or_incompatible_units",
                op=op,
                value=None,
                unit=canon_req_unit,
                dedup_key=dedup_key,
                matched_turn_count=len(turns),
                source_turn_ids=source_ids,
                conflicting_turn_ids=conflict_ids,
                observed_units=observed_units,
                extracted_quantities=tuple(all_quantities),
            )

        single_unit = observed_units[0]
        if canon_req_unit is not None and single_unit != canon_req_unit:
            conflict_ids = tuple(sorted({q.turn_idx for q in all_quantities}))
            return ReductionResult(
                status="ambiguous_or_incompatible_units",
                op=op,
                value=None,
                unit=canon_req_unit,
                dedup_key=dedup_key,
                matched_turn_count=len(turns),
                source_turn_ids=source_ids,
                conflicting_turn_ids=conflict_ids,
                observed_units=observed_units,
                extracted_quantities=tuple(all_quantities),
            )

        # Apply strict observation-key & multiplicity contract
        selected_quantities: list[ExtractedQuantity] = []
        if dedup_key == "mention":
            selected_quantities = list(all_quantities)
        else:
            multi_turn_ids = tuple(sorted(ti for ti, qs in quants_by_turn.items() if len(qs) > 1))
            if multi_turn_ids:
                return ReductionResult(
                    status="ambiguous_dedup_conflict",
                    op=op,
                    value=None,
                    unit=single_unit,
                    dedup_key=dedup_key,
                    matched_turn_count=len(turns),
                    source_turn_ids=source_ids,
                    conflicting_turn_ids=multi_turn_ids,
                    observed_units=observed_units,
                    extracted_quantities=tuple(all_quantities),
                )

            if dedup_key == "turn_idx":
                selected_quantities = list(all_quantities)
            elif dedup_key == "batch_num":
                by_batch: dict[int, list[ExtractedQuantity]] = {}
                for q in all_quantities:
                    by_batch.setdefault(q.batch_num, []).append(q)
                for b_quants in by_batch.values():
                    distinct_vals = {q.value for q in b_quants}
                    if len(distinct_vals) > 1:
                        conflict_ids = tuple(sorted({q.turn_idx for q in b_quants}))
                        return ReductionResult(
                            status="ambiguous_dedup_conflict",
                            op=op,
                            value=None,
                            unit=single_unit,
                            dedup_key=dedup_key,
                            matched_turn_count=len(turns),
                            source_turn_ids=source_ids,
                            conflicting_turn_ids=conflict_ids,
                            observed_units=observed_units,
                            extracted_quantities=tuple(all_quantities),
                        )
                    selected_quantities.append(b_quants[0])
            else:  # dedup_key == "event_key"
                missing_ek = tuple(sorted({q.turn_idx for q in all_quantities if not q.event_key}))
                if missing_ek:
                    return ReductionResult(
                        status="ambiguous_missing_dedup_key",
                        op=op,
                        value=None,
                        unit=single_unit,
                        dedup_key=dedup_key,
                        matched_turn_count=len(turns),
                        source_turn_ids=source_ids,
                        conflicting_turn_ids=missing_ek,
                        observed_units=observed_units,
                        extracted_quantities=tuple(all_quantities),
                    )
                by_event: dict[str, list[ExtractedQuantity]] = {}
                for q in all_quantities:
                    assert q.event_key is not None
                    by_event.setdefault(q.event_key, []).append(q)
                for ev_quants in by_event.values():
                    distinct_vals = {q.value for q in ev_quants}
                    if len(distinct_vals) > 1:
                        conflict_ids = tuple(sorted({q.turn_idx for q in ev_quants}))
                        return ReductionResult(
                            status="ambiguous_dedup_conflict",
                            op=op,
                            value=None,
                            unit=single_unit,
                            dedup_key=dedup_key,
                            matched_turn_count=len(turns),
                            source_turn_ids=source_ids,
                            conflicting_turn_ids=conflict_ids,
                            observed_units=observed_units,
                            extracted_quantities=tuple(all_quantities),
                        )
                    selected_quantities.append(ev_quants[0])

        # Arbitrary-precision exact Decimal addition with trapped Inexact / Rounded / Overflow.
        total_input_digits = max(
            (len(q.value.as_tuple().digits) + abs(int(q.value.as_tuple().exponent)) for q in selected_quantities),
            default=1,
        )
        ctx = decimal.Context(
            prec=max(100, total_input_digits + len(selected_quantities) + 32),
            traps=[
                decimal.Inexact,
                decimal.Rounded,
                decimal.Overflow,
                decimal.InvalidOperation,
                decimal.DivisionByZero,
            ],
        )
        with decimal.localcontext(ctx):
            total_dec = Decimal("0")
            for q in selected_quantities:
                total_dec = ctx.add(total_dec, q.value)

        exact_str = _format_exact_decimal(total_dec)
        try:
            num_out: float | int = float(total_dec)
            if not math.isfinite(num_out) and total_dec == total_dec.to_integral_value():
                num_out = int(total_dec)
        except OverflowError:
            num_out = int(total_dec) if total_dec == total_dec.to_integral_value() else float("inf")

        return ReductionResult(
            status="exact",
            op=op,
            value=num_out,
            unit=single_unit,
            dedup_key=dedup_key,
            matched_turn_count=len(turns),
            source_turn_ids=source_ids,
            observed_units=observed_units,
            exact_decimal=exact_str,
            extracted_quantities=tuple(all_quantities),
        )


# --------------------------------------------------------------------------- Functional Convenience Wrappers
def search_m0_paged(
    target: PagedM0SearchEngine | AuthorizedM0Snapshot,
    query: str | Sequence[str],
    *,
    role: RoleScope = "user",
    batch_range: tuple[int, int] | None = None,
    effective_date_range: tuple[str, str] | None = None,
    recorded_date_range: tuple[str, str] | None = None,
    mode: SearchMode = "ranked",
    analyzer: AnalyzerName = "unicode_exact",
    order: SortOrder = "relevance",
    page_size: int = 6,
    cursor: str | None = None,
    include_facets: bool = False,
    excerpt_chars: int = 240,
    emit_receipt: bool = True,
) -> PagedSearchResponse:
    engine = target if isinstance(target, PagedM0SearchEngine) else PagedM0SearchEngine(target)
    return engine.search_m0_paged(
        query,
        role=role,
        batch_range=batch_range,
        effective_date_range=effective_date_range,
        recorded_date_range=recorded_date_range,
        mode=mode,
        analyzer=analyzer,
        order=order,
        page_size=page_size,
        cursor=cursor,
        include_facets=include_facets,
        excerpt_chars=excerpt_chars,
        emit_receipt=emit_receipt,
    )


def read_turns_verbatim(
    engine: PagedM0SearchEngine,
    turn_ids: Sequence[int],
    max_bytes: int = 24_000,
    *,
    cursor: str | None = None,
) -> VerbatimReadResponse:
    return engine.read_turns_verbatim(turn_ids, max_bytes=max_bytes, cursor=cursor)


def reduce_result_handle(
    engine: PagedM0SearchEngine,
    result_handle: str,
    *,
    op: ReductionOp,
    unit: str | None = None,
    dedup_key: DedupKey = "turn_idx",
    entity_candidates: Sequence[str] | None = None,
) -> ReductionResult:
    return engine.reduce_result_handle(
        result_handle,
        op=op,
        unit=unit,
        dedup_key=dedup_key,
        entity_candidates=entity_candidates,
    )
