"""Deterministic slot index: typed edges from per-record claims, with no embeddings and no pairwise model call.

A claim is a grounded partial tool call extracted from ONE record (see extract.py):
  plan          the record prescribes or plans this call with these argument values
  retract       the record explicitly says this argument value must no longer be used
  precondition  before running `before_tool` on subject `on`, run `tool(args)`
  event         a call that already happened; never supersedes and never requires
A slot is (tool, identity argument values, one non-identity argument). Identity arguments come from the
tool schema (`ident`), so the vocabulary is closed.

Rules (code, not model):
  corrects  within a slot, in date order, a different planned value supersedes the current one: the new
            record corrects every record holding the current value. Restating the current value joins the
            holders. Two values on one day, or two values for one slot in one record, are left unordered.
            An explicit retraction marks the holders of the retracted value, and a retracted value cannot be
            revived by a later plan (stale echo).
  requires  a record that plans or requires a call of tool T on subject S requires every record that states
            a precondition for T on S.
"""
from collections import Counter, defaultdict

TYPES = ('plan', 'retract', 'precondition', 'event')
KIND_ORDER = {'requires': 0, 'corrects': 1}


def _val(v):
    if isinstance(v, bool):
        return 'true' if v else 'false'
    if isinstance(v, (int, float, str)):
        return str(v).strip()
    return None


def validate_claims(text, raw, tools, ident=()):
    """Keep only well-typed claims whose tool/argument names exist in the schema (`on` may also name the domain's
    identity args) and whose quote and every argument value occur verbatim in the record. Returns (claims, dropped)."""
    ok, bad = [], Counter()
    for c in raw if isinstance(raw, list) else []:
        if not isinstance(c, dict) or c.get('type') not in TYPES:
            bad['malformed'] += 1
            continue
        tool, args, quote = c.get('tool'), c.get('args') or {}, c.get('quote')
        if tool not in tools or (c['type'] == 'precondition' and c.get('before_tool') not in tools):
            bad['unknown_tool'] += 1
            continue
        if not isinstance(args, dict):
            bad['malformed'] += 1
            continue
        on = (c.get('on') or {}) if c['type'] == 'precondition' else {}
        if not isinstance(on, dict):
            bad['malformed'] += 1
            continue
        if any(k not in tools[tool]['args'] for k in args) or any(k not in tools[c['before_tool']]['args'] and k not in ident for k in on):
            bad['unknown_arg'] += 1
            continue
        if not isinstance(quote, str) or len(quote.strip()) < 8 or quote not in text:
            bad['quote_not_verbatim'] += 1
            continue
        a = {k: _val(v) for k, v in args.items()}
        o = {k: _val(v) for k, v in on.items()}
        if any(not v or v not in text for v in list(a.values()) + list(o.values())):
            bad['value_not_in_record'] += 1
            continue
        out = {'type': c['type'], 'tool': tool, 'args': a, 'quote': quote}
        if c['type'] == 'precondition':
            out.update(before_tool=c['before_tool'], on=o)
        ok.append(out)
    return ok, bad


def _subject(tool, args, tools, ident):
    keys = [k for k in ident if k in tools[tool]['args']]
    if not keys or any(k not in args for k in keys):
        return None
    return tuple((k, args[k]) for k in keys)


def slot_edges(recs, claims, tools, ident):
    """recs: [{nid, day, text}]; claims: {nid: [validated claims]}. Returns raw edges for the v13 validator."""
    day = {r['nid']: r['day'] for r in recs}
    entries = defaultdict(list)                       # slot -> [(day, nid, type, value, quote)]
    calls, pres = [], defaultdict(list)               # requires
    for nid in sorted(claims):
        per_slot = defaultdict(list)
        for c in claims[nid]:
            if c['type'] == 'event':
                continue
            if c['type'] == 'precondition':
                on = _subject(c['before_tool'], c['on'], tools, ident)
                sub = _subject(c['tool'], c['args'], tools, ident)
                if on:
                    pres[(c['before_tool'], on)].append((nid, c['quote']))
                if sub:
                    calls.append((nid, c['tool'], sub, c['quote']))
                continue
            sub = _subject(c['tool'], c['args'], tools, ident)
            if not sub:
                continue
            if c['type'] == 'plan':
                calls.append((nid, c['tool'], sub, c['quote']))
            for k, v in c['args'].items():
                if k not in dict(sub):
                    per_slot[(c['tool'], sub, k)].append((c['type'], v, c['quote']))
        for slot, xs in per_slot.items():
            plans = {v for t, v, _ in xs if t == 'plan'}
            if len(plans) > 1 or plans & {v for t, v, _ in xs if t == 'retract'}:
                continue                              # one record, conflicting values for one slot
            seen = set()
            for t, v, q in xs:
                if (t, v) not in seen:
                    seen.add((t, v))
                    entries[slot].append((day[nid], nid, t, v, q))

    out = {}

    def add(s, kind, t, sq, tq):
        if s != t and (s, kind, t) not in out:
            out[(s, kind, t)] = {'source': s, 'kind': kind, 'target': t, 'evidence_quote': sq, 'target_quote': tq}

    for slot in sorted(entries, key=repr):
        current, holders, retracted = None, [], set()
        by_day = defaultdict(list)
        for e in entries[slot]:
            by_day[e[0]].append(e)
        for d in sorted(by_day):
            group = by_day[d]
            for _, nid, t, v, q in group:
                if t == 'retract':
                    retracted.add(v)
                    if v == current:
                        for h, hq in holders:
                            add(nid, 'corrects', h, q, hq)
                        current, holders = None, []
            plans = [(nid, v, q) for _, nid, t, v, q in group if t == 'plan' and v not in retracted]
            vals = {v for _, v, _ in plans}
            if len(vals) > 1:
                current, holders = None, []           # same-day conflict: no order, no edge
            elif vals:
                v = vals.pop()
                if v != current:
                    for nid, _, q in plans:
                        for h, hq in holders:
                            add(nid, 'corrects', h, q, hq)
                    current, holders = v, []
                holders += [(nid, q) for nid, _, q in plans]

    for nid, tool, sub, q in calls:
        for b, bq in pres.get((tool, sub), ()):
            add(nid, 'requires', b, q, bq)
    return sorted(out.values(), key=lambda e: (KIND_ORDER[e['kind']], day[e['source']], e['source'], e['target']))
