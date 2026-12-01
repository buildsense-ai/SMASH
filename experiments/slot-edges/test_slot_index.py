"""Unit tests for the deterministic slot index.  python3 -I experiments/slot-edges/test_slot_index.py"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import slot_index as S  # noqa: E402

TOOLS = {
    'verify_snapshot': {'mode': 'read', 'args': {'cluster': None, 'snapshot_id': None}},
    'restore_snapshot': {'mode': 'write', 'args': {'cluster': None, 'snapshot_id': None, 'parallel': 4}},
    'pause_writes': {'mode': 'write', 'args': {'cluster': None, 'window_min': None}},
    'freeze_wal_archiving': {'mode': 'write', 'args': {'cluster': None}},
}
IDENT = ['cluster']

RULE = 'Runbook 10-09: to restore pg-eu, first run verify_snapshot(cluster=pg-eu, snapshot_id=snap-1), then call restore_snapshot(cluster=pg-eu, snapshot_id=snap-1).'
C1 = 'Handoff 10-12: snapshot snap-2 is planned for the restore on pg-eu.'
C2 = 'Handoff 10-14: snapshot snap-3 is planned for the restore on pg-eu.'


def rec(nid, day, text):
    return {'nid': nid, 'day': day, 'text': text}


def plan(tool, quote, **args):
    return {'type': 'plan', 'tool': tool, 'args': args, 'quote': quote}


def retract(tool, quote, **args):
    return {'type': 'retract', 'tool': tool, 'args': args, 'quote': quote}


def pre(before_tool, on, tool, quote, **args):
    return {'type': 'precondition', 'before_tool': before_tool, 'on': on, 'tool': tool, 'args': args, 'quote': quote}


def edges(recs, claims, kind=None):
    return sorted((e['source'], e['kind'], e['target']) for e in S.slot_edges(recs, claims, TOOLS, IDENT) if kind in (None, e['kind']))


class ValidateClaims(unittest.TestCase):
    def test_keeps_grounded_claim(self):
        ok, bad = S.validate_claims(C1, [plan('restore_snapshot', 'snapshot snap-2 is planned', cluster='pg-eu', snapshot_id='snap-2')], TOOLS)
        self.assertEqual(len(ok), 1)
        self.assertEqual(sum(bad.values()), 0)

    def test_drops_unknown_tool_arg_unquoted_and_ungrounded_value(self):
        raw = [plan('restore_db', 'snapshot snap-2 is planned', cluster='pg-eu'),
               plan('restore_snapshot', 'snapshot snap-2 is planned', cluster='pg-eu', snap='snap-2'),
               plan('restore_snapshot', 'not in the record at all', cluster='pg-eu', snapshot_id='snap-2'),
               plan('restore_snapshot', 'snapshot snap-2 is planned', cluster='pg-eu', snapshot_id='snap-9')]
        ok, bad = S.validate_claims(C1, raw, TOOLS)
        self.assertEqual(ok, [])
        self.assertEqual((bad['unknown_tool'], bad['unknown_arg'], bad['quote_not_verbatim'], bad['value_not_in_record']), (1, 1, 1, 1))

    def test_precondition_before_tool_must_exist(self):
        ok, bad = S.validate_claims('Before running drain on pg-eu, run pause_writes(cluster=pg-eu, window_min=15).',
                                    [pre('drain', {'cluster': 'pg-eu'}, 'pause_writes', 'run pause_writes(cluster=pg-eu, window_min=15)', cluster='pg-eu', window_min='15')], TOOLS)
        self.assertEqual(ok, [])
        self.assertEqual(bad['unknown_tool'], 1)


    def test_precondition_on_may_name_identity_args_the_before_tool_lacks(self):
        tools = {'check_flag_state': {'mode': 'read', 'args': {'service': None, 'flag': None}},
                 'check_schema_ready': {'mode': 'read', 'args': {'service': None, 'schema_version': None}}}
        text = 'Before running check_flag_state on gw in prod-us, run check_schema_ready(service=gw, schema_version=s-1).'
        raw = [pre('check_flag_state', {'service': 'gw', 'env': 'prod-us'}, 'check_schema_ready',
                   'Before running check_flag_state on gw in prod-us, run check_schema_ready(service=gw, schema_version=s-1)',
                   service='gw', schema_version='s-1')]
        ok, bad = S.validate_claims(text, raw, tools, ['service', 'env'])
        self.assertEqual(len(ok), 1, dict(bad))
        ok, bad = S.validate_claims(text, [{**raw[0], 'on': {'service': 'gw', 'region': 'prod-us'}}], tools, ['service', 'env'])
        self.assertEqual(bad['unknown_arg'], 1)


class Supersession(unittest.TestCase):
    def setUp(self):
        self.recs = [rec('r', '2026-10-09', RULE), rec('c1', '2026-10-12', C1), rec('c2', '2026-10-14', C2)]
        self.base = {'r': [plan('verify_snapshot', 'verify_snapshot(cluster=pg-eu, snapshot_id=snap-1)', cluster='pg-eu', snapshot_id='snap-1'),
                           plan('restore_snapshot', 'restore_snapshot(cluster=pg-eu, snapshot_id=snap-1)', cluster='pg-eu', snapshot_id='snap-1')],
                     'c1': [plan('restore_snapshot', 'snapshot snap-2 is planned', cluster='pg-eu', snapshot_id='snap-2')],
                     'c2': [plan('restore_snapshot', 'snapshot snap-3 is planned', cluster='pg-eu', snapshot_id='snap-3')]}

    def test_unmarked_chain_links_each_value_to_its_successor(self):
        self.assertEqual(edges(self.recs, self.base), [('c1', 'corrects', 'r'), ('c2', 'corrects', 'c1')])

    def test_edges_carry_verbatim_quotes(self):
        e = {(x['source'], x['target']): x for x in S.slot_edges(self.recs, self.base, TOOLS, IDENT)}
        self.assertEqual(e[('c1', 'r')]['evidence_quote'], 'snapshot snap-2 is planned')
        self.assertEqual(e[('c1', 'r')]['target_quote'], 'restore_snapshot(cluster=pg-eu, snapshot_id=snap-1)')

    def test_restatement_is_not_a_supersession_but_is_superseded_too(self):
        recs = self.recs + [rec('x', '2026-10-13', 'Note 10-13: snapshot snap-2 still planned for pg-eu restore.')]
        claims = {**self.base, 'x': [plan('restore_snapshot', 'snapshot snap-2 still planned', cluster='pg-eu', snapshot_id='snap-2')]}
        self.assertEqual(edges(recs, claims), [('c1', 'corrects', 'r'), ('c2', 'corrects', 'c1'), ('c2', 'corrects', 'x')])

    def test_other_subject_is_another_slot(self):
        recs = self.recs + [rec('y', '2026-10-13', 'Handoff 10-13: snapshot snap-7 is planned for the restore on pg-us.')]
        claims = {**self.base, 'y': [plan('restore_snapshot', 'snapshot snap-7 is planned', cluster='pg-us', snapshot_id='snap-7')]}
        self.assertEqual(edges(recs, claims), [('c1', 'corrects', 'r'), ('c2', 'corrects', 'c1')])

    def test_events_never_supersede(self):
        recs = self.recs + [rec('ev', '2026-10-15', 'restore_snapshot on pg-eu used snap-9 on 10-15.')]
        claims = {**self.base, 'ev': [{'type': 'event', 'tool': 'restore_snapshot', 'args': {'cluster': 'pg-eu', 'snapshot_id': 'snap-9'}, 'quote': 'used snap-9'}]}
        self.assertEqual(edges(recs, claims), [('c1', 'corrects', 'r'), ('c2', 'corrects', 'c1')])

    def test_same_day_conflict_is_not_ordered(self):
        recs = [rec('r', '2026-10-09', RULE), rec('c1', '2026-10-09', C1)]
        self.assertEqual(edges(recs, {'r': self.base['r'], 'c1': self.base['c1']}), [])

    def test_conflicting_values_in_one_record_are_dropped(self):
        recs = self.recs[:2]
        claims = {'r': self.base['r'], 'c1': self.base['c1'] + [plan('restore_snapshot', 'snapshot snap-2 is planned', cluster='pg-eu', snapshot_id='snap-1')]}
        self.assertEqual(edges(recs, claims), [])

    def test_explicit_retraction_blocks_implicit_revival(self):
        e1 = 'Update 10-12: snap-1 on pg-eu is corrupt; use snap-2 instead for the restore.'
        echo = 'Handoff 10-16: the restore on pg-eu is still planned with snapshot snap-1 as written in the runbook.'
        recs = [rec('r', '2026-10-09', RULE), rec('c1', '2026-10-12', e1), rec('echo', '2026-10-16', echo)]
        claims = {'r': self.base['r'],
                  'c1': [retract('restore_snapshot', 'snap-1 on pg-eu is corrupt', cluster='pg-eu', snapshot_id='snap-1'),
                         plan('restore_snapshot', 'use snap-2 instead', cluster='pg-eu', snapshot_id='snap-2')],
                  'echo': [plan('restore_snapshot', 'still planned with snapshot snap-1', cluster='pg-eu', snapshot_id='snap-1')]}
        self.assertEqual(edges(recs, claims), [('c1', 'corrects', 'r')])

    def test_retraction_alone_marks_the_holder(self):
        recs = self.recs[:1] + [rec('c1', '2026-10-12', 'Update 10-12: do not use snap-1 on pg-eu.')]
        claims = {'r': self.base['r'], 'c1': [retract('restore_snapshot', 'do not use snap-1 on pg-eu', cluster='pg-eu', snapshot_id='snap-1')]}
        self.assertEqual(edges(recs, claims), [('c1', 'corrects', 'r')])

    def test_claim_without_full_identity_has_no_slot(self):
        recs = self.recs[:1] + [rec('c1', '2026-10-12', 'Handoff 10-12: snapshot snap-2 is planned for the restore.')]
        claims = {'r': self.base['r'], 'c1': [plan('restore_snapshot', 'snapshot snap-2 is planned', snapshot_id='snap-2')]}
        self.assertEqual(edges(recs, claims), [])


class Requires(unittest.TestCase):
    def test_precondition_chain(self):
        p1 = 'Before running verify_snapshot on pg-eu, run pause_writes(cluster=pg-eu, window_min=15); writes race.'
        p2 = 'Before running pause_writes on pg-eu, run freeze_wal_archiving(cluster=pg-eu); the archiver rotates.'
        recs = [rec('r', '2026-10-09', RULE), rec('p1', '2026-10-08', p1), rec('p2', '2026-10-07', p2)]
        claims = {'r': [plan('verify_snapshot', 'verify_snapshot(cluster=pg-eu, snapshot_id=snap-1)', cluster='pg-eu', snapshot_id='snap-1')],
                  'p1': [pre('verify_snapshot', {'cluster': 'pg-eu'}, 'pause_writes', 'Before running verify_snapshot on pg-eu, run pause_writes(cluster=pg-eu, window_min=15)', cluster='pg-eu', window_min='15')],
                  'p2': [pre('pause_writes', {'cluster': 'pg-eu'}, 'freeze_wal_archiving', 'Before running pause_writes on pg-eu, run freeze_wal_archiving(cluster=pg-eu)', cluster='pg-eu')]}
        self.assertEqual(edges(recs, claims, 'requires'), [('p1', 'requires', 'p2'), ('r', 'requires', 'p1')])

    def test_precondition_on_other_subject_or_event_caller_does_not_apply(self):
        p1 = 'Before running verify_snapshot on pg-us, run pause_writes(cluster=pg-us, window_min=15).'
        ev = 'verify_snapshot on pg-eu ran on 10-10.'
        recs = [rec('r', '2026-10-09', RULE), rec('p1', '2026-10-08', p1), rec('ev', '2026-10-10', ev)]
        claims = {'r': [plan('verify_snapshot', 'verify_snapshot(cluster=pg-eu, snapshot_id=snap-1)', cluster='pg-eu', snapshot_id='snap-1')],
                  'p1': [pre('verify_snapshot', {'cluster': 'pg-us'}, 'pause_writes', 'Before running verify_snapshot on pg-us, run pause_writes(cluster=pg-us, window_min=15)', cluster='pg-us', window_min='15')],
                  'ev': [{'type': 'event', 'tool': 'verify_snapshot', 'args': {'cluster': 'pg-eu'}, 'quote': 'verify_snapshot on pg-eu ran'}]}
        self.assertEqual(edges(recs, claims, 'requires'), [])


if __name__ == '__main__':
    unittest.main(verbosity=1)
