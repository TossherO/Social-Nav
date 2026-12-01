"""Offline evidence links and scope for navigation log review."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.navigation_debug import runtime_logs


class NavigationDebugRuntimeTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.session = Path(workspace.name)
        self.run = self.session / 'run'
        self.run.mkdir()
        self.write_json('run.json', dict(clock_domain='runtime_live', source='live',
                                        interactive=dict(execution_requested=True)))
        self.write_json('summary.json', dict(success=True, association_delivery=dict(used=7)))

    def write_json(self, name, data):
        path = self.run / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(json.dumps(data))

    def write_rows(self, name, *rows):
        path = self.run / name
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open('w') as stream:
            for row in rows:
                stream.write(json.dumps(row) + '\n')

    def review(self, **kwargs):
        report = runtime_logs.analyze_run(self.session, **kwargs)
        json.dumps(report, allow_nan=False)
        return report

    def test_exact_links_keep_distinct_goals_and_host_times(self):
        first = dict(request_id='selected', task_id='task-a', goal_revision=2)
        other = dict(request_id='other', task_id='task-b', goal_revision=2)
        live = 'runtime_live'
        bag = 'runtime_bag'
        self.write_rows('control.jsonl',
            dict(clock_domain=live, stamp_s=100, request=first, packet_binding='p-a',
                 feedback=dict(clock_domain=live, stamp_s=100, local_identity=['session', 0, 'odom']),
                 proposal=dict(status='candidate', velocity=[0.07, 0.0], reference_binding='ref-a')),
            dict(clock_domain=live, stamp_s=100, request=other, packet_binding='p-b',
                 feedback=dict(clock_domain=live, stamp_s=100, local_identity=['session', 1, 'odom']),
                 proposal=dict(status='candidate', velocity=[0.0, 0.0])),
            dict(clock_domain=bag, stamp_s=100, request=other, packet_binding='p-a',
                 proposal=dict(status='candidate', velocity=[0.2, 0.0])))
        self.write_rows('localization.jsonl',
            dict(clock_domain=live, stamp_s=100, session_id='session', frame_id='odom', generation=0,
                 status='PRIOR_ASSOCIATED', has_map_pose=True),
            dict(clock_domain=live, stamp_s=100, session_id='session', frame_id='odom', generation=1,
                 status='LOCAL_ONLY'),
            dict(clock_domain=live, stamp_s=100, session_id='session', frame_id='odom', generation=2,
                 status='LOCAL_INVALID'))
        self.write_rows('reference.jsonl',
            dict(clock_domain=live, as_of=100, request_id='selected', event='status',
                 reason='start_footprint_not_free', blocked=True),
            dict(clock_domain=live, as_of=100, request_id='other', event='status',
                 reason='waiting_for_background_reference'),
            dict(as_of=100, reference_binding='ref-a', event='reference_withdrawn'))
        self.write_rows('safety.jsonl',
            dict(clock_domain=live, stamp_s=100, sequence_id=11, state='stop_request',
                 proposal_binding='p-a', reason='motion_sweep_unknown', grid_layer_binding='grid-a'),
            dict(clock_domain=live, stamp_s=99.9, sequence_id=12, state='allowed', proposal_binding='p-a'),
            dict(clock_domain=live, stamp_s=100, sequence_id=13, state='allowed', proposal_binding='p-b'),
            dict(clock_domain=bag, stamp_s=100, sequence_id=14, state='allowed', proposal_binding='p-a'),
            dict(clock_domain=live, stamp_s=100, sequence_id=15, state='stop_request',
                 reason='planner_unavailable'))
        self.write_rows('chassis/events.jsonl',
            dict(kind='authorization', mono=8, packet=dict(allowed=False, expires_mono=8.1,
                 diagnostics=dict(safety_sequence=11, clock_domain=live, decision_stamp_s=100))),
            dict(kind='wire_target', mono=8.1, safety_sequence=11,
                 command_reason='authorization_denied', units=[0, 0, 1]),
            dict(kind='wire_target', mono=8.2, safety_sequence=12, units=[70, 0, 1]),
            dict(kind='wire_target', mono=8.3, safety_sequence=13, units=[80, 0, 1]),
            dict(kind='wire_target', mono=100, units=[200, 0, 1]),
            dict(kind='feedback', mono=100, feedback=dict(velocity_mps_rps=[0.25, 0.0])))

        report = self.review(start=100, end=100, revision=2, request_id='selected')
        stages = report['stages']
        self.assertEqual(stages['control']['category_counts'], {'low_linear_speed': 1})
        positioning, background = stages['localization']['groups']
        self.assertEqual(positioning['target'], first)
        self.assertEqual(background['scope'], 'source_window_context')
        self.assertEqual(background['first']['line'], 3)
        self.assertEqual(stages['reference']['selected_rows'], 1)
        safety, unknown = stages['safety']['groups']
        self.assertEqual(safety['first']['linked_control']['line'], 1)
        self.assertEqual(safety['first']['grid_layer_binding'], 'grid-a')
        self.assertEqual(unknown['scope'], 'source_window_context')
        wire = next(g for g in stages['chassis']['groups'] if g['category'] == 'wire_zero')
        self.assertEqual(wire['first']['mono'], 8.1)
        self.assertEqual(wire['first']['source_stamp_s'], 100)
        self.assertEqual(wire['first']['linked_safety']['line'], 1)
        self.assertEqual(wire['first']['linked_authorization']['line'], 1)
        self.assertEqual(stages['chassis']['selected_rows'], 2)
        self.assertEqual(report['run_context']['association_delivery'], {'used': 7})

    def test_duplicate_bindings_and_sequences_leave_unlinked_evidence(self):
        clock = 'runtime_live'
        request = dict(task_id='first', request_id='a', goal_revision=2)
        self.write_rows('control.jsonl',
            dict(clock_domain=clock, stamp_s=90, request=request, packet_binding='duplicate'),
            dict(clock_domain=clock, stamp_s=100, request=request, packet_binding='duplicate'))
        self.write_rows('safety.jsonl',
            dict(clock_domain=clock, stamp_s=90, sequence_id=10, proposal_binding='duplicate'),
            dict(clock_domain=clock, stamp_s=100, sequence_id=10, proposal_binding='duplicate'))
        self.write_rows('chassis/events.jsonl',
            dict(kind='wire_target', mono=9, units=[50, 0, 1], safety_sequence=10))
        report = self.review(start=100, end=100, revision=2)
        stage = report['stages']['safety']['groups'][0]
        self.assertEqual(stage['scope'], 'source_window_context')
        self.assertNotIn('linked_control', stage['first'])
        self.assertEqual(report['stages']['chassis']['selected_rows'], 0)
        self.assertIn('chassis_safety_sequence_unlinked', {gap['kind'] for gap in report['gaps']})

    def test_zero_wire_segments_measure_only_consecutive_linked_writes(self):
        request = dict(task_id='first', request_id='a', goal_revision=2)
        for interruption in ('none', 'unlinked_write', 'missing_sequence', 'sparse_writes',
                             'mono_reversal', 'source_reversal', 'source_clock', 'new_goal'):
            with self.subTest(interruption=interruption):
                writes = [dict(kind='wire_target', mono=20 + n * 0.05, wire_sequence=n,
                               safety_sequence=10 + n, units=[50 if n in (1, 6) else 0, 0, 1],
                               command_reason='authorization_expired' if n == 3 else 'authorized_zero')
                          for n in range(1, 7)]
                safety = [dict(clock_domain='runtime_live', stamp_s=100 + n * 0.05, sequence_id=10 + n,
                               request=request) for n in range(1, 7)]
                if interruption == 'unlinked_write':
                    writes.insert(3, dict(kind='wire_target', mono=20.16, units=[0, 0, 1]))
                for wire, decision in zip(writes[3:], safety[3:]):
                    if interruption == 'missing_sequence':
                        wire['wire_sequence'] += 1
                    elif interruption in ('sparse_writes', 'mono_reversal'):
                        wire['mono'] += 1 if interruption == 'sparse_writes' else -1
                    elif interruption == 'source_reversal':
                        decision['stamp_s'] -= 1
                    elif interruption == 'source_clock':
                        decision['clock_domain'] = 'runtime_bag'
                    elif interruption == 'new_goal':
                        decision['request'] = dict(request, request_id='b')
                writes.insert(2, dict(kind='feedback', mono=20.125))
                self.write_rows('safety.jsonl', *safety)
                self.write_rows('chassis/events.jsonl', *writes)
                stages = self.review(start=98, end=101)['stages']
                segments = stages['chassis']['zero_wire_segments']
                if interruption != 'none':
                    self.assertEqual(len(segments), 2)
                    self.assertTrue(all(segment['writes'] == 2 for segment in segments))
                    continue
                self.assertEqual(len(segments), 1)
                segment = segments[0]
                self.assertEqual(segment['target'], request)
                self.assertEqual(segment['first']['line'], 2)
                self.assertEqual(segment['last']['line'], 6)
                self.assertEqual(segment['first']['wire_sequence'], 2)
                self.assertEqual(segment['last']['wire_sequence'], 5)
                self.assertEqual(segment['first']['safety_sequence'], 12)
                self.assertEqual(segment['last']['safety_sequence'], 15)
                self.assertAlmostEqual(segment['duration_s'], 0.15)
                self.assertEqual(segment['reason_counts'], dict(authorized_zero=3, authorization_expired=1))
                self.assertTrue(segment['adjacent_nonzero_before'])
                self.assertTrue(segment['adjacent_nonzero_after'])

    def test_manual_preview_is_preserved_without_inspecting_disabled_chassis(self):
        self.write_json('run.json', dict(clock_domain='runtime_live',
                                        interactive=dict(execution_requested=False)))
        self.write_rows('reference.jsonl',
            dict(as_of=100, event='status', request_id='preview', reason='start_footprint_not_free'),
            dict(as_of=100, event='status', request_id='other', reason='start_footprint_not_free'),
            dict(as_of=101, event='discarded', goal_revision=7, job_id=42, epoch=4, result_reason='no_path'))
        self.write_json('planning/queries/42.json',
            dict(job_id=42, epoch=4, request=dict(request_id='preview', goal_revision=7, task_id='manual')))
        for path in ('chassis/events.jsonl', 'people.jsonl', 'timing.jsonl'):
            self.write_rows(path, dict(unused=True))
        original_open = Path.open

        def checked_open(path, *args, **kwargs):
            self.assertNotIn(path.relative_to(self.run).as_posix(),
                             {'chassis/events.jsonl', 'people.jsonl', 'timing.jsonl'})
            return original_open(path, *args, **kwargs)

        with patch.object(Path, 'open', checked_open):
            report = self.review(start=99, end=102, revision=7, request_id='preview')
        groups = report['stages']['reference']['groups']
        self.assertEqual(groups[0]['first']['planning_query_file'], 'planning/queries/42.json')
        self.assertEqual(groups[1]['scope'], 'request_id_only')
        self.assertEqual(groups[1]['reason'], 'start_footprint_not_free')
        self.assertEqual(report['stages']['chassis']['rows_read'], 0)
        self.assertFalse(report['run_context']['execution_requested'])

    def test_oversized_and_malformed_rows_preserve_later_line_numbers(self):
        first = dict(clock_domain='runtime_live', stamp_s=10, reason='no_active_goal')
        later = dict(clock_domain='runtime_live', stamp_s=12, reason='controller_unavailable')
        with (self.run / 'control.jsonl').open('wb') as stream:
            stream.write((json.dumps(first) + '\n').encode())
            stream.write(b'{"blob":"' + b'X' * (3 * runtime_logs._MAX_LINE) + b'"}\n')
            stream.write(b'broken\n\n')
            stream.write((json.dumps(later) + '\n').encode())
        report = self.review(limit=1)
        stage = report['stages']['control']
        self.assertEqual(stage['rows_read'], 2)
        self.assertEqual(stage['groups'][0]['first']['line'], 5)
        self.assertEqual(stage['omitted_groups'], 1)
        gaps = {g['kind']: g for g in report['gaps'] if g['file'] == 'control.jsonl'}
        self.assertEqual(gaps['oversized_line']['first_line'], 2)
        self.assertEqual(gaps['invalid_json_object']['first_line'], 3)


if __name__ == '__main__':
    unittest.main()
