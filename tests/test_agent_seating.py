"""Agent-side T3 navigation ownership and observed stop requirements."""
from types import SimpleNamespace
import time
import unittest
from unittest.mock import Mock

from decision.agent.core.seating import poll_navigation, poll_selection, start_selection
from decision.agent.tools.navigation import spatial_context
from decision.vlm.t3.direct import T3_DECISION_TIMEOUT_S


class SeatingTests(unittest.TestCase):
    def setUp(self):
        self.handle = dict(call_id='view')
        self.feedback = dict(stamp_s=10., clock_domain='runtime_live', session_id='s', generation=0,
                             frame_id='odom', map_binding=dict(valid=True, map_id='m', map_frame='map'))
        self.context = spatial_context(self.feedback)
        self.selection = dict(selection_id='selection', handle=self.handle, revision=1, context=self.context,
                              instruction='在凹形桌边停靠', observation_binding='first', task_binding='task',
                              goal_id='seat', started=time.monotonic())
        self.goal = dict(binding='goal', requirement={}, selected=None, seating_views=[[1.,2.]])
        self.skill = SimpleNamespace(record=dict(handle=self.handle, connected=True, status='holding', completed=[]),
                                     current_planning_observation=Mock(return_value=None), start=Mock(),
                                     blockage_matches_feedback=Mock(return_value=True), cancel=Mock())
        self.nav = SimpleNamespace(scope='live', snapshot=lambda:self.feedback, value={},
                                    client=SimpleNamespace(exchange=Mock(side_effect=self.exchange)), tick=Mock())
        self.session = SimpleNamespace(skill=self.skill, navigation=self.nav,
            state=dict(status='waiting_navigation', revision=1), seating_active=None, seating_pending=None,
            observation_stop=Mock(return_value=False), task_goals=SimpleNamespace(current=lambda _:self.goal),
            _save=Mock(), stop=Mock(), conversation=SimpleNamespace(notice=Mock()),
            catalog=SimpleNamespace(value=dict(frame_id='map')), prepare_current_images=Mock())

    @staticmethod
    def exchange(kind, request):
        return dict(request, accepted=True)

    def observe(self, stamp, binding):
        self.nav.value['observation'] = dict(input_fingerprint=binding, stamp_s=stamp,
            clock_domain=self.feedback['clock_domain'], local_identity=self.context['local_identity'],
            map_binding=self.context['map_binding'], rgb=dict(stamp_s=stamp,status='valid'))

    def test_manual_and_live_both_submit_exact_rgb_captured_after_confirmed_stop(self):
        for scope in ('manual', 'live'):
            with self.subTest(scope=scope):
                self.setUp()
                self.nav.scope = scope
                self.session.seating_active = dict(self.selection, observation_pose=[1.,2.,.3])
                self.observe(10., 'before_stop')
                poll_navigation(self.session)
                self.nav.client.exchange.assert_not_called()
                if scope == 'manual':
                    self.skill.record.update(status='succeeded', handle=None)
                    self.feedback.update(manual_arrival_observation=True, manual_arrival_evidence=dict(handle=self.handle))
                else:
                    self.skill.record.update(status='held')
                self.skill.record['completed'] = [dict(handle=self.handle)]
                self.session.observation_stop.return_value = True
                poll_navigation(self.session)
                self.nav.client.exchange.assert_not_called()
                self.feedback['stamp_s'] = 10.2
                self.observe(10.1, 'after_stop')
                poll_navigation(self.session)
                self.assertEqual(self.session.state['status'], 'waiting_seating')
                self.assertIsNone(self.session.seating_active)
                self.assertIsNone(self.goal['selected'])
                self.assertEqual([call.args[0] for call in self.nav.client.exchange.call_args_list],
                                 ['agent_seating_cancel', 'agent_seating_select'])
                request = self.nav.client.exchange.call_args.args[1]
                self.assertEqual(request['observation_binding'], 'after_stop')
                self.assertEqual(request['task_binding'], 'task')
                self.assertEqual(request['manual_observation'], dict(after_s=10.,visited_xy_m=[[1.,2.]]))
                self.assertNotIn('round_table', request)
                self.assertNotIn('roi', request)

    def test_blocked_observation_waits_for_matching_cancel_and_stop(self):
        self.nav.scope = 'manual'
        self.session.seating_active = dict(self.selection, observation_pose=[1.,2.,.3])
        self.skill.record.update(status='blocked', blockage=dict(current=True))
        observation = self.skill.current_planning_observation
        observation.return_value = dict(status='blocked', reason='start_footprint_occupied')
        poll_navigation(self.session)
        self.skill.cancel.assert_not_called()
        self.assertEqual(self.session.state['reason'], 'seating_observation_start_occupied')
        observation.return_value = dict(status='blocked', reason='route_occupied')
        poll_navigation(self.session)
        self.skill.cancel.assert_called_once_with(reason='seating_observation_path_blocked')
        self.skill.record.update(status='cancelled', handle=None, recovery_stop=dict(handle=self.handle))
        self.observe(10., 'not_stopped')
        poll_navigation(self.session)
        self.nav.client.exchange.assert_not_called()
        self.feedback['stamp_s'] = 11.
        self.session.observation_stop.return_value = True
        poll_navigation(self.session)
        self.feedback['stamp_s'] = 12.
        self.observe(11.5, 'after_cancel_stop')
        poll_navigation(self.session)
        self.assertEqual(self.session.seating_pending['manual_observation']['after_s'], 11.)
        self.assertEqual(self.session.seating_pending['observation_binding'], 'after_cancel_stop')

    def test_runtime_recheck_denial_and_context_change_prevent_navigation(self):
        for reject in ('geometry', 'context'):
            with self.subTest(reject=reject):
                self.setUp()
                self.session.seating_pending = dict(self.selection, manual_observation={})
                self.session.observation_stop.return_value = True
                proposal = dict(status='selected', selection_id='selection', task_binding='task',
                    source_observation_binding='first', request_binding='bound', sequence=1, source_stamp_s=3.,
                    pose=[4.,4.,0.], geometry_stamp_s=3., **self.context)
                self.nav.value['seating'] = proposal
                if reject=='context':
                    self.feedback['generation'] += 1

                def reject_geometry(kind, request):
                    if kind == 'agent_seating_recheck':
                        return dict(proposal, accepted=True, status='unavailable', reason='seating_local_footprint_occupied')
                    return self.exchange(kind, request)
                self.nav.client.exchange.side_effect = reject_geometry

                poll_selection(self.session)
                self.skill.start.assert_not_called()
                self.assertIsNone(self.session.seating_pending)
                self.assertEqual(self.nav.client.exchange.call_args.args[0], 'agent_seating_cancel')
                self.assertEqual(self.session._save.call_args.args[1]['reason'],
                    'seating_local_footprint_occupied' if reject=='geometry'
                    else 'seating_proposal_expired_or_context_changed')
                rejected = self.goal.get('seating_rejected_poses',[])
                self.assertEqual(len(rejected), 1 if reject=='geometry' else 0)

    def test_initial_park_and_observe_rejections_reach_next_proposal(self):
        for phase, reason, geometry_rejection in (
            ('park', 'returned_path_no_curvature_route', 'no_curvature_route'),
            ('observe', 'seating_view_current_path_occupied', None),
            ('park', 'seating_checked_geometry_expired', None),
        ):
            with self.subTest(phase=phase,reason=reason):
                self.setUp()
                self.session.seating_pending = dict(self.selection, manual_observation={})
                self.session.observation_stop.return_value = True
                pose = [4.,4.,.5]
                result = dict(status='unavailable', reason=reason, selection_id='selection', task_binding='task',
                              source_observation_binding='first', request_binding='bound', proposal_phase=phase,
                              proposed_pose=pose, **self.context)
                if geometry_rejection:
                    result['geometry_rejection'] = geometry_rejection
                self.nav.value['seating'] = result
                poll_selection(self.session)
                self.assertEqual(self.session.state['status'], 'ready')
                self.session._applying_context = dict(observation_binding='latest')
                self.session._current_rgb_context = Mock(return_value=True)
                self.session.observation = Mock()
                self.session.state['task_id'] = 'task'
                self.skill.record['handle'] = None
                self.goal['requirement']['goal_id'] = 'seat'
                self.observe(9.9, 'latest')
                started = start_selection(self.session,self.goal,'在凹形桌边停靠',None)
                self.assertEqual(started['status'], 'selecting')
                history = self.nav.client.exchange.call_args.args[1]['manual_observation']
                if reason == 'seating_checked_geometry_expired':
                    self.assertNotIn('rejected_views',history)
                else:
                    self.assertEqual(history['rejected_views'],[dict(pose=pose,reason=geometry_rejection or reason)])

    def test_text_request_uses_latest_rgb_and_roi_keeps_the_original_binding(self):
        for roi in (None, [.1,.2,.5,.6]):
            with self.subTest(roi=roi):
                self.setUp()
                self.session._applying_context = dict(observation_binding='presented')
                self.session._current_rgb_context = Mock(return_value=True)
                self.session.observation = Mock()
                self.session.observation_stop.return_value = True
                self.session.state['task_id'] = 'task'
                self.skill.record['handle'] = None
                self.goal['requirement']['goal_id'] = 'seat'
                self.observe(9.5, 'latest')
                result = start_selection(self.session,self.goal,'在凹形桌边停靠',roi)
                self.assertEqual(result['status'], 'selecting')
                request = self.nav.client.exchange.call_args.args[1]
                self.assertEqual(request['observation_binding'], 'latest' if roi is None else 'presented')
                self.assertEqual(request.get('roi'), roi)

    def test_expired_selection_never_applies_a_late_valid_proposal(self):
        self.session.seating_pending = dict(self.selection, started=time.monotonic()-T3_DECISION_TIMEOUT_S)
        self.session.observation_stop.return_value = True
        self.nav.value['seating'] = dict(status='selected', selection_id='selection', task_binding='task',
            source_observation_binding='first', request_binding='bound', sequence=1, source_stamp_s=10.,
            pose=[4.,4.,0.], geometry_stamp_s=10., **self.context)
        self.observe(10., 'newer')
        poll_selection(self.session)
        self.assertEqual(self.session._save.call_args.args[1]['reason'], 'seating_selection_timeout')
        self.nav.client.exchange.assert_called_once_with('agent_seating_cancel',dict(selection_id='selection'))
        self.skill.start.assert_not_called()


if __name__=='__main__':
    unittest.main()
