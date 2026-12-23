"""Ordered navigation and follow stages using explicit simulated live feedback."""

import copy
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

from decision.agent.core.loop import AgentLoop
from decision.agent.core.session import AgentSession
from decision.agent.core.store import Store
from decision.agent.tools.navigation import spatial_context

from tests.fixtures.agent import follow_goal, navigate, point_goal, reply
from tests.fixtures.follow import candidate_observation, frame
from tests.fixtures.navigation import scene_at
from tests.fixtures.sessions import CompositionCase


class CompositionTests(CompositionCase):

    def finish_navigation(self, goal_id):
        self.assertEqual(navigate(self.session, goal_id)['status'], 'accepted')
        self.nav.arrive()
        self.nav.state.update(arrival_observation=True, origin_pose=copy.deepcopy(self.nav.target_pose))
        self.session.tick(); self.session.tick()
        self.assertEqual(self.session.skill.record['status'], 'held')
        return self.session.call('check_goal', goal_id=goal_id)

    def test_seated_target_hands_off_table_only_after_stop(self):
        self.session.call('record_task', goals=[
            dict(follow_goal('person'),target_seated=True),
            dict(goal_id='table',kind='skill',stage_type='seating',target_id='',description='停靠同一桌')])
        ref = self.select_follow('红衣')
        self.session.call('start_local_task',goal_id='person',task_type='follow',reference_id=ref)
        self.session.tick()
        self.observation('a')
        self.nav.state['follow_status'].update(status='searching',target_identity=None)
        self.nav.state.update(status='pending',follow_owned=True)
        self.assertIsNotNone(self.session.prompt()['follow_reference_image'])
        ctx = self.session.context()
        args = dict(goal_id='person',evidence='红衣目标已坐在右侧桌边')
        self.assertEqual(self.session.call('complete_subtask',_context=ctx,**args)['status'],'refused')
        self.session.prompt()
        box = [.5,.2,.9,.8]
        result = self.session.call('complete_subtask',_context=self.session.context(),table_roi=box,**args)
        self.assertEqual(result['status'],'stopping',result)
        self.assertNotIn('table_handoff',self.session.task_goals.goals[1])
        self.nav.observe = lambda: None
        self.nav.state.update(status='stopped', stopped=True, stop_observation=True)
        self.session.tick()
        payload = self.session.prompt()
        table = payload['current_state']['table_handoff']
        self.assertEqual(table['table_roi'],box)
        self.assertIn(table['keyframe_id'],payload['keyframes'])
        self.assertIsNone(payload['follow_reference_image'])
        self.assertEqual(self.session.start_local_task('table','seating')['status'],'refused')

    def test_second_follow_uses_same_saved_person_after_navigation(self):
        from decision.agent.core.model_projection import ModelProjection
        self.nav.save_follow_reference = Mock(return_value=True)
        self.nav.start_follow = Mock(wraps=self.nav.start_follow)
        self.session.call('record_task', goals=[
            follow_goal('person'), point_goal('elevator'), follow_goal('person_again')])

        def model_reference():
            state = self.session.prompt()['current_state']
            self.assertEqual(len(state['saved_follow_references']), 1)
            projection = ModelProjection(self.session.model_reference_names)
            projection.allow(dict(state, visual_inputs={}))
            short = projection.project(state['saved_follow_references'][0])['reference_id']
            action = projection.resolve_action(dict(tool='start_local_task', arguments=dict(reference_id=short)))
            return short, action['arguments']['reference_id']

        original = self.select_follow('红衣')
        short, resolved = model_reference()
        self.assertEqual(resolved, original)
        first = self.session.call('start_local_task', goal_id='person', task_type='follow', reference_id=original)
        self.assertEqual(first['status'], 'accepted')
        self.session.tick()
        self.observation('a')
        self.session.prompt()
        stopping = self.session.call('complete_subtask', _context=self.session.context(),
                                    goal_id='person', evidence='目标举手')
        self.assertEqual(stopping['status'], 'stopping')
        self.nav.observe = lambda: None
        self.nav.state.update(status='stopped', stopped=True, stop_observation=True)
        self.session.tick()
        self.assertEqual(self.session.task_goals.goals[0]['status'], 'completed')
        self.assertIsNone(self.session.follow_reference)
        self.assertEqual(self.finish_navigation('elevator')['status'], 'completed')

        self.assertEqual(model_reference(), (short, original))
        second = self.session.call('start_local_task', goal_id='person_again', task_type='follow', reference_id=original)
        self.assertEqual(second['status'], 'accepted')
        self.assertNotEqual(second['handle']['call_id'], first['handle']['call_id'])
        self.assertEqual(second['handle']['goal_id'], 'person_again')
        self.nav.save_follow_reference.assert_called_once()
        first_intent, second_intent = [call.args[0] for call in self.nav.start_follow.call_args_list]
        self.assertTrue(second_intent['use_saved_reference'])
        self.assertEqual(first_intent, second_intent)

    def test_observation_saves_numbered_person_for_follow_after_navigation(self):
        self.nav.save_follow_reference = Mock(return_value=True)
        self.nav.start_follow = Mock(wraps=self.nav.start_follow)
        self.session.call('record_task', goals=[dict(goal_id='remember', stage='observation',
            description='停稳并记住红衣人物'), point_goal('elevator'),
            dict(follow_goal('person'), person_source_goal_id='remember')])
        self.nav.state['idle_stop_observation'] = True
        self.nav.tick()
        observation = candidate_observation(self.nav.state['stamp_s'])
        self.nav.state['pose'] = copy.deepcopy(observation.record['base_pose'])
        self.nav.observe = lambda: observation if self.nav.want_follow_candidates else None
        self.assertEqual(self.session.call('observe_scene', with_follow_candidates=True)['status'], 'available')
        observation_id = observation.record['observation_id']
        self.assertIn('saved_follow_reference', self.session.prompt()['current_state']['completion_evidence']['missing'])
        selected = self.session.call('select_follow_target', _context=self.session.context(), goal_id='remember',
            observation_id=observation_id, candidate_id=0, target_description='红衣人物')
        self.assertEqual(selected['status'], 'selected', selected)
        self.assertTrue(selected['reusable'])
        self.assertFalse(self.nav.want_follow_candidates)
        self.nav.start_follow.assert_not_called()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'session.sqlite'
            db = Store(path)
            self.store.db.backup(db.db)
            db.close()
            state = self.session.state
            ids = [selected['reference_id']]
            restored = Store.floor_references(path, state['task_id'], state['revision'], ids)
            self.assertEqual(restored[ids[0]][0], self.session.saved_follow_references[ids[0]])
            self.assertTrue(restored[ids[0]][1].startswith(b'\x89PNG'))
            with self.assertRaises(ValueError):
                Store.floor_references(path, state['task_id'], state['revision']+1, ids)
            with self.assertRaises(ValueError):
                Store.floor_references(path, state['task_id'], state['revision'], ['unconfirmed'])
        result = self.session.call('check_goal', _context=self.session.context(), goal_id='remember',
            observation_id=observation_id, semantic_result='satisfied', evidence='已保存红衣人物外观参考')
        self.assertEqual(result['status'], 'completed', result)
        self.assertEqual(self.finish_navigation('elevator')['status'], 'completed')
        from decision.agent.core.recovery import reset_stage
        reset_stage(self.session, 'test_recovery_before_follow')
        self.assertIn(selected['reference_id'], self.session.saved_follow_references)
        wrong = self.session.start_local_task('person', 'follow', reference_id='another-person')
        self.assertEqual(wrong['reason'], 'original_observation_reference_required')
        result = self.session.call('start_local_task', goal_id='person', task_type='follow',
                                   reference_id=selected['reference_id'])
        self.assertEqual(result['status'], 'accepted', result)
        intent = self.nav.start_follow.call_args.args[0]
        self.assertTrue(intent['use_saved_reference'])
        self.assertEqual(intent['reference']['goal_id'], 'remember')
        self.assertEqual(intent['reference']['reference_id'], selected['reference_id'])

    def test_model_cannot_restart_active_follow_during_search_or_after_recovery(self):
        self.session.call('record_task',goals=[follow_goal('person')])
        ref=self.select_follow()
        started=self.session.call('start_local_task',goal_id='person',task_type='follow',reference_id=ref)
        for phase in ('searching','running'):
            self.session.skill.follow_phase=phase
            self.assertEqual(self.session.navigation_summary()['follow_phase'],phase)
            result=self.session.call('cancel_navigation',_context=self.session.context())
            self.assertEqual(result['reason'],'local_follow_owns_recovery')
            result=self.session.call('start_local_task',_context=self.session.context(),
                                     goal_id='person',task_type='follow',reference_id=ref)
            self.assertEqual(result['reason'],'local_follow_owns_recovery')
            self.assertEqual(self.session.skill.record['handle'],started['handle'])
        self.assertEqual(self.session.call('cancel_navigation')['status'],'stopping')

    def test_follow_rejects_wrong_or_modified_reference(self):
        self.session.call('record_task',goals=[follow_goal('person')])
        ref=self.select_follow()
        for kwargs in ({}, {'reference_id':'wrong'}):
            result=self.session.call('start_local_task',goal_id='person',task_type='follow',**kwargs)
            self.assertEqual(result['reason'],'agent_confirmed_follow_reference_required')
        self.session.follow_reference['description']='被修改的描述'
        result=self.session.call('start_local_task',goal_id='person',task_type='follow',reference_id=ref)
        self.assertEqual(result['reason'],'agent_confirmed_follow_reference_required')
        self.assertIsNone(self.session.skill.record['handle'])

    def test_region_only_follow_stops_before_review_without_visible_person(self):
        self.session.catalog.value['frame_id'] = 'map'
        first = candidate_observation(10., mapped=True)
        self.nav.state.update(origin_frame_id='map', map_binding=first.record['map_binding'])
        self.session.skill.context = spatial_context(self.nav.state)
        goal = dict(follow_goal('person'), robot_inside_region_id='lobby_area')
        self.session.call('record_task', goals=[goal])
        self.nav.observe = lambda: first
        self.session.call('observe_scene')
        selected = self.session.call('select_follow_target', _context=self.session.context(), goal_id='person',
            observation_id=first.record['observation_id'], candidate_id=0, target_description='红衣')
        self.session.start_local_task('person', 'follow', '红衣', reference_id=selected['reference_id'])
        self.session.tick()
        self.nav.finish_follow = Mock(wraps=self.nav.finish_follow)
        self.session.observation = None
        self.nav.state['follow_status']['status'] = 'searching'
        self.nav.state['origin_pose'] = [7., 4., 0.]
        stale = self.nav.snapshot()
        stale['origin_stamp_s'] -= 1.
        with patch.object(self.nav, 'snapshot', return_value=stale):
            self.session.tick()
        self.nav.finish_follow.assert_not_called()
        self.session.tick()
        self.nav.finish_follow.assert_called_once()
        self.assertEqual(self.session.skill.record['status'], 'holding')
        self.nav.state.update(status='stopped', stopped=True, stop_observation=True)
        self.session.tick()
        self.assertEqual(self.session.skill.record['status'], 'held')
        self.assertEqual(self.session.task_goals.goals[0]['status'], 'pending')
        facts = self.session.prompt()['current_state']['completion_evidence']
        self.assertEqual(facts['missing'], [])
        context = self.session.context()
        self.nav.state['origin_pose'] = [4., 4., 0.]
        result = self.session.call('complete_subtask', _context=context, goal_id='person', evidence='入区')
        self.assertIn('completion_region_outside', result['missing'])
        self.nav.state['origin_pose'] = [7., 4., 0.]
        self.session.prompt()
        self.session.call('complete_subtask', _context=self.session.context(), goal_id='person', evidence='入区且停稳')
        self.assertEqual(self.session.state['status'], 'succeeded')
        self.nav.finish_follow.assert_called_once()

    def test_agent_reviews_person_stop_after_losing_track_and_waits_for_vehicle_stop(self):
        self.session.catalog.value['frame_id']='map'
        first=candidate_observation(10.,mapped=True)
        self.nav.state.update(origin_frame_id='map',map_binding=first.record['map_binding'],origin_pose=[4.,4.,0.])
        self.session.skill.context=spatial_context(self.nav.state)
        self.session.call('record_task',goals=[dict(goal_id='person',stage='follow',description='入区后等人停下',
            conditions=dict(robot_inside_region_id='lobby_area',target_stopped=True))])
        self.nav.observe=lambda:first
        self.session.call('observe_scene')
        selected=self.session.call('select_follow_target',_context=self.session.context(),goal_id='person',
            observation_id=first.record['observation_id'],candidate_id=0,target_description='红衣')
        self.session.start_local_task('person','follow','红衣',reference_id=selected['reference_id'])
        self.session.tick()
        self.session.observation=None
        follow=self.nav.state['follow_status']
        follow['phase']='tracking_3d'
        self.nav.finish_follow=Mock(wraps=self.nav.finish_follow)
        self.assertEqual(self.session.wait_for_event('monitor')['status'],'waiting')
        follow['target_motion']=dict(target_identity=follow['target_identity'],target_generation=7,
                                     stamp_s=self.nav.state['stamp_s'],stopped=True,stationary_s=1.7,
                                     follow_goal_distance_m=4.78)
        self.session.tick()
        self.assertEqual(self.session.state['status'],'ready')
        self.nav.finish_follow.assert_not_called()
        facts=self.session.prompt()['current_state']['completion_evidence']
        self.assertIn('completion_region_outside',facts['missing'])
        self.session.set_navigation_monitor('person','入区后等人停下',distance_m=10.)
        self.nav.state.update(origin_pose=[7.,4.,0.],stopped=True,follow_owned=True,status='pending')
        follow.update(status='searching',phase='approaching_last_goal',target_identity=None,target_motion=None)
        self.session.tick()
        self.session.wait_for_event('navigation')
        for _ in range(16):
            self.session.tick()
        self.assertEqual(self.session.state['status'],'ready')
        self.assertEqual(self.session.monitor.last_trigger['reasons'][0]['kind'],'stopped_duration')
        self.nav.finish_follow.assert_not_called()
        self.nav.observe=lambda:candidate_observation(self.nav.state['stamp_s'],mapped=True)
        self.session.call('observe_scene')
        facts=self.session.prompt()['current_state']['completion_evidence']
        self.assertEqual(facts['missing'],[])
        self.assertIsNone(facts['observed_follow_target'])
        outcome=self.session.call('complete_subtask',_context=self.session.context(),goal_id='person',evidence='入区且双方已停')
        self.assertEqual(outcome['status'],'stopping')
        self.nav.finish_follow.assert_called_once()
        self.assertEqual(self.session.skill.record['status'],'holding')
        self.nav.state.update(status='stopped',stopped=True,stop_observation=True)
        self.session.tick()
        self.assertEqual(self.session.state['status'],'succeeded')

    def test_follow_region_review_waits_for_new_observation_and_rechecks_completion(self):
        self.session.catalog.value['frame_id']='map'
        first=candidate_observation(10.,mapped=True)
        self.nav.state.update(origin_frame_id='map',map_binding=first.record['map_binding'])
        self.session.skill.context=spatial_context(self.nav.state)
        goal=dict(follow_goal('person'),robot_inside_region_id='lobby_area',
            monitor=dict(continuous_region_id='lobby_area',review_mode='after_result',focus='查看举手'))
        self.session.call('record_task',goals=[goal])
        self.nav.observe=lambda:first
        self.assertEqual(self.session.call('observe_scene')['status'],'available')
        selected=self.session.call('select_follow_target',_context=self.session.context(),goal_id='person',
            observation_id=first.record['observation_id'],candidate_id=0,target_description='红衣')
        self.assertEqual(selected['status'],'selected')
        result=self.session.start_local_task('person','follow','红衣',reference_id=selected['reference_id'])
        self.assertEqual(result['status'],'accepted')
        self.session.tick()
        self.session.wait_for_event('navigation')
        self.nav.state['origin_pose']=[7.,4.,0.]
        current=candidate_observation(self.nav.state['stamp_s'],mapped=True)
        self.nav.observe=lambda:current
        self.session.tick()
        self.assertEqual(self.session.state['status'],'ready')
        self.assertEqual(self.session.monitor.review_phase,'reviewing')
        self.session.prompt()
        review=self.session.call('record_monitor_review',_context=self.session.context(),goal_id='person',
            result='not_satisfied',evidence='尚未举手')
        self.assertEqual(review['status'],'recorded',review)
        self.assertEqual(self.session.state['status'],'waiting_monitor')
        self.session.tick()
        self.assertEqual(self.session.state['status'],'waiting_monitor')
        current=candidate_observation(self.nav.state['stamp_s'],mapped=True)
        self.nav.observe=lambda:current
        self.session.tick()
        self.assertEqual(self.session.state['status'],'ready')
        facts=self.session.prompt()['current_state']['completion_evidence']
        self.assertEqual(facts['completion_region']['status'],'inside')
        self.assertEqual(facts['missing'],[])
        context=self.session.context()
        self.nav.state['origin_pose']=[4.,4.,0.]
        # Completion rechecks current position even before the next monitor tick.
        outcome=self.session.call('complete_subtask',_context=context,goal_id='person',evidence='行人举手')
        self.assertEqual(outcome['status'],'unproven')
        self.assertIn('completion_region_outside',outcome['missing'])
        self.assertEqual(self.session.skill.record['status'],'running')
        self.session.tick()
        self.assertFalse(self.session.valid_context(context))
        self.session.wait_for_event('navigation')
        self.nav.state['origin_pose']=[7.,4.,0.]
        self.session.tick()
        current=candidate_observation(self.nav.state['stamp_s'],mapped=True)
        self.nav.observe=lambda:current
        self.assertEqual(self.session.state['status'],'ready')
        self.assertEqual(self.session.prompt()['current_state']['completion_evidence']['missing'],[])
        outcome=self.session.call('complete_subtask',_context=self.session.context(),goal_id='person',evidence='目标停下举手')
        self.assertEqual(outcome['status'],'stopping')
        self.nav.state.update(status='stopped',stopped=True,stop_observation=True)
        self.session.tick()
        self.assertEqual(self.session.state['status'],'succeeded')
        proof=self.session.task_goals.goals[0]['completion']['semantic']
        self.assertEqual(proof['completion_region']['status'],'inside')

    def test_local_task_reuses_cancellation_and_waits_for_stop(self):
        self.session.call('record_task',goals=[follow_goal('person')])
        ref=self.select_follow()
        result=self.session.call('start_local_task',goal_id='person',task_type='follow',target_description='红衣人物',reference_id=ref)
        self.assertEqual(result['status'],'accepted')
        cancelled=self.session.call('cancel_navigation')
        self.assertEqual(cancelled['status'],'stopping')
        self.assertEqual(self.nav.state['status'],'stopping')
        self.assertFalse(self.session.task_goals.finished())
        self.assertIsNotNone(self.session.skill.record['handle'])

    def test_table_selection_arrival_and_single_agent_completion(self):
        self._arrive_at_table('model')

    def test_adopted_table_pose_still_requires_visual_review(self):
        self._arrive_at_table('adopted')

    def test_operator_parking_finishes_only_with_current_stop(self):
        self._arrive_at_table('operator')

    def test_operator_parking_advances_to_next_stage(self):
        self._arrive_at_table('operator', more=True)

    def _arrive_at_table(self, source, more=False):
        from types import SimpleNamespace
        from unittest.mock import patch
        import numpy as np
        from decision.agent.tools.observations import Observation
        from navigation.planning.footprint import VehicleGeometry
        from perception.environment.layers import load_config
        from perception.environment.scene import assemble_scene

        frame = self.session.catalog.value['frame_id']
        self.nav.geometry = VehicleGeometry([[-.15,-.15],[.2,-.15],[.2,.15],[-.15,.15]],
                                           np.eye(4), source='synthetic', assumed=False)
        def observe_table():
            stamp = self.nav.state['stamp_s']
            grid = scene_at(stamp).geometry
            grid.metadata['association']['map_frame'] = frame
            scene = assemble_scene(grid, clock_domain='synthetic', settings=load_config()['scene'])
            return Observation.from_scene(scene, geometry=self.nav.geometry, rgb=dict(
                pixels=np.full((30,40,3), 180, np.uint8), stamp_s=stamp, frame_id='camera'))
        self.nav.observe = observe_table
        binding = observe_table().record['map_binding']
        self.nav.state.update(map_binding=binding, idle_stop_observation=True)
        self.nav.value = {}
        def exchange(kind, request):
            if kind == 'agent_seating_recheck':
                proposal = self.nav.value['seating']
                self.assertEqual(request['request_binding'], proposal['request_binding'])
                return dict(proposal, accepted=True, geometry_stamp_s=self.nav.state['stamp_s'])
            return dict(request, accepted=True)
        self.nav.client = SimpleNamespace(exchange=exchange)
        self.session.skill.context = spatial_context(self.nav.state)
        goals = [dict(goal_id='seat', kind='skill', stage_type='seating', target_id='',
                      description='面向桌沿停靠')]
        if more:
            goals.append(point_goal('elevator'))
        self.session.record_task(goals)
        self.nav.tick()
        obs = self.nav.observe()
        self.assertEqual(self.session.observe_scene()['status'], 'available')
        self.nav.state['pose'] = obs.record['base_pose']
        context = self.session.context()
        result = self.session.call('start_local_task', _context=context, goal_id='seat', task_type='seating')
        self.assertEqual(result['status'], 'selecting', result)
        self.nav.value['seating'] = dict(status='selected', pose_source=source, selection_id=result['selection_id'],
            source_observation_binding=context['observation_binding'], local_identity=['test',0,'odom'],
            clock_domain='synthetic', map_binding=binding, geometry_stamp_s=self.nav.state['stamp_s']-5.,
            task_binding=self.session.seating_pending['task_binding'], sequence=1,
            request_binding='table_view', source_stamp_s=obs.record['rgb']['stamp_s'], pose=[4.,4.,0.])
        with patch.object(self.session, 'check_candidate', return_value=dict(status='available',
                          static_footprint=dict(status='free'), local_footprint=dict(status='free'))):
            self.session.tick()
        self.assertEqual(self.session.state['status'], 'waiting_navigation')
        self.assertFalse(self.session.task_goals.finished())
        self.nav.arrive()
        self.nav.state.update(arrival_observation=True, origin_pose=self.nav.target_pose)
        if source == 'operator':
            self.nav.state['seating_stop_since_s'] = None
        self.session.tick()
        self.session.tick()
        self.assertEqual(self.session.skill.record['status'], 'held')
        self.assertFalse(self.session.task_goals.finished())
        self.nav.state['seating_stop_since_s'] = self.nav.state['stamp_s']
        if source == 'operator':
            self.session.tick()
            self.assertEqual(self.session.state['status'],'ready' if more else 'succeeded')
            completion = self.session.task_goals.goals[0]['completion']
            self.assertEqual(completion['semantic']['source'],'operator_parking_pose')
            self.assertEqual(completion['checks']['distance_to_selected_m'],0.)
            return
        self.assertEqual(self.session.observe_scene()['status'], 'available')
        self.assertIn('current_rgb', self.session.prompt()['current_state']['completion_evidence']['missing'])
        self.nav.tick()
        stopped = self.nav.observe()
        self.assertEqual(self.session.observe_scene()['status'], 'available')
        self.nav.state['pose'] = stopped.record['base_pose']
        facts = self.session.prompt()['current_state']['completion_evidence']
        self.assertEqual(facts['missing'], [])
        self.assertEqual(facts['table_selection']['source_stamp_s'], obs.record['rgb']['stamp_s'])
        context = self.session.context()
        self.nav.t += 6.
        self.nav.tick()
        self.assertGreater(self.nav.state['stamp_s']-facts['rgb']['source_stamp_s'], 3.)
        with patch.dict(self.nav.state, seating_stop_since_s=self.nav.state['stamp_s']):
            result = self.session.call('complete_subtask', _context=context, goal_id='seat',
                                       evidence='车头朝向目标桌')
            self.assertEqual(result['status'], 'unproven')
            self.assertIn('current_rgb', result['missing'])
        self.session.call('complete_subtask', _context=context, goal_id='seat',
                          evidence='当前停稳画面中车头朝向目标桌，停靠侧没有椅子')
        self.assertEqual(self.session.state['status'], 'succeeded')

    def test_unavailable_skill_cannot_complete_or_be_relabelled_navigation(self):
        goal = dict(goal_id='seat', kind='skill', stage_type='seating', target_id='', description='桌边停靠')
        self.session.call('record_task', goals=[goal, point_goal('elevator')])
        self.assertEqual(self.session.call('start_local_task',goal_id='seat',task_type='seating')['reason'],
                         'stage_skill_not_available')
        self.assertEqual(self.session.call('start_local_task',goal_id='seat',task_type='seating',
            target_description='桌边')['reason'],'stage_skill_not_available')
        self.assertEqual(self.session.call('start_local_task',goal_id='seat',task_type='follow',
            target_description='人物')['reason'],'local_task_type_does_not_match_stage')
        self.assertEqual(self.session.call('finish_local_task',goal_id='seat',observation_id='obs',
            evidence='桌边')['reason'],'stage_skill_not_available')
        self.assertIsNone(self.session.skill.record['handle'])
        self.assertEqual(self.session.call('check_goal', goal_id='seat')['reason'], 'stage_skill_not_available')
        self.assertEqual(self.session.call('finish_task', status='succeeded', evidence='尚未完成')['status'], 'refused')
        other = AgentSession('invalid', self.session.reference_catalog, self.nav, self.store)
        result = other.call('record_task', goals=[dict(point_goal('elevator'), stage_type='follow')])
        self.assertEqual(result['status'], 'unavailable')

    def test_observation_stage_needs_new_image_and_stop_before_next_follow(self):
        observation = dict(goal_id='inspect', kind='skill', stage_type='observation', target_id='',
                           description='观察门是否打开')
        self.session.call('record_task', goals=[point_goal('elevator'), observation, follow_goal('person')])
        self.assertEqual(self.finish_navigation('elevator')['status'], 'completed')
        old = self.observation('a')
        self.nav.state['pose'] = copy.deepcopy(old.record['base_pose'])
        result = self.session.call('check_goal', _context=self.session.context(), goal_id='inspect',
            observation_id=old.record['observation_id'], semantic_result='satisfied', evidence='门打开')
        self.assertEqual(result['reason'], 'read_current_rgb_after_stage_entry')
        self.nav.tick()
        current = self.observation('a')
        self.nav.state['pose'] = copy.deepcopy(current.record['base_pose'])
        kwargs = dict(goal_id='inspect', observation_id=current.record['observation_id'], evidence='看到门')
        self.assertEqual(self.session.call('check_goal', _context=self.session.context(),
                         semantic_result='unknown', **kwargs)['status'], 'unknown')
        self.assertEqual(self.session.call('check_goal', _context=self.session.context(),
                         semantic_result='satisfied', **kwargs)['status'], 'completed')
        self.assertIsNone(self.session.observation)
        self.assertEqual(self.session.prompt()['current_state']['next_goal_id'], 'person')
        self.assertIsNotNone(self.session.task_goals.goals[1]['completion']['semantic']['observation_binding'])

    def test_follow_finish_and_completion_keep_delayed_visual_source(self):
        self.session.call('record_task', goals=[follow_goal('person')])
        obs = self.observation('a')
        from decision.vlm.t2.target import reference
        ref,_,_=reference(obs,0,'目标',task_id=self.session.state['task_id'],revision=1,goal_id='person')
        self.session.follow_reference=ref
        requirement=self.session.task_goals.current('person')['requirement']
        started=self.session.skill.start_follow('person',ref,1,requirement)
        self.assertEqual(started['status'],'accepted')
        self.session.task_goals.current('person')['selected']=dict(handle=copy.deepcopy(started['handle']),
            follow_reference_id=ref['reference_id'],pose=None,orientation_source=None,view_id=None)
        self.session.tick()
        other=self.observation('unrelated')
        self.assertEqual(self.session.call('finish_local_task',_context=self.session.context(),goal_id='person',
            observation_id=other.record['observation_id'],evidence='other person')['reason'],
            'follow_target_not_identified_in_observed_rgb')
        obs = self.observation('a')
        self.nav.state['follow_status']['target_generation']=8
        self.assertEqual(self.session.call('finish_local_task',_context=self.session.context(),goal_id='person',
            observation_id=obs.record['observation_id'],evidence='reused track ID')['reason'],
            'follow_target_not_identified_in_observed_rgb')
        self.nav.state['follow_status']['target_generation']=7
        self.assertEqual(self.session.call('finish_local_task',_context=self.session.context(),goal_id='person')['status'],'refused')
        context = self.session.context()
        self.nav.t += 4
        self.nav.state['stamp_s'] = 10 + self.nav.t
        self.assertTrue(self.session.valid_context(context))
        self.assertEqual(self.session.call('finish_local_task', _context=context, goal_id='person',
            observation_id=obs.record['observation_id'], evidence='目标已到达')['status'], 'stopping')
        self.nav.state.update(status='stopped', stopped=True, stop_observation=True)
        self.session.tick()
        self.nav.tick()
        obs = self.observation('a')
        self.nav.state['pose'] = copy.deepcopy(obs.record['base_pose'])
        context = self.session.context()
        self.nav.t += 4
        self.nav.state['stamp_s'] = 10 + self.nav.t
        self.assertTrue(self.session.valid_context(context))
        result=self.session.call('check_goal', _context=context, goal_id='person',
            observation_id=obs.record['observation_id'], semantic_result='satisfied', evidence='位置符合要求')
        self.assertEqual(result['status'],'completed')
        semantic=self.session.task_goals.goals[0]['completion']['semantic']['after_stop']
        self.assertGreater(semantic['observation_age_s'],3.)
        self.assertFalse(semantic['current_scene_verified'])

    def test_reid_completion_requires_an_appearance_match_in_the_action_frame(self):
        from decision.agent.adapters.runtime import follow_observation

        self.session.record_task([follow_goal('person')])
        ref = self.select_follow()
        self.session.start_local_task('person', 'follow', reference_id=ref)
        self.session.tick()
        follow = self.nav.state['follow_status']
        call = follow['handle']['call_id']
        _, arrays, association, scene = frame(self.nav.state['stamp_s'])
        rgb_stamp = association['image_input']['rgb_stamp_ns']
        for candidate, owner, accepted, eligible in (
            (None, call, rgb_stamp, False), (1, call, rgb_stamp, False),
            (0, 'old_call', rgb_stamp, False), (0, call, rgb_stamp-1, False),
            (0, call, rgb_stamp+1, True),
        ):
            with self.subTest(candidate=candidate, owner=owner, accepted=accepted):
                follow['visual_stamp_ns'] = accepted
                obs = follow_observation(scene, arrays['rgb'], association, None, None,
                    reid_observation=dict(confirmed_candidate_id=candidate, call_id=owner))
                self.nav.observe = lambda: obs
                self.session.call('observe_scene')
                facts = self.session.prompt()['current_state']['completion_evidence']
                self.assertEqual(facts['observed_follow_target'] is not None, eligible)
                if not eligible:
                    result = self.session.call('complete_subtask', _context=self.session.context(),
                                               goal_id='person', evidence='画面中有人举手')
                    self.assertIn('current_follow_target', result['missing'])

    def test_agent_tool_loop_completes_idle_observation_from_new_image(self):
        self.nav.state.update(idle_stop_observation=True, stopped=True, pose=[1.33,1.67,0.])
        self.nav.observe=lambda:candidate_observation(self.nav.state['stamp_s'], 'a')
        goal=dict(goal_id='inspect',kind='skill',stage_type='observation',target_id='',description='观察门')
        def work(payload, observation, spatial_view):
            current=payload['current_state']
            if not current['requirements_registered']:
                return reply('record_task',goals=[goal])
            if current['next_goal_id'] is not None:
                if observation is None:
                    return reply('observe_scene')
                return reply('complete_subtask',goal_id='inspect',evidence='看到门')
            self.fail('Unexpected second completion request')
        actor=AgentLoop(self.session,work)
        try:
            for _ in range(16):
                actor.tick()
                if actor.model.thread is not None:
                    actor.model.thread.join(2)
                if self.session.state['status']=='succeeded':break
            self.assertEqual(self.session.state['status'],'succeeded')
            self.assertTrue(self.session.task_goals.finished())
        finally:actor.close()
