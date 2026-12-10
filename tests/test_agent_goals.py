"""Indoor goal contracts and spatial input; synthetic fixtures, no live model."""
import copy
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
import httpx
import numpy as np
from PIL import Image
from decision.agent import CONFIG_DIR
from decision.agent.core.model import Model
from decision.agent.core.session import AgentSession
from decision.agent.core.store import Budget, Store
from decision.agent.core.tasks import inside
from decision.agent.passage_site import NORTH_DOOR_ID, NORTH_DOOR_LOCALIZATION_MAP_ID, NORTH_DOOR_MAP_SNAPSHOT_ID, RIDGE_ID
from decision.agent.tools.observations import Observation
from decision.agent.tools.places import Catalog
from perception.environment.context import fingerprint
from tests.test_agent import ScriptedFeedback, point_goal, navigate, query_map
from tests.test_agent_conversation import wire


def stitched_catalog(base):
    door = dict(place_id=NORTH_DOOR_ID, name='北门', reference='base_link',
                status='manual_annotation', pose=[8.36, 16.37])
    dining = dict(place_id='p-02-3', name='食堂门', reference='base_link',
                  status='manual_annotation', pose=[-13.74, 64.21])
    ridge = dict(region_id=RIDGE_ID, name='地面凸起',
                 polygon=[[6.1581, 50.53929], [7.85956, 51.36217], [7.74636, 51.59623], [6.0449, 50.77335]])
    junction = dict(region_id='a-04-1', name='路口1', polygon=[[5., 49.], [9., 49.], [9., 52.], [5., 52.]])
    return Catalog(dict(base.value, places=[door, dining], regions=[ridge, junction], floor_id='floor1', frame_id='map',
                        scope='development_prior', map_snapshot_id=NORTH_DOOR_MAP_SNAPSHOT_ID,
                        localization_map_id=NORTH_DOOR_LOCALIZATION_MAP_ID))


def passage(goal_id, target_id, **options):
    return dict(goal_id=goal_id, stage='assisted_passage', description=goal_id, target=dict(id=target_id), **options)


class IndoorGoalTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.store = Store(self.root/'session.sqlite')
        self.catalog = Catalog.load(CONFIG_DIR/'simulation.json')
        self.nav = ScriptedFeedback()
        self.session = AgentSession('Synthetic indoor instruction',self.catalog,self.nav,self.store)

    def tearDown(self):
        self.store.close()
        self.temp.cleanup()

    def select(self, goal, pose, source='semantic'):
        self.session.call('record_task',goals=[goal])
        view_id = query_map(self.session)
        return self.session.call('navigate',goal_id=goal['goal_id'],pose=pose,view_id=view_id,orientation_source=source)

    def rgb(self, stamp=None):
        stamp = self.nav.state['stamp_s'] if stamp is None else stamp
        pixels = np.zeros((12,16,3),np.uint8)
        buffer = io.BytesIO();Image.fromarray(pixels).save(buffer,format='PNG')
        image = buffer.getvalue()
        r = dict(observation_id='unit-rgb-'+str(stamp),stamp_s=stamp,clock_domain=self.nav.clock_domain,
            local_identity=[self.nav.state[k] for k in ('session_id','generation','frame_id')],
            scene_binding='unit-scene',localization_status='valid',base_pose=self.nav.state['pose'],map_base_pose=None,
            pose_reference='base_link',geometry_reference='synthetic_fixture',map_binding=None,
            geometry=dict(status='valid',stamp_s=stamp),people=dict(status='missing',count=None),
            scope='synthetic_visual_input_not_accuracy_evidence',
            rgb=dict(status='valid',stamp_s=stamp-.05,age_s=.05,encoded_sha256=hashlib.sha256(image).hexdigest(),
                     pixel_sha256=hashlib.sha256(pixels.tobytes()).hexdigest(),shape=list(pixels.shape)),source={'kind':'unit_fixture'})
        r['input_fingerprint'] = fingerprint(r)
        return Observation(r,image).verify()

    def arrived(self):
        self.nav.arrive()
        self.session.tick()

    def test_point_heading_is_chosen_by_model_without_implicit_annotation_yaw(self):
        result = self.select(point_goal('elevator'),[5,4,.71],'autonomous')
        self.assertEqual(result['status'],'accepted')
        selected = self.session.task_goals.goals[0]['selected']
        self.assertEqual(selected['pose'],[5,4,.71])
        self.assertEqual(selected['orientation_source'],'autonomous')
        self.assertNotIn('required_yaw',selected['requirement'])

    def test_region_accepts_continuous_pose_without_candidates_or_snapping(self):
        pose = [6.837,4.173,.037]
        result = self.select(dict(goal_id='r',stage='region',target=dict(id='lobby_area'),description='到大厅中央'),pose)
        self.assertEqual(result['status'],'accepted')
        self.assertEqual(self.nav.target_pose,pose)
        self.assertEqual(self.session.task_goals.goals[0]['selected']['pose'],pose)
        self.arrived()
        self.assertEqual(self.session.call('check_goal',goal_id='r')['status'],'completed')

    def test_only_the_linked_north_door_approach_has_a_waiting_area(self):
        catalog = stitched_catalog(self.catalog)
        self.nav.scope = 'live'
        self.nav.state.update(localization_status='valid', origin_frame_id='map',
                              origin_pose=[9., 19.17, 1.57], map_binding=dict(valid=True))
        session = AgentSession('出北门，在门外约五米停留，再返回楼内', catalog, self.nav, self.store)
        crossing = dict(goal_id='out', stage='assisted_passage', description='出门',
                        target=dict(id=NORTH_DOOR_ID), exit_side='outside')
        stop = dict(goal_id='stop', stage='reference', description='距门约五米停车', target=dict(id=NORTH_DOOR_ID))
        back = dict(crossing, goal_id='back', description='进门', exit_side='inside')
        stages = session.task_goals.record([crossing, stop, back])
        self.assertEqual([g.get('assisted_passage_for') for g in stages], ['out', None, None, 'back', None])
        feedback = self.nav.snapshot()
        self.assertIsNone(session._passage_waiting_area(stages[2], feedback))
        self.assertEqual(session._passage_waiting_area(stages[3], feedback)['current_side'], 'outside')

    def test_follow_passage_requires_supported_map_mode_and_explicit_continuation(self):
        from decision.agent.core.tasks import TaskGoals
        catalog = stitched_catalog(self.catalog)
        accepted = ('跟着穿红衣的人去食堂，路口 １由我用手柄通过，过去后继续跟着他',
                    '跟着穿红衣的人，过路口1后继续跟着他')
        refused = ('跟他到路口1，过后我自己导航到食堂',
                   '跟到路口1，不要过去',
                   '过路口1后继续跟另一个人',
                   '跟红衣人物到路口1，手柄通过后继续跟着穿蓝衣的人',
                   '路口1有护线槽，绕道后从北门过了再继续跟他',
                   '跟他去食堂，过北门后继续跟着他')
        for instruction in (*accepted, *refused):
            with self.subTest(instruction=instruction):
                goal = dict(goal_id='person', stage='follow', description=instruction,
                            follow_passage=dict(target_id=RIDGE_ID, instruction_quote=instruction))
                task = TaskGoals(catalog, follow_passage_enabled=True)
                if instruction in accepted:
                    task.record([goal], user_messages=[instruction])
                    self.assertEqual(len(task.goals), 1)
                    self.assertEqual(task.goals[0]['requirement']['follow_passage'], goal['follow_passage'])
                    for unsupported in (TaskGoals(catalog), TaskGoals(self.catalog, follow_passage_enabled=True)):
                        with self.assertRaisesRegex(ValueError, 'requires live OSNet'):
                            unsupported.record([goal], user_messages=[instruction])
                    with self.assertRaisesRegex(ValueError, 'verbatim'):
                        TaskGoals(catalog, follow_passage_enabled=True).record([goal],
                                                                               user_messages=['只跟随红衣人物'])
                else:
                    with self.assertRaisesRegex(ValueError, 'verbatim'):
                        task.record([goal], user_messages=[instruction])

    def test_prompt_advertises_follow_passage_only_on_the_supported_map(self):
        self.nav.scope = 'live'
        self.nav.follow_passage_enabled = True
        for catalog, available in ((self.catalog, False), (stitched_catalog(self.catalog), True)):
            with self.subTest(available=available):
                session = AgentSession('过路口1后继续跟着红衣人', catalog, self.nav, self.store)
                self.assertIs(session.prompt()['current_state']['follow_passage_available'], available)

    def start_stitched_follow(self):
        from navigation.planning.footprint import VehicleGeometry
        from tests.test_follow_recovery import candidate_observation

        nav = self.nav
        nav.scope = 'live'
        nav.follow_passage_enabled = True
        nav.geometry = VehicleGeometry([[-.5, -.3], [.5, -.3], [.5, .3], [-.5, .3]], np.eye(4),
                                       source='unit_fixture', assumed=False)
        nav.take_over_follow_passage = Mock()
        nav.cancel_follow_passage = Mock()
        nav.clear_passage_target = Mock()
        nav.check_route = Mock(return_value=dict(proposal_allowed=True))
        nav.start_follow = Mock(side_effect=lambda intent, handle: dict(accepted=True, handle=handle))
        nav.resume_follow_passage = Mock(side_effect=lambda old, new: dict(accepted=True, handle=new))
        obs = candidate_observation(10., mapped=True)
        nav.observe = lambda: obs
        nav.clock_domain = 'synthetic'
        nav.state.update(scope='live', clock_domain=nav.clock_domain, localization_status='valid',
                         origin_frame_id='map', origin_pose=[8., 48.6, 0.], map_binding=obs.record['map_binding'],
                         goal_idle=False, chassis_state='armed', chassis_status_fresh=True, chassis_arm_revision=4,
                         stop_measurement_stamp_s=10., idle_stop_observation=False)
        nav.state.update(zip(('session_id', 'generation', 'frame_id'), obs.record['local_identity']))
        instruction = '跟着穿红衣的人去食堂，路口1由我用手柄通过，过去后继续跟着他'
        session = AgentSession(instruction, stitched_catalog(self.catalog), nav, self.store)
        result = session.call('record_task', goals=[dict(goal_id='f', stage='follow', description=instruction,
            follow_passage=dict(target_id=RIDGE_ID, instruction_quote=instruction))])
        self.assertEqual(result['status'], 'recorded', result)
        session.call('observe_scene')
        selected = session.call('select_follow_target', _context=session.context(), goal_id='f',
                                observation_id=obs.record['observation_id'], candidate_id=0,
                                target_description='红衣人物')
        self.assertEqual(selected['status'], 'selected', selected)
        reference_id = selected['reference_id']
        result = session.call('start_local_task', goal_id='f', task_type='follow', reference_id=reference_id)
        self.assertEqual(result['status'], 'accepted', result)
        old = result['handle']
        report = dict(phase='ready', target_id=RIDGE_ID, exit_side='northwest',
                      reference_id=reference_id, stamp_s=10.)
        nav.state.update(handle=old, status='running', follow_status=dict(handle=old, status='running', passage=report))
        return nav, session, old, report

    def test_follow_passage_retains_selected_person_and_resumes_after_full_clearance_and_rearm(self):
        from decision.agent.core.assisted_passage import operator_status
        from decision.agent.tools.navigation import IntentRejected

        nav, session, old, report = self.start_stitched_follow()
        reference_id = report['reference_id']
        self.assertEqual(nav.start_follow.call_args.args[0]['follow_passage'], dict(target_id=RIDGE_ID))
        self.assertEqual(session.finish_local_task('f')['reason'], 'awaiting_local_follow_passage_handoff')
        self.assertEqual(session.start_local_task('f', 'follow', reference_id='different')['reason'],
                         'follow_passage_requires_original_person')
        report['reference_id'] = 'different'
        session.tick()
        nav.take_over_follow_passage.assert_not_called()
        report['reference_id'] = reference_id
        report['stamp_s'] = 9.
        session.tick()
        nav.take_over_follow_passage.assert_not_called()
        report['stamp_s'] = 10.2
        session.tick()
        nav.take_over_follow_passage.assert_called_once_with(old)
        self.assertEqual(session.state['status'], 'waiting_passage')
        self.assertEqual(session.state['assisted_passage']['phase'], 'releasing')

        nav.state.update(chassis_state='disarmed', chassis_arm_revision=5, goal_idle=True, stop_measurement_stamp_s=10.3)
        session.tick()
        self.assertEqual(session.state['assisted_passage']['phase'], 'releasing')
        report['phase'] = 'observing'
        nav.state['follow_status']['status'] = 'observing_passage'
        nav.state['follow_passage_observer'] = old['call_id']
        session.tick()
        self.assertEqual(session.state['assisted_passage']['phase'], 'waiting')

        nav.state.update(origin_pose=[6.85, 51.28, 0.], stop_measurement_stamp_s=10.5)
        session.tick()
        self.assertIsNone(session.state['assisted_passage']['ready_arm_revision'])
        nav.state.update(origin_pose=[5.8, 53.4, 0.], stopped=False, stop_measurement_stamp_s=10.6)
        session.tick()
        self.assertIsNone(session.state['assisted_passage']['ready_arm_revision'])
        nav.state.update(stopped=True, stop_measurement_stamp_s=10.7)
        session.tick()
        self.assertIsNone(session.state['assisted_passage']['ready_arm_revision'])
        report['exit_stop_stamp_s'] = 10.7
        session.tick()
        self.assertIn('自动继续跟随同一人', operator_status(session, nav.snapshot())['operator_instruction'])
        nav.state.update(chassis_state='armed', chassis_arm_revision=6, idle_stop_observation=True)
        session.tick()
        nav.resume_follow_passage.assert_not_called()
        nav.resume_follow_passage.side_effect = IntentRejected('follow_passage_resume_observation_pending')
        nav.state['stop_measurement_stamp_s'] = 10.9
        session.tick()
        self.assertEqual(nav.resume_follow_passage.call_count, 1)
        session.tick()
        self.assertEqual(nav.resume_follow_passage.call_count, 1)
        nav.resume_follow_passage.side_effect = lambda old_handle, new: dict(accepted=True, handle=new)
        nav.state['stop_measurement_stamp_s'] = 11.1
        session.tick()
        stage = session.task_goals.goals[0]
        new = stage['selected']['handle']
        self.assertEqual(nav.resume_follow_passage.call_args.args, (old, new))
        self.assertNotEqual(old['call_id'], new['call_id'])
        self.assertEqual(old['task_goal_binding'], new['task_goal_binding'])
        self.assertEqual(stage['follow_passage_proof']['reference_id'], reference_id)
        self.assertEqual(stage['follow_passage_proof']['resumed_arm_revision'], 6)
        self.assertEqual(stage['status'], 'pending')
        self.assertEqual(session.state['status'], 'waiting_navigation')
        self.assertNotIn('assisted_passage', session.state)

    def test_cancel_follow_passage_uses_original_handle_and_waits_for_observer_retirement(self):
        nav, session, old, report = self.start_stitched_follow()
        session.tick()
        report['phase'] = 'observing'
        nav.state['follow_status']['status'] = 'observing_passage'
        nav.state.update(chassis_state='disarmed', goal_idle=True, stop_measurement_stamp_s=10.2,
                         follow_passage_observer=old['call_id'])
        session.tick()
        session.event('cancel')
        nav.state.update(chassis_state='armed', idle_stop_observation=True, origin_pose=[5.8, 53.4, 0.],
                         stop_measurement_stamp_s=10.3)
        session.tick()
        session.tick()
        nav.cancel_follow_passage.assert_called_once_with(old)
        nav.resume_follow_passage.assert_not_called()
        self.assertEqual(session.state['status'], 'stopping')
        nav.state.update(follow_passage_observer=None, follow_status=None)
        session.tick()
        self.assertEqual(session.state['status'], 'cancelled')
        self.assertNotIn('assisted_passage', session.state)
        self.assertIsNone(session.skill.record['handle'])

    def test_follow_passage_retries_known_takeover_refusal_and_holds_observer_while_paused(self):
        from decision.agent.core.assisted_passage import operator_status
        from decision.agent.tools.navigation import IntentRejected

        nav, session, old, report = self.start_stitched_follow()
        nav.take_over_follow_passage.side_effect = [
            IntentRejected('follow_passage_takeover_observation_pending'), None]
        session.tick()
        session.tick()
        self.assertEqual(nav.take_over_follow_passage.call_count, 1)
        nav.state['stop_measurement_stamp_s'] = 10.2
        session.tick()
        self.assertEqual(nav.take_over_follow_passage.call_count, 2)
        report['phase'] = 'observing'
        nav.state['follow_status']['status'] = 'observing_passage'
        nav.state.update(chassis_state='disarmed', goal_idle=True, stop_measurement_stamp_s=10.3,
                         follow_passage_observer=old['call_id'])
        session.tick()
        session.event('pause')
        stamp = nav.state['stamp_s']
        session.tick()
        self.assertGreater(nav.state['stamp_s'], stamp)
        self.assertEqual(session.state['status'], 'paused')
        nav.state.update(follow_status=dict(handle=old, status='preempted'), follow_passage_observer=None, stopped=False)
        session.tick()
        self.assertIn('已中断', operator_status(session, nav.snapshot())['operator_instruction'])
        nav.cancel_follow_passage.assert_not_called()
        nav.state['stopped'] = True
        session.tick()
        nav.resume_follow_passage.assert_not_called()
        self.assertEqual(session.state['status'], 'needs_clarification')

    def test_follow_passage_reconciles_lost_takeover_ack_without_duplicate_command(self):
        nav, session, old, report = self.start_stitched_follow()
        nav.take_over_follow_passage.side_effect = OSError('connection lost')
        session.tick()
        nav.state['stop_measurement_stamp_s'] = 10.2
        session.tick()
        nav.take_over_follow_passage.assert_called_once_with(old)
        report['phase'] = 'observing'
        nav.state['follow_status']['status'] = 'observing_passage'
        nav.state.update(chassis_state='disarmed', goal_idle=True, follow_passage_observer=old['call_id'])
        session.tick()
        self.assertEqual(session.state['assisted_passage']['phase'], 'waiting')

    def test_ridge_handoff_waits_for_body_clearance_and_rearm_then_finishes_return_disarmed(self):
        from decision.agent.core.assisted_passage import operator_status
        from navigation.planning.footprint import VehicleGeometry

        catalog = stitched_catalog(self.catalog)
        self.nav.scope = 'live'
        self.nav.geometry = VehicleGeometry([[-.5, -.3], [.5, -.3], [.5, .3], [-.5, .3]], np.eye(4),
                                            source='unit_fixture', assumed=False)
        self.nav.clear_passage_target = Mock()
        self.nav.release_passage_execution = Mock()
        self.nav.state.update(localization_status='valid', origin_frame_id='map', origin_pose=[8., 48.6, 0.],
                              map_binding=dict(valid=True), goal_idle=True, chassis_state='armed',
                              chassis_status_fresh=True, chassis_arm_revision=4, stop_measurement_stamp_s=10.,
                              idle_stop_observation=True)
        session = AgentSession('过地面凸起后返回', catalog, self.nav, self.store)
        stages = session.task_goals.record([passage('out', RIDGE_ID), passage('back', RIDGE_ID)])
        out_wait, _, back_wait, _ = stages
        area = session._passage_waiting_area(out_wait, self.nav.snapshot())
        self.assertEqual(area['current_side'], 'southeast')
        session._complete_stage(out_wait['requirement']['goal_id'], {}, {}, {})
        session.tick()
        self.nav.release_passage_execution.assert_called_once()
        self.assertEqual(session.state['assisted_passage']['phase'], 'releasing')
        self.nav.state.update(chassis_state='disarmed', idle_stop_observation=False, stop_measurement_stamp_s=10.1)
        session.tick()
        self.assertEqual(session.state['assisted_passage']['phase'], 'waiting')
        self.nav.state.update(origin_pose=[6.85, 51.28, 0.], stop_measurement_stamp_s=10.2)
        session.tick()
        self.assertIsNone(session.state['assisted_passage']['ready_arm_revision'])
        self.nav.state.update(origin_pose=[5.8, 53.4, 0.], stopped=False, stop_measurement_stamp_s=10.3)
        session.tick()
        self.assertIsNone(session.state['assisted_passage']['ready_arm_revision'])
        self.nav.state.update(stopped=True, stop_measurement_stamp_s=10.35, chassis_state='unavailable',
                              chassis_status_fresh=False, chassis_reason='chassis_serial_reconnecting')
        session.tick()
        self.assertEqual(session.state['assisted_passage']['phase'], 'waiting')
        self.assertIsNone(session.state['assisted_passage']['ready_arm_revision'])
        self.assertIn('正在重连', operator_status(session, self.nav.snapshot())['operator_instruction'])
        self.nav.state.update(chassis_state='disarmed', chassis_status_fresh=True, chassis_reason=None)
        self.nav.state.update(stopped=True, stop_measurement_stamp_s=10.4)
        session.tick()
        self.assertEqual(session.state['assisted_passage']['ready_arm_revision'], 4)
        self.assertEqual(session.state['status'], 'waiting_passage')
        self.nav.state.update(chassis_state='armed', chassis_arm_revision=5, idle_stop_observation=True,
                              stop_measurement_stamp_s=10.5)
        self.assertIn('已重新使能', operator_status(session, self.nav.snapshot())['operator_instruction'])
        session.tick()
        self.assertEqual(session.state['status'], 'ready')
        self.assertEqual(session.task_goals.goals[1]['completion']['proof']['resumed_arm_revision'], 5)
        area = session._passage_waiting_area(back_wait, self.nav.snapshot())
        self.assertEqual(area['current_side'], 'northwest')
        session._complete_stage(back_wait['requirement']['goal_id'], {}, {}, {})
        session.tick()
        self.nav.state.update(chassis_state='disarmed', idle_stop_observation=False, stop_measurement_stamp_s=10.7)
        session.tick()
        self.nav.state.update(origin_pose=[8., 48.6, 0.], stop_measurement_stamp_s=10.8)
        session.tick()
        self.assertEqual(session.state['status'], 'succeeded')
        self.assertEqual(session.task_goals.goals[-1]['completion']['proof']['target_id'], RIDGE_ID)
        self.assertIsNone(session.task_goals.goals[-1]['completion']['proof']['resumed_arm_revision'])

    def test_registered_dining_route_through_junction_one_requires_ridge_for_historical_reuse(self):
        from decision.agent.core.reuse import verify_registered_task
        from decision.agent.core.tasks import TaskGoals

        catalog = stitched_catalog(self.catalog)
        junction = dict(goal_id='junction', stage='region', description='过路口1', target=dict(id='a-04-1'))
        dining = dict(goal_id='dining', stage='point', description='到食堂门', target=dict(id='p-02-3'))
        assets = {'floor1': dict(frame_id='map', localization_map_id=NORTH_DOOR_LOCALIZATION_MAP_ID,
                                 global_binding={'fixture': True}, annotations=catalog.annotations())}
        plan = dict(initial_floor='floor1', assets=assets, instruction='出北门经路口1到食堂门', clarifications=[])
        old = [passage('door', NORTH_DOOR_ID, exit_side='outside'), junction, dining]
        current = [*old[:2], passage('ridge', RIDGE_ID), dining]
        with self.assertRaisesRegex(ValueError, '缺少地面凸起人工通行'):
            TaskGoals(catalog).record(old)
        goals = TaskGoals(catalog).record(current)
        self.assertEqual([goal['requirement']['goal_id'] for goal in goals],
                         ['p-02-2-waiting-area', 'door', 'junction', 'a-06-waiting-area', 'ridge', 'dining'])
        stored = [goal['requirement'] for goal in goals]
        self.assertEqual(TaskGoals(catalog).record(stored), goals)
        legacy = [dict(stored[0], goal_id='north-door-waiting-area-2'), *stored[1:]]
        legacy_goals = TaskGoals(catalog).record(legacy)
        self.assertEqual([goal['requirement'] for goal in legacy_goals], legacy)
        self.assertEqual(legacy_goals[0]['assisted_passage_for'], 'door')
        with patch('decision.agent.core.reuse.catalog_assets', return_value=assets):
            with self.assertRaisesRegex(ValueError, '缺少地面凸起人工通行'):
                verify_registered_task(dict(plan, goals=old), {'floor1': catalog}, 'floor1')
            self.assertEqual(verify_registered_task(dict(plan, goals=stored), {'floor1': catalog}, 'floor1'), assets)
            self.assertEqual(verify_registered_task(dict(plan, goals=legacy), {'floor1': catalog}, 'floor1'), assets)
            self.assertEqual(verify_registered_task(dict(plan, goals=[dining]), {'floor1': catalog}, 'floor1'), assets)
        for invalid in (dict(junction, target=dict(id=RIDGE_ID)), passage('ridge', RIDGE_ID, exit_side='outside')):
            with self.assertRaises(ValueError):
                TaskGoals(catalog).record([invalid])

    def test_final_live_passage_can_wait_for_continue_while_disarmed(self):
        from navigation.planning.footprint import VehicleGeometry

        catalog = stitched_catalog(self.catalog)
        self.nav.scope = 'live'
        self.nav.geometry = VehicleGeometry([[-.5, -.3], [.5, -.3], [.5, .3], [-.5, .3]], np.eye(4),
                                            source='unit_fixture', assumed=False)
        self.nav.clear_passage_target = Mock()
        self.nav.state.update(localization_status='valid', origin_frame_id='map', origin_pose=[8., 48.6, 0.],
                              map_binding=dict(valid=True), goal_idle=True, chassis_state='disarmed',
                              chassis_status_fresh=True, chassis_arm_revision=4, stop_measurement_stamp_s=10.)
        quote = '停稳后等我说继续'
        session = AgentSession(f'通过地面凸起，{quote}', catalog, self.nav, self.store)
        waiting, _ = session.task_goals.record(
            [passage('ridge', RIDGE_ID, conditions=dict(wait_after=quote))],
            user_messages=[session.state['instruction']])
        session._complete_stage(waiting['requirement']['goal_id'], {}, {}, {})
        session.tick()
        self.nav.state.update(origin_pose=[5.8, 53.4, 0.], stop_measurement_stamp_s=10.1)
        session.tick()
        self.assertEqual(session.state['status'], 'waiting_user')
        session.tick()
        self.assertEqual(session.state['status'], 'waiting_user')
        self.assertFalse(session.skill.record['context_lost'])
        session.event('continue')
        self.assertEqual(session.state['status'], 'succeeded')

    def test_manual_handoff_waits_for_preview_clear_before_finishing(self):
        from navigation.planning.footprint import VehicleGeometry

        catalog = stitched_catalog(self.catalog)
        self.nav.scope = 'manual'
        self.nav.geometry = VehicleGeometry([[-.5, -.3], [.5, -.3], [.5, .3], [-.5, .3]], np.eye(4),
                                            source='unit_fixture', assumed=False)
        self.nav.clear_passage_target = Mock()
        control = dict(manual_preview={'owner': 'unit-preview'})
        self.nav.value = {'control': control}
        self.nav.state.update(localization_status='valid', origin_frame_id='map', origin_pose=[8., 48.6, 0.],
                              map_binding=dict(valid=True), stop_measurement_stamp_s=10.)
        session = AgentSession('通过地面凸起', catalog, self.nav, self.store)
        waiting, _ = session.task_goals.record([passage('ridge', RIDGE_ID)])
        session._complete_stage(waiting['requirement']['goal_id'], {}, {}, {})
        session.tick()
        self.assertEqual(session.state['assisted_passage']['phase'], 'releasing')
        self.nav.clear_passage_target.assert_not_called()
        control['manual_preview'] = None
        session.tick()
        self.assertEqual(session.state['assisted_passage']['phase'], 'waiting')
        self.nav.state['origin_pose'] = [5.8, 53.4, 0.]
        session.tick()
        self.assertEqual(session.state['status'], 'waiting_passage')
        self.nav.state['stop_measurement_stamp_s'] = 10.4
        session.tick()
        self.assertEqual(session.state['status'], 'succeeded')

    def test_semantic_reference_allows_a_free_pose_but_needs_post_arrival_evidence(self):
        goal=dict(goal_id='near',kind='reference',target_id='front_window',description='Stop by the window',
                  semantic_conditions=['The chosen stopping place is by the window'])
        pose=[5.,4.,0.]
        result=self.select(goal,pose)
        self.assertEqual(result['status'],'accepted')
        self.assertEqual(self.nav.target_pose,pose)
        self.arrived()
        self.assertEqual(self.session.call('check_goal',goal_id='near')['status'],'needs_semantic_evidence')
        self.session.tick()
        self.session.observation=self.rgb()
        checked=self.session.call('check_goal',goal_id='near',observation_id=self.session.observation.record['observation_id'],
            semantic_result='satisfied',evidence='Synthetic window visible',_context=self.session.context(),review_result='satisfied',review_evidence='Synthetic task review')
        self.assertEqual(checked['status'],'completed')
        self.assertFalse(checked['real_robot_success'])

    def test_named_reference_without_radius_needs_fresh_map_review(self):
        goal=dict(goal_id='near',kind='reference',target_id='front_window',description='By window')
        self.assertEqual(self.select(goal,[5.,4.,0.])['status'],'accepted')
        self.arrived()
        self.assertEqual(self.session.call('check_goal',goal_id='near')['reason'],'review_proximity_on_the_post_arrival_map')
        original=self.nav.spatial_inputs
        self.nav.spatial_inputs=lambda:dict(original(),pose=self.nav.state['pose'],stamp_s=self.nav.state['stamp_s'])
        query_map(self.session)
        result=self.session.call('check_goal',goal_id='near',_context=self.session.context(),
                                 review_result='satisfied',review_evidence='Fixture map shows the stop next to the window')
        self.assertEqual(result['status'],'completed')
        self.assertEqual(result['semantic']['reference']['target_id'],'front_window')

    def test_reference_does_not_complete_when_actual_pose_misses_selected_point(self):
        goal=dict(goal_id='near',kind='reference',target_id='front_window',description='Stop by window',
                  semantic_conditions=['Near the window'])
        self.assertEqual(self.select(goal,[5.,4.,0.])['status'],'accepted')
        self.arrived();self.nav.state['pose']=[6.,4.,0.]
        result=self.session.call('check_goal',goal_id='near')
        self.assertEqual(result['status'],'not_met')
        self.assertFalse(result['checks']['selected_position_met'])

    def test_explicit_point_id_and_yaw_resolve_without_borrowing_annotation_yaw(self):
        self.session.call('record_task',goals=[point_goal('elevator')])
        view_id=query_map(self.session)
        refused=self.session.call('navigate',goal_id='elevator',pose=[5.1,4,.71],
            view_id=view_id,orientation_source='autonomous')
        self.assertEqual(refused['reason'],'use_registered_annotation_point')
        result=self.session.call('navigate',goal_id='elevator',point_id='elevator',yaw=.71,
            view_id=view_id,orientation_source='autonomous')
        self.assertEqual(result['status'],'accepted')
        self.assertEqual(self.nav.target_pose,[5,4,.71])
        self.assertEqual(self.session.task_goals.goals[0]['selected']['selected_point_id'],'elevator')

    def test_named_point_without_yaw_keeps_exact_annotated_xy(self):
        self.session.call('record_task',goals=[point_goal('elevator')])
        result=self.session.call('navigate',goal_id='elevator',point_id='elevator',
                                 view_id=query_map(self.session))
        self.assertEqual(result['status'],'accepted')
        self.assertEqual(self.nav.target_pose,[5,4])

    def test_navigate_rejects_ambiguous_pose_forms(self):
        from decision.agent.tools.framework import validate_call
        import jsonschema
        common=dict(goal_id='g',view_id='v',orientation_source='autonomous')
        for extra in ({},{'point_id':'elevator'},{'pose':[5,4,0],'yaw':0},
                      {'pose':[5,4,0],'point_id':'elevator','yaw':0}):
            with self.assertRaises(jsonschema.ValidationError):
                validate_call(dict(tool='navigate',arguments=dict(common,**extra)))

    def test_required_yaw_is_checked_and_never_repaired(self):
        goal = dict(point_goal('elevator'),required_yaw=.4)
        self.session.call('record_task',goals=[goal])
        view_id=query_map(self.session)
        missing=self.session.call('navigate',goal_id='elevator',point_id='elevator',view_id=view_id)
        self.assertEqual(missing['reason'],'heading_required_for_current_goal')
        result=self.session.call('navigate',goal_id='elevator',pose=[5,4,1.4],view_id=view_id,orientation_source='user')
        self.assertEqual(result['status'],'refused')
        self.assertFalse(result['checks']['required_yaw_met'])
        self.assertIsNone(self.session.skill.record['handle'])
        self.assertIsNone(self.session.task_goals.goals[0]['selected'])

    def test_facing_named_point_allows_semantic_heading_and_needs_current_judgement(self):
        result = self.select(dict(point_goal('elevator'),facing='front_window'),[5,4,1.57])
        self.assertEqual(result['status'],'accepted')
        self.assertEqual(self.nav.target_pose,[5,4,1.57])
        self.arrived()
        self.assertEqual(self.session.call('check_goal',goal_id='elevator')['reason'],
                         'read_a_fresh_post_arrival_map_then_judge_facing')
        original=self.nav.spatial_inputs
        self.nav.spatial_inputs=lambda:dict(original(),pose=self.nav.state['pose'],stamp_s=self.nav.state['stamp_s'])
        query_map(self.session)
        result=self.session.call('check_goal',goal_id='elevator',facing_result='satisfied',
            facing_evidence='Synthetic map indicates the relevant corridor direction',_context=self.session.context(),review_result='satisfied',review_evidence='Synthetic task review')
        self.assertEqual(result['status'],'completed')
        self.assertIn('not_independent_ground_truth',result['semantic']['facing']['source'])

    def test_facing_region_can_follow_corridor_instead_of_region_centroid(self):
        goal=dict(point_goal('elevator'),facing='lobby_area')
        self.assertEqual(self.select(goal,[5,4,1.57])['status'],'accepted')
        self.arrived()
        original=self.nav.spatial_inputs
        self.nav.spatial_inputs=lambda:dict(original(),pose=self.nav.state['pose'],stamp_s=self.nav.state['stamp_s'])
        query_map(self.session)
        args=dict(goal_id='elevator',facing_result='unknown',facing_evidence='No corridor evidence')
        self.assertEqual(self.session.call('check_goal',_context=self.session.context(),review_result='satisfied',review_evidence='Synthetic task review',**args)['status'],'unknown')
        args.update(facing_result='satisfied',facing_evidence='Synthetic connected corridor lies to the left')
        self.nav.state['pose']=[5,4,0.]
        self.assertEqual(self.session.call('check_goal',_context=self.session.context(),review_result='satisfied',review_evidence='Synthetic task review',**args)['reason'],
                         'actual_heading_differs_from_selected_heading')
        self.nav.state['pose']=[5,4,1.57]
        self.assertEqual(self.session.call('check_goal',_context=self.session.context(),review_result='satisfied',review_evidence='Synthetic task review',**args)['status'],'completed')

    def test_facing_judgement_requires_a_post_arrival_view_used_by_model(self):
        self.assertEqual(self.select(dict(point_goal('elevator'),facing='lobby_area'),[5,4,1.57])['status'],'accepted')
        self.arrived()
        original=self.nav.spatial_inputs
        self.nav.spatial_inputs=lambda:dict(original(),pose=self.nav.state['pose'],stamp_s=self.nav.state['stamp_s']-.01)
        query_map(self.session)
        args=dict(goal_id='elevator',facing_result='satisfied',facing_evidence='Synthetic corridor')
        result=self.session.call('check_goal',_context=self.session.context(),review_result='satisfied',review_evidence='Synthetic task review',**args)
        self.assertEqual(result['reason'],'read_a_fresh_post_arrival_map_then_judge_facing')
        self.nav.spatial_inputs=lambda:dict(original(),pose=self.nav.state['pose'],stamp_s=self.nav.state['stamp_s'])
        query_map(self.session)
        self.assertEqual(self.session.call('check_goal',**args)['status'],'needs_semantic_evidence')
        self.assertEqual(self.session.call('check_goal',_context=self.session.context(),review_result='satisfied',review_evidence='Synthetic task review',**args)['status'],'completed')

    def test_facing_rejects_semantic_view_with_different_pose(self):
        self.assertEqual(self.select(dict(point_goal('elevator'),facing='lobby_area'),[5,4,1.57])['status'],'accepted')
        self.arrived()
        original=self.nav.spatial_inputs
        self.nav.spatial_inputs=lambda:dict(original(),pose=[5,4,0.],stamp_s=self.nav.state['stamp_s'])
        query_map(self.session)
        result=self.session.call('check_goal',goal_id='elevator',facing_result='satisfied',
            facing_evidence='Synthetic map',_context=self.session.context(),review_result='satisfied',review_evidence='Synthetic task review')
        self.assertEqual(result['reason'],'map_view_pose_differs_from_current_pose')

    def test_region_geometry_supports_concavity_and_boundary(self):
        polygon = [[0,0],[2,0],[2,1],[1,1],[1,2],[0,2]]
        self.assertTrue(inside([.5,1.5],polygon))
        self.assertTrue(inside([1,1],polygon))
        self.assertFalse(inside([1.5,1.5],polygon))

    def test_task_order_and_all_goal_completion_are_required(self):
        self.session.call('record_task',goals=[point_goal('elevator'),point_goal('lobby_entrance')])
        result = navigate(self.session,'lobby_entrance')
        self.assertEqual(result['status'],'unavailable')
        self.assertEqual(self.session.skill.record['attempts'],[])
        navigate(self.session,'elevator');self.arrived()
        self.assertEqual(self.session.call('check_goal',goal_id='elevator')['status'],'completed')
        result = self.session.call('finish_task',status='succeeded',evidence='Only first goal done')
        self.assertEqual(result['status'],'refused')
        self.assertEqual(result['uncompleted_goals'],['lobby_entrance'])
        self.assertEqual(self.session.call('record_task',goals=[point_goal('elevator')])['status'],'unavailable')

    def test_semantic_completion_requires_consumed_post_arrival_rgb(self):
        self.select(dict(point_goal('elevator'),semantic_conditions=['Entrance is visible']),[5,4,0])
        self.arrived()
        self.session.tick()
        self.session.observation = self.rgb()
        args=dict(goal_id='elevator',observation_id=self.session.observation.record['observation_id'],
                  semantic_result='satisfied',evidence='Synthetic fixture judgement only')
        self.assertEqual(self.session.call('check_goal',**args)['status'],'needs_semantic_evidence')
        result = self.session.call('check_goal',_context=self.session.context(),review_result='satisfied',review_evidence='Synthetic task review',**args)
        self.assertEqual(result['status'],'completed')
        self.assertIn('not_independent_ground_truth',result['semantic']['source'])

    def test_visual_preference_without_post_arrival_rgb_is_explicitly_unassessed(self):
        goal=dict(goal_id='near',kind='reference',target_id='front_window',description='Near window; prefer a view',
                  max_distance_m=5.,visual_preferences=['Prefer to see all targets'])
        self.assertEqual(self.select(goal,[5.,4.,0.])['status'],'accepted')
        self.arrived()
        result=self.session.call('check_goal',goal_id='near')
        self.assertEqual(result['status'],'completed')
        self.assertEqual(result['semantic']['visual_preferences']['status'],'not_assessed')
        self.assertFalse(result['real_robot_success'])

    def test_visual_preference_judgement_needs_current_post_arrival_rgb(self):
        self.select(dict(point_goal('elevator'),visual_preferences=['Prefer to see all targets']),[5,4,0])
        self.arrived()
        self.session.observation=self.rgb(self.nav.state['stamp_s']-.01)
        args=dict(goal_id='elevator',observation_id=self.session.observation.record['observation_id'],
                  preference_result='partly_satisfied',preference_evidence='Two targets visible in fixture')
        result=self.session.call('check_goal',_context=self.session.context(),review_result='satisfied',review_evidence='Synthetic task review',**args)
        self.assertEqual(result['status'],'needs_preference_evidence')
        self.session.tick();self.session.observation=self.rgb()
        args['observation_id']=self.session.observation.record['observation_id']
        result=self.session.call('check_goal',_context=self.session.context(),review_result='satisfied',review_evidence='Synthetic task review',**args)
        self.assertEqual(result['status'],'completed')
        self.assertEqual(result['semantic']['visual_preferences']['status'],'partly_satisfied')
        self.assertIn('not_independent_ground_truth',result['semantic']['visual_preferences']['source'])

    def test_reference_can_register_visual_preference_without_invented_radius(self):
        goal=dict(goal_id='view',kind='reference',target_id='elevator',description='尽量看见电梯口',
                  visual_preferences=['尽量看见电梯口'])
        result=self.session.call('record_task',goals=[goal])
        self.assertEqual(result['status'],'recorded')
        registered=self.session.task_goals.current('view')['requirement']
        self.assertNotIn('max_distance_m',registered)
        self.assertNotIn('semantic_conditions',registered)

    def test_soft_preference_does_not_weaken_hard_visual_conditions(self):
        self.select(dict(point_goal('elevator'),semantic_conditions=['Entrance must be visible'],
                         visual_preferences=['Prefer to see all targets']),[5,4,0])
        self.arrived()
        result=self.session.call('check_goal',goal_id='elevator')
        self.assertEqual(result['status'],'needs_semantic_evidence')
        self.assertFalse(self.session.task_goals.finished())

    def test_scene_after_arrival_cannot_make_pre_arrival_rgb_current(self):
        self.select(dict(point_goal('elevator'),semantic_conditions=['Entrance is visible']),[5,4,0])
        self.arrived()
        self.nav.state['stamp_s'] += .02
        self.session.observation = self.rgb()
        result=self.session.call('check_goal',goal_id='elevator',observation_id=self.session.observation.record['observation_id'],
            semantic_result='satisfied',evidence='Fixture',_context=self.session.context(),review_result='satisfied',review_evidence='Synthetic task review')
        self.assertEqual(result['status'],'needs_semantic_evidence')

    def test_old_image_and_unknown_semantics_cannot_complete_goal(self):
        self.select(dict(point_goal('elevator'),semantic_conditions=['View is clear']),[5,4,0])
        self.arrived()
        self.session.observation = self.rgb(self.nav.state['stamp_s']-.01)
        args=dict(goal_id='elevator',observation_id=self.session.observation.record['observation_id'],
                  semantic_result='satisfied',evidence='Old image')
        self.assertEqual(self.session.call('check_goal',_context=self.session.context(),review_result='satisfied',review_evidence='Synthetic task review',**args)['status'],'needs_semantic_evidence')
        self.session.tick()
        self.session.observation = self.rgb()
        args.update(observation_id=self.session.observation.record['observation_id'],semantic_result='unknown',evidence='Insufficient evidence')
        self.assertEqual(self.session.call('check_goal',_context=self.session.context(),review_result='satisfied',review_evidence='Synthetic task review',**args)['status'],'unknown')
        self.assertFalse(self.session.task_goals.finished())

    def test_spatial_view_tampering_or_age_does_not_move_target(self):
        self.session.call('record_task',goals=[point_goal('elevator')])
        view_id = query_map(self.session)
        self.session.spatial_view.record['local_bounds'][0] += 1
        result = self.session.call('navigate',goal_id='elevator',pose=[5,4,0],view_id=view_id,orientation_source='autonomous')
        self.assertEqual(result['status'],'unavailable')
        self.assertIsNone(self.session.skill.record['handle'])
        query_map(self.session)
        self.nav.state['stamp_s'] += 4
        result = self.session.call('navigate',goal_id='elevator',pose=[5,4,0],
            view_id=self.session.spatial_view.record['view_id'],orientation_source='autonomous')
        self.assertEqual(result['status'],'refused')

    def test_future_map_conditions_do_not_expose_complete_annotations_or_execute(self):
        for mode in ('simple','none'):
            catalog = Catalog.load(CONFIG_DIR/'simulation.json',condition=mode)
            self.assertEqual(catalog.annotations()['points'],[])
            self.assertEqual(catalog.lookup(''),[])
            session = AgentSession('Future mode',catalog,self.nav,self.store)
            result = session.call('record_task',goals=[point_goal('elevator')])
            self.assertEqual(result['status'],'unavailable')
            self.assertIn('not_implemented',result['reason'])

    def test_map_view_never_projects_a_pose_from_a_different_map(self):
        from types import SimpleNamespace
        from decision.agent.adapters.shadow import SavedShadowNavigation, RuntimeShadowNavigation
        catalog = Catalog(dict(self.catalog.value,map_snapshot_id='expected_map'))
        record = dict(localization_status='valid',map_base_pose=[5,4,0],stamp_s=10.,
                      local_identity=['local',1,'odom'],clock_domain='bag',
                      map_binding=dict(valid=True,map_id='other_map',map_frame='sim_odom'))
        saved = object.__new__(SavedShadowNavigation)
        saved.catalog,saved.current = catalog,SimpleNamespace(record=record)
        with self.assertRaisesRegex(ValueError,'not localized'):
            saved.spatial_inputs()
        value = dict(observation=record, control=dict(stamp_s=10., clock_domain='bag'))
        runtime = RuntimeShadowNavigation(catalog, SimpleNamespace(snapshot=lambda **_: value))
        runtime._asset = SimpleNamespace(snapshot=None)
        runtime.snapshot = lambda:dict(stamp_s=10.,input_stale=False,localization_status='valid',
            session_id='local',generation=1,frame_id='odom',map_binding=record['map_binding'])
        inputs = runtime.spatial_inputs()
        self.assertIsNone(inputs['pose'])
        self.assertIsNone(inputs['stamp_s'])

    def test_three_source_bound_images_reach_same_model_request(self):
        self.session.call('record_task',goals=[dict(point_goal('elevator'), initial_yaw=.2)])
        query_map(self.session)
        view = self.session.spatial_view
        rows = self.store.db.execute('SELECT role,sha256,png FROM map_images WHERE view_id=? ORDER BY role',(view.record['view_id'],)).fetchall()
        self.assertEqual(len(rows),2)
        self.assertTrue(all(hashlib.sha256(bytes(row[2])).hexdigest()==row[1] for row in rows))
        observation = self.rgb()
        config = self.root/'private.json'
        config.write_text(json.dumps(dict(base_url='https://unit.invalid/v1',api_key='unit-key')))
        budget = Budget(self.root/'budget.sqlite')
        seen=[]
        def handle(request):
            body=json.loads(request.content);seen.append(body)
            native=dict(id='fixture_navigate',type='function',function=dict(name='navigate',arguments='{}'))
            return httpx.Response(200,text=wire([native]))
        try:
            result=Model(config,budget,self.store,transport=httpx.MockTransport(handle)).decide(
                self.session.prompt(),observation=observation,spatial_view=view)
            self.assertEqual(result.action['arguments'],dict(goal_id='elevator',point_id='elevator',
                yaw=.2,orientation_source='user',view_id=view.record['view_id']))
            images=[v for v in seen[0]['messages'][-1]['content'] if v['type']=='image_url']
            self.assertEqual(len(images),3)
            self.assertTrue(images[1]['image_url']['url'].startswith('data:image/png;'))
        finally:
            budget.close()

    def test_annotation_overlay_preserves_map_asset_and_adds_regions(self):
        asset = self.root/'asset.json'
        base = copy.deepcopy(self.catalog.value)
        base.pop('regions')
        asset.write_text(json.dumps(base))
        overlay = dict(self.catalog.value,asset=str(asset))
        path = self.root/'catalog.json';path.write_text(json.dumps(overlay))
        loaded = Catalog.load(path)
        self.assertIn('lobby_area',loaded.regions)
        self.assertIn('front_window',loaded.places)
        self.assertNotIn('regions',json.loads(asset.read_text()))


if __name__=='__main__':
    unittest.main()
