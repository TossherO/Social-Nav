"""Indoor goal contracts and spatial input; synthetic fixtures, no live model."""

import hashlib
import json
from unittest.mock import Mock, patch

import httpx
import numpy as np

from decision.agent.core.assisted_passage import operator_status
from decision.agent.core.model import Model
from decision.agent.core.session import AgentSession, can_plan_follow_passage
from decision.agent.core.store import Budget
from decision.agent.core.tasks import TaskGoals
from decision.agent.passage_site import NORTH_DOOR_ID, NORTH_DOOR_LOCALIZATION_MAP_ID, RIDGE_ID
from decision.agent.tools.navigation import IntentRejected
from decision.agent.tools.places import Catalog
from navigation.planning.footprint import VehicleGeometry

from tests.fixtures.agent import navigate, point_goal, query_map, stitched_catalog, unit_rgb, wire
from tests.fixtures.follow import candidate_observation
from tests.fixtures.sessions import AgentCase


def passage(goal_id, target_id, **options):
    return dict(goal_id=goal_id, stage='assisted_passage', description=goal_id, target=dict(id=target_id), **options)


class IndoorGoalTests(AgentCase):
    def setUp(self):
        super().setUp()
        self.session = AgentSession('Synthetic indoor instruction',self.catalog,self.nav,self.store)

    def select(self, goal, pose, source='semantic'):
        self.session.call('record_task',goals=[goal])
        view_id = query_map(self.session)
        return self.session.call('navigate',goal_id=goal['goal_id'],pose=pose,view_id=view_id,orientation_source=source)

    def arrived(self):
        self.nav.arrive()
        self.session.tick()

    def test_hidden_annotations_only_filter_agent_inputs(self):
        source = stitched_catalog(self.catalog)
        path = self.root/'catalog.json'
        path.write_text(json.dumps(source.value))
        config = self.root/'hidden_annotations.json'
        with patch('decision.agent.tools.places.CONFIG_DIR', self.root):
            config.write_text(json.dumps({'floor1': ['食堂门', '路口1']}))
            visible = Catalog.for_agent(path)
            self.assertFalse(visible.lookup('食堂门'))
            self.assertNotIn('a-04-1', visible.regions)
            self.assertEqual(visible.bind_start({}, 'task').navigation_annotations, source.annotations())
            self.assertEqual(Catalog.load(path).annotations(), source.annotations())
            config.write_text(json.dumps({'floor1': ['北门']}))
            with self.assertRaisesRegex(ValueError, '不能屏蔽'):
                Catalog.for_agent(path)
            config.write_text(json.dumps({'floor1': ['旧名称']}))
            self.assertEqual(Catalog.for_agent(path).fingerprint, source.fingerprint)

    def test_point_heading_is_chosen_by_model_without_implicit_annotation_yaw(self):
        result = self.select(point_goal('elevator'),[5,4,.71],'autonomous')
        self.assertEqual(result['status'],'accepted')
        selected = self.session.task_goals.goals[0]['selected']
        self.assertEqual(selected['pose'],[5,4,.71])
        self.assertEqual(selected['orientation_source'],'autonomous')
        self.assertNotIn('required_yaw',selected['requirement'])

    def test_plan_future_floor_follow_without_enabling_current_floor_passage(self):
        source = Catalog(dict(self.catalog.value, floor_id='floor2'))
        catalogs = {'floor2':source, 'floor1':stitched_catalog(self.catalog)}
        self.nav.scope = 'live'
        self.nav.value = dict(local_skills=dict(follow_passage_capable=True))
        self.assertFalse(can_plan_follow_passage(self.nav, {'floor2':source}))
        self.assertTrue(can_plan_follow_passage(self.nav, catalogs))
        self.nav.value['local_skills']['follow_passage_capable'] = False
        self.assertFalse(can_plan_follow_passage(self.nav, catalogs))

    def test_follow_passage_requires_supported_map_mode_and_explicit_continuation(self):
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

    def test_history_checks_current_follow_passage_support(self):
        from decision.agent.core.reuse import verify_registered_task

        catalog = stitched_catalog(self.catalog)
        instruction = '跟着穿红衣的人，过路口1后继续跟着他'
        goal = dict(goal_id='person', stage='follow', description=instruction,
                    follow_passage=dict(target_id=RIDGE_ID, instruction_quote=instruction))
        task = TaskGoals(catalog, follow_passage_enabled=True)
        task.record([goal], user_messages=[instruction])
        assets = {'floor1': dict(frame_id='map', localization_map_id=NORTH_DOOR_LOCALIZATION_MAP_ID,
                                 global_binding={'fixture': True}, annotations=catalog.annotations())}
        plan = dict(initial_floor='floor1', assets=assets, instruction=instruction,
                    clarifications=[], goals=[task.goals[0]['requirement']])
        args = plan, {'floor1': catalog}, 'floor1'
        with patch('decision.agent.core.reuse.catalog_assets', return_value=assets):
            with self.assertRaisesRegex(ValueError, 'requires live OSNet'):
                verify_registered_task(*args)
            self.assertEqual(verify_registered_task(*args, follow_passage_enabled=True), assets)

    def start_stitched_follow(self, *, door=False):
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
        goals=[dict(goal_id='f', stage='follow', description=instruction,
                    follow_passage=dict(target_id=RIDGE_ID, instruction_quote=instruction))]
        if door:
            quote='跟着红衣人到北门'
            instruction=quote+'，我手动出门，再自主导航到食堂门'
            goals=[dict(goal_id='f',stage='follow',description=quote,follow_until_door=quote),
                   passage('door',NORTH_DOOR_ID,exit_side='outside'),point_goal('p-02-3')]
        session = AgentSession(instruction, stitched_catalog(self.catalog), nav, self.store)
        result = session.call('record_task', goals=goals)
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

    def test_door_handoff_cannot_skip_independent_requirements(self):
        quote='跟随红衣人到北门'
        follow=dict(goal_id='f',stage='follow',description=quote,follow_until_door=quote)
        door=passage('door',NORTH_DOOR_ID)
        for goals in ([follow,point_goal('p-02-3'),door],
                      [dict(follow,monitor=dict(focus='等待举手')),door]):
            with self.assertRaisesRegex(ValueError,'follow_until_door'):
                TaskGoals(stitched_catalog(self.catalog)).record(goals,user_messages=[quote])

    def test_stopped_door_follow_releases_only_inside_waiting_area(self):
        nav,session,old,_=self.start_stitched_follow(door=True)
        nav.release_passage_execution=Mock()
        nav.state.update(origin_pose=[8.,10.,1.57],origin_stamp_s=10.,stopped=True,
                         follow_status=dict(status='running',handle=old,target_identity=[1,2]))
        session.tick()
        nav.release_passage_execution.assert_not_called()
        nav.state.update(origin_pose=[8.,14.,1.57],origin_stamp_s=10.1,stop_measurement_stamp_s=10.1)
        session.tick()
        nav.release_passage_execution.assert_called_once()
        self.assertEqual(session.state['assisted_passage']['phase'],'releasing')
        self.assertNotEqual(session.task_goals.goals[0]['status'],'completed')
        nav.state.update(chassis_state='disarmed',goal_idle=True)
        session.tick()
        self.assertEqual(session.state['assisted_passage']['phase'],'releasing')
        nav.state.update(stop_measurement_stamp_s=10.25)
        session.tick()
        self.assertEqual(session.state['assisted_passage']['phase'],'waiting')

    def test_north_door_early_takeover_is_not_an_automatic_stop(self):
        from decision.agent.passage_site import passage_sites, passage_waiting_area, passage_waiting_pose, passage_exit_reached
        site = passage_sites(stitched_catalog(self.catalog))[NORTH_DOOR_ID]
        body = VehicleGeometry([[-.28,-.33],[.82,-.33],[.82,.33],[-.28,.33]], np.eye(4),
                               source='unit_fixture', assumed=False)
        for along, distance in [(2.79, 4.97), (2.33, 5.09), (-3.4, 5.9)]:
            pose = [*site.map_point(along, -distance), 1.57]
            area = passage_waiting_area(site, pose, 'outside')
            self.assertFalse(passage_waiting_pose(site, area, pose, body))
            self.assertTrue(passage_waiting_pose(site, area, pose, body, takeover=True))
            self.assertFalse(passage_exit_reached(site, pose, pose, body, exit_side='outside'))
            self.assertFalse(passage_exit_reached(site, pose, [8., 16.5, 1.57], body, exit_side='outside'))
            self.assertTrue(passage_exit_reached(site, pose, [8., 18., 1.57], body, exit_side='outside'))
        for along, normal in [(0., -6.1), (3.6, -5.), (0., 5.)]:
            pose = [*site.map_point(along, normal), 1.57]
            self.assertFalse(passage_waiting_pose(site, passage_waiting_area(site, pose), pose, body, takeover=True))

    def test_joystick_ends_door_follow_only_after_crossing(self):
        nav,session,old,_=self.start_stitched_follow(door=True)
        nav.state.update(origin_pose=[10.69,11.28,1.57],origin_stamp_s=10.,stopped=False,
                         follow_status=dict(status='running',handle=old,target_identity=[1,2]))
        session.tick()
        nav.state.update(chassis_state='disarmed',chassis_reason='operator_disarmed',goal_idle=True,
                         follow_status=dict(handle=old,status='failed',joystick_stamp_s=10.15,
                             reason='follow_owner_arming_or_agent_heartbeat_lost'))
        session.tick()
        self.assertEqual(session.state['status'],'waiting_passage')
        session.tick()
        nav.state.update(origin_pose=[8.,18.,1.57],origin_stamp_s=10.35,stopped=True,stop_measurement_stamp_s=10.35)
        session.tick()
        self.assertEqual([g['status'] for g in session.task_goals.goals],['pending']*4)
        nav.state.update(chassis_state='armed',chassis_arm_revision=5,idle_stop_observation=True,
                         origin_stamp_s=10.45,stop_measurement_stamp_s=10.45)
        session.tick()
        self.assertEqual([g['status'] for g in session.task_goals.goals],['completed']*3+['pending'])
        self.assertIsNone(session.follow_reference)
        self.assertEqual(session.state['status'],'ready')

    def test_interrupted_door_follow_reconciles_only_after_measured_crossing(self):
        nav,session,old,_=self.start_stitched_follow(door=True)
        nav.state['map_binding']['map_id']=NORTH_DOOR_LOCALIZATION_MAP_ID
        session.skill.context['map_binding']['map_id']=NORTH_DOOR_LOCALIZATION_MAP_ID
        nav.state.update(chassis_state='disarmed',chassis_reason='joystick_takeover',
                         origin_pose=[8.,9.,1.57],origin_stamp_s=10.,stopped=False,
                         follow_status=dict(status='running',handle=old,target_identity=[1,2]))
        session.tick()
        self.assertIn('recovery',session.state)
        nav.state.update(goal_idle=True,handle=None,chassis_reason='operator_disarmed')
        for y in [14.,16.2,16.6,23.]:
            stamp=10.+nav.t+.05
            nav.state.update(origin_pose=[8.,y,1.57],origin_stamp_s=stamp,stopped=y==23.,
                             stop_measurement_stamp_s=stamp)
            session.tick()
        self.assertEqual(session.state['status'],'paused')
        nav.state.update(chassis_state='armed',chassis_arm_revision=5,origin_stamp_s=10.55,
                         stop_measurement_stamp_s=10.55)
        session.tick()
        self.assertEqual([g['status'] for g in session.task_goals.goals],['completed']*3+['pending'])

    def test_interrupted_region_before_door_requires_visit_crossing_and_rearm(self):
        from decision.agent.core import assisted_passage
        nav=self.nav
        nav.scope='live'
        nav.geometry=VehicleGeometry([[-.5,-.3],[.5,-.3],[.5,.3],[-.5,.3]],np.eye(4),
                                     source='unit_fixture',assumed=False)
        nav.state.update(localization_status='valid',origin_frame_id='map',origin_pose=[7.89,12.88,1.29],
                         map_binding=dict(valid=True,map_id=NORTH_DOOR_LOCALIZATION_MAP_ID),
                         chassis_state='disarmed',chassis_reason='joystick_takeover',chassis_status_fresh=True,
                         chassis_arm_revision=4,origin_stamp_s=10.,stopped=False,goal_idle=True,serial_link_epoch=1)
        base=stitched_catalog(self.catalog)
        entrance=dict(region_id='a-06-1',name='北门口',polygon=[[7.6,15.17],[10.,15.17],[9.5,18.],[8.,18.]])
        catalog=Catalog(dict(base.value,regions=[*base.value['regions'],entrance]))
        session=AgentSession('到北门口，人工通过北门出楼后继续导航',catalog,nav,self.store)
        region=dict(goal_id='near',stage='region',description='到北门口',target=dict(id='a-06-1'))
        session.task_goals.record([region,passage('door',NORTH_DOOR_ID,exit_side='outside'),
                                   point_goal('p-02-3')])
        goals=session.task_goals.goals
        with patch.dict(goals[0]['requirement'],required_yaw=1.57):
            self.assertIsNone(assisted_passage.interrupted_approach(session))
        session.tick()
        p=session.state['recovery']['passage']
        self.assertNotIn('entry_pose',p)
        for y in [15.45,16.2,16.6,20.25]:
            stamp=10.+nav.t+.05
            nav.state.update(origin_pose=[8.44,y,1.57],origin_stamp_s=stamp,stop_measurement_stamp_s=stamp,
                             stopped=y==20.25,chassis_reason='operator_disarmed')
            session.tick()
            self.assertEqual('crossed_s' in p,y>16.37)
        self.assertEqual([g['status'] for g in goals],['pending']*4)
        nav.state.update(chassis_state='armed',chassis_arm_revision=5,origin_stamp_s=10.55,
                         stop_measurement_stamp_s=10.55)
        session.tick()
        self.assertEqual([g['status'] for g in goals],['completed']*3+['pending'])
        self.assertEqual(session.state['status'],'ready')

    def test_interrupted_route_requires_prior_visits_and_real_passage(self):
        from decision.agent.core import assisted_passage
        nav=self.nav
        nav.scope='live'
        nav.geometry=VehicleGeometry([[-.5,-.3],[.5,-.3],[.5,.3],[-.5,.3]],np.eye(4),
                                     source='unit_fixture',assumed=False)
        nav.state.update(localization_status='valid', origin_frame_id='map', origin_pose=[13.,46.,1.57],
                         map_binding=dict(valid=True,map_id=NORTH_DOOR_LOCALIZATION_MAP_ID),
                         chassis_state='disarmed',chassis_reason='joystick_takeover',chassis_status_fresh=True,
                         chassis_arm_revision=4,origin_stamp_s=10.,stopped=False,goal_idle=True,serial_link_epoch=1)
        session=AgentSession('经食堂门到路口1后人工通过凸起再返回食堂门',stitched_catalog(self.catalog),nav,self.store)
        route=dict(goal_id='via',stage='sequence',description='经食堂门到路口1',
                   target=dict(checkpoints=['p-02-3','a-04-1']))
        session.task_goals.record([route,passage('cross',RIDGE_ID),point_goal('p-02-3')])
        goals=session.task_goals.goals
        self.assertIsNone(assisted_passage.interrupted_approach(session))
        goals[0]['verified_checkpoint_count']=1
        session.tick()
        p=session.state['recovery']['passage']
        for x,y in [(8.,49.3),(5.,52.),(7.,50.9),(7.,51.2),(5.4,53.5)]:
            stamp=10.+nav.t+.05
            nav.state.update(origin_pose=[x,y,1.57],origin_stamp_s=stamp,stop_measurement_stamp_s=stamp,
                             stopped=y==53.5,serial_link_epoch=2)
            session.tick()
            if x==5.:
                self.assertNotIn('crossed_s',p)
        nav.state.update(chassis_state='armed',chassis_arm_revision=5,origin_stamp_s=10.65,
                         stop_measurement_stamp_s=10.65)
        session.tick()
        self.assertEqual(session.state['status'],'paused')
        session.event('resume')
        self.assertEqual([g['status'] for g in goals],['completed']*3+['pending'])
        self.assertEqual(goals[0]['completion']['proof']['source'],'manual_route_handoff')

    def test_joystick_during_ridge_approach_preserves_follow(self):
        nav,session,old,report=self.start_stitched_follow()
        report.update(phase='approach',exit_side=None)
        nav.state.update(stopped=False,chassis_state='disarmed',chassis_reason='joystick_takeover')
        session.tick()
        nav.take_over_follow_passage.assert_called_once_with(old)
        report.update(phase='observing',exit_side='northwest')
        nav.state['follow_status']['status']='observing_passage'
        nav.state.update(goal_idle=True,follow_passage_observer=old['call_id'],chassis_arm_revision=5)
        session.tick()
        self.assertEqual(session.state['assisted_passage']['phase'],'waiting')
        nav.state.update(origin_pose=[5.8,53.4,0.],stopped=True,stop_measurement_stamp_s=10.25)
        report['exit_stop_stamp_s']=10.25
        session.tick()
        nav.state.update(chassis_state='armed',chassis_arm_revision=6,idle_stop_observation=True,
                         stop_measurement_stamp_s=10.35)
        session.tick()
        nav.resume_follow_passage.assert_called_once()
        self.assertEqual(session.task_goals.goals[0]['follow_passage_proof']['reference_id'],report['reference_id'])

    def test_agent_recognizes_runtime_first_handoff_after_joystick_release(self):
        nav,session,old,report=self.start_stitched_follow()
        report.update(phase='observing')
        nav.state['follow_status']['status']='observing_passage'
        nav.state.update(stopped=False,chassis_state='disarmed',chassis_reason='operator_disarmed',
                         goal_idle=True,follow_passage_observer=old['call_id'],origin_pose=[6.85,51.28,0.],
                         joystick_passage_entry=dict(pose=[8.,48.6,0.],exit_side='northwest'))
        session.tick()
        session.tick()
        handoff=session.state['assisted_passage']
        self.assertEqual(handoff['phase'],'waiting')
        self.assertEqual(handoff['entry_pose'],[8.,48.6,0.])

    def test_follow_passage_retains_selected_person_and_resumes_after_full_clearance_and_rearm(self):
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

    def test_waiting_suggestion_preserves_required_clearance_at_a_narrow_approach(self):
        from decision.agent.passage_site import passage_sites, passage_waiting_area, refine_waiting_suggestion
        from perception.environment.layers import GridSnapshot
        site = passage_sites(stitched_catalog(self.catalog))[NORTH_DOOR_ID]
        geometry = VehicleGeometry([[-.28,-.33],[.82,-.33],[.82,.33],[-.28,.33]], np.eye(4),
                                   source='unit_fixture', assumed=False)
        xy = site.map_point(0., -2.5)
        cells = np.zeros((40,40),np.int8)
        grid = GridSnapshot(dict(origin_xy=[v-2 for v in xy],resolution=.1,shape=[40,40]),dict(occupancy=cells))
        def suggestion():
            area = passage_waiting_area(site, xy)
            refine_waiting_suggestion(site, area, grid, geometry, 0.)
            return area
        np.testing.assert_allclose(suggestion()['suggested_xy'], xy)
        cells[:,26:] = 100
        area = suggestion()
        self.assertNotIn('suggested_xy',area)
        np.testing.assert_allclose(area['suggested_pose'], [*xy,np.pi/2])
        cells[24,:] = -1
        from navigation.planning.footprint import footprint_status
        fallback = suggestion()['suggested_pose']
        self.assertLess(fallback[1], xy[1])
        self.assertEqual(footprint_status(grid,geometry,fallback,0.), 'free')
        cells[:,:] = -1
        self.assertNotIn('suggested_pose',suggestion())

    def test_ramp_is_transit_only_and_waiting_stop_is_reused(self):
        from decision.agent.core.navigation_actions import _reject_ramp_stop
        base = stitched_catalog(self.catalog)
        ramp = dict(region_id='a-03', name='坡道', polygon=[[34.8,25.3],[36.,25.3],[36.,33.8],[34.8,33.8]])
        catalog = Catalog(dict(base.value, regions=[*base.value['regions'], ramp]))
        goals = TaskGoals(catalog)
        with self.assertRaisesRegex(ValueError, '坡道'):
            goals.record([dict(goal_id='bad',stage='region',description='坡道',target=dict(id='a-03'))])
        self.nav.scope = 'live'
        self.nav.geometry = VehicleGeometry([[-.5,-.3],[.5,-.3],[.5,.3],[-.5,.3]], np.eye(4),
                                            source='unit_fixture', assumed=False)
        self.nav.state.update(localization_status='valid', origin_frame_id='map', origin_pose=[8.105,49.332,1.76],
                              map_binding=dict(valid=True), chassis_state='armed', stop_observation=True,
                              chassis_status_fresh=True, stop_measurement_stamp_s=10., handle={'call_id':'arrival'})
        session = AgentSession('经过坡道到路口1后人工通过凸起', catalog, self.nav, self.store)
        self.assertTrue(_reject_ramp_stop(session, [35.36,30.]))
        self.assertTrue(_reject_ramp_stop(session, [35.36,34.]))
        self.assertIsNone(_reject_ramp_stop(session, [8.105,49.332]))
        route = dict(goal_id='via',stage='sequence',description='经坡道到路口1',
                     target=dict(checkpoints=['a-03','a-04-1']))
        session.task_goals.record([route,passage('cross',RIDGE_ID)])
        session.skill.record.update(status='held',handle={'call_id':'arrival'})
        session._complete_stage('via', {}, {}, {})
        self.assertEqual(session.state['assisted_passage']['entry_pose'], self.nav.state['origin_pose'])
        self.assertEqual(session.task_goals.goals[1]['completion']['proof']['source'], 'localized_waiting_stop')

    def test_joystick_at_valid_waiting_stop_preserves_passage_through_disconnect(self):
        self.nav.scope = 'live'
        self.nav.geometry = VehicleGeometry([[-.28,-.33],[.82,-.33],[.82,.33],[-.28,.33]], np.eye(4),
                                            source='unit_fixture', assumed=False)
        self.nav.clear_passage_target = Mock()
        self.nav.state.update(localization_status='valid', origin_frame_id='map', origin_pose=[8.105,49.332,1.764],
                              map_binding=dict(valid=True), chassis_state='armed', chassis_status_fresh=True,
                              chassis_arm_revision=4, origin_stamp_s=10., stop_measurement_stamp_s=10., goal_idle=False)
        session = AgentSession('到凸起前人工接管', stitched_catalog(self.catalog), self.nav, self.store)
        session.task_goals.record([passage('cross',RIDGE_ID)])
        session._enter_current_stage()
        session.skill.record.update(status='running',handle={'call_id':'approach'})
        self.nav.state.update(handle={'call_id':'approach'}, chassis_state='disarmed', chassis_reason='joystick_takeover')
        session.tick()
        self.assertEqual(session.state['status'], 'waiting_passage')
        self.assertEqual(self.nav.state['status'], 'stopping')
        self.nav.state.update(chassis_state='unavailable',chassis_reason='chassis_serial_reconnecting',
                              chassis_status_fresh=False, stopped=False)
        session.tick()
        self.assertEqual(session.state['assisted_passage']['phase'],'releasing')
        self.nav.state.update(chassis_state='disarmed',chassis_reason=None,chassis_status_fresh=True,
                              stopped=True,goal_idle=True,stop_measurement_stamp_s=10.25)
        session.tick()
        self.assertEqual(session.state['assisted_passage']['phase'],'waiting')
        self.assertFalse(session.skill.record['context_lost'])
        self.assertEqual(session.task_goals.goals[0]['status'],'pending')
        self.nav.state.update(origin_pose=[5.8,53.4,0.],origin_stamp_s=10.35,stop_measurement_stamp_s=10.35)
        session.tick()
        self.assertEqual(session.state['status'],'succeeded')
        self.assertEqual(self.nav.state['chassis_state'],'disarmed')

    def test_moving_door_takeover_waits_for_clear_side_and_rearm(self):
        self.nav.scope = 'live'
        self.nav.geometry = VehicleGeometry([[-.5,-.3],[.5,-.3],[.5,.3],[-.5,.3]], np.eye(4),
                                            source='unit_fixture', assumed=False)
        self.nav.clear_passage_target = Mock()
        self.nav.state.update(localization_status='valid', origin_frame_id='map', origin_pose=[8.,14.,1.57],
                              map_binding=dict(valid=True), chassis_state='disarmed', chassis_status_fresh=True,
                              chassis_arm_revision=4, origin_stamp_s=10., goal_idle=True, stopped=False,
                              chassis_reason='joystick_takeover')
        session = AgentSession('过北门再返回', stitched_catalog(self.catalog), self.nav, self.store)
        session.task_goals.record([passage('out',NORTH_DOOR_ID),passage('back',NORTH_DOOR_ID)])
        session._enter_current_stage()
        goals = session.task_goals.goals
        def sample(y, armed=False):
            stamp=10.+self.nav.t+.05
            self.nav.state.update(origin_pose=[8.,y,1.57],origin_stamp_s=stamp,stop_measurement_stamp_s=stamp,
                stopped=True,chassis_state='armed' if armed else 'disarmed',idle_stop_observation=armed)
            if armed:
                self.nav.state['chassis_arm_revision']+=1
            session.tick()
        session.tick()
        session.tick()
        self.assertEqual(session.state['assisted_passage']['phase'],'waiting')
        sample(16.5)
        sample(16.5,True)
        self.assertIsNone(session.state['assisted_passage']['ready_arm_revision'])
        sample(14.)
        sample(14.,True)
        self.assertNotIn('assisted_passage',session.state)
        self.assertEqual(goals[0]['status'],'pending')
        sample(14.)
        sample(16.5)
        sample(18.)
        self.assertEqual([g['status'] for g in goals[:2]],['pending','pending'])
        sample(18.,True)
        self.assertEqual([g['status'] for g in goals],['completed','completed','pending','pending'])
        self.assertEqual(goals[0]['completion']['proof']['source'],'manual_approach_handoff')
        self.assertEqual(goals[1]['completion']['proof']['resumed_arm_revision'],7)

    def test_ridge_handoff_waits_for_body_clearance_and_rearm_then_finishes_return_disarmed(self):
        catalog = stitched_catalog(self.catalog)
        self.nav.scope = 'live'
        self.nav.geometry = VehicleGeometry([[-.5, -.3], [.5, -.3], [.5, .3], [-.5, .3]], np.eye(4),
                                            source='unit_fixture', assumed=False)
        self.nav.clear_passage_target = Mock()
        self.nav.release_passage_execution = Mock()
        self.nav.state.update(localization_status='valid', origin_frame_id='map', origin_pose=[8., 48.6, 0.],
                              map_binding=dict(valid=True, map_id='floor1',map_frame='map',map_revision=0,
                                               association_session='roll',association_generation=1),
                              goal_idle=True, chassis_state='armed',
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
        binding = dict(self.nav.state['map_binding'], association_generation=2)
        self.nav.state.update(map_binding=dict(binding,map_id='other'), origin_stamp_s=10.5,
                              association_measurement_stamp_s=10.5, stop_measurement_stamp_s=10.5)
        session.tick()
        self.assertIsNone(session.state['assisted_passage']['ready_arm_revision'])
        self.nav.state.update(map_binding=binding, association_measurement_stamp_s=10.)
        session.tick()
        self.assertIsNone(session.state['assisted_passage']['ready_arm_revision'])
        self.nav.state.update(association_measurement_stamp_s=10.75, origin_stamp_s=10.78,
                              stop_measurement_stamp_s=10.78)
        session.tick()
        self.assertEqual(session.state['assisted_passage']['ready_arm_revision'], 4)
        self.assertEqual(session.skill.context['map_binding'],binding)
        self.assertEqual(session.state['status'], 'waiting_passage')
        self.nav.state.update(chassis_state='arming')
        session.tick()
        self.nav.state.update(chassis_state='armed', chassis_arm_revision=5, idle_stop_observation=True,
                              stop_measurement_stamp_s=10.95)
        self.assertIn('已重新使能', operator_status(session, self.nav.snapshot())['operator_instruction'])
        session.tick()
        self.assertEqual(session.state['status'], 'ready')
        self.assertEqual(session.task_goals.goals[1]['completion']['proof']['resumed_arm_revision'], 5)
        area = session._passage_waiting_area(back_wait, self.nav.snapshot())
        self.assertEqual(area['current_side'], 'northwest')
        session._complete_stage(back_wait['requirement']['goal_id'], {}, {}, {})
        session.tick()
        self.nav.state.update(chassis_state='disarmed', idle_stop_observation=False, stop_measurement_stamp_s=11.1)
        session.tick()
        self.nav.state.update(origin_pose=[8., 48.6, 0.], stop_measurement_stamp_s=11.2)
        session.tick()
        self.assertEqual(session.state['status'], 'succeeded')
        self.assertEqual(session.task_goals.goals[-1]['completion']['proof']['target_id'], RIDGE_ID)
        self.assertIsNone(session.task_goals.goals[-1]['completion']['proof']['resumed_arm_revision'])

    def test_registered_dining_route_through_junction_one_requires_ridge_for_historical_reuse(self):
        from decision.agent.core.reuse import verify_registered_task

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

    def test_manual_handoff_waits_for_preview_clear_before_finishing(self):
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

    def test_reference_does_not_complete_when_actual_pose_misses_selected_point(self):
        goal=dict(goal_id='near',kind='reference',target_id='front_window',description='Stop by window',
                  semantic_conditions=['Near the window'])
        self.assertEqual(self.select(goal,[5.,4.,0.])['status'],'accepted')
        self.arrived();self.nav.state['pose']=[6.,4.,0.]
        result=self.session.call('check_goal',goal_id='near')
        self.assertEqual(result['status'],'not_met')
        self.assertFalse(result['checks']['selected_position_met'])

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
        self.session.observation = unit_rgb(self.nav)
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

    def test_soft_preference_does_not_weaken_hard_visual_conditions(self):
        self.select(dict(point_goal('elevator'),semantic_conditions=['Entrance must be visible'],
                         visual_preferences=['Prefer to see all targets']),[5,4,0])
        self.arrived()
        result=self.session.call('check_goal',goal_id='elevator')
        self.assertEqual(result['status'],'needs_semantic_evidence')
        self.assertFalse(self.session.task_goals.finished())

    def test_old_image_and_unknown_semantics_cannot_complete_goal(self):
        self.select(dict(point_goal('elevator'),semantic_conditions=['View is clear']),[5,4,0])
        self.arrived()
        self.session.observation = unit_rgb(self.nav, self.nav.state['stamp_s']-.01)
        args=dict(goal_id='elevator',observation_id=self.session.observation.record['observation_id'],
                  semantic_result='satisfied',evidence='Old image')
        self.assertEqual(self.session.call('check_goal',_context=self.session.context(),review_result='satisfied',review_evidence='Synthetic task review',**args)['status'],'needs_semantic_evidence')
        self.session.tick()
        self.session.observation = unit_rgb(self.nav)
        args.update(observation_id=self.session.observation.record['observation_id'],semantic_result='unknown',evidence='Insufficient evidence')
        self.assertEqual(self.session.call('check_goal',_context=self.session.context(),review_result='satisfied',review_evidence='Synthetic task review',**args)['status'],'unknown')
        self.assertFalse(self.session.task_goals.finished())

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
        observation = unit_rgb(self.nav)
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
