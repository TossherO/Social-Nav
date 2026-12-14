"""Navigation progress, sustained blockage and recovery feedback."""

import copy
import threading

import numpy as np

from decision.agent.core.loop import AgentLoop
from decision.agent.core.monitor import TaskMonitor
from decision.agent.core.session import AgentSession
from decision.agent.tools.navigation import NavigationSkill, spatial_context
from decision.agent.workflows.manual_reference import reference_request
from navigation.planning.continuity import goal_binding, reference_envelope
from navigation.planning.footprint import VehicleGeometry
from navigation.planning.inputs import load_config
from navigation.planning.motion import load_motion_config
from navigation.planning.planner import Planner
from navigation.planning.reference import ReferenceRuntime, control_planning_observation
from runtime.command import AgentState

from tests.fixtures.agent import navigate, point_goal, query_map, reply
from tests.fixtures.navigation import FakeWorker, bundle, request, scene_at
from tests.fixtures.sessions import AgentCase, ManualCase


class AgentMonitorTests(AgentCase):
    def setUp(self):
        super().setUp()
        self.session = AgentSession('到电梯并留意入口', self.catalog, self.nav, self.store)


    def start(self, **settings):
        self.session.call('record_task', goals=[point_goal('elevator')])
        result = self.session.call('set_navigation_monitor', goal_id='elevator', focus='观察入口', **settings)
        self.assertEqual(result['status'], 'configured')
        self.assertEqual(navigate(self.session, 'elevator')['status'], 'accepted')
        self.session.call('wait_for_event', event='navigation')
        self.session.tick()

    def test_periodic_review_keeps_the_active_goal_and_coalesces(self):
        self.start(interval_s=5)
        handle = copy.deepcopy(self.nav.state['handle'])
        self.nav.t = 5.1
        self.session.tick()
        self.assertEqual(self.session.state['status'], 'ready')
        event = self.session.state['history'][-1]['value']
        self.assertEqual(event['handle'], handle)
        self.assertEqual(event['reasons'][0]['kind'], 'semantic_review_due')
        self.assertEqual(self.nav.state['status'], 'running')
        self.assertEqual(self.session.call('wait_for_event', event='navigation')['status'], 'waiting')
        self.session.tick()
        self.assertEqual(self.session.state['status'], 'waiting_navigation')
        self.assertEqual(self.nav.state['handle'], handle)

    def test_region_transition_is_reported_once(self):
        self.start(region_ids=['lobby_area'])
        self.nav.state['pose'] = [7., 4., 0.]
        self.session.tick()
        event = self.session.state['history'][-1]['value']
        self.assertEqual(event['reasons'][0]['region_id'], 'lobby_area')
        self.session.call('wait_for_event', event='navigation')
        self.session.tick()
        self.assertEqual(self.session.state['status'], 'waiting_navigation')

    def test_idle_model_turns_preserve_region_and_single_stage_timeout(self):
        s = self.session
        goal = dict(goal_id='inspect', kind='skill', target_id='', stage_type='observation', description='观察大厅')
        s.call('record_task', goals=[goal])
        s.call('set_navigation_monitor', goal_id='inspect', focus='查看现场',
               region_ids=['lobby_area'], interval_s=5, timeout_s=10)
        self.nav.state['pose'] = [7., 4., 0.]
        s.call('wait_for_event', event='monitor')
        events = []
        for stamp in (1., 2., 6.2, 11.4, 16.6, 21.8):
            self.nav.t = stamp
            s.tick()
            if s.state['status'] == 'ready':
                events.extend(r['kind'] for r in s.monitor.last_trigger['reasons'])
                s.tick()  # another poll before the model's wait call arrives
                s.call('wait_for_event', event='monitor')
        self.assertEqual(events.count('region_entered'), 1)
        self.assertEqual(events.count('monitor_timeout'), 1)
        self.assertEqual(events.count('semantic_review_due'), 4)

    def test_stale_feedback_does_not_consume_a_pending_timeout(self):
        monitor = TaskMonitor(self.catalog)
        monitor.configure('inspect', '观察', timeout_s=10)
        def poll(t, stale=False):
            monitor.update_idle('inspect', dict(stamp_s=t, input_stale=stale))
        poll(1.)
        poll(11.)
        poll(11.1, True)
        self.assertIsNone(monitor.take())
        poll(12.)
        self.assertEqual(monitor.take()['reasons'][0]['kind'], 'monitor_timeout')
        poll(13., True)
        poll(23.)
        self.assertIsNone(monitor.take())

    def test_new_monitor_events_do_not_invalidate_pending_model(self):
        self.start(interval_s=5)
        entered, gate = threading.Event(), threading.Event()
        def work(*_):
            entered.set()
            gate.wait(2)
            return reply('wait_for_event', event='navigation')
        actor = AgentLoop(self.session, work)
        try:
            self.nav.t = 5.1
            actor.tick()
            self.assertTrue(entered.wait(1))
            self.nav.t = 10.5
            actor.tick()
            self.assertTrue(actor.model.busy)
            gate.set()
            actor.model.thread.join(1)
            actor.tick()
            self.assertEqual(self.session.state['status'], 'waiting_navigation')
            self.assertEqual(self.nav.state['status'], 'running')
            actor.tick()
            self.assertEqual(self.store.db.execute("SELECT COUNT(*) FROM events WHERE kind='model_result_discarded'").fetchone()[0], 0)
            self.assertEqual(self.nav.state['status'], 'running')
        finally:
            gate.set()
            if actor.model.thread is not None:
                actor.model.thread.join(1)
            actor.close()

    def test_unsupported_stage_cannot_start_navigation(self):
        goal = dict(goal_id='follow', kind='skill', target_id='', stage_type='follow',
                    description='跟随蓝衣引导员到电梯')
        self.assertEqual(self.session.call('record_task', goals=[goal, point_goal('elevator')])['status'], 'recorded')
        result = self.session.call('navigate', goal_id='follow', pose=[5., 4., 0.],
                                   view_id='unused', orientation_source='autonomous')
        self.assertEqual(result['reason'], 'current_stage_does_not_support_navigation')
        self.assertIsNone(self.session.skill.record['handle'])
        self.assertEqual(self.session.task_goals.goals[0]['status'], 'pending')
        self.assertEqual(len(self.session.task_goals.goals), 2)

    def test_rejected_goal_during_review_does_not_overwrite_active_selection(self):
        self.start(interval_s=5)
        selected = copy.deepcopy(self.session.task_goals.goals[0]['selected'])
        self.nav.t = 5.1
        self.session.tick()
        view = query_map(self.session)
        result = self.session.call('navigate', goal_id='elevator', pose=[5., 4., 0.],
                                   view_id=view, orientation_source='autonomous')
        self.assertEqual(result['reason'], 'cancel_and_confirm_existing_call_first')
        self.assertEqual(self.session.task_goals.goals[0]['selected'], selected)
        self.nav.arrive()
        self.session.tick()
        self.assertEqual(self.session.call('check_goal', goal_id='elevator')['status'], 'completed')
        self.assertIsNone(self.session.monitor.snapshot())

    def test_replacement_waits_for_stop_and_clears_monitor(self):
        self.start(interval_s=5)
        self.session.event('replace', '改去大厅')
        self.assertIsNotNone(self.session.skill.record['handle'])
        self.assertEqual(self.session.state['revision'], 1)
        self.nav.stopped()
        self.session.tick()
        self.assertEqual(self.session.state['revision'], 2)
        self.assertIsNone(self.session.monitor.snapshot())

    def test_progress_uses_continuous_pose_and_does_not_call_waiting_a_failure(self):
        monitor = TaskMonitor(self.catalog)
        monitor.configure('g', '检查进展', progress_interval_s=10)
        navigation = dict(handle={'call_id':'c'}, status='running', goal_id='g', context_lost=False, connected=True)
        def update(stamp, pose, **extra):
            value = dict(stamp_s=stamp, frame_id='sim_odom', pose=pose, localization_status='valid', handle={'call_id':'c'})
            value.update(extra)
            monitor.update(navigation, value)
        for stamp in range(11):
            update(stamp, [0., 0., 0.], planning_reason='waiting_for_pedestrian')
        event = monitor.take()
        self.assertEqual(event['reasons'][0]['kind'], 'no_measured_progress')
        self.assertEqual(event['reasons'][0]['planning_reason'], 'waiting_for_pedestrian')
        monitor.reset_runtime()
        for stamp in range(11):
            update(stamp, [0., 0., stamp*.2])
        self.assertIsNone(monitor.take())
        monitor.reset_runtime()
        update(0, [0., 0., 0.])
        update(11, [0., 0., 0.])
        self.assertIsNone(monitor.take())
        monitor.reset_runtime()
        for stamp in range(11):
            update(stamp, [0., 0., 0.])
        update(11, [.2, 0., 0.])
        self.assertIsNone(monitor.take())
        monitor.reset_runtime()
        update(0, [0., 0., 0.], handle={'call_id':'other'})
        self.assertIsNone(monitor.take())

    def test_region_requires_current_pose_and_matching_handle(self):
        monitor = TaskMonitor(self.catalog)
        monitor.configure('g', '关注大厅', region_ids=['lobby_area'])
        nav = dict(handle={'call_id':'c'}, status='running', goal_id='g', context_lost=False, connected=True)
        value = dict(stamp_s=20., origin_stamp_s=19., origin_frame_id='sim_odom',
                     origin_pose=[7., 4., 0.], handle={'call_id':'c'}, localization_status='valid')
        monitor.update(nav, value)
        self.assertIsNone(monitor.take())
        value.update(stamp_s=20.1, origin_stamp_s=20.1, handle={'call_id':'old'})
        monitor.update(nav, value)
        self.assertIsNone(monitor.take())
        value['handle'] = {'call_id':'c'}
        monitor.update(nav, value)
        self.assertEqual(monitor.take()['reasons'][0]['kind'], 'region_entered')

    def test_conditional_review_serializes_new_observations_and_resets_on_exit(self):
        monitor=TaskMonitor(self.catalog)
        monitor.configure('g','观察举手',continuous_region_id='lobby_area',review_mode='after_result')
        nav=dict(handle={'call_id':'c'},status='running',goal_id='g',context_lost=False,connected=True)
        feedback=dict(handle={'call_id':'c'},stamp_s=20.,origin_stamp_s=20.,origin_frame_id='sim_odom',
                      origin_pose=[0.,0.,0.],localization_status='valid')
        monitor.update(nav,feedback)
        self.assertEqual(monitor.snapshot()['conditional_review']['region_state'],'outside')
        self.assertIsNone(monitor.take())
        feedback.update(stamp_s=21.,origin_stamp_s=21.,origin_pose=[7.,4.,0.])
        monitor.update(nav,feedback)
        self.assertEqual(monitor.take()['reasons'][0]['kind'],'conditional_review_due')
        monitor.observe('frame-2',21.)
        self.assertIsNone(monitor.take())  # no second review while one is being judged
        self.assertTrue(monitor.await_next_observation('frame-1'))
        monitor.observe('frame-1',21.)
        self.assertIsNone(monitor.take())
        monitor.observe('frame-2',21.1)
        self.assertEqual(monitor.take()['reasons'][0]['kind'],'conditional_review_due')
        epoch=monitor.region_epoch
        feedback.update(stamp_s=22.,origin_stamp_s=22.,origin_pose=[0.,0.,0.])
        monitor.update(nav,feedback)
        self.assertGreater(monitor.region_epoch,epoch)
        self.assertEqual(monitor.snapshot()['conditional_review']['region_state'],'outside')
        self.assertFalse(monitor.await_next_observation('frame-2'))
        monitor.observe('frame-3',22.)
        self.assertIsNone(monitor.take())
        feedback.update(stamp_s=23.,origin_stamp_s=23.,origin_pose=[7.,4.,0.])
        monitor.update(nav,feedback)
        self.assertEqual(monitor.take()['reasons'][0]['kind'],'conditional_review_due')
        feedback.update(stamp_s=24.,input_stale=True)
        monitor.update(nav,feedback)
        self.assertEqual(monitor.snapshot()['conditional_review']['region_state'],'unknown')

    def test_conditional_review_registration_checks_regions(self):
        goal=dict(goal_id='person',stage='follow',description='进入大厅后观察',
            conditions=dict(robot_inside_region_id='lobby_area'),
            monitor=dict(continuous_region_id='lobby_area',review_mode='after_result',focus='观察目标'))
        self.assertEqual(self.session.call('record_task',goals=[goal])['status'],'recorded')
        req=self.session.task_goals.goals[0]['requirement']
        self.assertEqual(req['robot_inside_region_id'],'lobby_area')
        self.assertEqual(self.session.monitor.settings['continuous_region_id'],'lobby_area')

    def test_conditional_monitor_rejects_incomplete_or_unknown_region(self):
        base=dict(goal_id='g',stage='follow',description='跟随')
        for monitor in (dict(continuous_region_id='lobby_area'),
                        dict(continuous_region_id='missing',review_mode='after_result')):
            result=self.session.call('record_task',goals=[dict(base,monitor=monitor)])
            self.assertNotEqual(result['status'],'recorded')
        result=self.session.call('record_task',goals=[dict(base,conditions=dict(robot_inside_region_id='missing'))])
        self.assertNotEqual(result['status'],'recorded')

    def test_inflight_review_is_discarded_after_region_exit(self):
        self.start(continuous_region_id='lobby_area',review_mode='after_result')
        entered,gate=threading.Event(),threading.Event()
        def work(*_):
            entered.set();gate.wait(2.)
            return reply('wait_for_event',event='monitor')
        actor=AgentLoop(self.session,work)
        try:
            self.nav.state['pose']=[7.,4.,0.]
            actor.tick();self.assertTrue(entered.wait(1))
            self.nav.state['pose']=[4.,4.,0.]
            actor.tick()
            self.assertTrue(actor.model.busy)
            gate.set();actor.model.thread.join(1);actor.tick()
            self.assertEqual(self.store.db.execute("SELECT COUNT(*) FROM events WHERE kind='model_result_discarded'").fetchone()[0],1)
            self.assertEqual(self.nav.state['status'],'running')
            self.assertEqual(self.session.state['status'],'waiting_monitor')
            self.assertEqual(self.session.monitor.snapshot()['conditional_review']['region_state'],'outside')
            self.nav.state['pose']=[7.,4.,0.]
            actor.tick()
            self.assertEqual(actor.requests,2)
            self.assertEqual(self.session.monitor.snapshot()['conditional_review']['region_state'],'inside')
        finally:
            gate.set()
            if actor.model.thread is not None:actor.model.thread.join(1)
            actor.close()

    def test_idle_observation_can_use_conditional_region_review(self):
        monitor=TaskMonitor(self.catalog)
        monitor.configure('g','观察',continuous_region_id='lobby_area',review_mode='after_result')
        feedback=dict(stamp_s=10.,frame_id='sim_odom',pose=[7.,4.,0.],localization_status='valid')
        monitor.update_idle('g',feedback)
        self.assertEqual(monitor.take()['reasons'][0]['kind'],'conditional_review_due')

    def test_idle_wait_uses_measured_triggers_and_drops_obsolete_stop(self):
        monitor = TaskMonitor(self.catalog)
        monitor.configure('g','复核',region_ids=['lobby_area'],stopped_s=.5)
        def update(stamp, **extra):
            monitor.update_idle('g',dict(stamp_s=stamp,frame_id='sim_odom',pose=[7.,4.,0.],**extra))
        update(1.,stopped=True)
        self.assertEqual(monitor.take()['reasons'][0]['kind'], 'region_entered')
        update(1.5,stopped=True)
        update(1.6,stopped=False)
        self.assertIsNone(monitor.take())
        update(2.,stopped=True)
        update(2.5,stopped=True)
        self.assertEqual(monitor.take()['reasons'][0]['kind'],'stopped_duration')

    def test_arrival_interrupts_wait_for_camera_even_when_no_new_frame_arrives(self):
        self.start(interval_s=30)
        self.session.wait_for_event('observation')
        self.nav.arrive()
        self.session.tick()
        self.assertEqual(self.session.state['status'], 'ready')
        self.assertIsNone(self.session.state['waiting_binding'])

    def test_missing_observation_is_not_a_new_frame(self):
        self.nav.observation_key = lambda: 'old'
        self.session.wait_for_event('observation')
        self.nav.observation_key = lambda: None
        self.session.tick()
        self.assertEqual(self.session.state['status'],'waiting_observation')
        self.nav.observation_key = lambda: 'new'
        self.session.tick()
        self.assertEqual(self.session.state['status'],'ready')

    def test_agent_review_is_required_and_cannot_override_execution_evidence(self):
        self.session.call('record_task',goals=[point_goal('elevator')])
        navigate(self.session,'elevator')
        self.nav.arrive();self.session.tick()
        context=self.session.context()
        self.assertEqual(self.session.call('check_goal',_context=context,goal_id='elevator')['status'],
                         'needs_task_review')
        context=self.session.context()
        result=self.session.call('check_goal',_context=context,goal_id='elevator',
                                 review_result='unknown',review_evidence='当前依据不足')
        self.assertEqual(result['status'],'unknown')
        self.assertEqual(self.session.task_goals.goals[0]['status'],'pending')
        context=self.session.context()
        result=self.session.call('check_goal',_context=context,goal_id='elevator',
                                 review_result='satisfied',review_evidence='定位与目标一致且已停稳')
        self.assertEqual(result['status'],'completed')
        review=self.session.task_goals.goals[0]['completion']['semantic']['agent_task_review']
        self.assertEqual(review['result'],'satisfied')
        self.assertEqual(review['evidence'],'定位与目标一致且已停稳')

    def test_satisfied_model_review_cannot_create_arrival(self):
        self.session.call('record_task',goals=[point_goal('elevator')])
        navigate(self.session,'elevator')
        result=self.session.call('check_goal',_context=self.session.context(),goal_id='elevator',
            review_result='satisfied',review_evidence='认为已经到达')
        self.assertEqual(result['status'],'unproven')
        self.assertEqual(self.session.task_goals.goals[0]['status'],'pending')

    def test_model_loop_applies_review_after_navigation_completion(self):
        self.session.call('record_task',goals=[point_goal('elevator')])
        navigate(self.session,'elevator');self.nav.arrive();self.session.tick()
        actor=AgentLoop(self.session,lambda *_:reply('complete_subtask',goal_id='elevator',
            evidence='当前位置与任务目标一致，且已停稳'))
        try:
            actor.tick()
            self.assertIsNotNone(actor.model.thread)
            actor.model.thread.join(3.)
            actor.tick()
            self.assertEqual(self.session.task_goals.goals[0]['status'],'completed')
            self.assertEqual(self.session.task_goals.goals[0]['completion']['semantic']
                             ['agent_task_review']['result'],'satisfied')
            self.assertEqual(self.session.state['status'],'succeeded')
            self.assertEqual(actor.requests,1)
        finally:actor.close()

    def test_completion_refuses_movement_after_offer(self):
        self.session.record_task([point_goal('elevator')])
        navigate(self.session,'elevator');self.nav.arrive();self.session.tick()
        facts=self.session.prompt()['current_state']['completion_evidence']
        self.assertEqual(facts['missing'],[])
        context=self.session.context()
        self.nav.state.update(stopped=False,pose=[1.,1.,0.])
        result=self.session.call('complete_subtask',_context=context,goal_id='elevator',evidence='先前已到达')
        self.assertEqual(result['status'],'unproven')
        self.assertFalse(self.session.task_goals.finished())

    def test_stopped_trigger_restarts_after_missing_measurements(self):
        monitor=TaskMonitor(self.catalog);monitor.configure('g','停稳复核',stopped_s=1.)
        nav=dict(handle={'call_id':'c'},status='running',goal_id='g',context_lost=False,connected=True)
        def update(stamp):
            monitor.update(nav,dict(stamp_s=stamp,origin_stamp_s=stamp,origin_frame_id='sim_odom',
                origin_pose=[0.,0.,0.],localization_status='valid',handle={'call_id':'c'},stopped=True))
        update(0.);update(1.1)
        self.assertIsNone(monitor.take())
        for stamp in (1.35,1.6,1.85,2.1):update(stamp)
        self.assertEqual(monitor.take()['reasons'][0]['kind'],'stopped_duration')

    def test_combined_motion_stop_and_timeout_triggers_use_new_pose_times(self):
        monitor=TaskMonitor(self.catalog)
        monitor.configure('g','复核',distance_m=.5,rotation_rad=.5,stopped_s=1.,timeout_s=3.)
        nav=dict(handle={'call_id':'c'},status='running',goal_id='g',context_lost=False,connected=True)
        def update(stamp,pose,stopped=False):
            monitor.update(nav,dict(stamp_s=stamp,origin_stamp_s=stamp,origin_frame_id='sim_odom',
                origin_pose=pose,localization_status='valid',handle={'call_id':'c'},stopped=stopped))
        update(0.,[0.,0.,0.]);update(1.,[.6,0.,.6],True)
        self.assertEqual({x['kind'] for x in monitor.take()['reasons']},{'distance_progress','rotation_progress'})
        for stamp in (1.25,1.5,1.75,2.):update(stamp,[.6,0.,.6],True)
        self.assertEqual(monitor.take()['reasons'][0]['kind'],'stopped_duration')
        update(3.,[.6,0.,.6],True)
        self.assertEqual(monitor.take()['reasons'][0]['kind'],'monitor_timeout')
        update(4.,[.6,0.,.6],True)
        self.assertIsNone(monitor.take())

    def test_observation_stage_monitor_wait_and_operator_review(self):
        goal=dict(goal_id='inspect',kind='skill',target_id='',stage_type='observation',description='查看现场')
        self.session.call('record_task',goals=[goal])
        self.assertEqual(self.session.call('set_navigation_monitor',goal_id='inspect',focus='查看现场',
                                           interval_s=5)['status'],'configured')
        self.assertEqual(self.session.call('wait_for_event',event='monitor')['status'],'waiting')
        self.session.tick();self.nav.t=5.1;self.session.tick()
        self.assertEqual(self.session.state['status'],'ready')
        self.assertEqual(self.session.monitor.snapshot()['last_trigger']['reasons'][0]['kind'],'semantic_review_due')
        self.session.call('wait_for_event',event='monitor')
        self.session.event('review')
        self.assertEqual(self.session.state['status'],'ready')
        self.assertEqual(self.session.monitor.snapshot()['last_trigger']['reasons'][0]['kind'],'operator_review_requested')


class BlockageFeedbackTests(ManualCase):
    def test_reference_distinguishes_an_occupied_destination_from_a_waypoint(self):
        cells = np.zeros((60, 60), np.int8)
        cells[40, 40] = 100
        scene = bundle(cells)
        geometry = VehicleGeometry([[-.2,-.2],[.2,-.2],[.2,.2],[-.2,.2]], np.eye(4), source='test')
        for behavior, expected in (('stop','destination_occupied'), ('pass_through','route_blocked')):
            with self.subTest(behavior=behavior):
                with ReferenceRuntime(load_config(),load_motion_config(),geometry,worker_factory=FakeWorker) as runtime:
                    goal = request('local',goal_behavior=behavior)
                    runtime.update(goal,scene,None,now=10.)
                    runtime.tick(now=10.,clock_domain='synthetic')
                    result = Planner(runtime.planning,geometry).query(goal,scene=scene,now=10.,clock_domain='synthetic')
                    self.assertEqual(result['reason'],'goal_occupied')
                    runtime.worker.reply(reference_envelope(result,goal,scene,None))
                    outcome = runtime.tick(now=10.,clock_domain='synthetic')['planning_observation']
                    self.assertEqual(outcome['kind'],expected)
                    self.assertEqual(outcome['blocked_position'],[4.,4.])
                    self.assertEqual(outcome['scene_binding'],scene.record['input_fingerprint'])
                    self.assertEqual(outcome['source_stamp_s'],10.)
                    runtime.update(dict(goal,request_id='replacement'),scene,None,now=10.)
                    self.assertIsNone(runtime.status(now=10.,clock_domain='synthetic')['planning_observation'])

    def test_local_control_preserves_geometry_stamp_and_inconclusive_status(self):
        scene = scene_at(10.)
        intent = request('local',goal_behavior='stop')
        packet = dict(request=intent,stamp_s=10.2,clock_domain='synthetic',feedback=dict(status='valid'),
                      scene_binding=scene.record['input_fingerprint'])
        for reason, kind in (('no_admissible_velocity','local_control_blocked'), ('certification_time_budget_exceeded',None)):
            packet['proposal']=dict(status='unavailable',reason=reason,unattempted_candidates=0,rejections={'sweep_occupied':3})
            observation=control_planning_observation(packet,scene,.5)
            self.assertEqual(observation['status'],'unknown')
            self.assertEqual(observation['kind'],kind)
            self.assertEqual(observation['source_stamp_s'],10.)
            state=AgentState()
            state.publish_control(packet,control_observation=observation)
            self.assertEqual(state.snapshot()['control']['control_observation'],observation)

    def setUp(self):
        super().setUp()
        self.events=[]
        self.skill=NavigationSkill(self.nav,self.catalog,'task',lambda name,_:self.events.append(name))

    def start(self, route=None):
        place=dict(goal_id='goal',place_id='elevator',frame_id='sim_odom',pose=[6.,4.],
            view_id='view',task_goal_binding='binding',requirement=dict(kind='point',target_id='elevator'))
        if route:
            place['route']=route
        self.assertEqual(self.skill.start(place,1)['status'],'accepted')

    def sample(self, now, source_stamp, *, status='blocked', kind='destination_occupied', request_override=None,
               preview_reason=None):
        handle=self.nav.handle
        expected=reference_request(handle,self.nav.request['pose'],self.nav.route,self.nav.route_index,self.catalog,
                                   route_context=spatial_context(self.nav.snapshot()))
        identity=request_override or expected
        observation=dict(source='reference',status=status,kind=kind,source_stamp_s=source_stamp,
            valid_until_s=source_stamp+5.,reason='goal_occupied' if status=='blocked' else None,
            goal_binding=goal_binding(identity), clock_domain='runtime_live',local_identity=['s',0,'odom'],
            map_binding=self.binding,scene_binding=str(source_stamp), **{k:identity[k] for k in
            ('request_id','task_id','goal_revision')})
        self.control.update(stamp_s=now,manual_preview=dict(owner=handle['call_id'],request_id=identity['request_id'],
            goal_revision=identity['goal_revision'],route_index=identity.get('route_index'),status='unavailable',reason=preview_reason,
            planning_observation=observation if preview_reason is None else None))
        self.feedback['stamp_s']=self.state['observation']['stamp_s']=now
        return self.skill.tick()

    def test_same_route_blockage_across_background_replanning(self):
        self.start(dict(waypoints=[[5.,4.],[6.,4.]],final_yaw=None))
        for stamp, reason in ((10.,'waiting_for_background_reference'),(11.1,'reference_observation_changed'),
                              (12.2,'waiting_for_background_reference')):
            self.assertFalse(self.sample(stamp+.1,stamp,kind='route_blocked'))
            self.assertFalse(self.sample(stamp+.2,stamp,preview_reason=reason))
            self.assertFalse(self.sample(stamp+.3,stamp,kind='route_blocked'))  # Same scan republished.
        self.assertFalse(self.sample(13.1,12.2,preview_reason='waiting_for_background_reference'))
        self.assertTrue(self.sample(13.3,13.2,kind='route_blocked'))
        proof=self.skill.record['blockage']
        self.assertEqual((proof['first_source_stamp_s'],proof['source_stamp_s'],proof['observation_count']),
                         (10.,13.2,4))
        self.assertFalse(self.sample(13.4,13.2,preview_reason='waiting_for_background_reference'))
        self.assertFalse(proof['current'])
        self.assertFalse(self.sample(14.4,14.3,kind='route_blocked'))
        self.assertEqual(self.events.count('navigation_blocked'),1)

    def test_pending_reference_expires_or_is_interrupted_by_other_feedback(self):
        self.start(dict(waypoints=[[5.,4.],[6.,4.]],final_yaw=None))
        def blocked(stamp):
            return self.sample(stamp,stamp,kind='route_blocked')

        self.assertFalse(blocked(10.1))
        self.assertFalse(self.sample(15.2,15.2,preview_reason='waiting_for_background_reference'))
        self.assertFalse(blocked(15.3))  # Previous scan expired while waiting.
        self.assertFalse(self.sample(17.,17.,status='clear'))
        self.assertFalse(blocked(18.4))
        self.assertFalse(self.sample(20.,20.,preview_reason='observation_unavailable'))
        self.assertFalse(blocked(21.5))
        wrong=reference_request(self.nav.handle,[6.,4.],self.nav.route,1,self.catalog)
        self.assertFalse(self.sample(24.,24.,preview_reason='waiting_for_background_reference',request_override=wrong))
        self.assertFalse(blocked(24.6))
        self.assertTrue(blocked(27.7))
        self.assertEqual(self.skill.record['blockage']['first_source_stamp_s'],24.6)

    def test_duplicate_source_and_unknown_never_trigger_then_new_failure_recovers(self):
        self.start()
        self.assertFalse(self.sample(10.1,10.))
        self.assertFalse(self.sample(13.2,10.))
        self.assertFalse(self.sample(13.3,13.3,status='unknown'))
        self.assertFalse(self.sample(13.4,13.4))
        self.assertTrue(self.sample(16.5,16.5))
        blockage=self.skill.record['blockage']
        self.assertEqual(blockage['first_source_stamp_s'],13.4)
        self.assertEqual(blockage['kind'],'destination_occupied')
        self.assertFalse(self.sample(16.6,16.5))
        self.assertEqual(self.events.count('navigation_blocked'),1)
        self.assertFalse(self.sample(16.7,16.7,status='unknown'))
        self.assertFalse(self.skill.record['blockage']['current'])
        self.assertTrue(self.sample(16.8,16.8,status='clear'))
        self.assertEqual(self.skill.record['status'],'running')
        self.assertIsNone(self.skill.record['blockage'])

    def test_changed_route_segment_drops_an_old_planner_report(self):
        self.start(dict(waypoints=[[5.,4.],[6.,4.]],final_yaw=None))
        old=reference_request(self.nav.handle,[6.,4.],self.nav.route,0,self.catalog)
        self.assertFalse(self.sample(10.1,10.1,kind='route_blocked'))
        self.assertTrue(self.sample(13.2,13.2,kind='route_blocked'))
        self.assertEqual(self.skill.record['blockage']['route_index'],0)
        self.nav.route_index=1
        self.assertTrue(self.sample(13.3,13.3,kind='route_blocked',request_override=old))
        self.assertIsNone(self.nav.snapshot()['planning_observation'])
        self.assertIsNone(self.skill.record['blockage'])

    def test_manual_detour_checks_matching_reference_path_even_with_free_waypoints(self):
        self.start(dict(waypoints=[[5.,4.],[6.,4.]],final_yaw=None))
        self.nav.detour_check=dict(position=[4.,5.],frame_id='sim_odom',tolerance_m=.2)
        self.sample(10.1,10.1,status='clear',kind=None)
        preview=self.control['manual_preview']
        preview['planning_observation']['result_binding']='new-path'
        preview.update(reference_frame='sim_odom',path_result_binding='old-path',
                       reference_path=[[4.,4.],[4.,5.],[5.,4.]])
        self.assertEqual(self.nav.snapshot()['planning_observation']['status'],'clear')
        preview['path_result_binding']='new-path'
        self.assertEqual(self.nav.snapshot()['planning_observation']['reason'],'detour_preview_crosses_prior_blockage')
        self.assertEqual(preview['planning_observation']['status'],'clear')
        preview.update(path_result_binding='different-path',reference_path=[[4.,4.],[5.,4.]])
        preview['planning_observation']['result_binding']='different-path'
        self.assertEqual(self.nav.snapshot()['planning_observation']['status'],'clear')

    def test_gaps_or_inconclusive_results_break_sustained_evidence(self):
        self.start()
        self.assertFalse(self.sample(10.1,10.1))
        self.assertFalse(self.sample(16.2,16.2))
        self.assertTrue(self.sample(19.3,19.3))
        self.assertFalse(self.sample(19.4,19.3,status='unknown'))
        self.assertFalse(self.sample(19.5,19.3))
        self.assertFalse(self.sample(19.6,19.6))
        self.assertFalse(self.skill.record['blockage']['current'])
        self.assertFalse(self.sample(22.7,22.7))
        self.assertTrue(self.skill.record['blockage']['current'])
        self.assertEqual(self.events.count('navigation_blocked'),1)
        self.assertEqual(self.skill.record['blockage']['first_source_stamp_s'],19.6)
        self.assertFalse(self.sample(30.,30.))
        self.assertFalse(self.skill.record['blockage']['current'])

    def test_recovery_cancel_requires_matching_fresh_stop(self):
        self.start()
        handle=self.nav.handle
        self.skill.cancel()
        self.skill.record['recovery_cancel_stamp_s']=10.
        self.control['stamp_s']=self.state['observation']['stamp_s']=10.2
        self.assertFalse(self.skill.tick())  # Stop estimate predates the cancellation sample.
        self.control['stamp_s']=self.state['observation']['stamp_s']=10.3
        self.feedback.update(stamp_s=10.3,velocity=[.2,0.])
        self.assertFalse(self.skill.tick())
        self.control['stamp_s']=self.state['observation']['stamp_s']=10.4
        self.feedback.update(stamp_s=10.4,velocity=[0.,0.])
        self.assertTrue(self.skill.tick())
        self.assertEqual(self.skill.record['status'],'cancelled')
        self.assertEqual(self.skill.record['recovery_stop']['handle'],handle)
        self.assertEqual(self.skill.record['recovery_stop']['stop_measurement_stamp_s'],10.4)
