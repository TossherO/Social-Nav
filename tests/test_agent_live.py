"""Live intent ownership and arrival evidence; no physical hardware is used."""
from collections import deque
import copy
from pathlib import Path
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock
from runtime.command import CommandInbox
from decision.agent.tools.navigation import NavigationSkill


class LiveIntentTests(unittest.TestCase):
    def setUp(self):
        self.sent=[]
        self.chassis=dict(state='armed',status_fresh=True,arm_revision=1)
        self.control=dict(request=None,map_binding=dict(valid=True),goal_observation={})
        self.inbox=object.__new__(CommandInbox)
        self.inbox.agent_execution=True
        self.inbox.agent_owner=self.inbox.follow_observer=None
        self.inbox.direct_goal_owner=None
        self.inbox.direct_goal_revisions={}
        self.inbox.serial_goal=None
        self.inbox.retired_serial_goal_revisions={}
        self.inbox.initial_goal=None
        self.inbox.live_goal_revisions={}
        self.inbox.operator_rearm_required=False
        self.inbox.operator_cancel_arm_revision=None
        self.inbox.lock=threading.Lock()
        self.inbox.pending=deque()
        self.inbox.route_preempted=False
        self.inbox.session=SimpleNamespace(status=lambda:dict(chassis=self.chassis),note_command=lambda *a:None)
        self.inbox.safety=SimpleNamespace(command=Mock(side_effect=lambda *a, **_:self.sent.append(a)))
        self.inbox.agent_state=SimpleNamespace(snapshot=lambda:dict(control=self.control,received_age_s=.01))
        self.goal=dict(request_id='one',task_id='task',goal_revision=1,mode='mapped',frame_id='map',
                       target_reference='base_link',goal=[1.,2.,0.],map_snapshot_id='static')

    def test_requires_manual_arm_and_current_map(self):
        self.chassis['state']='disarmed'
        with self.assertRaisesRegex(ValueError,'manual_arming_required'):self.inbox.agent_live('goal',self.goal)
        self.chassis['state']='armed';self.control['map_binding']['valid']=False
        with self.assertRaisesRegex(ValueError,'live_navigation_state_unavailable'):self.inbox.agent_live('goal',self.goal)
        self.assertEqual(self.sent,[])

    def test_serial_disconnect_retires_owned_goal_before_rearming(self):
        self.inbox.safety.serial_link_epoch = 1
        self.inbox.agent_live('goal', self.goal)
        self.inbox.safety.command.assert_called_once_with('goal', self.goal, serial_link_epoch=1)
        self.assertEqual(self.inbox.drain(), [('goal', self.goal)])
        self.inbox.safety.serial_link_epoch = 2
        pending = self.inbox.drain()
        self.assertEqual(pending[0][0], 'operator_cancel')
        self.assertEqual(pending[0][1]['target'], dict(task_id='task', goal_revision=1))
        self.assertIsNone(self.inbox.agent_owner)
        self.assertTrue(self.inbox.operator_rearm_required)
        self.inbox.safety.serial_link_epoch = 3
        self.assertEqual(self.inbox.drain(), [])
        self.assertEqual(self.sent[-1], ('operator_cancel', {}))

    def test_serial_disconnect_while_sending_does_not_relabel_plain_goal(self):
        from runtime.safety import SafetyProcess

        safety = SafetyProcess.__new__(SafetyProcess)
        link = SimpleNamespace(value=1)
        safety.chassis = SimpleNamespace(serial_link=link)
        safety._send = Mock()
        self.inbox.safety = safety
        self.inbox.session.note_command = lambda *_: setattr(link, 'value', 3)
        self.inbox.offer('goal', self.goal)
        self.assertEqual(safety._send.call_args.args[0]['serial_link_epoch'], 1)
        self.assertIsNone(self.inbox.direct_goal_owner)
        items = self.inbox.drain()
        self.assertEqual(items, [('goal', self.goal), ('operator_cancel', {
            'target': {'task_id': 'task', 'goal_revision': 1}, 'follow_call': None})])
        self.assertTrue(self.inbox.operator_rearm_required)
        with self.assertRaisesRegex(ValueError, 'retired_serial_goal_revision'):
            self.inbox.offer('goal', self.goal)

    def test_retarget_preserves_serial_epoch_across_enqueue(self):
        safety = self.inbox.safety
        safety.serial_link_epoch = 1
        self.inbox.agent_live('goal', self.goal)
        self.control['request'] = copy.deepcopy(self.goal)
        self.inbox.session.note_command = lambda *_: setattr(safety, 'serial_link_epoch', 3)
        retarget = dict(self.goal, goal_revision=2, goal=[2., 3., 0.])
        self.inbox.agent_live_retarget(dict(previous_revision=1, goal=retarget))
        safety.command.assert_called_with('goal', retarget, serial_link_epoch=1)

    def test_initial_goal_waits_for_first_link_and_retires_on_disconnect(self):
        self.inbox.safety.serial_link_epoch = 0
        self.inbox.queue_initial_goal(self.goal)
        self.assertEqual(self.inbox.drain(), [])
        self.assertEqual(self.sent, [])
        self.inbox.safety.serial_link_epoch = 1
        self.assertEqual(self.inbox.drain(), [('goal', self.goal)])
        self.inbox.safety.command.assert_called_once_with('goal', self.goal, serial_link_epoch=1)
        self.inbox.safety.serial_link_epoch = 3
        self.assertEqual(self.inbox.drain(), [('operator_cancel', {
            'target': {'task_id': 'task', 'goal_revision': 1}, 'follow_call': None})])
        self.assertIsNone(self.inbox.serial_goal)

    def test_deferred_initial_goal_is_not_admitted_after_first_link_disconnects(self):
        self.inbox.safety.serial_link_epoch = 0
        self.inbox.queue_initial_goal(self.goal)
        self.inbox.safety.serial_link_epoch = 3
        self.assertEqual(self.inbox.drain(), [])
        self.assertEqual(self.sent, [])

    def test_follow_packet_keeps_admission_epoch_if_status_read_races_reconnect(self):
        import time
        from runtime.safety import SafetyProcess

        safety = SafetyProcess.__new__(SafetyProcess)
        link = SimpleNamespace(value=1)
        safety.chassis = SimpleNamespace(serial_link=link)
        safety._send = Mock()
        self.inbox.safety = safety
        self.inbox.agent_owner = dict(kind='follow', live=True, request_id='one',
            internal_task_id='task', internal_revision=0, arm_revision=1, heartbeat_mono=time.monotonic())
        def chassis_status():
            link.value = 3
            return {'chassis': self.chassis}
        self.inbox.session.status = chassis_status
        self.assertTrue(self.inbox.follow_goal({'call_id': 'one'}, self.goal, packet={'data': 1}))
        sent = safety._send.call_args.args[0]
        self.assertEqual(sent['goal'], self.goal)
        self.assertEqual(sent['serial_link_epoch'], 1)

    def test_goals_do_not_override_another_owner_or_unfinished_goal(self):
        self.control['request']=dict(request_id='manual')
        with self.assertRaisesRegex(ValueError,'another_goal_is_active'):self.inbox.agent_live('goal',self.goal)
        self.control['request']=None
        self.inbox.agent_live('goal',self.goal)
        self.control['request']=copy.deepcopy(self.goal)
        second=dict(self.goal,request_id='two',goal_revision=2)
        with self.assertRaisesRegex(ValueError,'previous_agent_goal_not_completed'):self.inbox.agent_live('goal',second)
        self.control['goal_observation']=dict(status='criteria_held',task_id='task',goal_revision=1)
        self.inbox.agent_live('goal',second)
        self.assertEqual([item[1]['request_id'] for item in self.sent],['one','two'])

    def test_manual_goal_revokes_agent_and_old_cancel_cannot_preempt_it(self):
        self.inbox.agent_live('goal',self.goal)
        manual=dict(self.goal,request_id='manual',task_id='operator')
        self.inbox.offer('goal',manual)
        with self.assertRaisesRegex(ValueError,'agent_goal_ownership_lost'):
            self.inbox.agent_live('cancel',dict(task_id='task',goal_revision=1))
        self.assertEqual(self.sent[-1],('goal',manual))

    def test_hold_requires_owned_current_arrival_and_next_goal_requires_fresh_stop(self):
        self.inbox.agent_live('goal',self.goal)
        self.control['request']=copy.deepcopy(self.goal)
        target=dict(task_id='task',goal_revision=1)
        with self.assertRaisesRegex(ValueError,'agent_goal_not_ready_for_hold'):
            self.inbox.agent_live('hold',target)
        self.control['goal_observation']=dict(status='criteria_held',task_id='task',goal_revision=1)
        self.inbox.agent_live('hold',target)
        self.assertEqual(self.sent[-1],('goal_hold',target))
        second=dict(self.goal,request_id='two',goal_revision=2)
        with self.assertRaisesRegex(ValueError,'previous_agent_goal_not_completed'):
            self.inbox.agent_live('goal',second)
        self.control.update(request=None,cancelled_request=target,stamp_s=10.,
            localization=dict(health=0,session_id='s',generation=0,frame_id='odom'))
        with self.assertRaisesRegex(ValueError,'previous_agent_goal_not_completed'):
            self.inbox.agent_live('goal',second)
        self.control['idle_feedback']=dict(status='valid',source='causal_algorithm_poses_not_chassis_feedback',
            local_identity=['s',0,'odom'],stamp_s=10.,velocity=[0.,0.])
        self.control['idle_feedback']['velocity']=[1.,0.]
        with self.assertRaisesRegex(ValueError,'previous_agent_goal_not_completed'):
            self.inbox.agent_live('goal',second)
        self.control['idle_feedback']['velocity']=[0.,0.]
        self.inbox.agent_live('goal',second)
        self.assertEqual(self.sent[-1],('goal',second))

    def test_cancel_during_hold_still_disarms_and_blocks_old_owner(self):
        self.inbox.agent_live('goal',self.goal)
        self.control.update(request=copy.deepcopy(self.goal),
            goal_observation=dict(status='criteria_held',task_id='task',goal_revision=1))
        target=dict(task_id='task',goal_revision=1)
        self.inbox.agent_live('hold',target)
        self.inbox.agent_live('cancel',target)
        self.assertEqual(self.sent[-1],('cancel',target))
        self.assertIsNone(self.inbox.agent_owner)
        with self.assertRaisesRegex(ValueError,'agent_goal_ownership_lost'):
            self.inbox.agent_live('hold',target)

    def test_safety_hold_clears_goal_but_manual_cancel_and_override_disarm(self):
        from runtime.safety import _apply_command
        events=[];engine=SimpleNamespace(command=lambda *args:events.append(args))
        arm=dict(enabled=True,revision=3);target=dict(task_id='task',goal_revision=1)
        _apply_command(engine,arm,object(),'goal_hold',target)
        self.assertEqual(events[-1],('cancel',target))
        self.assertEqual(arm,dict(enabled=True,revision=3))
        _apply_command(engine,arm,object(),'cancel',target)
        self.assertEqual(arm,dict(enabled=False,revision=4))
        arm['enabled']=True
        _apply_command(engine,arm,object(),'override',dict(manual_override=True,emergency_stop=False))
        self.assertEqual(arm,dict(enabled=False,revision=5))


    def test_route_goal_is_bound_to_dispatch_context_and_owner(self):
        binding=dict(valid=True,map_id='map-id',map_frame='map',association_generation=1)
        context=dict(clock_domain='runtime_live',local_identity=['s',0,'odom'],map_binding=binding)
        self.control.update(map_binding=binding,stamp_s=10.,agent_mapped_pose=dict(context,pose=[0.,0.,0.],stamp_s=10.))
        route=dict(self.goal,goal_behavior='stop',route_waypoints=[[0.,0.],[1.,2.]],
                   route_checkpoint_indices=[0],route_context=context,route_after_stamp_s=10.)
        wrong=dict(route,route_context=dict(context,local_identity=['s',1,'odom']))
        with self.assertRaisesRegex(ValueError,'agent_route_dispatch_context_changed'):
            self.inbox.agent_live('goal',wrong)
        self.assertEqual(self.sent,[])
        self.assertTrue(self.inbox.agent_live('goal',route)['accepted'])
        self.assertEqual(self.sent,[('goal',route)])
        self.assertEqual(self.inbox.drain(),[('goal',route)])
        self.control['request']=route
        with self.assertRaisesRegex(ValueError,'agent_retarget_ownership_or_state_invalid'):
            self.inbox.agent_live_retarget(dict(previous_revision=1,goal=dict(route,goal_revision=2)))
        self.inbox.agent_live('cancel',dict(task_id='task',goal_revision=1))
        self.assertIsNone(self.inbox.agent_owner)


class LiveRouteProgressTests(unittest.TestCase):
    def test_association_pause_requires_new_evidence_and_preserves_route_progress(self):
        from decision.agent.core.route import validate_route_progress
        from runtime.control import GoalAssociation, RouteProgress

        binding = dict(valid=True, map_id='map-id', map_frame='map', map_revision=0,
                       association_session='map-session', association_generation=1)
        context = dict(clock_domain='runtime_live', local_identity=['s', 0, 'odom'], map_binding=binding)
        request = dict(route_waypoints=[[0., 0.], [1., 0.]], route_context=context, route_after_stamp_s=10.)
        progress = RouteProgress(request)
        gate = GoalAssociation(context)
        start = dict(context, pose=[0., 0., 0.], stamp_s=10.1, association_stamp_s=10.1)
        progress.observe(start, 10.1)
        row = dict(session_id='s', generation=0, frame_id='odom', health=0, stamp_s=10.2, status='LOCAL_ONLY')
        self.assertEqual(gate.update(start, row, now=10.2, mono=1., environment_fault=None), 'waiting')
        row.update(stamp_s=10.7, status='PRIOR_ASSOCIATED')
        self.assertEqual(gate.update(start, row, now=10.7, mono=1.5, environment_fault=None), 'waiting')
        new_binding = dict(binding, association_generation=2)
        recovered = dict(start, map_binding=new_binding, pose=[1., 0., 0.], stamp_s=10.8,
                         association_stamp_s=10.7)
        self.assertEqual(gate.update(recovered, row, now=10.8, mono=1.6, environment_fault=None), 'recovered')
        progress.resume(gate.context)
        progress.observe(recovered, 10.8, final_criteria=True)
        report = progress.snapshot()
        proof = dict(route_visits=report['visits'], route_map_bindings=report['map_bindings'],
                     context=report['context'], handle={}, frame_id='map', stamp_s=10.8, source='runtime_live_observer')
        for visit in proof['route_visits']:
            visit['handle'] = {}
        self.assertEqual([v['map_binding']['association_generation'] for v in proof['route_visits']], [1, 2])
        self.assertEqual(validate_route_progress(progress.route, proof)['status'], 'met')
        self.assertEqual(validate_route_progress(progress.route, dict(proof, route_map_bindings=None))['status'], 'unproven')
        from decision.agent.core.completion import navigation_facts
        from decision.agent.core.route import route_attempt_evidence, visited_checkpoints
        handle = dict(plan_revision=1, call_id='route')
        proof['handle'] = handle
        for visit in proof['route_visits']:
            visit['handle'] = handle
        points = progress.route['waypoints']
        state = dict(row, clock_domain='runtime_live', map_binding=new_binding, source=proof['source'],
                     stamp_s=10.8, origin_stamp_s=10.8, origin_pose=recovered['pose'], origin_frame_id='map',
                     chassis_state='armed', chassis_status_fresh=True, stop_observation=True, stopped=True)
        session = SimpleNamespace(navigation=SimpleNamespace(scope='live'), state=dict(revision=1),
            catalog=SimpleNamespace(value=dict(frame_id='map')), skill=SimpleNamespace(record=dict(handle=handle,status='held')),
            task_goals=SimpleNamespace(geometry=lambda *_: {}, checkpoint_met=lambda point, xy: point == xy))
        selected = dict(handle=handle, route=progress.route, frame_id='map')
        goal = dict(requirement=dict(kind='sequence', checkpoints=points))
        facts = navigation_facts(session, goal, state, selected, [proof])
        self.assertEqual(facts['status'], 'available', facts)
        self.assertEqual(facts['checks']['sequence_checkpoint_progress']['confirmed_count'], 2)

        # A withdrawal freezes visits in their original association. A later call
        # can count them only if the runtime witnessed a transition to its map.
        blockage = dict(handle=handle, reason='route_blocked', route_visits=proof['route_visits'][:1],
                        route_map_bindings=proof['route_map_bindings'])
        attempt = route_attempt_evidence(selected, state, [], blockage)
        self.assertEqual(attempt['visits'], blockage['route_visits'])
        replacement = dict(handle, call_id='replacement')
        third = dict(new_binding, association_generation=3)
        def confirmed(chain):
            return visited_checkpoints([attempt], points, session.task_goals.checkpoint_met,
                context=dict(context, map_binding=third), handle=replacement, route_map_bindings=chain)
        self.assertEqual(confirmed([new_binding, third]), 1)
        self.assertEqual(confirmed([third]), 0)
        self.assertEqual(confirmed([dict(binding, map_id='other-map'), third]), 0)
        self.assertEqual(confirmed([dict(binding, association_generation=4), third]), 0)
        from navigation.planning.inputs import request_status
        scene = SimpleNamespace(record=dict(clock_domain='runtime_live', session_id='s', generation=0,
                                            frame_id='odom', prior=new_binding))
        planned = dict(request, mode='mapped', goal=[1., 0.])
        self.assertIsNone(request_status(planned, scene, 10.8, 'runtime_live'))
        scene.record['prior'] = dict(new_binding, map_id='other-map')
        self.assertEqual(request_status(planned, scene, 10.8, 'runtime_live'), 'route_context_unavailable')

        for fault in ('timeout', 'local_reset', 'map_change'):
            with self.subTest(fault=fault):
                gate = GoalAssociation(context)
                self.assertEqual(gate.update(None, row, now=10.7, mono=1., environment_fault=None), 'waiting')
                later_row = dict(row, generation=1) if fault == 'local_reset' else row
                incoming = (dict(recovered, map_binding=dict(new_binding, map_id='another-map'))
                            if fault == 'map_change' else recovered)
                mono = 3. if fault == 'timeout' else 1.2
                self.assertEqual(gate.update(incoming, later_row, now=10.8, mono=mono, environment_fault=None), 'failed')
                self.assertEqual(gate.update(recovered, row, now=10.8, mono=mono, environment_fault=None), 'failed')

    def test_waypoints_require_ordered_fresh_pose_and_final_stop_criteria(self):
        from runtime.control import RouteProgress

        context=dict(clock_domain='runtime_live',local_identity=['s',0,'odom'],
                     map_binding=dict(valid=True,map_frame='map',association_generation=1))
        request=dict(route_waypoints=[[0.,0.],[1.,0.],[0.,0.]],route_checkpoint_indices=[1],
                     route_context=context,route_after_stamp_s=10.)
        progress=RouteProgress(request)

        def observe(stamp, x, *, mapped_context=context, final=False):
            progress.observe(dict(mapped_context,pose=[x,0.,0.],stamp_s=stamp),stamp,final_criteria=final)

        observe(10.,0.)
        self.assertEqual(progress.visits,[])
        observe(10.1,1.)
        self.assertEqual(progress.index,0)
        observe(10.2,0.)
        observe(10.2,1.)
        observe(10.3,.7)
        observe(10.4,1.,mapped_context=dict(context,local_identity=['s',1,'odom']))
        observe(10.5,1.,mapped_context=dict(context,map_binding=dict(context['map_binding'],association_generation=2)))
        self.assertEqual(progress.index,1)
        observe(10.6,1.)
        self.assertTrue(progress.final_leg)
        observe(10.7,0.)
        self.assertEqual(len(progress.visits),2)
        observe(10.8,0.,final=True)
        self.assertEqual([visit['stamp_s'] for visit in progress.visits],[10.2,10.6,10.8])
        replacement=RouteProgress(dict(request,route_after_stamp_s=10.8))
        self.assertNotEqual(replacement.request_binding,progress.request_binding)
        self.assertFalse(replacement.final_leg)


class LiveCompletionTests(unittest.TestCase):
    def test_live_goal_survives_reported_association_recovery_but_not_disarm(self):
        from tests.test_agent import ScriptedFeedback

        nav = ScriptedFeedback()
        nav.scope = 'live'
        initial = dict(valid=True, map_id='map-id', map_frame='map', map_revision=0,
                       association_session='map-session', association_generation=1)
        nav.state.update(scope='live', chassis_state='armed', chassis_status_fresh=True,
                         localization_status='valid', map_binding=initial, status='running')
        events = []
        skill = NavigationSkill(nav, None, 'task', lambda event, _: events.append(event))
        handle = dict(call_id='goal', task_id='task', goal_revision=1)
        skill.record.update(status='running', handle=handle)
        nav.state.update(handle=handle, map_binding=dict(valid=False), goal_association='waiting')
        skill.tick()
        self.assertTrue(skill.record['association_waiting'])
        self.assertEqual(skill.record['handle'], handle)
        self.assertFalse(skill.record['context_lost'])
        recovered = dict(initial, association_generation=2)
        nav.state.update(map_binding=recovered, goal_association='recovered')
        skill.tick()
        self.assertFalse(skill.record['association_waiting'])
        self.assertEqual(skill.context['map_binding'], recovered)
        self.assertEqual(skill.record['handle'], handle)
        self.assertEqual(events, ['navigation_association_waiting', 'navigation_association_recovered'])
        nav.state.update(chassis_state='disarmed', goal_association='waiting')
        skill.tick()
        self.assertEqual(skill.record['reason'], 'chassis_disarmed_or_status_unavailable')
        self.assertEqual(skill.record['status'], 'stopping')

    def test_live_route_arrival_requires_bound_visits_and_final_dwell(self):
        from decision.agent import CONFIG_DIR
        from decision.agent.adapters.shadow import RuntimeLiveNavigation
        from decision.agent.tools.places import Catalog
        from runtime.control import RouteProgress

        catalog=copy.deepcopy(Catalog.load(CONFIG_DIR/'simulation.json').value)
        catalog.update(scope='development_prior',map_snapshot_id='static',localization_map_id='map-id')
        binding=dict(valid=True,map_id='map-id',map_frame='sim_odom',association_generation=1)
        context=dict(clock_domain='runtime_live',local_identity=['s',0,'odom'],map_binding=binding)
        loc=dict(session_id='s',generation=0,frame_id='odom',health=0)
        mapped=dict(context,pose=[4.,4.,0.],stamp_s=10.)
        control=dict(clock_domain='runtime_live',stamp_s=10.,request=None,feedback={},
                     localization=loc,map_binding=binding,agent_mapped_pose=mapped)
        state=dict(control=control,received_age_s=.01,agent_owner=None,
                   chassis=dict(state='armed',status_fresh=True,arm_revision=3))
        calls=[]
        def exchange(kind,value):
            calls.append(kind)
            control['request']=copy.deepcopy(value)
            state['agent_owner']=dict(request_id=value['request_id'],arm_revision=3)
            return dict(accepted=True)

        nav=RuntimeLiveNavigation(Catalog(catalog),SimpleNamespace(snapshot=lambda **_:state,exchange=exchange))
        route=dict(waypoints=[[4.,4.],[6.,4.],[4.,4.]],yaw_required=False)
        handle=dict(call_id='route',task_id='full-task',goal_revision=1)
        nav.start_route(dict(route=route,pose=[4.,4.,0.]),handle)
        self.assertEqual(calls,['goal'])
        self.assertEqual(control['request']['goal'],[4.,4.])
        self.assertEqual(control['request']['route_waypoints'],route['waypoints'])
        progress=RouteProgress(control['request'])
        stopped=dict(status='valid',source='causal_algorithm_poses_not_chassis_feedback',
                     local_identity=['s',0,'odom'],pose=[4.,4.,0.],velocity=[0.,0.],stamp_s=12.)
        evidence=dict(status='criteria_held',task_id='full-task',goal_revision=1,source=stopped['source'],
                      request_binding=progress.request_binding)
        control.update(stamp_s=12.,goal_observation=evidence,feedback=stopped,
                       agent_mapped_pose=dict(mapped,stamp_s=12.),route_progress=progress.snapshot())
        self.assertFalse(nav.snapshot()['arrival_observation'])
        self.assertEqual(nav.snapshot()['route_visited_count'],0)
        progress.observe(dict(mapped,stamp_s=10.1),10.1)
        self.assertEqual(nav.snapshot()['route_visited_count'],1)
        progress.observe(dict(mapped,pose=[6.,4.,0.],stamp_s=11.),11.)
        progress.observe(dict(mapped,stamp_s=12.),12.,final_criteria=True)
        control['goal_observation']=dict(evidence,status='holding')
        self.assertFalse(nav.snapshot()['arrival_observation'])
        control['goal_observation']=evidence
        self.assertTrue(nav.snapshot()['arrival_observation'])
        self.assertEqual(nav.snapshot()['route_visited_count'],3)
        self.assertEqual([visit['handle'] for visit in nav.snapshot()['route_visits']],[handle]*3)
        control['route_progress']=dict(progress.snapshot(),request_binding='retired')
        self.assertFalse(nav.snapshot()['arrival_observation'])
        self.assertIsNone(nav.snapshot()['route_visited_count'])

    def test_live_adapter_uses_current_map_pose_without_stale_rgb(self):
        from decision.agent import CONFIG_DIR
        from decision.agent.tools.places import Catalog
        from decision.agent.adapters.shadow import RuntimeLiveNavigation
        value=copy.deepcopy(Catalog.load(CONFIG_DIR/'simulation.json').value)
        value.update(scope='development_prior',map_snapshot_id='static',localization_map_id='map-id')
        binding=dict(valid=True,map_id='map-id',map_frame='sim_odom')
        mapped=dict(pose=[5.,4.,0.],stamp_s=10.,clock_domain='runtime_live',
                    local_identity=['s',0,'odom'],map_binding=binding)
        control=dict(clock_domain='runtime_live',stamp_s=10.,request=None,feedback={},idle_feedback={},
            localization=dict(session_id='s',generation=0,frame_id='odom',health=0),map_binding=binding,
            agent_mapped_pose=mapped)
        obs=dict(local_identity=['s',0,'odom'],clock_domain='runtime_live',map_binding=binding,
                 map_base_pose=[1.,2.,0.],stamp_s=8.)
        state=dict(control=control,observation=obs,received_age_s=.01,
                   chassis=dict(state='armed',status_fresh=True,arm_revision=3),agent_owner=None)
        nav=RuntimeLiveNavigation(Catalog(value),SimpleNamespace(snapshot=lambda **_:state))
        self.assertEqual(nav.snapshot()['origin_pose'],[5.,4.,0.])
        control['agent_mapped_pose']=None
        self.assertIsNone(nav.snapshot()['origin_pose'])

    def test_idle_stop_requires_unowned_fresh_localization_feedback(self):
        from decision.agent import CONFIG_DIR
        from decision.agent.tools.places import Catalog
        from decision.agent.adapters.shadow import RuntimeLiveNavigation
        value=copy.deepcopy(Catalog.load(CONFIG_DIR/'simulation.json').value)
        value.update(scope='development_prior',map_snapshot_id='static',localization_map_id='map-id')
        binding=dict(valid=True,map_id='map-id',map_frame='sim_odom')
        feedback=dict(status='valid',source='causal_algorithm_poses_not_chassis_feedback',
                      local_identity=['s',0,'odom'],stamp_s=10.,pose=[1.,2.,0.],velocity=[0.,0.])
        control=dict(clock_domain='runtime_live',stamp_s=10.,request=None,feedback={},idle_feedback=feedback,
                     localization=dict(session_id='s',generation=0,frame_id='odom',health=0),map_binding=binding)
        obs=dict(local_identity=['s',0,'odom'],clock_domain='runtime_live',map_binding=binding,
                 map_base_pose=[1.,2.,0.],stamp_s=10.)
        state=dict(control=control,observation=obs,received_age_s=.01,
                   chassis=dict(state='armed',status_fresh=True,arm_revision=3),agent_owner=None)
        nav=RuntimeLiveNavigation(Catalog(value),SimpleNamespace(snapshot=lambda **_:state))
        self.assertTrue(nav.snapshot()['idle_stop_observation'])
        self.assertFalse(nav.snapshot()['stop_observation'])
        feedback['velocity']=[.5,0.]
        self.assertFalse(nav.snapshot()['idle_stop_observation'])
        feedback['velocity']=[0.,0.];state['agent_owner']=dict(request_id='other')
        self.assertFalse(nav.snapshot()['idle_stop_observation'])
        state['agent_owner']=None;control['stamp_s']=11.
        self.assertFalse(nav.snapshot()['idle_stop_observation'])

    def test_exit_cancels_held_goal_but_does_not_repeat_pending_cancel(self):
        from decision.agent.workflows.live import cleanup_goal
        calls=[]
        nav=SimpleNamespace(handle=dict(task_id='task'),cancel_requested=True,
            cancel=lambda handle:calls.append(handle),tick=lambda:dict(stop_observation=True))
        result=cleanup_goal(nav,SimpleNamespace(record=dict(status='held')))
        self.assertTrue(result['requested']);self.assertTrue(result['stop_observed'])
        self.assertEqual(len(calls),1)
        result=cleanup_goal(nav,SimpleNamespace(record=dict(status='stopping')))
        self.assertFalse(result['requested']);self.assertEqual(len(calls),1)

    def test_two_goals_progress_with_held_first_goal_and_explicit_cancel(self):
        from decision.agent import CONFIG_DIR
        from decision.agent.core.session import AgentSession
        from decision.agent.core.store import Store
        from decision.agent.tools.places import Catalog
        from tests.test_agent import ScriptedFeedback,navigate,point_goal
        value=copy.deepcopy(Catalog.load(CONFIG_DIR/'simulation.json').value)
        value['scope']='development_prior'
        for place in value['places']:place['status']='manual_annotation'
        nav=ScriptedFeedback();nav.scope='live'
        nav.state.update(scope='live',origin_pose=[4.,4.,0.],origin_frame_id='sim_odom',origin_stamp_s=10.,
            arrival_observation=False,stop_observation=False,chassis_state='armed',chassis_status_fresh=True)
        original_tick=nav.tick
        def tick():
            feedback=original_tick()
            nav.state['origin_stamp_s']=feedback['stamp_s']
            return nav.snapshot()
        nav.tick=tick
        holds=[]
        def hold(handle):
            holds.append(copy.deepcopy(handle))
            nav.state.update(status='stopped',stopped=True,arrival_observation=False,stop_observation=True)
        nav.hold=hold
        with tempfile.TemporaryDirectory() as root:
            store=Store(Path(root)/'session.sqlite')
            try:
                session=AgentSession('two stops',Catalog(value),nav,store)
                session.call('record_task',goals=[point_goal('elevator'),point_goal('lobby_entrance')])
                self.assertEqual(navigate(session,'elevator')['status'],'accepted')
                nav.arrive();nav.state.update(arrival_observation=True,origin_pose=copy.deepcopy(nav.target_pose))
                session.tick()
                self.assertEqual(session.skill.record['status'],'holding')
                session.tick()
                self.assertEqual(session.skill.record['status'],'held')
                self.assertEqual(session.call('check_goal',goal_id='elevator')['status'],'completed')
                nav.state.update(stop_observation=False,arrival_observation=False)
                self.assertEqual(navigate(session,'lobby_entrance')['status'],'accepted')
                self.assertEqual(len(holds),1)
                self.assertEqual(session.task_goals.goals[1]['status'],'pending')
                session.event('cancel')
                self.assertEqual(nav.state['status'],'stopping')
            finally:store.close()

    def test_cancelled_goal_needs_fresh_idle_localization_not_command_ack(self):
        from decision.agent import CONFIG_DIR
        from decision.agent.tools.places import Catalog
        from decision.agent.adapters.shadow import RuntimeLiveNavigation
        value=copy.deepcopy(Catalog.load(CONFIG_DIR/'simulation.json').value)
        value.update(scope='development_prior',map_snapshot_id='static',localization_map_id='map-id')
        catalog=Catalog(value)
        binding=dict(valid=True,map_id='map-id',map_frame='sim_odom')
        handle=dict(task_id='task',goal_revision=1,call_id='call')
        feedback=dict(status='valid',source='causal_algorithm_poses_not_chassis_feedback',
                      local_identity=['s',0,'odom'],stamp_s=10.,pose=[1.,2.,0.],velocity=[0.,0.])
        control=dict(clock_domain='runtime_live',stamp_s=10.,request=dict(request_id='call'),feedback=feedback,
                     localization=dict(session_id='s',generation=0,frame_id='odom',health=0),map_binding=binding,
                     goal_observation=dict(status='criteria_held',task_id='task',goal_revision=1,source=feedback['source']))
        obs=dict(local_identity=['s',0,'odom'],clock_domain='runtime_live',map_binding=binding,
                 map_base_pose=[1.,2.,0.],stamp_s=10.)
        state=dict(control=control,observation=obs,received_age_s=.01,
                   chassis=dict(state='armed',status_fresh=True,arm_revision=3),
                   agent_owner=dict(request_id='call',arm_revision=3))
        client=SimpleNamespace(snapshot=lambda **kwargs:state,exchange=lambda *args:dict(accepted=True))
        nav=RuntimeLiveNavigation(catalog,client);nav.handle=handle
        self.assertTrue(nav.snapshot()['arrival_observation'])
        control['request']=None
        self.assertEqual(nav.snapshot()['status'],'pending')
        control['request']=dict(request_id='call')
        nav.cancel(handle)
        control.update(request=None,feedback={},cancelled_request=dict(task_id='task',goal_revision=1),idle_feedback=None)
        state['agent_owner']=None
        self.assertFalse(nav.snapshot()['stop_observation'])
        control['idle_feedback']=feedback
        self.assertTrue(nav.snapshot()['stop_observation'])
        feedback['local_identity']=['s',1,'odom']
        self.assertFalse(nav.snapshot()['stop_observation'])
        feedback['local_identity']=['s',0,'odom']
        control['stamp_s']=11.
        self.assertFalse(nav.snapshot()['stop_observation'])

    def test_arrival_requires_hold_then_fresh_stop(self):
        from decision.agent import CONFIG_DIR
        from decision.agent.tools.places import Catalog
        from tests.test_agent import ScriptedFeedback
        value=copy.deepcopy(Catalog.load(CONFIG_DIR/'simulation.json').value)
        value['scope']='development_prior'
        for place in value['places']:place['status']='manual_annotation'
        catalog=Catalog(value)
        nav=ScriptedFeedback();nav.scope='live';nav.state['scope']='live'
        nav.state.update(origin_pose=[4.,4.,0.],origin_frame_id='sim_odom',arrival_observation=False,stop_observation=False,
                         chassis_state='armed',chassis_status_fresh=True)
        holds=[]
        nav.hold=lambda handle:holds.append(copy.deepcopy(handle))
        skill=NavigationSkill(nav,catalog,'task',lambda *args:None)
        requirement=dict(kind='point',target_id='elevator')
        destination=dict(goal_id='goal',place_id='elevator',frame_id='sim_odom',pose=[5.,4.,0.],
                         view_id='view',task_goal_binding='binding',requirement=requirement)
        result=skill.start(destination,1)
        self.assertEqual(result['status'],'accepted')
        handle=skill.record['handle']
        nav.state.update(status='arrived',arrival_observation=True,stopped=True,origin_pose=[5.,4.,0.],
                         goal=dict(task_id='task',goal_revision=handle['goal_revision']))
        skill.tick()
        self.assertEqual(skill.record['status'],'holding')
        self.assertEqual(skill.record['completed'],[])
        self.assertEqual(holds,[handle])
        nav.state.update(status='stopped',arrival_observation=False,stop_observation=True)
        skill.tick()
        self.assertEqual(skill.record['status'],'held')
        self.assertEqual(skill.record['handle'],handle)
        proof=skill.record['completed'][0]
        self.assertEqual(proof['evidence_kind'],'localization_estimate')
        self.assertFalse(proof['execution_feedback'])
        self.assertFalse(proof['physical_acceptance'])
        skill.cancel(reason='operator_cancel')
        self.assertEqual(skill.record['status'],'stopping')
        self.assertEqual(nav.state['status'],'stopping')

    def test_manual_disarm_invalidates_agent_context_before_another_goal(self):
        from decision.agent import CONFIG_DIR
        from decision.agent.tools.places import Catalog
        from tests.test_agent import ScriptedFeedback
        value=copy.deepcopy(Catalog.load(CONFIG_DIR/'simulation.json').value);value['scope']='development_prior'
        for place in value['places']:place['status']='manual_annotation'
        nav=ScriptedFeedback();nav.scope='live';nav.state.update(scope='live',chassis_state='armed',chassis_status_fresh=True)
        skill=NavigationSkill(nav,Catalog(value),'task',lambda *args:None)
        destination=dict(goal_id='goal',place_id='elevator',frame_id='sim_odom',pose=[5.,4.,0.],
            view_id='view',task_goal_binding='binding',requirement=dict(kind='point',target_id='elevator'))
        self.assertEqual(skill.start(destination,1)['status'],'accepted')
        nav.state['chassis_state']='disarmed'
        skill.tick()
        self.assertTrue(skill.record['context_lost'])
        self.assertEqual(skill.record['status'],'stopping')
        self.assertEqual(skill.start(destination,1)['reason'],'navigation_context_unavailable')

    def test_explicit_rejection_is_not_treated_as_an_uncertain_submission(self):
        from decision.agent import CONFIG_DIR
        from decision.agent.tools.navigation import IntentRejected
        from decision.agent.tools.places import Catalog
        from tests.test_agent import ScriptedFeedback
        value=copy.deepcopy(Catalog.load(CONFIG_DIR/'simulation.json').value);value['scope']='development_prior'
        for place in value['places']:place['status']='manual_annotation'
        nav=ScriptedFeedback();nav.scope='live';nav.state.update(scope='live',chassis_state='armed',chassis_status_fresh=True)
        nav.start=lambda *_: (_ for _ in ()).throw(IntentRejected('manual_arming_required'))
        nav.cancel=lambda *_: self.fail('An explicitly rejected goal must not be cancelled as accepted')
        skill=NavigationSkill(nav,Catalog(value),'task',lambda *args:None)
        destination=dict(goal_id='goal',place_id='elevator',frame_id='sim_odom',pose=[5.,4.,0.],
            view_id='view',task_goal_binding='binding',requirement=dict(kind='point',target_id='elevator'))
        result=skill.start(destination,1)
        self.assertEqual(result['status'],'refused')
        self.assertEqual(result['reason'],'manual_arming_required')
        self.assertIsNone(skill.record['handle'])

    def test_rejected_live_submission_restores_previous_adapter_handle(self):
        from decision.agent.adapters.shadow import RuntimeLiveNavigation
        from decision.agent.tools.navigation import IntentRejected
        nav=object.__new__(RuntimeLiveNavigation)
        nav.catalog=SimpleNamespace(value=dict(frame_id='map',map_snapshot_id='map-id'))
        nav.handle=dict(call_id='old');nav.request=dict(request_id='old');nav.cancel_requested=True
        nav.client=SimpleNamespace(exchange=lambda *_:(_ for _ in ()).throw(IntentRejected('manual_arming_required')))
        with self.assertRaises(IntentRejected):
            nav.start(dict(pose=[1.,2.,0.]),dict(call_id='new',task_id='task',goal_revision=2))
        self.assertEqual(nav.handle,dict(call_id='old'))
        self.assertEqual(nav.request,dict(request_id='old'))
        self.assertTrue(nav.cancel_requested)

    def test_blocked_planner_notifies_once_without_issuing_an_extra_command(self):
        from decision.agent import CONFIG_DIR
        from decision.agent.tools.places import Catalog
        from tests.test_agent import ScriptedFeedback
        value=copy.deepcopy(Catalog.load(CONFIG_DIR/'simulation.json').value);value['scope']='development_prior'
        for place in value['places']:place['status']='manual_annotation'
        nav=ScriptedFeedback();nav.scope='live';nav.state.update(scope='live',chassis_state='armed',chassis_status_fresh=True)
        events=[];skill=NavigationSkill(nav,Catalog(value),'task',lambda kind,_:events.append(kind))
        destination=dict(goal_id='goal',place_id='elevator',frame_id='sim_odom',pose=[5.,4.,0.],
            view_id='view',task_goal_binding='binding',requirement=dict(kind='point',target_id='elevator'))
        self.assertEqual(skill.start(destination,1)['status'],'accepted')
        nav.state['planning_reason']='no_admissible_velocity'
        evidence=dict(source='dwa',status='blocked',kind='local_control_blocked',
            reason='no_admissible_velocity',goal_binding='goal',source_stamp_s=10.,valid_until_s=10.5)
        nav.state['planning_observation']=evidence
        self.assertFalse(skill.tick())
        for i in range(1,40):
            nav.t=i/4
            stamp=10+nav.t
            evidence.update(source_stamp_s=stamp,valid_until_s=stamp+.5)
            self.assertFalse(skill.tick())
        nav.t=10.
        evidence.update(source_stamp_s=20.,valid_until_s=20.5)
        self.assertTrue(skill.tick())
        self.assertEqual(skill.record['status'],'blocked')
        self.assertIsNotNone(skill.record['handle'])
        self.assertFalse(skill.tick())
        self.assertEqual(events.count('navigation_blocked'),1)
        nav.state['planning_reason']=None
        evidence.update(status='clear',source_stamp_s=20.2,valid_until_s=20.7)
        self.assertTrue(skill.tick())
        self.assertEqual(skill.record['status'],'running')

        skill.record['stage_type']='follow'
        nav.state['planning_observation']=None
        nav.state['planning_reason']='no_admissible_velocity'
        self.assertFalse(skill.tick())
        nav.t=21.
        self.assertTrue(skill.tick())
        self.assertEqual(skill.record['status'],'blocked')
        self.assertIsNone(skill.record['blockage'])

    def test_manual_disarm_stops_agent_loop_without_another_model_call(self):
        from decision.agent import CONFIG_DIR
        from decision.agent.core.loop import AgentLoop
        from decision.agent.core.session import AgentSession
        from decision.agent.core.store import Store
        from decision.agent.tools.places import Catalog
        from tests.test_agent import ScriptedFeedback,reply
        value=copy.deepcopy(Catalog.load(CONFIG_DIR/'simulation.json').value);value['scope']='development_prior'
        nav=ScriptedFeedback();nav.scope='live';nav.state.update(scope='live',chassis_state='armed',chassis_status_fresh=True)
        with tempfile.TemporaryDirectory() as root:
            store=Store(Path(root)/'session.sqlite')
            try:
                session=AgentSession('test',Catalog(value),nav,store)
                nav.state['chassis_state']='disarmed'
                actor=AgentLoop(session,lambda *_:reply('get_navigation_state'))
                try:
                    actor.tick()
                    self.assertEqual(session.state['status'],'needs_clarification')
                    self.assertEqual(session.state['reason'],'chassis_disarmed_or_status_unavailable')
                    self.assertEqual(actor.requests,0)
                finally:actor.close()
            finally:store.close()
