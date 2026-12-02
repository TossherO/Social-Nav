"""Offline checks of source-floor registration, geometry and execution release."""
import copy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from decision.agent import CONFIG_DIR
from decision.agent.adapters.runtime import LiveRuntimeClient
from decision.agent.core.session import AgentSession
from decision.agent.core.store import Store
from decision.agent.core.tasks import ELEVATOR_WAITING_GOAL_ID, TaskGoals
from decision.agent.tools.places import Catalog
from decision.agent.workflows.floor_handoff import ElevatorRide, release_floor_goal
from runtime.command import CommandInbox
from runtime.session import InteractiveSession
from tests.test_agent import ScriptedFeedback, point_goal, query_map


def floors():
    original = Catalog.load(CONFIG_DIR/'simulation.json').value
    catalogs = {}
    for floor in ('floor1', 'floor2'):
        value = dict(copy.deepcopy(original), scope='development_prior',floor_id=floor,
                     localization_map_id=f'{floor}-map')
        value['regions'][0].update(region_id='a-01', name='电梯等候区',
                                   polygon=[[5.,3.],[8.,3.],[8.,4.],[6.,4.],[6.,6.],[5.,6.]])
        value['places'].extend(dict(place_id=f'p-01-{i}',name=f'电梯{i}',status='manual_annotation',
                                    reference='base_link',pose=[5.,3.+i*.4,0.]) for i in range(1,5))
        catalogs[floor] = Catalog(value)
    return catalogs


def elevator(source='floor2', destination='floor1'):
    return dict(goal_id='lift', stage='elevator', description='乘电梯', floor_id=source, to_floor=destination)


class ElevatorDepartureTests(unittest.TestCase):
    def setUp(self):
        catalogs = self.catalogs = floors()
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.store = Store(Path(self.directory.name)/'session.sqlite')
        self.addCleanup(self.store.close)
        self.navigation = nav = ScriptedFeedback()
        nav.scope = 'live'
        nav.clock_domain = 'runtime_live'
        nav.state.update(scope='live', source='runtime_live_observer', clock_domain='runtime_live',
                         origin_pose=[5.5,5.,0.], origin_stamp_s=10., origin_frame_id='sim_odom',
                         map_binding=dict(valid=True,map_id='floor2-map',map_frame='sim_odom'),
                         input_stale=False, localization_status='valid', chassis_state='armed',
                         chassis_status_fresh=True, idle_stop_observation=True, stop_measurement_stamp_s=10.)
        self.session = AgentSession('乘电梯到一楼',catalogs['floor2'],nav,self.store,floor_catalogs=catalogs)
        self.session.elevator = SimpleNamespace(start=Mock(return_value=dict(status='accepted')))

    def test_registration_preserves_user_stages_and_reuses_canonical_plan_at_limit(self):
        previous = [dict(point_goal('elevator'), goal_id=f'p{i}', floor_id='floor2') for i in range(14)]
        previous[0]['goal_id'] = ELEVATOR_WAITING_GOAL_ID
        goals = [*previous, elevator(), dict(point_goal('lobby_center'),floor_id='floor1')]
        registered = self.session.record_task(goals)['goals']
        self.assertEqual(len(registered),17)
        self.assertEqual([g['requirement'] for g in registered[:14]],previous)
        self.assertEqual(registered[14]['elevator_departure_for'],'lift')
        self.assertEqual(registered[14]['requirement']['goal_id'],ELEVATOR_WAITING_GOAL_ID+'-2')
        self.assertEqual(registered[14]['requirement']['target_id'],'a-01')
        imported = [item['requirement'] for item in registered]
        for live in (True,False):
            fresh = TaskGoals(self.catalogs['floor2'],floor_catalogs=self.catalogs,live_elevator=live)
            self.assertEqual([item['requirement'] for item in fresh.record(imported)],imported)
        self.session.tick()
        self.session.elevator.start.assert_not_called()

    def test_registration_checks_direction_and_retains_explicit_waiting_area(self):
        live = TaskGoals(self.catalogs['floor1'],floor_catalogs=self.catalogs,live_elevator=True)
        with self.assertRaisesRegex(ValueError,'direction is unavailable'):
            live.record([elevator('floor1','floor2')])
        self.assertFalse(live.goals)
        manual = TaskGoals(self.catalogs['floor1'],floor_catalogs=self.catalogs)
        self.assertEqual(len(manual.record([elevator('floor1','floor2')])),1)
        area = dict(goal_id='right', stage='region', target=dict(id='a-01'), description='等候区靠右侧停稳',
                    floor_id='floor2',conditions=dict(required_yaw=.5))
        self.assertEqual(len(self.session.record_task([area,elevator()])['goals']),2)
        self.session.tick()
        self.session.elevator.start.assert_not_called()
        self.assertEqual(self.session.task_goals.current('right')['requirement']['required_yaw'],.5)

    def test_inside_starts_without_navigation_after_current_stop(self):
        self.session.record_task([elevator()])
        nav = self.navigation
        nav.state['stop_measurement_stamp_s'] = 9.
        self.assertEqual(self.session.tick()['status'],'waiting_monitor')
        self.session.elevator.start.assert_not_called()
        nav.state['stop_measurement_stamp_s'] = 10.1
        self.session.tick()
        self.session.elevator.start.assert_called_once_with(self.session,'lift')
        self.assertTrue(self.session.state['elevator_active'])
        approach = self.session.task_goals.goals[0]
        self.assertEqual(approach['status'],'completed')
        self.assertIsNone(approach['selected'])
        self.assertEqual(approach['completion']['proof']['measured_pose'],[5.5,5.,0.])
        self.assertNotIn('navigation_arrival',approach['completion']['proof'])

    def test_outside_uses_registered_region_geometry_and_normal_navigation(self):
        nav = self.navigation
        nav.state['origin_pose'] = [7.,5.,0.]  # Inside the bounds, outside the nonconvex polygon.
        self.session.record_task([elevator()])
        self.assertEqual(self.session.tick()['status'],'ready')
        self.session.elevator.start.assert_not_called()
        view = query_map(self.session)
        outside = self.session.call('navigate',goal_id=ELEVATOR_WAITING_GOAL_ID,pose=[7.,5.],view_id=view)
        self.assertEqual(outside['status'],'refused')
        inside = self.session.call('navigate',goal_id=ELEVATOR_WAITING_GOAL_ID,pose=[5.5,5.],view_id=view)
        self.assertEqual(inside['status'],'accepted',inside)
        self.session.elevator.start.assert_not_called()
        nav.arrive()
        nav.state.update(arrival_observation=True,origin_pose=[5.5,5.,0.],origin_stamp_s=10.2)
        def hold(_handle):
            nav.state.update(status='stopped',arrived=False,stop_observation=True,stop_measurement_stamp_s=10.3)
        nav.hold = hold
        self.session.tick()
        self.assertEqual(self.session.skill.record['status'],'holding')
        self.session.elevator.start.assert_not_called()
        self.session.tick()
        self.session.elevator.start.assert_called_once_with(self.session,'lift')
        proof = self.session.task_goals.goals[0]['completion']['proof']['navigation_arrival']
        self.assertEqual(proof['handle'],inside['handle'])

    def test_idle_release_requires_fresh_post_disarm_stop_and_same_map(self):
        nav = self.navigation
        nav.handle = nav.request = None
        nav.value = dict(control=dict(request=None),agent_owner=None,chassis=dict(arm_revision=4))
        nav.client = SimpleNamespace(release_idle_execution=Mock())
        armed = nav.snapshot()
        stale = dict(armed,chassis_state='disarmed',stamp_s=10.2)
        other_map = dict(stale, stop_measurement_stamp_s=10.2,
                         map_binding=dict(armed['map_binding'],map_id='floor1-map'))
        disarmed = dict(stale,stop_measurement_stamp_s=10.2,origin_stamp_s=10.2)
        nav.tick = Mock(side_effect=[armed,stale,other_map,disarmed])
        release_floor_goal(self.session,elevator())
        nav.client.release_idle_execution.assert_called_once_with(arm_revision=4,map_binding=armed['map_binding'])
        self.assertEqual(nav.tick.call_count,4)
        self.assertEqual(self.session.skill.record['status'],'idle')

    def test_live_start_from_idle_disarms_before_camera_and_source_exit(self):
        from decision.agent.workflows import floor_handoff

        nav = self.navigation
        nav.geometry = SimpleNamespace(base_from_lidar='extrinsic')
        nav.handle = nav.request = None
        nav.value = dict(control=dict(request=None),agent_owner=None,chassis=dict(arm_revision=4))
        nav.start = Mock()
        phase = []
        def disarm(**_):
            phase.append('disarm_requested')
        def feedback():
            if phase == ['disarm_requested']:
                phase.append('disarmed_measured')
                return dict(nav.state,chassis_state='disarmed',stamp_s=10.2,origin_stamp_s=10.2,
                            stop_measurement_stamp_s=10.2)
            return nav.snapshot()
        nav.client = SimpleNamespace(release_idle_execution=Mock(side_effect=disarm))
        nav.tick = feedback
        self.session.record_task([elevator()])
        ride = ElevatorRide({},'/source/run/commands.sock',self.directory.name)
        self.session.elevator = ride
        camera = Mock()
        camera.start.side_effect = lambda *_args,**_kwargs: phase.append('camera_started')
        with patch.object(floor_handoff,'load_standard_start',return_value=(None,None)), \
             patch.object(floor_handoff,'observation_owner',return_value=123), \
             patch.object(floor_handoff,'source_execution_options'), \
             patch.object(floor_handoff,'navigation_ros_master',return_value='http://127.0.0.1:11311'), \
             patch('decision.agent.adapters.shadow.load_catalog_map'), \
             patch('decision.agent.tools.spatial.render',return_value=b'map'), \
             patch('decision.agent.adapters.elevator_camera.ElevatorCamera',return_value=camera), \
             patch.object(floor_handoff.os,'kill',side_effect=lambda *_: phase.append('source_exit_requested')):
            self.session.tick()
        self.assertEqual(phase,['disarm_requested','disarmed_measured','camera_started','source_exit_requested'])
        nav.start.assert_not_called()
        self.assertEqual(ride.transition.status,'monitoring_ride')
        self.assertEqual(ride.source_pid,123)
        self.assertTrue(self.session.state['elevator_active'])


class IdleReleaseCommandTests(unittest.TestCase):
    def test_local_command_refuses_busy_stale_or_moving_and_only_disarms(self):
        sent = []
        safety = SimpleNamespace(command=lambda *args: sent.append(args))
        chassis = dict(state='armed',status_fresh=True,arm_revision=4)
        binding = dict(valid=True,map_id='floor2-map',map_frame='map')
        control = dict(request=None,stamp_s=10.,map_binding=binding,
                       localization=dict(health=0,session_id='s',generation=0,frame_id='odom'),
                       idle_feedback=dict(status='valid',source='causal_algorithm_poses_not_chassis_feedback',
                                          local_identity=['s',0,'odom'],stamp_s=10.,velocity=[0.,0.]))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            session = InteractiveSession(live=True,execute=True,safety=safety,output=root)
            self.addCleanup(session.close)
            session._chassis_status = lambda: dict(chassis)
            inbox = CommandInbox(root/'commands.sock',safety,session=session,agent_execution=True)
            try:
                state = dict(control=control,received_age_s=.01)
                inbox.agent_state.snapshot = lambda **_: state
                client = LiveRuntimeClient(inbox.path)
                with self.assertRaisesRegex(ValueError,'cannot arm or manage safety'):
                    client.exchange('arm',dict(enabled=True))
                with self.assertRaisesRegex(ValueError,'cannot arm or manage safety'):
                    client.exchange('agent_live_release_idle',{})
                with self.assertRaisesRegex(ValueError,'release_unavailable'):
                    client.release_idle_execution(arm_revision=3,map_binding=binding)
                inbox.direct_goal_owner = dict(request_id='operator')
                with self.assertRaisesRegex(ValueError,'release_unavailable'):
                    client.release_idle_execution(arm_revision=4,map_binding=binding)
                inbox.direct_goal_owner = None
                state['received_age_s'] = .6
                with self.assertRaisesRegex(ValueError,'release_unavailable'):
                    client.release_idle_execution(arm_revision=4,map_binding=binding)
                state['received_age_s'] = .01
                control['idle_feedback']['velocity'] = [.2,0.]
                with self.assertRaisesRegex(ValueError,'release_unavailable'):
                    client.release_idle_execution(arm_revision=4,map_binding=binding)
                self.assertEqual(sent,[])
                control['idle_feedback']['velocity'] = [0.,0.]
                client.release_idle_execution(arm_revision=4,map_binding=binding)
                self.assertEqual(sent,[('operator_cancel',{})])
                self.assertTrue(inbox.operator_rearm_required)
            finally:
                inbox.close()
