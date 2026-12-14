"""Elevator entry, camera evidence, floor changes and destination localization."""

import base64
import copy
import io
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
import numpy as np

from decision.agent import CONFIG_DIR
from decision.agent.adapters.elevator_camera import ElevatorCamera
from decision.agent.adapters.runtime import LiveRuntimeClient
from decision.agent.core.elevator_links import destination_seed
from decision.agent.core.elevator_transition import ElevatorTransition
from decision.agent.core.model import ApiError, Model
from decision.agent.core.session import AgentSession
from decision.agent.core.store import Budget, Store
from decision.agent.core.tasks import ELEVATOR_WAITING_GOAL_ID, TaskGoals
from decision.agent.tools.framework import Reply
from decision.agent.tools.places import Catalog
from decision.agent.workflows.elevator_camera import image_record, scan_record
from decision.agent.workflows.floor_handoff import ElevatorRide, release_floor_goal
from runtime.command import CommandInbox
from runtime.session import InteractiveSession

from tests.fixtures.agent import ScriptedFeedback, point_goal, query_map, wire


class ElevatorCameraTests(unittest.TestCase):
    def record(self, stamp=10., sequence=0):
        return image_record(np.zeros((30,40,3),dtype=np.uint8),stamp_s=stamp,
                            frame_id='camera_color_optical_frame',sequence=sequence)

    def read(self, records):
        camera=ElevatorCamera()
        camera.process=SimpleNamespace(stdout=io.StringIO(''.join('FRAME '+json.dumps(x)+'\n' for x in records)))
        camera._read()
        return camera

    def test_lidar_and_rgb_keep_distinct_source_times_and_frames(self):
        fields=[SimpleNamespace(name=n,offset=i*4,count=1,datatype=7) for i,n in enumerate('xyz')]
        cloud=SimpleNamespace(fields=fields,width=1,height=1,point_step=12,row_step=12,is_bigendian=False,
            data=np.array([1.,2.,.8],dtype='<f4').tobytes(),
            header=SimpleNamespace(frame_id='lidar',stamp=SimpleNamespace(to_sec=lambda:10.5)))
        with self.assertRaises(ValueError):scan_record(cloud,np.eye(4),'wrong',1)
        scan=scan_record(cloud,np.eye(4),'lidar',1)
        camera=ElevatorCamera()
        camera.process=SimpleNamespace(stdout=io.StringIO('SCAN '+json.dumps(scan)+'\nFRAME '+json.dumps(self.record(11))+'\n'))
        camera._read()
        frame=camera.snapshot()
        self.assertEqual((frame['record']['stamp_s'],frame['scan_record']['stamp_s']),(11.,10.5))
        self.assertEqual(frame['scan_record']['display_frame'],'base_link')
        self.assertEqual(frame['base_xy_dm'],[[10,20]])
        self.assertNotIn('base_xy_dm',frame['scan_record'])
        self.assertTrue(frame['scan_image'].startswith(b'\x89PNG'))

    def test_invalid_or_regressing_frames_are_not_used_as_current(self):
        for records in ([self.record(10.,0),self.record(9.,1)],
                        [self.record(10.,0),self.record(11.,0)]):
            self.assertEqual(self.read(records).snapshot()['reason'],'invalid_camera_stream')
        bad=self.record();bad['image_base64']='not-valid'
        self.assertEqual(self.read([bad]).snapshot()['status'],'unavailable')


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


class ElevatorSeedTests(unittest.TestCase):
    def test_base_to_lidar_uses_selected_destination_pose_and_post_exit_scan(self):
        transition=SimpleNamespace(status='awaiting_destination_localization',task_id='t',goal_id='lift',
            from_floor='floor2',to_floor='floor1',destination_map_id='target-map',last_observation_stamp_s=10.)
        scan=dict(source='local_lidar_returns',clock_domain='ros_time',frame_id='lidar',stamp_s=11.)
        offset=np.eye(4);offset[:2,3]=[.67,.33]
        seed=destination_seed(transition,[2.,3.,math.pi/2],scan,offset)
        np.testing.assert_allclose(seed['lidar_xy_yaw'],[1.67,3.67,math.pi/2])
        self.assertFalse(seed['verified_localization'])
        with self.assertRaises(ValueError):
            destination_seed(transition,[2.,3.,0.],dict(scan,stamp_s=9.),offset)

    def test_live_handoff_seed_rejects_a_different_destination_map(self):
        from runtime.interactive import handoff_initial_pose
        hint=dict(pose=dict(quaternion_xyzw=[0.,0.,0.,1.]))
        asset=SimpleNamespace(snapshot=SimpleNamespace(metadata={'map_id':'target-map'}))
        value=dict(floor_id='floor1',lidar_xy_yaw=[2.,3.,.4],verified_localization=False,
                   source='agent_destination_scan_and_map',scan_frame='lidar',scan_stamp_s=11.,exit_stamp_s=10.,
                   destination=dict(to_floor='floor1',to_map_id='target-map'))
        with patch('runtime.interactive.selected_initial_height',return_value=dict(lidar_z_m=1.2)):
            self.assertEqual(handoff_initial_pose(value,asset,hint),[0.,0.,.4,2.,3.,1.2])
            value['destination']['to_map_id']='another-map'
            with self.assertRaises(ValueError):handoff_initial_pose(value,asset,hint)

    def test_handoff_seed_is_rejected_for_execution_and_bag_before_runtime_start(self):
        import contextlib,io
        from runtime.interactive import main
        for args in (['--bag','test.bag','--agent-observations'],
                     ['--live','--agent-observations','--execute','--vehicle-profile','x','--chassis-port','x']):
            with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                main(args+['--output','unused','--handoff-seed','unused.json'])


class ElevatorModelTests(unittest.TestCase):

    def test_standard_reference_images_and_prompt_are_in_the_actual_request(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as root:
            root=Path(root);config=root/'private.json'
            config.write_text(json.dumps(dict(base_url='https://unit.invalid/v1',api_key='fixture')))
            record=image_record(np.zeros((10,10,3),dtype=np.uint8),stamp_s=10.,frame_id='camera',sequence=0)
            jpeg=base64.b64decode(record.pop('image_base64'))
            buffer=io.BytesIO();Image.new('RGB',(10,10)).save(buffer,format='PNG');png=buffer.getvalue()
            native=Reply.fixture(dict(tool='record_elevator_observation',arguments=dict(
                judgment='unknown',evidence='尚不能确认',retain_observation=False))).message['tool_calls']
            captured=[]
            def handler(request):
                captured.append(json.loads(request.content));return httpx.Response(200,text=wire(native))
            store=Store(root/'session.sqlite');budget=Budget(root/'budget.sqlite')
            model=Model(config,budget,store,transport=httpx.MockTransport(handler))
            payload=dict(messages=[dict(role='user',content='乘梯')],
                current_state=dict(requirements_registered=True,ride=dict(status='monitoring_ride',
                    standard_start=dict(floor_id='floor1')),navigation=dict(feedback=dict(stamp_s=10.,clock_domain='ros_time'))),
                ride_inputs=[('current_elevator_rgb',record,jpeg,'JPEG'),('current_local_lidar',record,png,'PNG'),
                    ('standard_start_reference_rgb',record,jpeg,'JPEG'),('standard_start_reference_lidar',record,png,'PNG')])
            try:self.assertEqual(model.decide(payload).action['arguments']['judgment'],'unknown')
            finally:store.close();budget.close()
            body=json.dumps(captured[0],ensure_ascii=False)
            self.assertIn('standard_start_reference_rgb',body)
            self.assertIn('standard_start_reference_lidar',body)
            self.assertIn('固定初值启动定位',body)
            self.assertEqual(body.count('data:image/'),4)

    def test_destination_phase_offers_localization_and_rejects_stale_pause(self):
        with tempfile.TemporaryDirectory() as root:
            root=Path(root);config=root/'private.json'
            config.write_text(json.dumps(dict(base_url='https://unit.invalid/v1',api_key='fixture')))
            record=image_record(np.zeros((10,10,3),dtype=np.uint8),stamp_s=10.,frame_id='camera',sequence=0)
            image=base64.b64decode(record.pop('image_base64'))
            captured=[]
            response=Reply.fixture(dict(tool='restart_map_localization',arguments=dict(pose=[1.,2.,0.],evidence='墙角'))).message['tool_calls']
            def handler(request):
                captured.append(json.loads(request.content))
                return httpx.Response(200,text=wire(response))
            store=Store(root/'session.sqlite');budget=Budget(root/'budget.sqlite')
            model=Model(config,budget,store,transport=httpx.MockTransport(handler))
            payload=dict(messages=[dict(role='user',content='乘梯')],
                current_state=dict(requirements_registered=True,ride=dict(status='awaiting_destination_localization'),
                                   navigation=dict(feedback=dict(stamp_s=10.,clock_domain='ros_time'))),
                ride_inputs=[('current_elevator_rgb',record,image,'JPEG')])
            try:
                self.assertEqual(model.decide(payload).action['tool'],'restart_map_localization')
                offered={tool['function']['name'] for tool in captured[-1]['tools']}
                self.assertIn('restart_map_localization',offered)
                self.assertNotIn('pause_map_localization',offered)
                self.assertNotIn('record_elevator_observation',offered)
                state=json.loads(captured[-1]['messages'][-1]['content'][0]['text'])['state']
                self.assertEqual(state['ride']['status'],'awaiting_destination_localization')
                response[:]=Reply.fixture(dict(tool='pause_map_localization',arguments=dict(goal_id='lift'))).message['tool_calls']
                with self.assertRaises(ApiError):model.decide(payload)
                payload['current_state']['ride']['status']='unknown'
                with self.assertRaisesRegex(ValueError,'Unknown elevator phase'):model.decide(payload)
            finally:
                store.close();budget.close()


class ElevatorTransitionTests(unittest.TestCase):
    def setUp(self):
        self.transition=ElevatorTransition(task_id='task',goal_id='floor-change',from_floor='floor2',
                                           to_floor='floor1',destination_map_id='floor1-map')
        self.image=b'\xff\xd8synthetic\xff\xd9'

    def frame(self, sequence, stamp):
        return dict(source='ros_camera_independent_of_localization',clock_domain='ros_time',
                    frame_id='camera',stamp_s=stamp,sequence=sequence)

    def association(self, **changes):
        result=dict(valid=True,map_id='floor1-map',map_frame='map',local_session_id='new-session',
                    local_generation=0,local_frame='odom',association_session='association',
                    association_generation=1,measurement_stamp_s=12.)
        result.update(changes)
        return result

    def test_unknown_does_not_advance_and_fresh_destination_map_is_required(self):
        t=self.transition
        t.observe(camera_record=self.frame(0,10.),image=self.image,judgment='unknown',evidence='画面不足')
        self.assertEqual(t.status,'monitoring_ride')
        t.observe(camera_record=self.frame(1,11.),image=self.image,judgment='not_completed',evidence='仍在途中')
        t.observe(camera_record=self.frame(2,12.),image=self.image,judgment='completed',evidence='已完成乘梯')
        self.assertEqual(t.status,'awaiting_destination_localization')
        with self.assertRaisesRegex(ValueError,'localization'):
            t.accept_localization(association=self.association(map_id='old-map'),now_s=12.2,max_age_s=1.,clock_domain='ros_time')
        with self.assertRaisesRegex(ValueError,'localization'):
            t.accept_localization(association=self.association(measurement_stamp_s=11.),now_s=12.2,max_age_s=2.,clock_domain='ros_time')
        result=t.accept_localization(association=self.association(),now_s=12.2,max_age_s=1.,clock_domain='ros_time')
        self.assertEqual(result['status'],'completed')
        self.assertEqual(result['task_id'],'task')
        self.assertFalse(result['physical_elevator_control'])

    def test_duplicate_or_changed_camera_cannot_advance(self):
        t=self.transition
        t.observe(camera_record=self.frame(1,11.),image=self.image,judgment='not_completed',evidence='轿厢')
        with self.assertRaisesRegex(ValueError,'advance'):
            t.observe(camera_record=self.frame(1,11.),image=self.image,judgment='completed',evidence='走廊')
        bad=self.frame(2,12.);bad['frame_id']='another-camera'
        with self.assertRaisesRegex(ValueError,'identity'):
            t.observe(camera_record=bad,image=self.image,judgment='completed',evidence='走廊')
        self.assertEqual(t.status,'monitoring_ride')
