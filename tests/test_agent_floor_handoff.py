"""Mocked observation-only floor handoff; never starts a real runtime."""
import hashlib
import tempfile
import json
import copy
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock,patch

import numpy as np
from decision.agent import CONFIG_DIR
from decision.agent.core.elevator_transition import ElevatorTransition
from decision.agent.workflows.floor_handoff import FloorHandoff,ElevatorRide,follow_runtime_options,load_standard_start,release_floor_goal


class FloorHandoffTests(unittest.TestCase):
    def test_live_destination_starts_only_after_source_exit_and_rebinds_as_live(self):
        from decision.agent.workflows import floor_handoff

        catalog=SimpleNamespace(value=dict(floor_id='floor1',localization_map_id='m'))
        transition=ElevatorTransition(task_id='t',goal_id='lift',from_floor='floor2',
                                      to_floor='floor1',destination_map_id='m')
        transition.status='awaiting_destination_localization'
        transition.last_observation_stamp_s=11.
        session=MagicMock()
        session.navigation.scope='live'
        session.navigation.value={}
        session.skill.record=dict(handle=None)
        session.state=dict(task_id='t')
        session.catalog.value=dict(floor_id='floor2')
        session.task_goals.current.return_value=dict(requirement=dict(stage_type='elevator',
            floor_id='floor2',to_floor='floor1'))
        destination=MagicMock()
        destination.tick.return_value=dict(input_stale=False,origin_pose=[1.,2.,0.],
            localization_status='valid',map_binding=dict(valid=True,map_id='m',map_frame='map',
            association_session='new',association_generation=0),session_id='new',generation=0,
            frame_id='odom',stamp_s=12.,clock_domain='runtime_live',
            chassis_state='armed',chassis_status_fresh=True)
        destination.value=dict(control=dict(agent_mapped_pose=dict(
            source='current_localization_and_scene_association',association_stamp_s=12.)))
        with tempfile.TemporaryDirectory() as folder,patch.object(floor_handoff,'observation_owner',return_value=123), \
             patch.object(floor_handoff.os,'kill'),patch.object(floor_handoff.subprocess,'Popen') as launch, \
             patch.object(floor_handoff,'RuntimeLiveNavigation',return_value=destination), \
             patch.object(floor_handoff,'exchange_request',side_effect=[EOFError('reply lost'),dict(accepted=True)]) as release, \
             patch.object(FloorHandoff,'_source_stopped',side_effect=[False,True]):
            source=Path(folder)/'source';source.mkdir()
            (source/'command.json').write_text(json.dumps(['--execute','--chassis-port','/dev/source']))
            launch.return_value.poll.return_value=None
            handoff=FloorHandoff(session=session,transition=transition,target_catalog=catalog,
                config_path='floor1.yaml',seed=None,output=folder,source_socket=source/'run/commands.sock',
                ros_master_uri='http://source-master:11312')
            self.assertEqual(handoff.tick()['status'],'stopping_source')
            launch.assert_not_called()
            self.assertEqual(handoff.tick()['status'],'waiting_manual_pose')
            command=launch.call_args.args[0]
            self.assertIn('--agent-execution',command)
            self.assertIn('ROS_MASTER_URI=http://source-master:11312',command)
            self.assertEqual(command[command.index('--chassis-port')+1],'/dev/source')
            self.assertEqual(command[command.index('--handoff-arm-token')+1],handoff.run_dir.name)
            self.assertNotIn('--arm',command)
            (handoff.run_dir/'run').mkdir(parents=True)
            (handoff.run_dir/'run/commands.sock').touch()
            (handoff.run_dir/'initial_pose.json').write_text(json.dumps(dict(source='confirmed_rviz_initialpose',
                preview_scan_stamp_s=11.5,confirmed_monotonic_s=floor_handoff.time.monotonic()-floor_handoff.REGISTRATION_TIMEOUT_S)))
            result=handoff.tick()
            self.assertEqual(result['status'],'starting_destination')
            self.assertEqual(result['wait_reason'],'destination_disarm_required')
            self.assertTrue(result['localization_ready'])
            self.assertIsNone(result['error'])
            session.rebind_manual_floor.assert_not_called()
            release.assert_not_called()
            destination.tick.return_value['localization_status']='invalid'
            self.assertFalse(handoff.tick()['localization_ready'])
            self.assertGreater(handoff.deadline,floor_handoff.time.monotonic())
            with patch.object(floor_handoff.time,'monotonic',return_value=handoff.deadline):
                result=handoff.tick()
                self.assertEqual(result['status'],'starting_destination')
                self.assertEqual(result['wait_reason'],'destination_registration_timeout_waiting_disarm')
            destination.tick.return_value['localization_status']='valid'
            destination.tick.return_value.update(chassis_state='unavailable',chassis_status_fresh=False)
            self.assertEqual(handoff.tick()['wait_reason'],'destination_chassis_status_unavailable')
            destination.tick.return_value.update(chassis_state='disarmed',chassis_status_fresh=True)
            result=handoff.tick()
            self.assertEqual(result['status'],'waiting_arm_release')
            self.assertIn('reply lost',result['wait_reason'])
            self.assertIs(session.rebind_manual_floor.call_args.args[1],destination)
            self.assertEqual(handoff.tick()['status'],'complete')
            session.rebind_manual_floor.assert_called_once()
            self.assertEqual(release.call_count,2)
            release.assert_called_with(handoff.run_dir/'run/commands.sock','release_handoff_arm_inhibit',
                                       dict(token=handoff.run_dir.name),timeout=.5)
            handoff.close()

    def test_destination_process_exit_after_rebind_terminates_without_reselecting(self):
        from decision.agent.workflows import floor_handoff

        transition=ElevatorTransition(task_id='t',goal_id='lift',from_floor='floor2',to_floor='floor1',destination_map_id='m')
        transition.status='awaiting_destination_localization'
        session=MagicMock()
        session.navigation.scope='live'
        session.navigation.value={}
        session.skill.record={'handle':None}
        session.state=dict(task_id='t',elevator_active=True,status='waiting_monitor')
        session.catalog.value=dict(floor_id='floor2')
        session.task_goals.current.return_value=dict(requirement=dict(stage_type='elevator',floor_id='floor2',to_floor='floor1'))
        catalog=SimpleNamespace(value=dict(floor_id='floor1',localization_map_id='m'))
        with tempfile.TemporaryDirectory() as folder, \
             patch.object(floor_handoff,'observation_owner',return_value=None), \
             patch.object(floor_handoff,'source_execution_options',return_value=[]), \
             patch.object(floor_handoff,'exchange_request') as release:
            handoff=FloorHandoff(session=session,transition=transition,target_catalog=catalog,config_path='floor1.yaml',
                seed=None,output=folder,source_socket='source',ros_master_uri='http://source-master:11312')
            handoff.status='waiting_arm_release'
            handoff.process=MagicMock()
            handoff.process.poll.return_value=1
            session.catalog=catalog
            transition.status='completed'
            ride=ElevatorRide({},'source',folder)
            ride.transition=transition
            ride.handoff=handoff
            ride.standard={'map_id':'m'}
            ride.start_manual_selection=MagicMock()
            ride.poll(session)
            self.assertEqual(session.state['status'],'failed')
            self.assertEqual(session.state['reason'],'destination_observation_exited_after_rebind')
            self.assertFalse(session.state['elevator_active'] or session.state['waiting_floor_arm'])
            self.assertIs(session.catalog,catalog)
            self.assertEqual(ride.socket_path,str(handoff.run_dir/'run/commands.sock'))
            self.assertIsNone(ride.handoff)
            ride.start_manual_selection.assert_not_called()
            session.rebind_manual_floor.assert_not_called()
            release.assert_not_called()

    def test_live_floor_release_requires_owned_hold_and_verified_disarm(self):
        from decision.agent.tools.navigation import spatial_context

        handle=dict(task_id='task',goal_revision=1)
        record=dict(handle=handle,status='held')
        navigation=MagicMock()
        navigation.value=dict(control=dict(request=None),agent_owner=None)
        requirement=dict(floor_id='floor2',to_floor='floor1')
        state=dict(chassis_state='armed',chassis_status_fresh=True,stopped=True,stop_measurement_stamp_s=3.,
                   localization_status='valid',origin_pose=[0.,0.,0.],origin_stamp_s=3.,origin_frame_id='map',stamp_s=3.,
                   map_binding=dict(valid=True,map_id='m',map_frame='map'))
        catalog=SimpleNamespace(value=dict(floor_id='floor2',frame_id='map',localization_map_id='m'),
                                regions={'a-01':dict(polygon=[[-1.,-1.],[1.,-1.],[1.,1.],[-1.,1.]])})
        session=SimpleNamespace(navigation=navigation,catalog=catalog,
                                skill=SimpleNamespace(record=record,context=spatial_context(state)),
                                _confirmed_live_hold=MagicMock(return_value=False),_save=MagicMock())
        navigation.tick.return_value=state
        with self.assertRaisesRegex(ValueError,'stopped pose inside'):
            release_floor_goal(session,requirement)
        navigation.cancel.assert_not_called()
        session._confirmed_live_hold.return_value=True
        navigation.tick.side_effect=[state,dict(state,chassis_state='disarmed',stop_observation=True,
            stop_measurement_stamp_s=3.1,stamp_s=3.2)]
        release_floor_goal(session,requirement)
        navigation.cancel.assert_called_once_with(handle)
        self.assertIsNone(record['handle'])
        self.assertEqual(record['status'],'succeeded')

    def test_cross_frame_standard_uses_transferred_pose_and_preserves_reference(self):
        rgb=b'\xff\xd8reference\xff\xd9'
        lidar=b'\x89PNG\r\n\x1a\nreference'
        meta=dict(map_id='original',rgb_sha256=hashlib.sha256(rgb).hexdigest(),
                  lidar_sha256=hashlib.sha256(lidar).hexdigest(),rgb=dict(stamp_s=1.))
        original_metadata=json.dumps(meta).encode()
        original_pose=[0.,0.,0.,1.,2.,3.]
        transferred_pose=[0.,0.,.5,2.,3.,4.]
        standard=dict(map_id='original',frame_id='map',reference='rslidar',
            pose_rpy_xyz=original_pose,reference_observation='reference.json',
            transferred=dict(map_id='survey',pose_rpy_xyz=transferred_pose,
                             reference_observation_sha256=hashlib.sha256(original_metadata).hexdigest()))
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'elevator_standard_starts.json').write_text(json.dumps(dict(floor1=standard)))
            reference=root/'reference.json'
            reference.write_bytes(original_metadata)
            (root/'rgb.jpg').write_bytes(rgb)
            (root/'lidar.png').write_bytes(lidar)
            with patch('decision.agent.workflows.floor_handoff.CONFIG_DIR',root),patch('decision.agent.workflows.floor_handoff.ROOT',root):
                for map_id,expected in (('original',original_pose),('survey',transferred_pose)):
                    with self.subTest(map_id=map_id):
                        target=SimpleNamespace(value=dict(localization_map_id=map_id,frame_id='map'))
                        pose,observation=load_standard_start(target,'floor1')
                        self.assertEqual(pose['map_id'],map_id)
                        self.assertEqual(pose['pose_rpy_xyz'],expected)
                        self.assertEqual(observation,(meta,rgb,lidar))
                reference.write_text(json.dumps(dict(meta,rgb=dict(stamp_s=2.))))
                target=SimpleNamespace(value=dict(localization_map_id='survey',frame_id='map'))
                with self.assertRaisesRegex(ValueError,'reference is missing or changed'):
                    load_standard_start(target,'floor1')

    def test_live_destination_waits_for_fresh_arm_on_same_map(self):
        from decision.agent.core.session import AgentSession, spatial_context
        feedback=dict(clock_domain='runtime_live',session_id='floor1',generation=0,frame_id='odom',
                      map_binding=dict(map_id='map1',valid=True),chassis_state='disarmed',
                      chassis_status_fresh=True,localization_status='valid',input_stale=False,
                      origin_pose=[0.,0.,0.],idle_stop_observation=False)
        session=SimpleNamespace(state=dict(waiting_floor_arm=True,status='waiting_monitor'),
            navigation=SimpleNamespace(tick=lambda:feedback),skill=SimpleNamespace(context=spatial_context(feedback)),
            _save=MagicMock())
        self.assertEqual(AgentSession.tick(session)['status'],'waiting_monitor')
        feedback.update(chassis_state='armed',idle_stop_observation=True,session_id='old')
        self.assertEqual(AgentSession.tick(session)['status'],'waiting_monitor')
        feedback.update(session_id='floor1',chassis_status_fresh=False)
        self.assertEqual(AgentSession.tick(session)['status'],'waiting_monitor')
        feedback['chassis_status_fresh']=True
        self.assertEqual(AgentSession.tick(session)['status'],'ready')
        self.assertFalse(session.state['waiting_floor_arm'])

    def test_floor1_same_frame_update_only_rebinds_the_provisional_seed(self):
        standard=json.loads((CONFIG_DIR/'elevator_standard_starts.json').read_text())['floor1']
        old_id=standard['map_id']
        same_frame_ids=standard['same_frame_map_ids']
        rgb=b'\xff\xd8reference\xff\xd9'
        lidar=b'\x89PNG\r\n\x1a\nreference'
        meta=dict(map_id=old_id, rgb=dict(stamp_s=1.),lidar=dict(stamp_s=1.),
                  rgb_sha256=hashlib.sha256(rgb).hexdigest(),lidar_sha256=hashlib.sha256(lidar).hexdigest())
        with tempfile.TemporaryDirectory() as root,patch('decision.agent.workflows.floor_handoff.ROOT',Path(root)):
            reference=Path(root)/standard['reference_observation']
            reference.parent.mkdir(parents=True)
            reference.write_text(json.dumps(meta))
            (reference.parent/'rgb.jpg').write_bytes(rgb)
            (reference.parent/'lidar.png').write_bytes(lidar)
            for map_id in (old_id,*same_frame_ids):
                with self.subTest(map_id=map_id):
                    target=SimpleNamespace(value=dict(localization_map_id=map_id,frame_id='map'))
                    pose,observation=load_standard_start(target,'floor1')
                    self.assertEqual(observation,(meta,rgb,lidar))
                    self.assertEqual(json.loads(reference.read_text()),meta)
                    ride=ElevatorRide({},'unused','unused')
                    ride.standard=pose
                    ride.transition=SimpleNamespace(status='awaiting_destination_localization',to_floor='floor1',
                        from_floor='floor2',destination_map_id=map_id,last_observation_stamp_s=10.,task_id='t',goal_id='lift')
                    ride.frame=dict(scan_record=dict(source='local_lidar_returns',clock_domain='ros_time',
                                                    frame_id='rslidar',stamp_s=11.))
                    with patch.object(ride,'_new_handoff') as handoff:
                        ride.restart_standard(None)
                    seed=handoff.call_args.args[1]
                    self.assertEqual(seed['destination']['to_map_id'],map_id)
                    self.assertEqual(seed['lidar_pose_rpy_xyz'],standard['pose_rpy_xyz'])
                    self.assertIs(seed['verified_localization'],False)
                    wrong_frame=SimpleNamespace(value=dict(localization_map_id=map_id,frame_id='other_frame'))
                    with self.assertRaisesRegex(ValueError,'does not match the destination map'):
                        load_standard_start(wrong_frame,'floor1')
            unknown_map=SimpleNamespace(value=dict(localization_map_id='roll:'+'0'*64,frame_id='map'))
            with self.assertRaisesRegex(ValueError,'does not match the destination map'):
                load_standard_start(unknown_map,'floor1')
            for map_id in same_frame_ids:
                with self.subTest(reference_map_id=map_id):
                    reference.write_text(json.dumps(dict(meta,map_id=map_id)))
                    target=SimpleNamespace(value=dict(localization_map_id=map_id,frame_id='map'))
                    with self.assertRaisesRegex(ValueError,'reference is missing or changed'):
                        load_standard_start(target,'floor1')

    def test_real_handoff_accepts_standard_seed_and_rejects_mismatched_inputs(self):
        from decision.agent.core.elevator_links import standard_destination_seed
        transition=ElevatorTransition(task_id='t',goal_id='lift',from_floor='floor2',to_floor='floor1',destination_map_id='m')
        transition.observe(camera_record=dict(source='ros_camera_independent_of_localization',clock_domain='ros_time',
            frame_id='camera',stamp_s=10.,sequence=1),image=b'\xff\xd8test\xff\xd9',judgment='completed',evidence='已到标准点')
        transition.clear_observations()
        standard=dict(map_id='m',frame_id='map',reference='rslidar',pose_rpy_xyz=[.01,-.02,.3,1.,2.,-.14])
        scan=dict(source='local_lidar_returns',clock_domain='ros_time',frame_id='rslidar',stamp_s=11.)
        seed=standard_destination_seed(transition,standard,scan)
        session=MagicMock();session.skill.record={'handle':None};session.state={'task_id':'t'}
        session.catalog=SimpleNamespace(value={'floor_id':'floor2'})
        session.navigation.scope='live'
        session.navigation.value={'local_skills':{}}
        session.task_goals.current.return_value=dict(requirement=dict(stage_type='elevator',floor_id='floor2',to_floor='floor1'))
        target=SimpleNamespace(value={'floor_id':'floor1','localization_map_id':'m'})
        with tempfile.TemporaryDirectory() as root, \
             patch('decision.agent.workflows.floor_handoff.observation_owner',return_value=None), \
             patch('decision.agent.workflows.floor_handoff.source_execution_options',return_value=['--execute','--agent-execution']):
            def make(value):return FloorHandoff(session=session,transition=transition,target_catalog=target,
                config_path='x.yaml',seed=value,output=root,source_socket='source',ros_master_uri='http://source-master:11312')
            handoff=make(seed)
            self.assertEqual(json.loads(handoff.seed_path.read_text()),seed)
            self.assertEqual(handoff.status,'stopping_source')
            process=MagicMock();process.poll.return_value=None
            with patch.object(handoff,'_source_stopped',return_value=True), \
                    patch('decision.agent.workflows.floor_handoff.subprocess.Popen',return_value=process) as start:
                self.assertEqual(handoff.tick()['status'],'starting_destination')
                command=start.call_args.args[0]
                self.assertIn('--handoff-seed',command)
                self.assertIn('ROS_MASTER_URI=http://source-master:11312',command)
                self.assertIn(str(handoff.seed_path),command)
                self.assertEqual(command[command.index('--handoff-arm-token')+1],handoff.run_dir.name)
                handoff.deadline=0.
                self.assertEqual(handoff.tick()['error'],'destination_registration_timeout')
                handoff.close()
                handoff=make(seed)
                self.assertEqual(handoff.tick()['status'],'starting_destination')
                socket_path=handoff.run_dir/'run/commands.sock'
                socket_path.parent.mkdir(parents=True)
                socket_path.touch()
                destination=MagicMock()
                destination.tick.return_value=dict(input_stale=False,localization_status='valid',origin_pose=[1.,2.,0.],
                    map_binding=dict(valid=True,map_id='m',map_frame='map',association_session='new',association_generation=0),
                    chassis_state='disarmed',chassis_status_fresh=True,session_id='new',generation=0,frame_id='odom',
                    stamp_s=12.,clock_domain='runtime_live')
                destination.value=dict(control=dict(agent_mapped_pose=dict(
                    source='current_localization_and_scene_association',association_stamp_s=12.)))
                session.rebind_manual_floor.side_effect=ValueError('Destination runtime does not match localization evidence')
                with patch('decision.agent.workflows.floor_handoff.RuntimeLiveNavigation',return_value=destination), \
                     patch('decision.agent.workflows.floor_handoff.exchange_request') as release:
                    self.assertEqual(handoff.tick()['status'],'starting_destination')
                    handoff.deadline=0.
                    result=handoff.tick()
                    self.assertEqual(result['status'],'failed')
                    self.assertEqual(result['error'],'destination_rebind_failed')
                    self.assertIn('does not match localization evidence',result['wait_reason'])
                    self.assertEqual(transition.status,'awaiting_destination_localization')
                    release.assert_not_called()
                handoff.close()
            for change in (dict(source='unrecognized'),dict(task_id='other'),dict(scan_stamp_s=10.),
                           dict(destination=dict(from_floor='floor2',to_floor='floor1',to_map_id='other')),
                           dict(lidar_pose_rpy_xyz=[0.]),dict(lidar_xy_yaw=[9.,2.,.3]),dict(scan_frame='other')):
                invalid=copy.deepcopy(seed);invalid.update(change)
                with self.assertRaises(ValueError):make(invalid)

    def test_standard_reference_and_at_most_two_retained_images_fit_model_limit(self):
        ride=ElevatorRide({},'unused','unused')
        ride.transition=SimpleNamespace(status='monitoring_ride')
        ride.standard_reference=({'rgb':{'stamp_s':1},'lidar':{'stamp_s':1}},b'jpeg-reference',b'png-reference')
        ride.retained=[dict(record={'sequence':i},image=b'history') for i in range(4)]
        ride.frame=dict(record={'sequence':5},image=b'current',scan_record={'sequence':5},scan_image=b'current-scan')
        items=ride.attachments()
        self.assertEqual(len(items),6)
        self.assertEqual([x[0] for x in items],['historical_elevator_rgb','historical_elevator_rgb',
            'current_elevator_rgb','current_local_lidar','standard_start_reference_rgb','standard_start_reference_lidar'])
        self.assertEqual([x[1]['sequence'] for x in items[:2]],[2,3])

    def test_standard_failure_opens_picker_and_picker_start_failure_allows_operator_retry(self):
        from decision.agent.core.elevator_transition import ElevatorTransition
        transition=ElevatorTransition(task_id='t',goal_id='lift',from_floor='floor2',to_floor='floor1',destination_map_id='m')
        transition.observe(camera_record=dict(source='ros_camera_independent_of_localization',clock_domain='ros_time',
            frame_id='camera',stamp_s=10.,sequence=1),image=b'\xff\xd8test\xff\xd9',judgment='completed',evidence='已到标准点')
        transition.clear_observations()
        standard=dict(map_id='m',frame_id='map',reference='rslidar',pose_rpy_xyz=[.01,-.02,.3,1.,2.,-.14])
        scan=dict(source='local_lidar_returns',clock_domain='ros_time',frame_id='rslidar',stamp_s=11.)
        sample=dict(status='available',record=dict(stamp_s=11.1),scan_record=scan)
        session=MagicMock();session.state={'status':'waiting_monitor'}
        session.task_goals.floor_catalogs={'floor1':SimpleNamespace(value={'localization_map_id':'m'})}
        ride=ElevatorRide({'floor1':'unused'},'source','/tmp');ride.transition=transition;ride.standard=standard
        ride.ros_master_uri='http://source-master:11312'
        ride.camera=MagicMock();ride.camera.snapshot.return_value=sample
        with patch('decision.agent.workflows.floor_handoff.FloorHandoff') as factory:
            factory.return_value.tick.return_value=dict(status='failed',error='registration_failed')
            ride.poll(session)
            seed=factory.call_args.kwargs['seed']
            self.assertEqual(seed['lidar_pose_rpy_xyz'],standard['pose_rpy_xyz'])
            self.assertEqual(seed['scan_stamp_s'],11.)
            self.assertEqual(seed['source'],'standard_destination_start')
            self.assertEqual(factory.call_args.kwargs['ros_master_uri'],ride.ros_master_uri)
            self.assertIsNone(ride.poll(session))
            self.assertEqual(ride.wait_reason,'registration_failed')
            self.assertIsNone(factory.call_args.kwargs['seed'])
            self.assertEqual(factory.call_args.kwargs['ros_master_uri'],ride.ros_master_uri)
            factory.return_value.tick.return_value=dict(status='failed',error='destination_observation_exited',
                                                       manual_pose_confirmed=False)
            self.assertIsNone(ride.poll(session))
            self.assertIsNone(ride.poll(session))
            self.assertEqual(factory.call_count,2)
            self.assertIsNone(ride.handoff)
            ride.reopen_manual_selection(session)
            self.assertEqual(factory.call_count,3)
            self.assertIsNone(factory.call_args.kwargs['seed'])
            self.assertEqual(session.state['status'],'waiting_monitor')

    def test_floor_change_preserves_explicit_t2_configuration(self):
        with tempfile.TemporaryDirectory() as root:
            root=Path(root);(root/'run').mkdir();socket=root/'run/commands.sock'
            (root/'command.json').write_text(json.dumps(['python','-m','runtime','--t2-backend','dspark',
                '--t2-jpeg-quality','80','--t2-raw-rgb']))
            self.assertEqual(follow_runtime_options(socket),['--t2-backend','dspark','--t2-jpeg-quality','80','--t2-raw-rgb'])
            (root/'command.json').write_text(json.dumps(['--t2-backend','dspark','--t2-backend','hosted']))
            with self.assertRaises(ValueError):follow_runtime_options(socket)
            (root/'command.json').write_text(json.dumps(['--agent-follow-candidates']))
            with self.assertRaisesRegex(ValueError,'backend was not recorded'):follow_runtime_options(socket)
            for suffix in ('onnx','engine'):
                weights=root/'model directory'/f'osnet.{suffix}'
                weights.parent.mkdir(exist_ok=True)
                local=['--t2-backend','reid','--t2-reid-weights',str(weights)]
                (root/'command.json').write_text(json.dumps(local))
                with self.assertRaisesRegex(ValueError,'weights file is unavailable'):
                    follow_runtime_options(socket)
                weights.touch()
                if suffix=='engine':
                    with self.assertRaisesRegex(ValueError,r'\.engine\.json metadata file'):
                        follow_runtime_options(socket)
                    weights.with_suffix('.engine.json').write_text('{}')
                self.assertEqual(follow_runtime_options(socket),local)
                (root/'command.json').write_text(json.dumps(local+['--t2-raw-rgb']))
                with self.assertRaisesRegex(ValueError,'requires RGB-to-track'):follow_runtime_options(socket)

    def test_ride_starts_without_stopped_or_valid_source_localization(self):
        session=MagicMock()
        session.navigation.scope='manual'
        session.navigation.ros_master_uri='http://source-master:11312'
        session.navigation.snapshot.return_value=dict(stopped=False,input_stale=True,localization_status='invalid')
        session.navigation.geometry.base_from_lidar=np.eye(4)
        session.skill.record={'handle':None}
        session.state={'task_id':'t'}
        session.task_goals.current.return_value=dict(requirement=dict(stage_type='elevator',floor_id='floor2',to_floor='floor1'))
        target=SimpleNamespace(value={'localization_map_id':'m'},places={
            'p-01-'+str(i):{'pose':[float(i),0.]} for i in range(1,5)})
        session.task_goals.floor_catalogs={'floor1':target}
        with tempfile.TemporaryDirectory() as root, \
             patch('decision.agent.workflows.floor_handoff.load_standard_start',return_value=(None,None)), \
             patch('decision.agent.workflows.floor_handoff.observation_owner',return_value=123), \
             patch('decision.agent.workflows.floor_handoff.os.kill') as stop, \
             patch('decision.agent.adapters.elevator_camera.ElevatorCamera') as camera, \
             patch('decision.agent.adapters.shadow.load_catalog_map'), \
             patch('decision.agent.tools.spatial.render',return_value=b'crop'):
            ride=ElevatorRide({'floor1':'unused'},'source',root)
            with patch.object(session.navigation,'ros_master_uri',None), self.assertRaisesRegex(ValueError,'ROS master'):
                ride.start(session,'lift')
            stop.assert_not_called()
            camera.assert_not_called()
            result=ride.start(session,'lift')
            self.assertEqual(result['status'],'accepted')
            self.assertEqual(ride.transition.status,'monitoring_ride')
            camera.return_value.start.assert_called_once_with(session.navigation.geometry.base_from_lidar,
                                                               ros_master_uri=session.navigation.ros_master_uri)
            stop.assert_called_once()
            ride.close()

    def test_ride_refuses_active_navigation_or_nonmanual_scope(self):
        session=MagicMock();session.navigation.scope='manual';session.skill.record={'handle':{'goal_id':'g'}}
        session.task_goals.current.return_value=dict(requirement=dict(stage_type='elevator'))
        ride=ElevatorRide({},'unused','unused')
        with self.assertRaises(ValueError):ride.start(session,'lift')
        session.skill.record={'handle':None};session.navigation.scope='live'
        with self.assertRaises(ValueError):ride.start(session,'lift')

    def test_owned_observer_is_replaced_and_task_rebound_after_localization(self):
        transition=ElevatorTransition(task_id='t',goal_id='lift',from_floor='floor2',to_floor='floor1',destination_map_id='m')
        for i,judgment in enumerate(('not_completed','completed')):
            transition.observe(camera_record=dict(source='ros_camera_independent_of_localization',clock_domain='ros_time',
                frame_id='camera',stamp_s=10.+i,sequence=i),image=b'\xff\xd8test\xff\xd9',
                judgment=judgment,evidence='可见现场')
        transition.clear_observations()
        session=MagicMock();session.skill.record={'handle':None};session.state={'task_id':'t'}
        session.navigation.value={'local_skills':{'follow':True}}
        session.catalog=SimpleNamespace(value={'floor_id':'floor2'})
        session.task_goals.current.return_value=dict(requirement=dict(stage_type='elevator',floor_id='floor2',to_floor='floor1'))
        catalog=SimpleNamespace(value={'floor_id':'floor1','localization_map_id':'m'})
        seed=dict(verified_localization=False,floor_id='floor1',task_id='t',goal_id='lift',
                  source='agent_destination_scan_and_map',exit_stamp_s=11.,scan_stamp_s=11.5,
                  destination=dict(from_floor='floor2',to_floor='floor1',to_map_id='m'))
        process=MagicMock();process.poll.return_value=None
        binding=dict(valid=True,map_id='m',map_frame='map',association_session='assoc',association_generation=0)
        state=dict(input_stale=False,origin_pose=[1.,2.,0.],localization_status='valid',map_binding=binding,
                   session_id='s',generation=0,frame_id='odom',stamp_s=12.,clock_domain='runtime_live')
        navigation=MagicMock();navigation.tick.return_value=state
        navigation.value=dict(control=dict(agent_mapped_pose=dict(source='current_localization_and_scene_association',association_stamp_s=12.)))
        with tempfile.TemporaryDirectory() as root,\
             patch('decision.agent.workflows.floor_handoff.observation_owner',return_value=123),\
             patch('decision.agent.workflows.floor_handoff.os.kill') as stop,\
             patch('decision.agent.workflows.floor_handoff.subprocess.Popen',return_value=process) as start,\
             patch('decision.agent.workflows.floor_handoff.ManualRuntimeClient'),\
             patch('decision.agent.workflows.floor_handoff.ManualNavigation',return_value=navigation),\
             patch.object(FloorHandoff,'_source_stopped',return_value=True):
            source=Path(root)/'source';(source/'run').mkdir(parents=True)
            (source/'command.json').write_text(json.dumps(['--t2-backend','dspark','--t2-jpeg-quality','80','--t2-raw-rgb']))
            handoff=FloorHandoff(session=session,transition=transition,target_catalog=catalog,config_path='x.yaml',
                seed=seed,output=root,source_socket=source/'run/commands.sock',ros_master_uri='http://source-master:11312')
            self.assertEqual(stop.call_count,1)
            self.assertEqual(handoff.tick()['status'],'starting_destination')
            self.assertEqual(start.call_count,1)
            command=start.call_args.args[0]
            self.assertEqual(command[command.index('--t2-backend')+1],'dspark')
            self.assertEqual(command[command.index('--t2-jpeg-quality')+1],'80')
            self.assertIn('--t2-raw-rgb',command)
            socket=Path(handoff.run_dir)/'run/commands.sock';socket.parent.mkdir(parents=True);socket.touch()
            self.assertEqual(handoff.tick()['status'],'complete')
            session.rebind_manual_floor.assert_called_once()
            target,adapter,accepted=session.rebind_manual_floor.call_args.args
            self.assertEqual((target,adapter),(catalog,navigation))
            self.assertEqual(accepted.snapshot(),transition.snapshot())
            self.assertEqual(transition.status,'completed')
            handoff.close()
