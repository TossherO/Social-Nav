"""Interactive bag clocks, frozen planning and driver guards; no real hardware."""
import copy
import contextlib
import io
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, call, patch
import numpy as np
import yaml

from navigation.control.chassis import DriveState
from navigation.control.chassis_protocol import decode_feedback
from navigation.control.vehicle import load_vehicle_profile
from navigation.planning.manual_goal import ManualGoals
from navigation.planning.motion import load_motion_config
from runtime.playback import BagPlayback
from runtime.session import InteractiveSession
from tests.chassis_fixtures import frame
from tests.navigation_fixtures import shadow_inputs


class PlaybackTests(unittest.TestCase):
    def test_destination_handoff_releases_only_the_manual_arm_control(self):
        from runtime.command import SESSION_COMMANDS
        from runtime.interactive import panel_controls, session_notice

        with tempfile.TemporaryDirectory() as folder:
            folder=Path(folder)
            safety=Mock()
            session=InteractiveSession(live=True,safety=safety,output=folder,execute=True,handoff_arm_token='destination')
            release='release_handoff_arm_inhibit'
            self.assertIn(release,SESSION_COMMANDS)
            chassis=dict(state='armed',status_fresh=True)
            def panel():
                status=session.status()
                status['observation']=dict(localization=dict(health=0,has_map_pose=True),prior=dict(valid=True))
                controls=panel_controls(status,live=True,execute=True,preview_selected=False,preview_ready=False,
                                        runtime_ready=True)
                return controls,session_notice(status,selected=True)[0]
            try:
                with patch.object(session,'_chassis_status',return_value=chassis):
                    controls,notice=panel()
                    self.assertFalse(controls['arm'])
                    self.assertTrue(controls['cancel'])
                    self.assertEqual(notice,'handoff_disarm_required')
                    self.assertEqual(session.handle(release,dict(token='destination'))['error'],
                                     'destination_disarm_required')
                    with self.assertRaisesRegex(ValueError,'Keep the chassis disarmed'):
                        session.handle('arm',dict(enabled=True))
                    safety.command.assert_not_called()

                    self.assertTrue(session.handle('arm',dict(enabled=False))['accepted'])
                    safety.command.assert_called_once_with('arm',dict(enabled=False))
                    safety.command.reset_mock()
                    chassis.update(state='disarmed',status_fresh=False)
                    self.assertEqual(session.handle(release,dict(token='destination'))['error'],
                                     'destination_chassis_status_unavailable')
                    self.assertFalse(panel()[0]['arm'])
                    chassis['status_fresh']=True
                    with self.assertRaisesRegex(ValueError,'Invalid destination floor handoff token'):
                        session.handle(release,dict(token='other'))
                    self.assertTrue(session.handle(release,dict(token='destination'))['accepted'])
                    self.assertTrue(panel()[0]['arm'])
                    chassis['state']='armed'
                    self.assertTrue(session.handle(release,dict(token='destination'))['accepted'])
                    safety.command.assert_not_called()
                    self.assertTrue(session.handle('arm',dict(enabled=True))['accepted'])
                    safety.command.assert_called_once_with('arm',dict(enabled=True))
            finally:
                session.close()

    def test_panel_controls_follow_candidate_playback_and_execution_state(self):
        from runtime.interactive import panel_controls

        def controls(status=None, *, live=False, execute=False, selected=False, ready=False):
            return panel_controls(status, live=live, execute=execute, preview_selected=selected,
                                  preview_ready=ready, runtime_ready=status is not None)

        self.assertEqual({key for key, enabled in controls().items() if enabled}, {'exit'})
        candidate = controls(live=True, selected=True)
        self.assertTrue(candidate['adjust'])
        self.assertFalse(candidate['confirm'])
        self.assertTrue(controls(live=True, selected=True, ready=True)['confirm'])

        active_live = controls(dict(live=True), live=True, execute=True)
        self.assertTrue(active_live['arm'] and active_live['cancel'])
        self.assertFalse(active_live['pause'] or active_live['resume'])
        self.assertFalse(controls(dict(live=True), live=True)['arm'])

        playing = controls(dict(paused=False, shadow_navigation=dict(available=True, enabled=False)))
        self.assertTrue(playing['pause'] and playing['shadow_start'])
        self.assertFalse(playing['resume'] or playing['shadow_stop'] or playing['arm'])
        pausing = controls(dict(paused=False, pause_requested=True,
                                shadow_navigation=dict(available=True, enabled=True)))
        self.assertTrue(pausing['resume'] and pausing['shadow_stop'])
        self.assertFalse(pausing['pause'] or pausing['shadow_start'])
        ended = controls(dict(paused=True, source_ended=True))
        self.assertFalse(ended['pause'] or ended['resume'])
        self.assertTrue(controls(dict(paused=True,review_available=True))['review'])

    def test_terminal_chassis_error_takes_precedence_and_disables_arming(self):
        from runtime.interactive import panel_controls, session_notice

        reason = 'RuntimeError: Serial port is already in use or ownership cannot be verified'
        status = dict(live=True, chassis=dict(state='unavailable', reason=reason, serial_owner_stopped=True))
        for observation in ({}, dict(localization=dict(health=0, has_map_pose=True), prior=dict(valid=True))):
            status['observation'] = observation
            state, message, is_error = session_notice(status, selected=True)
            self.assertEqual(state, 'chassis_serial_stopped')
            self.assertIn(reason, message)
            self.assertTrue(is_error)
        controls = panel_controls(status, live=True, execute=True, preview_selected=False,
                                  preview_ready=False, runtime_ready=True)
        self.assertFalse(controls['arm'])

    def test_region_review_preserves_the_frozen_observation(self):
        from perception.environment.scene import SceneInputs
        from tests.navigation_fixtures import bundle

        with tempfile.TemporaryDirectory() as folder:
            session=InteractiveSession(live=False,safety=None,output=Path(folder))
            self.addCleanup(session.close)
            source=bundle()
            device=SimpleNamespace(metadata=source.geometry.metadata,_layers={})
            corners=[[2.,3.,0.],[1.,4.,0.]]
            snapshot_id=source.geometry.metadata['snapshot_id']
            selection=dict(epoch=1,snapshot_id=snapshot_id,frame='map',corners=corners)
            with self.assertRaisesRegex(ValueError,'暂停'):
                session.handle('save_anomaly_review',selection)
            session.update_playback(dict(epoch=1,paused=True,source_ended=False,offset_s=3.,stamp_s=10.1))
            row=dict(source.geometry.metadata,health=0,has_map_pose=True,map_frame='map')
            session.freeze_review(source,device,row,epoch=1,max_grid_age_s=.5,max_association_age_s=.5)
            self.assertFalse(session.status()['review_available'])
            session.confirm_review_display(1,'different-snapshot')
            self.assertFalse(session.status()['review_available'])
            session.confirm_review_display(1,snapshot_id)
            self.assertTrue(session.status()['review_available'])
            with self.assertRaisesRegex(ValueError,'变化'):
                session.handle('save_anomaly_review',dict(selection,epoch=0))
            with self.assertRaisesRegex(ValueError,'变化'):
                session.handle('save_anomaly_review',dict(selection,snapshot_id='different-snapshot'))
            result=session.handle('save_anomaly_review',selection)
            directory=Path(result['path'])
            stored=json.loads((directory/'review.json').read_text())
            self.assertEqual(stored['bounds_xy'],[1.,3.,2.,4.])
            self.assertEqual(stored['playback_stamp_s'],10.1)
            self.assertEqual(stored['map_stamp_s'],source.record['as_of'])
            saved=SceneInputs.load(directory/'scene')
            self.assertEqual(saved.record['input_fingerprint'],source.record['input_fingerprint'])

    def test_initial_pose_keyboard_adjustments_are_local_and_bounded(self):
        from runtime.interactive import adjust_initial_pose
        pose=[.1,.2,np.pi/2,2.,3.,4.]
        np.testing.assert_allclose(adjust_initial_pose(pose,'w'),[.1,.2,np.pi/2,2.,3.05,4.],atol=1e-12)
        np.testing.assert_allclose(adjust_initial_pose(pose,'a'),[.1,.2,np.pi/2,1.95,3.,4.],atol=1e-12)
        self.assertAlmostEqual(adjust_initial_pose(pose,'q')[2],np.pi/2+np.pi/36)
        self.assertEqual(pose,[.1,.2,np.pi/2,2.,3.,4.])
        with self.assertRaises(ValueError):adjust_initial_pose(pose,'invalid')

    def test_live_localization_gravity_override_is_forwarded(self):
        from runtime.interactive import parser,runtime_command
        args=parser().parse_args(['--live','--output','/tmp/example','--roll-gravity-deg','6'])
        config=dict(map='map',static_map='prior',coverage='coverage',motion_config='motion')
        command=runtime_command(args,config,[0.,0.,0.,0.,0.,0.])
        self.assertEqual(command[command.index('--roll-gravity-deg')+1],'6.0')

    def test_velocity_test_uses_mapped_pose_and_flat_motion_without_rviz_arming(self):
        from runtime.interactive import panel_controls, parser, runtime_command, session_notice

        args=parser().parse_args(['--live','--execute','--vehicle-profile','vehicle.yaml',
                                  '--chassis-port','/dev/test-only','--output','/tmp/example',
                                  '--motion-config','/tmp/frozen.yaml','--commissioning-request','/tmp/request.json'])
        command=runtime_command(args,dict(map='map',static_map='prior',motion_config='default.yaml',
                                          motion_profile='trial'),[0.]*6)
        fields={name:command[command.index(name)+1] for name in
                ('--mode','--map','--static-map','--motion-config','--commissioning-request','--output')}
        self.assertEqual(fields,{'--mode':'localization','--map':'map','--static-map':'prior',
                                 '--motion-config':'/tmp/frozen.yaml','--commissioning-request':'/tmp/request.json',
                                 '--output':'/tmp/example/run'})
        self.assertNotIn('--motion-profile',command)
        for flag in ('--pose','--execute','--live','--display','--interactive-session'):
            self.assertIn(flag,command)
        status=dict(live=True,observation=dict(localization=dict(health=0,has_map_pose=True),prior=dict(valid=True)))
        controls=panel_controls(status,live=True,execute=True,preview_selected=False,preview_ready=False,
                                runtime_ready=True,commissioning=True)
        self.assertEqual({key for key, enabled in controls.items() if enabled},{'cancel','exit'})
        controls=panel_controls(None,live=True,execute=True,preview_selected=True,preview_ready=True,
                                runtime_ready=False,commissioning=True)
        self.assertEqual({key for key, enabled in controls.items() if enabled},{'adjust','confirm','cancel','exit'})
        self.assertIn('velocity test panel',session_notice(status,selected=True,commissioning=True)[1])

    def test_velocity_test_rejects_noninteractive_or_nonexecuting_launch(self):
        from runtime.interactive import main

        common=['--output','/tmp/example','--motion-config','/tmp/frozen.yaml',
                '--commissioning-request','/tmp/request.json']
        live=['--live','--execute','--vehicle-profile','vehicle.yaml','--chassis-port','/dev/test-only']
        for flags, error in [
            (['--live'],'requires --live, --execute'),
            (['--bag','/tmp/test.bag'],'requires --live, --execute'),
            (live+['--pose-file','/tmp/pose.json'],'choosing and confirming the initial pose in RViz'),
            (live+['--no-rviz'],'choosing and confirming the initial pose in RViz'),
            (live+['--agent-observations'],'choosing and confirming the initial pose in RViz'),
            (live+['--motion-profile','trial'],'without --motion-profile'),
        ]:
            with self.subTest(flags=flags), contextlib.redirect_stderr(io.StringIO()) as stderr:
                with self.assertRaises(SystemExit):
                    main(common+flags)
                self.assertIn(error,stderr.getvalue())

    def test_velocity_test_only_proceeds_when_ros_reports_no_interactive_node(self):
        from runtime.interactive import check_ros_master

        class MasterError(Exception):
            pass

        master=Mock()
        rosgraph=SimpleNamespace(Master=Mock(return_value=master),MasterError=MasterError)
        check_ros_master(rosgraph,commissioning=False)
        master.lookupNode.assert_not_called()
        with self.assertRaisesRegex(RuntimeError,'请先结束已有'):
            check_ros_master(rosgraph,commissioning=True)
        master.lookupNode.assert_called_once_with('/social_nav_interactive')
        master.lookupNode.side_effect=MasterError('unknown node [/social_nav_interactive]')
        check_ros_master(rosgraph,commissioning=True)
        master.lookupNode.side_effect=OSError('master disconnected')
        with self.assertRaisesRegex(OSError,'master disconnected'):
            check_ros_master(rosgraph,commissioning=True)

    def test_velocity_test_child_receives_sigint_on_launcher_death(self):
        with tempfile.TemporaryDirectory() as folder:
            ready=Path(folder)/'ready'
            interrupted=Path(folder)/'interrupted'
            child_code = ('import pathlib, signal, sys; '
                          'signal.signal(signal.SIGINT, lambda *_: (pathlib.Path(sys.argv[2]).touch(), sys.exit(23))); '
                          'pathlib.Path(sys.argv[1]).touch(); signal.alarm(8); signal.pause()')
            launcher_code = ('import signal, subprocess, sys; from runtime.interactive import session_child_command; '
                             'subprocess.Popen(session_child_command([sys.executable, "-c", *sys.argv[1:]], "SIGINT"), '
                             'start_new_session=True); signal.pause()')
            with subprocess.Popen([sys.executable,'-c',launcher_code,child_code,str(ready),str(interrupted)],
                                  stdin=subprocess.DEVNULL,start_new_session=True) as launcher:
                try:
                    deadline=time.monotonic()+5
                    while not ready.exists() and launcher.poll() is None and time.monotonic()<deadline:
                        time.sleep(.02)
                    self.assertTrue(ready.exists())
                finally:
                    launcher.kill()
                    launcher.wait(timeout=5)
                deadline=time.monotonic()+5
                while not interrupted.exists() and time.monotonic()<deadline:
                    time.sleep(.02)
                self.assertTrue(interrupted.exists())

    def test_local_window_override_reaches_runtime(self):
        from runtime.interactive import parser,runtime_command
        args=parser().parse_args(['--live','--output','/tmp/example','--environment-window-m','12'])
        config=dict(map='map',static_map='prior',coverage='coverage',motion_config='motion')
        command=runtime_command(args,config,[0.,0.,0.,0.,0.,0.])
        index=command.index('--environment-window-m')
        self.assertEqual(command[index+1],'12.0')

    def test_person_extraction_experiment_is_forwarded_to_bag_runtime(self):
        from runtime.interactive import parser,runtime_command
        args=parser().parse_args(['--bag','/tmp/example.bag','--output','/tmp/example','--test-person-extraction'])
        config=dict(map='map',static_map='prior',coverage=None,motion_config='motion')
        self.assertIn('--test-person-extraction',runtime_command(args,config,[0.]*6))

    def test_fixed_map_replay_is_opt_in_and_rejected_for_live_or_unmapped_input(self):
        from runtime.__main__ import _runtime_inputs, parser as runtime_parser
        from runtime.interactive import parser, runtime_command
        opts = ['--bag', '/tmp/recorded.bag', '--output', '/tmp/example']
        config = dict(map='map', static_map='prior', coverage=None, motion_config='motion')
        for extra in ([], ['--replay-fixed-map']):
            args = parser().parse_args(opts + extra)
            self.assertEqual('--replay-fixed-map' in runtime_command(args, config, [0.]*6), bool(extra))
        for source in (['--live', '--static-map', 'prior'], ['--bag', 'bag'],
                       ['--bag', 'bag', '--execute', '--static-map', 'prior'],
                       ['--bag', 'bag', '--mode', 'mapping', '--static-map', 'prior']):
            with self.subTest(source=source), self.assertRaisesRegex(ValueError, 'replay-fixed-map'):
                _runtime_inputs(runtime_parser().parse_args(['--output', '/tmp/example', '--replay-fixed-map'] + source))

    def test_live_scheduling_replay_rejects_execution_and_archives(self):
        from runtime.__main__ import _runtime_inputs, parser
        common=['--output','/tmp/example','--bag','bag','--mode','localization','--replay-live-scheduling']
        for extra in (['--execute'],['--live'],['--rate','.5'],['--record-scans'],
                      ['--record-views'],['--record-decision-inputs']):
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError,'replay-live-scheduling'):
                _runtime_inputs(parser().parse_args(common+extra))

    def test_session_and_child_use_same_static_annotation_catalog(self):
        from perception.environment.layers import GridSnapshot
        from perception.environment.storage import content_hash
        from runtime.__main__ import parser as runtime_parser
        from runtime.interactive import parser, runtime_command, session_inputs
        from runtime.static_map import load_static_map

        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'COMPLETE').touch()
            cells=np.full((60, 60), -1, np.int8)
            cells[20, 20]=0
            grid=GridSnapshot(dict(frame_id='map', map_id='floor-map', snapshot_id='static',
                shape=list(cells.shape), origin_xy=[0., 0.], resolution=.2),
                dict(occupancy=cells))
            layers=root/'layers.npz'
            grid.save(layers)
            (root/'manifest.yaml').write_text(yaml.safe_dump(dict(kind='static_environment',
                time_scope='offline_final_prior', frame_id='map', snapshot_id='static',
                layers_sha256=content_hash(layers), source=dict(map_fingerprint='map-fingerprint'))))
            catalog=dict(frame_id='map', floor_id='test-floor', localization_map_id='floor-map',
                map_snapshot_id='static', places=[dict(place_id='far', reference='base_link', pose=[8., 8.])],
                regions=[dict(region_id='r',name='坡道',polygon=[[2.,2.],[3.,2.],[3.,3.]])])
            catalog_path=root/'catalog.json'
            catalog_path.write_text(json.dumps(catalog))
            hint=root/'hint.json'
            hint.write_text(json.dumps(dict(map=dict(fingerprint='map-fingerprint'))))
            configuration=root/'interactive.yaml'
            configuration.write_text(yaml.safe_dump(dict(map=directory, static_map=directory,
                catalog=str(catalog_path), ramp_regions=['r'], initial_pose_hint=str(hint))))
            with patch('perception.mapping_localization.results.map_fingerprint', return_value='map-fingerprint'), \
                    patch('perception.mapping_localization.coverage.full_map_coverage'):
                config, interactive_asset, _=session_inputs(configuration)

            args=parser().parse_args(['--live','--output',str(root/'output')])
            command=runtime_command(args,config,[0.]*6)
            child=runtime_parser().parse_args(command[4:])
            self.assertEqual(child.catalog,str(catalog_path))
            self.assertEqual(child.ramp_regions,['r'])
            child_asset=load_static_map(child.static_map,child.catalog,ramp_regions=child.ramp_regions)
            np.testing.assert_array_equal(child_asset.ramp_polygons[0],interactive_asset.ramp_polygons[0])
            self.assertEqual(interactive_asset.navigation_window,child_asset.navigation_window)
            self.assertEqual(interactive_asset.navigation_snapshot.metadata,child_asset.navigation_snapshot.metadata)
            original=load_static_map(child.static_map)
            self.assertGreater(child_asset.navigation_window[2],original.navigation_window[2])
            self.assertEqual(interactive_asset.snapshot.layers['occupancy'].shape,cells.shape)
            self.assertEqual(interactive_asset.manifest['snapshot_id'],'static')
            for field in ('frame_id','localization_map_id','map_snapshot_id'):
                catalog_path.write_text(json.dumps(dict(catalog,**{field:'other-floor'})))
                with self.subTest(field=field), self.assertRaisesRegex(ValueError,'map asset do not match'):
                    load_static_map(child.static_map,child.catalog)

    def test_follow_backend_is_frozen_for_floor_handoff(self):
        from runtime.interactive import parser,runtime_command
        args=parser().parse_args(['--live','--output','/tmp/example','--agent-observations',
                                  '--agent-follow-candidates'])
        config=dict(map='map',static_map='prior',coverage='coverage',motion_config='motion')
        with patch('decision.vlm.t2.hosted.follow_backend',return_value='hosted'):
            command=runtime_command(args,config,[0.]*6)
        self.assertEqual(command[command.index('--t2-backend')+1],'hosted')

    def test_reid_weights_are_frozen_for_floor_handoff_without_jpeg(self):
        from runtime.interactive import parser,runtime_command
        config=dict(map='map',static_map='prior',coverage='coverage',motion_config='motion')
        with tempfile.TemporaryDirectory(prefix='local reid ') as directory:
            weights=Path(directory)/'osnet.engine';weights.touch()
            args=parser().parse_args(['--live','--output','/tmp/example','--agent-observations',
                '--agent-follow-candidates','--t2-backend','reid','--t2-reid-weights',str(weights),
                '--t2-jpeg-quality','80'])
            with self.assertRaisesRegex(ValueError,r'\.engine\.json metadata file'):
                runtime_command(args,config,[0.]*6)
            weights.with_suffix('.engine.json').write_text('{}')
            command=runtime_command(args,config,[0.]*6)
            self.assertEqual(command[command.index('--t2-reid-weights')+1],str(weights))
            self.assertNotIn('--t2-jpeg-quality',command)
            args.t2_raw_rgb=True
            with self.assertRaisesRegex(ValueError,'conflicts with --t2-raw-rgb'):
                runtime_command(args,config,[0.]*6)

    def test_display_goal_follows_processed_intent_and_clears_on_cancel_or_replay_change(self):
        session=InteractiveSession(live=True,safety=None,output=Path('/tmp'))
        goal=dict(request_id='g',frame_id='map',goal=[1.,2.,.3])
        session.publish_observation(None,{},goal_intent=goal)
        goal['goal'][0]=99.
        self.assertEqual(session.status()['goal_intent']['goal'],[1.,2.,.3])
        session.publish_observation(None,{})
        self.assertIsNone(session.status()['goal_intent'])
        session.publish_observation(None,{},goal_intent=goal)
        session.update_playback(dict(paused=True,epoch=1,source_ended=False,stamp_s=10.,offset_s=1.))
        self.assertIsNone(session.status()['goal_intent'])

    def test_bag_pose_file_checks_source_and_never_initializes_live_input(self):
        from tests.test_initial_pose import InitialPoseTests
        from runtime.interactive import bag_initial_pose
        fixture=InitialPoseTests();fixture.setUp()
        try:
            config=dict(map=str(fixture.map))
            np.testing.assert_allclose(bag_initial_pose(fixture.path,config,bag=fixture.bag,start=0.),[.1,-.2,1.2,1,2,3])
            with self.assertRaises(ValueError):bag_initial_pose(fixture.path,config,bag=fixture.bag,start=1.)
            with self.assertRaises(ValueError):bag_initial_pose(fixture.path,config,bag=fixture.bag,start=0.,live=True)
            fixture.bag.write_bytes(b'different bag')
            with self.assertRaises(ValueError):bag_initial_pose(fixture.path,config,bag=fixture.bag,start=0.)
        finally:fixture.temporary.cleanup()

    def test_unassociated_localization_has_visible_reason_even_while_paused(self):
        from runtime.interactive import session_notice
        self.assertEqual(session_notice(None)[0],'waiting_for_initial_pose')
        self.assertEqual(session_notice(None,selected=True)[0],'initializing')
        status=dict(paused=True,observation=dict(localization=dict(health=0,has_map_pose=False),prior=dict(valid=False)))
        stage,text,error=session_notice(status,selected=True)
        self.assertEqual(stage,'map_unlocalized');self.assertTrue(error)
        self.assertIn('PAUSED',text);self.assertIn('initial pose',text)
        status['observation']['localization']['has_map_pose']=True
        self.assertEqual(session_notice(status,selected=True)[0],'map_association_unavailable')
        status['observation']['prior']['valid']=True
        self.assertEqual(session_notice(status,selected=True)[0],'paused_ready')

    def test_goal_reached_notice_only_for_latest_direct_selection(self):
        from runtime.interactive import session_notice
        request=dict(task_id='rviz-session',goal_revision=3)
        status=dict(live=True,observation=dict(localization=dict(health=0,has_map_pose=True),prior=dict(valid=True)),
                    goal_intent=None,direct_goal_completion=dict(request=request))
        def stage(revision):
            return session_notice(status,selected=True,latest_selection=('rviz-session',revision))[0]
        self.assertEqual(stage(3),'goal_reached')
        self.assertEqual(stage(4),'ready')
        status['goal_intent']=dict(task_id='agent')
        self.assertEqual(stage(3),'ready')

    def test_pause_holds_source_time_and_resume_reanchors_wall_clock(self):
        parent, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
        playback = BagPlayback(child, pause_at=1.)
        playback.start(100.); playback.last = 101.
        before = playback.anchor; stopped = threading.Event(); rows = []
        worker = threading.Thread(target=playback.boundary, args=(rows.append, stopped))
        try:
            worker.start(); time.sleep(.25)
            self.assertTrue(rows and rows[-1]['paused'])
            parent.send(b'{"paused":false}'); worker.join(timeout=1)
            self.assertFalse(worker.is_alive())
            self.assertFalse(rows[-1]['paused']); self.assertEqual(rows[-1]['stamp_s'],101.)
            self.assertGreater(playback.anchor-before,.25)
            self.assertEqual(playback.last,101.)
        finally: stopped.set(); worker.join(timeout=1); parent.close(); playback.close()

    def test_stale_preview_and_bag_arming_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            session = InteractiveSession(live=False,safety=None,output=Path(folder))
            try:
                session.update_playback(dict(paused=True,epoch=1,source_ended=False,stamp_s=12.,offset_s=2.))
                old = session.command_generation
                session.note_command('goal',{})
                self.assertFalse(session.publish_preview({'old':True},old))
                with self.assertRaises(ValueError): session.handle('arm',{'enabled':True})
            finally: session.close()

    def test_async_chassis_status_cannot_display_stale_armed_as_current(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'chassis').mkdir()
            status=root/'chassis/status.json'
            session=InteractiveSession(live=True,safety=None,output=root,execute=True)
            try:
                status.write_text(json.dumps(dict(state='armed',reason=None,status_mono=10.)))
                with patch('runtime.session.time.monotonic',return_value=10.1):
                    self.assertEqual(session.status()['chassis']['state'],'armed')
                with patch('runtime.session.time.monotonic',return_value=10.6):
                    row=session.status()['chassis']
                    self.assertEqual(row['state'],'unavailable')
                    self.assertEqual(row['reported_state'],'armed')
                    self.assertEqual(row['reason'],'chassis_status_stale')
                self.assertEqual(json.loads(status.read_text())['state'],'armed')
            finally:session.close()

    def test_xy_goal_does_not_invent_heading(self):
        values=[]
        bridge=ManualGoals(lambda kind,value: values.append(value) or {'accepted':True},task_id='point-test',frame='map',map_snapshot_id='map')
        bridge.point(frame='map',position=[1.,2.,3.],stamp_s=10.)
        self.assertEqual(values[0]['goal'],[1.,2.])
        self.assertEqual(values[0]['source_intent_stamp_s'],10.)

    def test_manual_pose_keeps_only_height_and_tilt_from_map_hint(self):
        from runtime.interactive import selected_initial_pose
        hint=dict(map=dict(frame_id='map'),pose=dict(position_m=[9.,8.,-.7],quaternion_xyzw=[0.,0.,0.,1.]))
        pose=selected_initial_pose('map',[1.,2.,0.],[0.,0.,0.,1.],hint)
        self.assertEqual(pose,[0.,0.,0.,1.,2.,-.7])
        with self.assertRaises(ValueError):selected_initial_pose('odom',[1.,2.,0.],[0.,0.,0.,1.],hint)

    def test_frozen_query_uses_causal_motion_and_preserves_scene(self):
        from navigation.control.dwa import DwaController
        from perception.environment.scene import assemble_scene
        from perception.environment.layers import load_config
        from navigation.planning.frozen import preview
        fixture=shadow_inputs()
        controller=DwaController(fixture.config,fixture.motion,fixture.geometry)
        scene=assemble_scene(fixture.scene.geometry,clock_domain='runtime_bag',settings=load_config()['scene'])
        original=copy.deepcopy(scene.record)
        future=dict(fixture.rows[-1],stamp_s=20.,position=[100.,100.,0.])
        result=preview(fixture.req,scene,[*fixture.rows,future],controller,fixture.config)
        self.assertTrue(result['reference_available'],result)
        self.assertTrue(result['generated'],result)
        self.assertEqual(result['feedback']['pose'],[2.,2.,0.])
        self.assertEqual(result['as_of'],10.);self.assertEqual(scene.record,original)
        self.assertFalse(result['executable']);self.assertFalse(result['task_completed'])
        with self.assertRaises(ValueError):preview(fixture.req,fixture.scene,fixture.rows,controller,fixture.config)

    def test_frozen_display_map_follows_accepted_preview_and_stays_out_of_session_json(self):
        from navigation.control.shadow import DwaShadowController
        from navigation.planning.runtime import decode_display_map
        from perception.environment.layers import load_config
        from perception.environment.scene import assemble_scene
        from runtime.control import ControlLoop
        from tests.navigation_fixtures import asset, bundle, request

        fixture=shadow_inputs()
        local=np.zeros((60,60),np.int8);local[45,44]=100
        scene=assemble_scene(bundle(local).geometry,clock_domain='runtime_bag',settings=load_config()['scene'])
        static=np.zeros_like(local);static[45,44:46]=100
        prior=asset(static)
        conditional=np.zeros_like(static,dtype=bool);conditional[45,44:46]=True
        prior.snapshot.layers['conditional_obstacle']=conditional
        goal=request('mapped',goal=[4.,2.],valid_until_s=12.)
        loop=ControlLoop.__new__(ControlLoop)
        loop.preview_token=None;loop.scene=scene;loop.device=object();loop.request=goal;loop.asset=prior
        loop.display=Mock();loop.batch=Mock();loop.lock=threading.Lock();loop.environment_epoch=0
        loop.controller=DwaShadowController(fixture.config,fixture.motion,fixture.geometry)
        loop.rows=fixture.rows;loop.settings=dict(control_period_s=.1)
        loop.reference=SimpleNamespace(planning=fixture.config,display_enabled=True);loop.metrics=None
        loop._search_scene=lambda scene:scene
        with tempfile.TemporaryDirectory() as folder:
            session=loop.session=InteractiveSession(live=False,safety=None,output=Path(folder))
            self.addCleanup(session.close)
            session.update_playback(dict(paused=True,epoch=1,source_ended=False,stamp_s=10.,offset_s=2.))
            token=session.command_generation
            with patch('perception.visualization.surface.DisplayGrids'), \
                 patch('perception.visualization.interactive.preview_geometry',return_value={}) as geometry:
                loop._preview_frozen(token,0,loop.request)
                clear,display=loop.display.frozen_basemap.call_args_list
                self.assertEqual(call(True,row=loop.rows[-1]),clear)
                snapshot=display.args[1]
                saved=json.loads((Path(folder)/'preview.json').read_text())
                self.assertEqual(saved,session.preview)
                self.assertEqual(saved['reference']['binding'],snapshot['reference_binding'])
                self.assertEqual(saved['reference']['result']['result_binding'],snapshot['result_binding'])
                self.assertNotIn('display_map',saved)
                self.assertNotIn('cells',saved['display'])
                cells,conditional=decode_display_map(snapshot)
                self.assertEqual(100,cells[45,44]);self.assertFalse(conditional[45,44])
                self.assertEqual(0,cells[45,45]);self.assertTrue(conditional[45,45])
                loop._preview_frozen(token,0,loop.request)
                self.assertEqual(2,loop.display.frozen_basemap.call_count)

                # A new command arrives between the planning result and publication.
                session.note_command('goal',goal)
                geometry.side_effect=lambda *args:session.note_command('cancel',{}) or {}
                loop._preview_frozen(session.command_generation,0,loop.request)
                self.assertEqual(call(True,row=loop.rows[-1]),loop.display.frozen_basemap.call_args)
                self.assertIsNone(session.preview)
                loop.request=None
                loop._preview_frozen(session.command_generation,0,loop.request)
                self.assertEqual(call(True,row=loop.rows[-1]),loop.display.frozen_basemap.call_args)

                # An environment fault arriving during the next query rejects its snapshot.
                loop.request=goal
                session.note_command('goal',goal)
                geometry.side_effect=lambda *args:setattr(loop,'environment_epoch',1) or {}
                loop._preview_frozen(session.command_generation,0,loop.request)
                self.assertEqual(call(True,row=loop.rows[-1]),loop.display.frozen_basemap.call_args)
                self.assertIsNone(session.preview)

                loop.scene=None
                loop._preview_frozen(session.command_generation,1,loop.request)
                self.assertEqual('observation_unavailable',session.preview['reason'])
                self.assertEqual(call(True,row=loop.rows[-1]),loop.display.frozen_basemap.call_args)
                loop.scene=scene
                resumed=dict(paused=False,epoch=2,source_ended=False,stamp_s=10.,offset_s=2.)
                geometry.side_effect=lambda *args:session.update_playback(resumed) or {}
                loop._preview_frozen(session.command_generation,1,loop.request)
                self.assertEqual(call(True,row=loop.rows[-1]),loop.display.frozen_basemap.call_args)
                self.assertIsNone(session.preview)

            loop.display=None;loop.preview_token=None
            session.update_playback(dict(resumed,paused=True,epoch=3))
            with patch('navigation.planning.runtime.encode_display_map') as encode:
                loop._preview_frozen(session.command_generation,1,loop.request)
            encode.assert_not_called()
            self.assertTrue(session.preview['reference_available'])


class DriverTests(unittest.TestCase):
    def setUp(self):
        self.motion=load_motion_config();self.state=DriveState(self.motion)

    def packet(self,stamp,revision=1,**values):
        return dict(mono=stamp,arm=True,arm_revision=revision,allowed=True,units=[20,0],expires_mono=stamp+.1,**values)

    def arm(self):
        for i in range(65):
            now=10.+i*.02
            self.state.receive(self.packet(now),now)
            mode=3 if self.state.state=='checking_stationary' else 1
            self.state.observe(decode_feedback(frame(mode=mode)),now)
            self.state.command(now)
        self.assertEqual(self.state.state,'armed')
        return now

    def test_only_armed_fresh_authorization_moves_and_expiry_stops(self):
        self.assertEqual(self.state.command(10.),(0,0,3))
        now=self.arm()
        self.assertEqual(self.state.command(now),(20,0,1))
        self.assertEqual(self.state.command(now+.11),(0,0,1))
        self.assertEqual(self.state.command(now+.21),(0,0,3))
        self.assertEqual(self.state.reason,'safety_watchdog')

    def test_arm_waits_for_fresh_stationary_evidence_after_speed_spikes(self):
        disturbed = set()
        for i in range(100):
            now = 10. + i * .02
            self.state.receive(self.packet(now), now)
            phase = self.state.state
            mode = 3 if phase == 'checking_stationary' else 1
            spike = phase not in disturbed and now - self.state.phase >= .46
            self.state.observe(decode_feedback(frame(mode=mode, angular=.06 if spike else 0.)), now)
            self.assertEqual(self.state.command(now)[:2], (0, 0))
            if spike:
                disturbed.add(phase)
                self.assertEqual(self.state.state, phase)
                self.assertEqual(self.state.command_reason, 'waiting_for_stationary')
                last_spike = now
            if self.state.state != phase:
                self.assertGreater(now - last_spike, .25)
            if self.state.state == 'armed':
                break
        self.assertEqual(disturbed, {'checking_stationary', 'arming'})
        self.assertEqual(self.state.state, 'armed')

    def test_arm_still_times_out_with_sustained_motion(self):
        for i in range(105):
            now = 10. + i * .02
            self.state.receive(self.packet(now), now)
            self.state.observe(decode_feedback(frame(mode=3, velocity=.018)), now)
            self.assertEqual(self.state.command(now), (0, 0, 3))
        self.assertEqual(self.state.state, 'disarmed')
        self.assertEqual(self.state.reason, 'not_stationary')

    def test_takeover_latches_until_new_operator_revision(self):
        now=self.arm()
        feedback=decode_feedback(frame());feedback['joystick_axes_raw']=[1,0]
        self.state.observe(feedback,now)
        self.state.receive(self.packet(now+.01),now+.01)
        self.assertEqual(self.state.command(now+.01),(0,0,3))
        self.assertEqual(self.state.reason,'joystick_takeover')
        self.state.receive(self.packet(now+.02,revision=2),now+.02)
        self.assertEqual(self.state.state,'checking_stationary')

    def test_stale_feedback_checksum_and_speed_limits_stop(self):
        now=self.arm()
        bad=self.packet(now+.02);bad['units']=[5000,0]
        self.state.receive(bad,now+.02)
        self.assertEqual(self.state.command(now+.02),(0,0,3))
        self.assertEqual(self.state.reason,'wire_target_over_limit')
        self.state=DriveState(self.motion);now=self.arm()
        bad=decode_feedback(frame());bad['candidate_checksum_matches']=False
        self.state.observe(bad,now)
        self.assertEqual(self.state.command(now),(0,0,3))
        self.state=DriveState(self.motion);now=self.arm()
        self.state.receive(self.packet(now+.3),now+.3)
        self.assertEqual(self.state.command(now+.3),(0,0,3))
        self.assertEqual(self.state.reason,'feedback_timeout')

    def test_unconfirmed_vehicle_template_cannot_execute(self):
        with self.assertRaises(ValueError):
            load_vehicle_profile('navigation/control/vehicle.example.yaml',self.motion,require_execution=True)

    def test_execution_gate_checks_quantized_target_and_original_clock(self):
        from perception.environment.scene import assemble_scene
        from perception.environment.layers import load_config
        from navigation.planning.planner import Planner
        from navigation.planning.continuity import reference_envelope
        from navigation.control.shadow import DwaShadowController
        from navigation.safety.shadow import ShadowSafety
        fixture=shadow_inputs()
        fixture.geometry.assumed=False;motion=dict(fixture.motion,parameters_assumed=False,
            execution_max_longitudinal_speed_mps=fixture.motion['max_forward_mps'],
            execution_max_angular_rps=fixture.motion['max_angular_rps'])
        scene=assemble_scene(fixture.scene.geometry,clock_domain='runtime_live',settings=load_config()['scene'])
        result=Planner(fixture.config,fixture.geometry,require_actual_start=True).query(fixture.req,scene=scene,now=10.,clock_domain='runtime_live')
        controller=DwaShadowController(fixture.config,motion,fixture.geometry)
        packet=controller.step(fixture.req,scene,fixture.rows,reference_envelope(result,fixture.req,scene,None),now=10.,clock_domain='runtime_live',mono=0.)
        original=copy.deepcopy(packet)
        safety=ShadowSafety(fixture.config,motion,fixture.geometry,clock_domain='runtime_live',execution=True)
        safety.command('goal',fixture.req);safety.push_grid(scene.geometry,mono=0.);safety.push_record(scene.record)
        for row in fixture.rows:safety.push_state(row)
        safety.push_packet(packet,mono=0.)
        result=safety.tick(10.,mono=0.,clock_now=lambda:10.)
        self.assertEqual(result['state'],'allowed',result)
        self.assertEqual(result['check']['status'],'free')
        self.assertGreater(result['motion_sweep']['points'][-1][0], safety.guard.settings['prediction_s'])
        self.assertEqual([x/1000 for x in result['wire_velocity_units']],result['velocity'])
        feedback_limit = safety.guard.settings['feedback_max_age_s']
        self.assertLessEqual(result['remaining_validity_s'],feedback_limit)
        self.assertEqual(packet,original)

    def test_bag_execution_is_rejected_before_gpu_or_serial_access(self):
        from runtime.__main__ import main
        with patch('sys.argv',['runtime','--bag','x.bag','--output','/tmp/unused','--execute']),self.assertRaises(ValueError):main()

    def test_serial_owner_handshake_reverse_spin_and_parent_stall(self):
        import os
        import pty
        import select
        import struct
        import tty
        from navigation.control.chassis import ChassisProcess
        master,slave=pty.openpty();tty.setraw(slave);port=os.ttyname(slave);os.close(slave)
        os.set_blocking(master,False);stop=threading.Event();writes=[];wire_limits=[]
        self.motion['controller']=dict(velocity_limit_field=1500,feedback_max_linear_mps=1.5,feedback_max_angular_rps=1.5)
        def controller():
            pending=bytearray();mode=3
            while not stop.wait(.015):
                if select.select([master],[],[],0)[0]:
                    try:pending.extend(os.read(master,4096))
                    except OSError:pass
                while len(pending)>=12:
                    start=pending.find(b'\xaf\x01')
                    if start<0:pending.clear();break
                    del pending[:start]
                    if len(pending)<12:break
                    packet=bytes(pending[:12]);del pending[:12]
                    _,_,v,w,mode,limit,error,led,checksum=struct.unpack('>2B2hBhBBB',packet)
                    writes.append((v,w,mode))
                    wire_limits.append(limit)
                try:os.write(master,frame(mode=mode))
                except OSError:pass
        emulator=threading.Thread(target=controller);emulator.start();driver=None
        try:
            with tempfile.TemporaryDirectory() as folder:
                output=Path(folder)/'chassis';driver=ChassisProcess(port,output,self.motion)

                def send_for(duration, sequence, units, *, allowed=True, reason=None):
                    deadline = time.monotonic() + duration
                    while time.monotonic() < deadline:
                        packet = self.packet(time.monotonic())
                        packet.update(allowed=allowed, units=units,
                                      diagnostics=dict(safety_sequence=sequence, reason=reason))
                        driver.channel.send(json.dumps(packet).encode())
                        time.sleep(.025)

                send_for(3., 10, [-20, 30])
                self.assertIn((-20,30,1),writes)
                self.assertTrue(wire_limits);self.assertEqual(set(wire_limits),{1500})
                send_for(.15, 11, [0, 0])
                send_for(.15, 12, [], allowed=False, reason='observation_invalid_or_stale')
                send_for(.15, 13, [-20, 30])
                # No more parent traffic: independent watchdog must restore zero/mode3.
                time.sleep(.4)
                self.assertEqual(writes[-1],(0,0,3))
                status=json.loads((output/'status.json').read_text())
                self.assertEqual(status['reason'],'safety_watchdog')
                driver.close();driver=None
                rows=[json.loads(line) for line in (output/'events.jsonl').read_text().splitlines()]
                self.assertTrue(any(row['kind']=='feedback' and row['device_measurement_stamp_s'] is None for row in rows))
                self.assertTrue(any(row['kind']=='authorization' for row in rows))
                self.assertTrue(any(row['kind']=='wire_target' and row['units']==[-20,30,1] for row in rows))
                self.assertTrue(any(row['kind']=='state' and row['reason']=='safety_watchdog' for row in rows))
                self.assertTrue(json.loads((output/'telemetry_summary.json').read_text())['complete'])
                targets = [row for row in rows if row['kind'] == 'wire_target']
                observed = {(row['command_reason'], row['safety_sequence'], row['safety_reason'],
                             tuple(row['units'])) for row in targets}
                self.assertIn(('authorized_motion', 10, None, (-20, 30, 1)), observed)
                self.assertIn(('authorized_zero', 11, None, (0, 0, 1)), observed)
                self.assertIn(('authorization_denied', 12, 'observation_invalid_or_stale', (0, 0, 1)), observed)
                self.assertIn(('authorization_expired', 13, None, (0, 0, 1)), observed)
                self.assertIn(('safety_watchdog', None, None, (0, 0, 3)), observed)
                self.assertEqual(targets[-1]['command_reason'], 'shutdown')
                self.assertIsNone(targets[-1]['command_checked_mono'])
                self.assertEqual(targets[-1]['units'], [0, 0, 3])
                expiry = next(row for row in targets if row['command_reason'] == 'authorization_expired'
                              and row['safety_sequence'] == 13)
                received = next(row for row in reversed(rows) if row['kind'] == 'authorization'
                                and row['mono'] <= expiry['command_checked_mono'])
                self.assertEqual(expiry['safety_sequence'], received['packet']['diagnostics']['safety_sequence'])
                self.assertLessEqual(received['packet']['expires_mono'], expiry['command_checked_mono'])
                self.assertLessEqual(expiry['command_checked_mono'], expiry['write_started_mono'])
        finally:
            if driver is not None:driver.close()
            stop.set();emulator.join(timeout=1);os.close(master)

