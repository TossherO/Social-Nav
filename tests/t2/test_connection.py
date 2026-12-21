"""Follow commands, manual preview and handoff at pedestrian crossings."""

import base64
import math
import tempfile
import threading
import time
import unittest
from collections import deque
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from decision.agent.adapters.runtime import LiveRuntimeClient
from decision.agent.adapters.shadow import RuntimeLiveNavigation
from decision.agent.passage_site import (
    RIDGE_ID, passage_follow_keepout, passage_follow_near, passage_follow_resume_goal_allowed,
    passage_follow_waiting_goal, passage_sites, passage_waiting_area, passage_waiting_pose,
)
from decision.agent.tools.navigation import IntentRejected
from decision.agent.tools.places import Catalog
from decision.vlm.t2.target import reference as visual_reference
from navigation.control.shadow import observed_feedback
from navigation.planning.footprint import VehicleGeometry
from navigation.planning.inputs import load_config
from navigation.planning.map_keepout import sweep_hits_segments
from navigation.planning.motion import load_motion_config
from navigation.planning.planner import Planner
from runtime.command import CommandInbox
from runtime.control import ControlLoop, agent_mapped_pose
from runtime.follow import FollowRunner
from runtime.follow_passage import FollowPassage
from runtime.transport import exchange_request

from tests.fixtures.agent import stitched_catalog
from tests.fixtures.follow import candidate_observation, frame as local_reid_frame, install_reference
from tests.fixtures.navigation import asset, request


class FollowIpcTests(unittest.TestCase):
    def test_saved_reference_preserves_crop_across_follow_segments_and_localization(self):
        from decision.agent.adapters.runtime import follow_observation

        events=[]
        session=SimpleNamespace(live=True,execute=True,status=lambda:dict(chassis=dict(
            state='armed',status_fresh=True,arm_revision=1)),note_command=lambda *_:None)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'commands.sock'
            def open_inbox():
                return CommandInbox(path,SimpleNamespace(command=lambda *value:events.append(value)),
                    session=session,agent_execution=True,follow_enabled=True,follow_backend='reid')
            inbox=open_inbox()
            packet=dict(request=None,stamp_s=10.,clock_domain='synthetic',feedback={})
            source_handle=dict(task_id='f',goal_id='navigate',plan_revision=1,goal_revision=1,call_id='before')
            try:
                inbox.agent_state.publish_control(packet)
                _,arrays,association,source=local_reid_frame(10.,associated=True)
                obs=follow_observation(source,arrays['rgb'],association,None,None)
                ref,binding=install_reference(inbox,source_handle,obs=obs)
                _,_,crop=visual_reference(obs,0,'red jacket',task_id='f',revision=1,goal_id='navigate')
                packet.update(stamp_s=17.)
                session_id,generation,frame_id=ref['local_identity']
                source_localization=dict(health=0,session_id=session_id,generation=generation,frame_id=frame_id)
                inbox.agent_state.publish_control(packet,source_localization,map_binding=binding)
                corrupt=dict(ref,crop_sha256='0'*64)
                self.assertIn('reference_mismatch',exchange_request(path,'agent_follow_reference_save',
                    dict(reference=corrupt),timeout=1.)['error'])
                saved=exchange_request(path,'agent_follow_reference_save',dict(reference=ref),timeout=1.)
                self.assertEqual(saved,dict(accepted=True,reference_id=ref['reference_id'],reusable=True,
                                            executable=False,execution_feedback=False))
                self.assertIsNone(inbox.agent_owner)
                self.assertFalse(inbox.drain())
                self.assertFalse(events)

                packet.update(stamp_s=30.)
                localization=dict(health=0,session_id='current',generation=2,frame_id='odom')
                current_map=dict(binding,map_revision='changed')
                inbox.agent_state.publish_control(packet,localization,map_binding=current_map)
                inbox.agent_state.clear_follow_observations()
                client=LiveRuntimeClient(path)
                intent=dict(target_description='red jacket',reference=ref,use_saved_reference=True)
                handle=dict(source_handle,goal_id='follow',goal_revision=2,call_id='first')
                inbox.agent_state.publish_control(dict(packet,stamp_s=9.),localization,map_binding=current_map)
                with self.assertRaisesRegex(ValueError,'saved_reference_not_causal'):
                    client.exchange('follow_start',dict(handle=handle,intent=intent))
                inbox.agent_state.publish_control(packet,localization,map_binding=current_map)
                for mismatched in (dict(handle,task_id='other'),dict(handle,plan_revision=2)):
                    with self.assertRaisesRegex(ValueError,'reference_invalid'):
                        client.exchange('follow_start',dict(handle=mismatched,intent=intent))
                for call,revision in (('first',2),('second',3)):
                    handle=dict(handle,goal_revision=revision,call_id=call)
                    inbox.agent_state.publish_control(packet,localization,map_binding=current_map)
                    self.assertTrue(client.exchange('follow_start',dict(handle=handle,intent=intent))['accepted'])
                    kind,pending=inbox.drain()[0]
                    self.assertEqual(kind,'follow_start')
                    self.assertEqual(pending['intent']['reference'],ref)
                    self.assertEqual(pending['reference_crop'],crop)
                    self.assertEqual(pending['reid_activation_scope'],('synthetic',('current',2,'odom')))
                    self.assertNotIn('goal',[kind for kind,_ in events])
                    inbox.agent_state.publish_follow(dict(status='starting',handle=handle))
                    self.assertTrue(client.exchange('follow_cancel',dict(call_id=call))['accepted'])
                    inbox.agent_state.publish_follow(dict(status='stopped',handle=handle))
                    inbox.drain()
            finally:inbox.close()

            inbox=open_inbox()
            try:
                inbox.agent_state.publish_control(packet,localization,map_binding=current_map)
                with self.assertRaisesRegex(ValueError,'saved_reference_unavailable'):
                    LiveRuntimeClient(path).exchange('follow_start',dict(handle=handle,intent=intent))
                self.assertFalse(inbox.drain())
            finally:inbox.close()

    def test_heartbeat_and_cancel_do_not_wait_for_image_materialization(self):
        session=SimpleNamespace(live=True,execute=True,status=lambda:dict(chassis=dict(
            state='armed',status_fresh=True,arm_revision=1)),note_command=lambda *_:None)
        with tempfile.TemporaryDirectory() as folder:
            inbox=CommandInbox(Path(folder)/'commands.sock',SimpleNamespace(command=lambda *_:None),
                               session=session,agent_execution=True,follow_enabled=True)
            started,release=threading.Event(),threading.Event()
            replies=[]
            try:
                client=LiveRuntimeClient(inbox.path)
                state=inbox.agent_state
                state.publish_control(dict(request=None,stamp_s=10.,clock_domain='synthetic',feedback={}))
                handle=dict(task_id='f',goal_id='g',plan_revision=1,goal_revision=1,call_id='call')
                ref,_=install_reference(inbox,handle)
                client.exchange('follow_start',dict(handle=handle,intent=dict(target_description='red jacket',reference=ref)))
                state.publish_follow(dict(status='running',handle=handle))
                obs=candidate_observation(10.,mapped=True)
                def materialize():
                    started.set()
                    if not release.wait(1.):
                        raise RuntimeError('test did not release encoding')
                    return obs.record,base64.b64encode(obs.image).decode('ascii')
                frame=SimpleNamespace(source=obs.record,encoded=None,materialize=materialize)
                state.offer_follow_frame(frame,handle)
                worker=threading.Thread(target=lambda:replies.append(client.snapshot(with_image=True)),daemon=True)
                worker.start()
                self.assertTrue(started.wait(.25))
                inbox.agent_owner['heartbeat_mono']=time.monotonic()-4.
                self.assertIsNotNone(client.snapshot(follow_call_id='call')['follow_frame'])
                self.assertLess(time.monotonic()-inbox.agent_owner['heartbeat_mono'],1.)
                self.assertTrue(client.exchange('follow_cancel',dict(call_id='call'))['accepted'])
                state.offer_follow_frame(frame,handle)
                self.assertIsNone(client.snapshot()['follow_frame'])
                release.set()
                worker.join(.5)
                self.assertFalse(worker.is_alive())
                self.assertIsNone(replies[0]['follow_frame'])
                self.assertIsNone(replies[0]['image_base64'])

                state.publish_follow(dict(status='stopped',handle=handle))
                next_handle=dict(handle,task_id='other-task')
                ref,_=install_reference(inbox,next_handle)
                client.exchange('follow_start',dict(handle=next_handle,intent=dict(
                    target_description='red jacket',reference=ref)))
                state.publish_follow(dict(status='running',handle=next_handle))
                state.offer_follow_frame(frame,handle)
                self.assertIsNone(client.snapshot()['follow_frame'])
                state.offer_follow_frame(frame,next_handle)
                self.assertEqual(client.snapshot()['follow_frame']['observation_id'],obs.record['observation_id'])
            finally:
                release.set()
                inbox.close()

    def follow_channel(self):
        events = []
        chassis = dict(state='armed', status_fresh=True, arm_revision=1)
        session = SimpleNamespace(live=True, execute=True, status=lambda: dict(chassis=chassis),
                                  note_command=lambda *_: None)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        inbox = CommandInbox(Path(directory.name)/'commands.sock', SimpleNamespace(command=lambda *v: events.append(v)),
                             session=session, agent_execution=True, follow_enabled=True)
        self.addCleanup(inbox.close)
        packet = dict(request=None, stamp_s=10., clock_domain='synthetic', feedback={})
        inbox.agent_state.publish_control(packet, map_binding=dict(valid=True))
        return inbox, LiveRuntimeClient(inbox.path), events, packet

    def test_navigation_follow_navigation_requires_confirmed_holds(self):
        inbox, client, events, packet = self.follow_channel()
        goal=dict(request_id='nav1',task_id='f',goal_revision=1,mode='mapped',frame_id='map',
            target_reference='base_link',goal=[1.,2.,0.],map_snapshot_id='static')
        self.assertTrue(client.exchange('goal',goal)['accepted'])
        packet.update(request=goal)
        inbox.agent_state.goal_evidence=SimpleNamespace(update=lambda *_:dict(status='criteria_held',task_id='f',goal_revision=1))
        inbox.agent_state.publish_control(packet,map_binding=dict(valid=True))
        self.assertTrue(client.exchange('hold',dict(task_id='f',goal_revision=1))['accepted'])
        handle=dict(task_id='f',goal_id='g',plan_revision=1,goal_revision=2,call_id='follow')
        ref,binding=install_reference(inbox,handle)
        inbox.agent_state.publish_control(packet,map_binding=binding)
        with self.assertRaisesRegex(ValueError,'previous_agent_goal_not_completed'):
            client.exchange('follow_start',dict(handle=handle,intent=dict(target_description='red jacket',reference=ref)))
        packet.update(request=None)
        localization=dict(health=0,session_id='s',generation=0,frame_id='odom')
        idle=dict(status='valid',source='causal_algorithm_poses_not_chassis_feedback',
                  local_identity=['s',0,'odom'],stamp_s=10.,velocity=[0.,0.])
        inbox.agent_state.publish_control(packet,localization,map_binding=binding,
            cancelled_request=dict(task_id='f',goal_revision=1),idle_feedback=idle)
        self.assertTrue(client.exchange('follow_start',dict(handle=handle,intent=dict(target_description='red jacket',reference=ref)))['accepted'])
        self.assertTrue(client.exchange('follow_finish',dict(call_id='follow'))['accepted'])
        next_goal=dict(goal,request_id='nav2',goal_revision=3)
        with self.assertRaisesRegex(ValueError,'previous_agent_goal_not_completed'):
            client.exchange('goal',next_goal)
        inbox.agent_state.publish_control(packet,localization,map_binding=dict(valid=True),
            cancelled_request=dict(task_id='follow:follow',goal_revision=0),idle_feedback=idle)
        self.assertTrue(client.exchange('goal',next_goal)['accepted'])
        self.assertEqual([kind for kind,_ in events],['goal','goal_hold','goal_hold','goal'])

    def test_lost_retains_zero_hold_and_cancel_releases_owner(self):
        inbox, client, events, packet = self.follow_channel()
        handle=dict(task_id='f',goal_id='g',plan_revision=1,goal_revision=1,call_id='call')
        ref,binding=install_reference(inbox,handle)
        inbox.agent_state.publish_control(packet,map_binding=binding)
        self.assertTrue(client.exchange('follow_start',dict(handle=handle,intent=dict(target_description='red jacket',reference=ref)))['accepted'])
        inbox.drain()
        self.assertTrue(client.exchange('follow_lost',dict(call_id='call',reason='follow_visual_lost'))['accepted'])
        self.assertEqual(events[-1][0],'goal_hold')
        self.assertIsNotNone(inbox.agent_owner)
        self.assertEqual(inbox.drain()[0][0],'follow_stop')
        self.assertTrue(client.exchange('follow_cancel',dict(call_id='call'))['accepted'])
        self.assertEqual(events[-1][0],'cancel')

    def test_start_renew_and_finish_use_real_socket(self):
        inbox, client, events, packet = self.follow_channel()
        handle=dict(task_id='f',goal_id='g',plan_revision=1,goal_revision=1,call_id='call')
        ref,binding=install_reference(inbox,handle)
        inbox.agent_state.publish_control(packet,map_binding=binding)
        corrupted=dict(ref,crop_sha256='0'*64)
        with self.assertRaisesRegex(ValueError,'reference_mismatch'):
            client.exchange('follow_start',dict(handle=handle,intent=dict(target_description='red jacket',reference=corrupted)))
        self.assertTrue(client.exchange('follow_start',dict(handle=handle,intent=dict(target_description='red jacket',reference=ref)))['accepted'])
        inbox.agent_owner['heartbeat_mono']=time.monotonic()-4.
        client.snapshot()
        self.assertGreater(time.monotonic()-inbox.agent_owner['heartbeat_mono'],3.)
        client.snapshot(follow_call_id='other')
        self.assertGreater(time.monotonic()-inbox.agent_owner['heartbeat_mono'],3.)
        client.snapshot(follow_call_id='call')
        self.assertLess(time.monotonic()-inbox.agent_owner['heartbeat_mono'],1.)
        kind,value=inbox.drain()[0];self.assertEqual(kind,'follow_start')
        request=dict(task_id='follow:call',request_id='call',goal_revision=1,frame_id='odom',mode='local',
            target_reference='base_link',goal=[2.5,2.],valid_until_s=10.5)
        self.assertTrue(inbox.follow_goal(handle,request))
        self.assertEqual(events[-1][0],'goal')
        inbox.agent_state.publish_follow(dict(status='running',handle=handle))
        from runtime.command import send_request
        def motion(paused,call_id='call'):
            return send_request(inbox.path,'follow_motion',dict(call_id=call_id,paused=paused))
        self.assertFalse(motion(True,'stale')['accepted'])
        self.assertTrue(motion(True)['accepted'])
        self.assertTrue(inbox._motion_status_locked()['paused'])
        self.assertEqual(events[-1],('goal_hold',dict(task_id='follow:call',goal_revision=1)))
        self.assertFalse(inbox.follow_goal(handle,dict(request,goal_revision=2)))
        self.assertTrue(inbox.follow_owner_valid(handle))
        self.assertIn('停稳',motion(False)['error'])
        inbox.agent_state.publish_follow(dict(status='searching',handle=handle,motion_paused=True))
        inbox.agent_state.publish_control(packet,dict(health=0,session_id='s',generation=0,frame_id='odom'),
            map_binding=binding,idle_feedback=dict(status='valid',source='causal_algorithm_poses_not_chassis_feedback',
                local_identity=['s',0,'odom'],stamp_s=10.,velocity=[0.,0.]))
        self.assertTrue(motion(False)['accepted'])
        self.assertTrue(inbox.follow_goal(handle,dict(request,goal_revision=2)))
        self.assertTrue(client.exchange('follow_finish',dict(call_id='call'))['accepted'])
        self.assertEqual(events[-1][0],'goal_hold')
        self.assertFalse(inbox.follow_goal(handle,dict(request,goal_revision=2)))
        self.assertEqual(inbox.drain()[0][0],'follow_stop')


class FollowPassageHandoffTests(unittest.TestCase):
    def test_stopped_follow_takeover_observer_and_rearm_reach_the_live_adapter(self):
        self._exercise_handoff(joystick=False)

    def test_moving_joystick_edge_before_agent_poll_uses_same_observer(self):
        self._exercise_handoff(joystick=True)

    def _exercise_handoff(self, *, joystick):
        site_catalog = stitched_catalog(Catalog(dict(places=[], frame_id='map')))
        site = passage_sites(site_catalog)[RIDGE_ID]
        geometry = VehicleGeometry([[-.35, -.3], [.65, -.3], [.65, .3], [-.35, .3]], np.eye(4),
                                   source='ipc_fixture', assumed=False)
        chassis = dict(state='armed', status_fresh=True, arm_revision=4)

        def arm(kind, value):
            self.assertEqual((kind, value), ('arm', {'enabled': True}))
            chassis.update(state='checking_stationary', arm_revision=6)
            return dict(accepted=True)

        session = SimpleNamespace(live=True, execute=True, commissioning=None, status=lambda: dict(chassis=dict(chassis)),
                                  note_command=lambda *_: None, handle=arm)
        safety = []
        with TemporaryDirectory() as folder:
            inbox = CommandInbox(Path(folder)/'commands.sock', SimpleNamespace(command=lambda *v: safety.append(v)),
                                 session=session, agent_execution=True, follow_enabled=True, follow_backend='reid',
                                 asset=SimpleNamespace(follow_passage_site=site), geometry=geometry)
            self.addCleanup(inbox.close)
            state = inbox.agent_state
            motion = load_motion_config()
            state.configure_vehicle(geometry, motion)
            state.publish_control(dict(request=None, stamp_s=10., clock_domain='synthetic'))
            old = dict(task_id='task', goal_id='follow', plan_revision=2, goal_revision=3, call_id='entry-call')
            reference, binding = install_reference(inbox, old)
            source = state.follow_candidate_history[-1][0]
            local_id = source['local_identity']
            home = site.map_point(0., -1.5)
            exit_xy = site.map_point(0., 1.5)
            a, b = site.segment
            heading = math.atan2(b[1]-a[1], b[0]-a[0]) + math.pi/2

            def publish(stamp, xy, *, stopped=True, cancelled=None):
                row = dict(zip(('session_id', 'generation', 'frame_id'), local_id))
                row.update(health=0, stamp_s=stamp, position=[*xy, 0.],
                           quaternion_xyzw=[0., 0., math.sin(heading/2), math.cos(heading/2)])
                prior = dict(binding, measurement_stamp_s=stamp-.05, map_from_local=np.eye(4).tolist(),
                             local_session_id=local_id[0], local_generation=local_id[1], local_frame=local_id[2])
                scene = SimpleNamespace(record=dict(row, prior=prior, clock_domain='synthetic',
                                                    localization=dict(status='valid')))
                mapped = agent_mapped_pose(scene, row, geometry, stamp, .5, 'synthetic')
                self.assertIsNotNone(mapped)
                rows = []
                for age in (.24, .16, .08, 0.):
                    travel = 0. if stopped else .1*age
                    position = [xy[0]-travel*math.cos(heading), xy[1]-travel*math.sin(heading), 0.]
                    rows.append(dict(row, stamp_s=stamp-age, position=position))
                idle = observed_feedback(rows, scene, geometry, motion, now=stamp)
                self.assertEqual('stationary_evidence' in idle, stopped)
                state.publish_control(dict(request=None, stamp_s=stamp, clock_domain='synthetic'), row,
                                      idle_feedback=idle, cancelled_request=cancelled,
                                      map_binding=binding, agent_mapped_pose=mapped)

            publish(10., home)
            catalog = Catalog(dict(site_catalog.value, localization_map_id=binding['map_id']))
            client = LiveRuntimeClient(inbox.path)
            nav = RuntimeLiveNavigation(catalog, client)
            self.assertTrue(nav.follow_passage_enabled)
            intent = dict(target_description=reference['description'], reference=reference,
                          follow_passage=dict(target_id=RIDGE_ID, exit_side='northwest'))
            self.assertTrue(nav.start_follow(intent, old)['accepted'])
            [(action, started)] = inbox.drain()
            self.assertEqual(action, 'follow_start')
            control = object.__new__(ControlLoop)
            control.lock = Lock()
            control.commands = inbox
            control.follow = FollowRunner(load_config(), geometry)
            control.follow.handle = old
            control.follow_pending = None
            control.follow_passage = FollowPassage(site, started)
            control.follow_passage.phase = 'ready'
            control.follow_decision = Mock(backend='reid')
            control.reference = Mock()
            control.controller = SimpleNamespace(geometry=geometry, clear=Mock())
            control.request = control.scene = None
            control._follow_passage_mapped = Mock(return_value=None)
            cancelled = inbox.pause_follow(old)
            passage = dict(target_id=RIDGE_ID, exit_side='northwest', reference_id=reference['reference_id'])
            state.publish_follow(dict(status='running', handle=old, passage=dict(passage, phase='approach', stamp_s=10.)))
            with self.assertRaisesRegex(IntentRejected, 'observation_pending'):
                nav.take_over_follow_passage(old)
            self.assertFalse(nav.cancel_requested)
            phase='approach' if joystick else 'ready'
            control.follow_passage.phase=phase
            state.publish_follow(dict(status='running', handle=old, passage=dict(passage, phase=phase, stamp_s=10.1)))
            publish(10.1, home, stopped=not joystick, cancelled=cancelled)
            if joystick:
                chassis.update(state='disarmed', reason='joystick_takeover')
                control._update_follow(10.1)
                chassis.update(reason='operator_disarmed',arm_revision=5)

            ready = nav.tick()
            self.assertEqual(ready['stopped'], not joystick)
            self.assertEqual(ready['goal_idle'], joystick)
            self.assertEqual(ready['follow_status']['passage']['phase'], phase)
            if joystick:
                self.assertEqual(ready['joystick_passage_entry']['exit_side'],'northwest')
            nav.take_over_follow_passage(old)
            self.assertTrue(nav.cancel_requested)
            self.assertEqual([kind for kind, _ in safety], ['operator_cancel'])
            control._update_follow(10.1)
            self.assertEqual(control.follow_passage.phase, phase)
            control._follow_passage_mapped.assert_not_called()
            [(action, observer)] = inbox.drain()
            self.assertEqual(action, 'follow_takeover')
            # A control tick already past the ownership check can finish in stopping.
            if not joystick:
                control.follow_passage.phase = 'stopping'
            control._begin_follow_passage(observer)
            self.assertEqual(control.follow_passage.phase, 'observing')
            self.assertIsNone(inbox.agent_owner)
            old_prediction=dict(task_id='follow:entry-call',request_id='entry-call',goal_revision=1,
                                mode='local',frame_id=local_id[2],target_reference='base_link',goal=home)
            self.assertFalse(inbox.follow_goal(old,old_prediction))

            chassis.update(state='disarmed', arm_revision=5)
            state.publish_follow(dict(status='observing_passage', handle=old,
                                      passage=dict(passage, phase='observing', stamp_s=16.2)))
            publish(16.2, exit_xy, cancelled=cancelled)
            with inbox.lock:
                inbox.follow_observer['heartbeat_mono'] = time.monotonic()-4.
            expired = nav.tick()
            self.assertIsNone(expired['follow_passage_observer'])
            self.assertIsNone(inbox.follow_observer_state(old))
            # Restore a still-valid observation lease for the successful handoff case.
            with inbox.lock:
                inbox.follow_observer['heartbeat_mono'] = time.monotonic()-2.
            stopped = nav.tick()
            self.assertTrue(stopped['goal_idle'] and stopped['stopped'])
            self.assertFalse(stopped['idle_stop_observation'])
            self.assertIsNotNone(stopped['follow_passage_observer'])
            self.assertEqual(stopped['chassis_arm_revision'], 5)
            self.assertEqual(inbox.follow_observer_state(old), 'observing')
            self.assertLess(time.monotonic()-inbox.follow_observer['heartbeat_mono'],1.)

            new = dict(old, goal_revision=4, call_id='exit-call')
            with self.assertRaisesRegex(IntentRejected, 'arm_unavailable'):
                nav.resume_follow_passage(old, new)
            self.assertEqual(nav.handle, old)
            self.assertTrue(nav.cancel_requested)
            self.assertTrue(exchange_request(inbox.path, 'arm', dict(enabled=True), timeout=.5)['accepted'])
            chassis.update(state='armed')
            publish(16.6, exit_xy, stopped=False, cancelled=cancelled)
            with self.assertRaisesRegex(IntentRejected, 'observation_pending'):
                nav.resume_follow_passage(old, new)
            publish(17., exit_xy, cancelled=cancelled)
            with self.assertRaisesRegex(IntentRejected, 'observation_pending'):
                nav.resume_follow_passage(old, new)
            if joystick:
                # A second takeover and re-arm must invalidate the first exit stop.
                chassis.update(arm_revision=7)
                state.publish_follow(dict(status='observing_passage',handle=old,
                    passage=dict(passage,phase='observing',stamp_s=17.,exit_stop_stamp_s=16.2,exit_stop_revision=5)))
                with self.assertRaisesRegex(IntentRejected,'observation_pending'):
                    nav.resume_follow_passage(old,new)
            revision=chassis['arm_revision']
            state.publish_follow(dict(status='observing_passage', handle=old,
                                      passage=dict(passage, phase='observing', stamp_s=17., exit_stop_stamp_s=16.8,
                                                   exit_stop_revision=revision-1)))
            armed = nav.tick()
            self.assertTrue(armed['idle_stop_observation'])
            self.assertEqual(armed['chassis_arm_revision'],revision)
            with self.assertRaisesRegex(ValueError, 'idle_execution_release_unavailable'):
                client.release_idle_execution(arm_revision=6, map_binding=binding)
            self.assertEqual(inbox.follow_observer_state(old), 'observing')
            self.assertTrue(nav.resume_follow_passage(old, new)['accepted'])
            self.assertEqual(inbox.follow_observer_state(old), 'resuming')
            self.assertEqual(control.follow.handle, old)
            with inbox.lock:
                observer_heartbeat = inbox.follow_observer['heartbeat_mono'] = time.monotonic()-2.
                owner_heartbeat = inbox.agent_owner['heartbeat_mono']
            snapshot = exchange_request(inbox.path, 'agent_live_state',
                                        dict(with_image=False, follow_call_id=old['call_id']), timeout=.5)
            self.assertIsNone(snapshot['follow_passage_observer'])
            self.assertEqual(inbox.follow_observer['heartbeat_mono'], observer_heartbeat)
            self.assertEqual(inbox.agent_owner['heartbeat_mono'], owner_heartbeat)
            with inbox.lock:
                inbox.follow_observer['heartbeat_mono'] = time.monotonic()-4.
            control._update_follow(17.)
            self.assertEqual(control.follow_passage.phase, 'observing')
            self.assertEqual(control.follow.handle, old)
            self.assertIsNone(control.request)
            control._follow_passage_mapped.assert_not_called()
            with self.assertRaisesRegex(IntentRejected, 'ownership_lost'):
                client.exchange('follow_cancel',dict(call_id=old['call_id']))
            self.assertFalse(inbox.follow_goal(old,old_prediction))
            self.assertEqual(nav.handle, new)
            self.assertFalse(nav.cancel_requested)
            self.assertEqual(inbox.agent_owner['arm_revision'],revision)
            [(action, resumed)] = inbox.drain()
            self.assertEqual(action, 'follow_resume')
            self.assertEqual(resumed['observer']['handle'], observer['handle'])
            control.clock = dict(clock_s=17., clock_mono=time.monotonic(), clock_rate=1.)
            control.clock_domain, _, _, control.environment_epoch = observer['context']
            control._follow_passage_mapped.return_value = snapshot['control']['agent_mapped_pose']
            control._resume_follow_passage(resumed)
            self.assertIsNone(inbox.follow_observer_state(old))
            self.assertEqual(control.follow.handle, new)
            self.assertEqual(control.follow_passage.phase, 'resume_guard')
            self.assertTrue(inbox.follow_owner_valid(new))
            self.assertEqual([kind for kind, _ in safety], ['operator_cancel'])


class PassageFollowGeometryTests(unittest.TestCase):
    def setUp(self):
        catalog = stitched_catalog(Catalog(dict(places=[], frame_id='map')))
        self.site = passage_sites(catalog)[RIDGE_ID]
        self.body = VehicleGeometry([[-.35, -.30], [.65, -.30], [.65, .30], [-.35, .30]],
                                    np.eye(4), source='test_footprint', assumed=False)
        a, b = self.site.segment
        self.tangent = math.atan2(b[1] - a[1], b[0] - a[0])

    def test_waiting_goal_clamps_crossing_on_both_approach_sides(self):
        for sign, side in zip((-1., 1.), self.site.exit_sides):
            with self.subTest(side=side):
                current = [*self.site.map_point(0., 2.5 * sign), self.tangent - sign * math.pi / 2]
                safe = self.site.map_point(.4, 1.8 * sign)
                crossing = self.site.map_point(.4, -2. * sign)
                self.assertEqual(passage_follow_waiting_goal(self.site, current, safe, self.body,
                                                             entry_side=side), safe)
                waiting = passage_follow_waiting_goal(self.site, current, crossing, self.body, entry_side=side)
                area = passage_waiting_area(self.site, current)
                self.assertTrue(passage_waiting_pose(self.site, area, waiting, self.body,
                                                    minimum_clearance_m=.50 - 1e-9))
                self.assertIsNone(passage_follow_waiting_goal(
                    self.site, [*crossing, current[2]], waiting, self.body, entry_side=side))

    def test_resume_rejects_turning_back_and_accounts_for_body_heading(self):
        for sign, side in zip((-1., 1.), self.site.exit_sides):
            with self.subTest(side=side):
                current = [*self.site.map_point(0., 1.7 * sign), self.tangent + sign * math.pi / 2]
                self.assertTrue(passage_follow_near(self.site, current, self.body))
                for along, normal in ((0., 1.2), (0., -2.), (3.5, .12)):
                    goal = self.site.map_point(along, normal * sign)
                    self.assertFalse(passage_follow_resume_goal_allowed(self.site, current, goal, self.body,
                                                                       exit_side=side))
                for along, normal in ((0., 3.), (1.5, 1.7), (3.5, 1.2)):
                    goal = self.site.map_point(along, normal * sign)
                    self.assertTrue(passage_follow_resume_goal_allowed(self.site, current, goal, self.body,
                                                                      exit_side=side))
                near = self.site.map_point(0., .79 * sign)
                distant = self.site.map_point(0., 6. * sign)
                self.assertFalse(passage_follow_near(self.site, [*distant, current[2]], self.body))
                self.assertFalse(passage_follow_resume_goal_allowed(
                    self.site, [*near, current[2] + math.pi], distant, self.body, exit_side=side))
                self.assertTrue(passage_follow_resume_goal_allowed(
                    self.site, [*near, self.tangent], distant, self.body, exit_side=side))

    def test_planner_and_body_sweep_enforce_the_temporary_barrier_past_strip_ends(self):
        source = asset(np.zeros((155, 145), np.int8))
        source.snapshot.metadata['origin_xy'] = [0., 43.]
        source.passage_keepout_segments = (self.site.segment,)
        for sign, side in zip((-1., 1.), self.site.exit_sides):
            with self.subTest(side=side):
                start = [*self.site.map_point(2.9, 2. * sign), self.tangent - sign * math.pi / 2]
                goal = self.site.map_point(2.9, -2. * sign)
                req = request('static', start=start, goal=goal)
                self.assertEqual(Planner(load_config(), self.body).query(req, asset=source)['status'], 'path_found')
                keepout = passage_follow_keepout(self.site, side, source.snapshot.metadata)
                guarded = dict(req, map_keepout_segments=[keepout])
                result = Planner(load_config(), self.body).query(guarded, asset=source)
                self.assertEqual(result['status'], 'no_path', result['reason'])
                poses = [start, [*goal, start[2]]]
                self.assertTrue(sweep_hits_segments([np.asarray(keepout)], self.body, poses, .05))
                same_side = dict(guarded, goal=self.site.map_point(2.9, 1.2 * sign))
                result = Planner(load_config(), self.body).query(same_side, asset=source)
                self.assertEqual(result['status'], 'path_found', result['reason'])

    def test_guarded_continuous_request_keeps_the_checked_goal_when_it_is_occupied(self):
        cells = np.zeros((60, 60), np.int8)
        cells[20, 42] = 100
        source = asset(cells)
        req = request('static', goal=[4.25, 2.05], algorithm='hybrid_astar', completion_policy='continuous')
        normal = Planner(load_config(), self.body).query(req, asset=source)
        self.assertGreater(normal['follow_goal_adjustment']['candidate_count'], 0)
        guarded = Planner(load_config(), self.body).query(dict(req, allow_follow_goal_adjustment=False), asset=source)
        self.assertEqual((guarded['status'], guarded['reason']), ('no_path', 'goal_occupied'))
        self.assertNotIn('follow_goal_adjustment', guarded)
        # Entry edge at x=5. A substitute may shift sideways or back, never closer.
        adjusted=Planner(load_config(),self.body).query(dict(req,allow_follow_goal_adjustment=True,
            map_keepout_segments=[[[5.,0.],[5.,6.]]]),asset=source)
        self.assertEqual(adjusted['status'],'path_found',adjusted.get('reason'))
        self.assertLessEqual(adjusted['follow_goal_adjustment']['selected_goal'][0],req['goal'][0]+1e-8)


class LocalTaskTests(unittest.TestCase):
    def test_manual_follow_only_updates_preview_even_on_cancel(self):
        inbox=object.__new__(CommandInbox)
        inbox.session=SimpleNamespace(live=True,execute=False)
        inbox.lock=threading.Lock()
        inbox.manual_preview_owner=inbox.agent_owner=inbox.follow_observer=None
        inbox.pending=deque()
        inbox.follow_enabled=True
        from decision.vlm.t2.target import reference
        import base64
        obs=candidate_observation(10.)
        control=dict(request=None,stamp_s=10.,clock_domain=obs.record['clock_domain'],map_binding=obs.record['map_binding'])
        inbox.agent_state=SimpleNamespace(snapshot=lambda:dict(received_age_s=.1,control=control),
            follow_candidate=lambda *_:(obs.record,base64.b64encode(obs.image).decode()),
            clear_follow_observations=Mock(), reserve_follow_observations=Mock())
        inbox.safety=SimpleNamespace(command=lambda *_:self.fail('Manual preview called the safety command channel'))
        handle=dict(task_id='mission',goal_id='follow',call_id='turn',plan_revision=1,goal_revision=1)
        ref,_,_=reference(obs,0,'红衣',task_id='mission',revision=1,goal_id='follow')
        inbox.agent_follow('start',dict(handle=handle,intent=dict(target_description='红衣',reference=ref)),live=False,manual=True)
        goal=dict(request_id='turn',task_id='follow:turn',goal_revision=1,mode='mapped',frame_id='map',
                  target_reference='base_link',goal=[1,2],map_snapshot_id='map-a')
        self.assertFalse(inbox.follow_goal(handle,goal))
        inbox.follow_preview(handle,goal)
        self.assertEqual(inbox.manual_preview_snapshot()['request'],goal)
        with self.assertRaises(ValueError):
            inbox.agent_follow('cancel',dict(call_id='turn'),live=False)
        inbox.agent_follow('finish',dict(call_id='turn'),live=False,manual=True)
        self.assertIsNone(inbox.manual_preview_snapshot())
        self.assertIsNone(inbox.agent_owner)
        inbox.agent_state.reserve_follow_observations.assert_called_once_with(handle)
        inbox.agent_state.clear_follow_observations.assert_called_once_with(stopped_call_id='turn')
