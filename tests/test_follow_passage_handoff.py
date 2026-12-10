"""Follow handoff through the live adapter and actual runtime command socket."""

import math
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from decision.agent.adapters.runtime import LiveRuntimeClient
from decision.agent.adapters.shadow import RuntimeLiveNavigation
from decision.agent.passage_site import RIDGE_ID, passage_sites
from decision.agent.tools.navigation import IntentRejected
from decision.agent.tools.places import Catalog
from navigation.control.shadow import observed_feedback
from navigation.planning.footprint import VehicleGeometry
from navigation.planning.inputs import load_config
from navigation.planning.motion import load_motion_config
from runtime.command import CommandInbox
from runtime.control import ControlLoop, agent_mapped_pose
from runtime.follow import FollowRunner
from runtime.follow_passage import FollowPassage
from runtime.transport import exchange_request
from tests.test_agent_goals import stitched_catalog
from tests.test_follow_ipc import install_reference


class FollowPassageHandoffTests(unittest.TestCase):
    def test_stopped_follow_takeover_observer_and_rearm_reach_the_live_adapter(self):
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
            state.publish_follow(dict(status='running', handle=old, passage=dict(passage, phase='ready', stamp_s=10.1)))
            publish(10.1, home, cancelled=cancelled)

            ready = nav.tick()
            self.assertTrue(ready['stopped'])
            self.assertFalse(ready['goal_idle'])
            self.assertEqual(ready['follow_status']['passage']['phase'], 'ready')
            nav.take_over_follow_passage(old)
            self.assertTrue(nav.cancel_requested)
            self.assertEqual([kind for kind, _ in safety], ['operator_cancel'])
            control._update_follow(10.1)
            self.assertEqual(control.follow_passage.phase, 'ready')
            control._follow_passage_mapped.assert_not_called()
            [(action, observer)] = inbox.drain()
            self.assertEqual(action, 'follow_takeover')
            # A control tick already past the ownership check can finish in stopping.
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
            state.publish_follow(dict(status='observing_passage', handle=old,
                                      passage=dict(passage, phase='observing', stamp_s=17., exit_stop_stamp_s=16.2)))
            armed = nav.tick()
            self.assertTrue(armed['idle_stop_observation'])
            self.assertEqual(armed['chassis_arm_revision'], stopped['chassis_arm_revision']+1)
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
            self.assertEqual(inbox.agent_owner['arm_revision'], 6)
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
