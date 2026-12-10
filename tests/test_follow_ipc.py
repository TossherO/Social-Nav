"""Exercise real local IPC ownership without a robot or model service."""
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
import base64

import numpy as np

from decision.agent.adapters.runtime import LiveRuntimeClient
from navigation.planning.footprint import VehicleGeometry
from navigation.planning.inputs import load_config
from perception.environment.context import fingerprint
from runtime.command import CommandInbox
from runtime.control import ControlLoop
from runtime.follow import FollowRunner
from runtime.transport import exchange_request
from tests.test_follow_continuity import reference,scene
from tests.test_local_follow_runtime import frame as local_reid_frame
from tests.test_follow_recovery import candidate_observation
from decision.vlm.t2.target import reference as visual_reference


def install_reference(inbox,handle,description='red jacket',*,obs=None):
    if obs is None:obs=candidate_observation(10.,mapped=True)
    ref,_,_=visual_reference(obs,0,description,task_id=handle['task_id'],revision=handle['plan_revision'],goal_id=handle['goal_id'])
    state=inbox.agent_state
    current=state.snapshot()['control']
    state.publish_control(dict(request=current['request'],stamp_s=10.,clock_domain='synthetic',feedback={}),
                          map_binding=obs.record['map_binding'])
    frame=SimpleNamespace(source=obs.record,encoded=None,
        materialize=lambda:(obs.record,base64.b64encode(obs.image).decode('ascii')))
    state.offer_follow_frame(frame,None)
    assert state.snapshot(with_image=True,with_follow_candidates=True)['observation']==obs.record
    return ref,obs.record['map_binding']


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

    def test_navigation_follow_navigation_requires_confirmed_holds(self):
        events=[];chassis=dict(state='armed',status_fresh=True,arm_revision=1)
        session=SimpleNamespace(live=True,execute=True,status=lambda:dict(chassis=chassis),note_command=lambda *_:None)
        with tempfile.TemporaryDirectory() as folder:
            inbox=CommandInbox(Path(folder)/'commands.sock',SimpleNamespace(command=lambda *v:events.append(v)),
                               session=session,agent_execution=True,follow_enabled=True)
            try:
                client=LiveRuntimeClient(inbox.path)
                packet=dict(request=None,stamp_s=10.,clock_domain='synthetic',feedback={})
                inbox.agent_state.publish_control(packet,map_binding=dict(valid=True))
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
            finally:inbox.close()

    def test_lost_retains_zero_hold_and_cancel_releases_owner(self):
        events=[]
        chassis=dict(state='armed',status_fresh=True,arm_revision=1)
        session=SimpleNamespace(live=True,execute=True,status=lambda:dict(chassis=chassis),note_command=lambda *_:None)
        with tempfile.TemporaryDirectory() as folder:
            inbox=CommandInbox(Path(folder)/'commands.sock',SimpleNamespace(command=lambda *v:events.append(v)),
                               session=session,agent_execution=True,follow_enabled=True)
            try:
                inbox.agent_state.publish_control(dict(request=None,stamp_s=10.,clock_domain='synthetic',feedback={}),
                                                  map_binding=dict(valid=True))
                client=LiveRuntimeClient(inbox.path)
                handle=dict(task_id='f',goal_id='g',plan_revision=1,goal_revision=1,call_id='call')
                ref,binding=install_reference(inbox,handle)
                inbox.agent_state.publish_control(dict(request=None,stamp_s=10.,clock_domain='synthetic',feedback={}),map_binding=binding)
                self.assertTrue(client.exchange('follow_start',dict(handle=handle,intent=dict(target_description='red jacket',reference=ref)))['accepted'])
                inbox.drain()
                self.assertTrue(client.exchange('follow_lost',dict(call_id='call',reason='follow_visual_lost'))['accepted'])
                self.assertEqual(events[-1][0],'goal_hold')
                self.assertIsNotNone(inbox.agent_owner)
                self.assertEqual(inbox.drain()[0][0],'follow_stop')
                self.assertTrue(client.exchange('follow_cancel',dict(call_id='call'))['accepted'])
                self.assertEqual(events[-1][0],'cancel')
            finally:inbox.close()

    def test_start_renew_and_finish_use_real_socket(self):
        events=[]
        chassis=dict(state='armed',status_fresh=True,arm_revision=1)
        session=SimpleNamespace(live=True,execute=True,status=lambda:dict(chassis=chassis),note_command=lambda *_:None)
        with tempfile.TemporaryDirectory() as folder:
            inbox=CommandInbox(Path(folder)/'commands.sock',SimpleNamespace(command=lambda *v:events.append(v)),
                               session=session,agent_execution=True,follow_enabled=True)
            try:
                packet=dict(request=None,stamp_s=10.,clock_domain='synthetic',feedback={})
                inbox.agent_state.publish_control(packet,map_binding=dict(valid=True))
                client=LiveRuntimeClient(inbox.path)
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
                self.assertTrue(client.exchange('follow_finish',dict(call_id='call'))['accepted'])
                self.assertEqual(events[-1][0],'goal_hold')
                self.assertFalse(inbox.follow_goal(handle,dict(request,goal_revision=2)))
                self.assertEqual(inbox.drain()[0][0],'follow_stop')
            finally:inbox.close()


if __name__=='__main__':unittest.main()
