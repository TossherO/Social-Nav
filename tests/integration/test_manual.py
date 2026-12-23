"""Manual navigation and preview of reference paths."""

import math
import struct
import tempfile
import threading
import time
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from decision.agent.workflows.manual_reference import reference_request, request_preview
from navigation.control.chassis_protocol import FeedbackFrames, decode_feedback, encode_command
from navigation.planning.manual_goal import ManualGoals
from runtime.command import CommandInbox

from tests.fixtures.navigation import request


class ManualGoalTests(unittest.TestCase):
    def test_ramp_stop_reserves_arrival_tolerance_for_points_and_poses(self):
        bridge = self.make_bridge(frame='map', map_snapshot_id='m', geometry=SimpleNamespace(radius=.50),
                                  ramp_polygons=([[0.,0.],[2.,0.],[2.,1.],[0.,1.]],))
        for x in (1., 2.55):
            goal = dict(frame='map', position=[x,.5,0.], stamp_s=1.)
            with self.assertRaisesRegex(ValueError, '坡道'):
                bridge.point(**goal)
            with self.assertRaisesRegex(ValueError, '坡道'):
                bridge.goal(**goal, quaternion=[0,0,0,1])
        self.assertFalse(self.sent)
        bridge.point(frame='map', position=[2.59,.5,0.], stamp_s=2.)
        self.assertEqual(len(self.sent), 1)

    def make_bridge(self,**kwargs):
        self.sent=[]
        def send(kind,value):
            self.sent.append((kind,value))
            return dict(accepted=True,executable=False,execution_feedback=False)
        return ManualGoals(send,task_id='manual-test',**kwargs)

    def pose(self,bridge,**changes):
        values=dict(frame=bridge.frame,position=[2.,3.,0.],quaternion=[0.,0.,math.sin(.3),math.cos(.3)],stamp_s=12.)
        values.update(changes)
        return bridge.goal(**values)

    def test_mapped_goal_retains_heading_source_time_and_map_binding(self):
        bridge=self.make_bridge(frame='map',map_snapshot_id='verified-map')
        result=self.pose(bridge);request=self.sent[-1][1]
        self.assertEqual(request['goal'][:2],[2.,3.]);self.assertAlmostEqual(request['goal'][2],.6)
        self.assertEqual(request['map_snapshot_id'],'verified-map')
        self.assertEqual(request['target_reference'],'base_link');self.assertEqual(request['goal_behavior'],'stop')
        self.assertEqual(request['source_intent_stamp_s'],12.)
        self.assertFalse(result['executable']);self.assertFalse(result['task_completed'])

    def test_cancel_covers_latest_attempt_after_a_negative_acknowledgement(self):
        bridge=self.make_bridge();self.pose(bridge)
        original=bridge.send
        bridge.send=lambda *args:dict(accepted=False,error='cancelled_goal_revision')
        self.pose(bridge);bridge.send=original;bridge.cancel()
        self.assertEqual(self.sent[-1][1]['goal_revision'],2)

    def test_lost_acknowledgement_can_still_cancel_the_attempted_revision(self):
        bridge=self.make_bridge();self.pose(bridge);original=bridge.send
        def lost(*args):raise TimeoutError('Runtime may already have received the goal')
        bridge.send=lost
        with self.assertRaises(TimeoutError):self.pose(bridge)
        bridge.send=original;bridge.cancel()
        self.assertEqual(self.sent[-1][1]['goal_revision'],2)

    def test_invalid_frames_and_orientations_never_reach_the_runtime(self):
        bridge=self.make_bridge()
        for change in (dict(frame='map'),dict(position=[float('nan'),0,0]),dict(stamp_s=-1),
                       dict(quaternion=[0,0,0,0]),dict(quaternion=[1,0,0,0]),dict(quaternion=[0,0,0,2])):
            with self.subTest(change=change),self.assertRaises(ValueError):self.pose(bridge,**change)
        self.assertEqual(self.sent,[])
        with self.assertRaises(ValueError):self.make_bridge(frame='map')

    def test_real_command_socket_accepts_goal_then_cancel_without_execution(self):
        from runtime.command import CommandInbox,send_request
        with tempfile.TemporaryDirectory() as directory:
            events=[];path=Path(directory)/'commands.sock'
            inbox=CommandInbox(path,SimpleNamespace(command=lambda *v:events.append(v)))
            try:
                bridge=ManualGoals(lambda kind,value:send_request(path,kind,value,timeout=1),task_id='socket-test')
                self.assertTrue(self.pose(bridge)['reply']['accepted'])
                self.assertTrue(bridge.cancel()['reply']['accepted'])
                self.assertEqual([k for k,_ in inbox.drain()],['goal','cancel'])
                self.assertEqual([k for k,_ in events],['goal','cancel'])
            finally:inbox.close()


class LegacyProtocolTests(unittest.TestCase):
    def feedback(self):
        return b'\xbf\x01'+struct.pack('>2h2i2HBHB2h2hBB',-200,150,1200,-3400,6280,80,0,1,3,120,-30,9,-8,0,77)

    def test_overflow_nonfinite_and_invalid_bytes_fail_without_clipping(self):
        for velocity in (float('nan'),float('inf'),32.768,-32.769,True):
            with self.subTest(velocity=velocity),self.assertRaises(ValueError):encode_command(velocity,0,mode=1)
        with self.assertRaises(ValueError):encode_command(0,0,mode=256)
        with self.assertRaises(ValueError):encode_command(0,0,mode=1,led=-1)

    def test_feedback_remains_unverified_and_has_no_fabricated_measurement_time(self):
        row=decode_feedback(self.feedback())
        self.assertEqual(row['velocity_mps_rps'],[-.2,.15])
        self.assertEqual(row['encoder_pose_m_m_rad'],[1.2,-3.4,6.28])
        self.assertEqual(row['mode_raw'],3);self.assertEqual(row['joystick_axes_raw'],[9,-8])
        self.assertIsNone(row['device_measurement_stamp_s'])
        self.assertFalse(row['checksum_verified']);self.assertFalse(row['execution_feedback'])
        self.assertEqual(row['status'],'unverified_protocol')
        corrupt=bytearray(self.feedback());corrupt[-1]^=255
        self.assertFalse(decode_feedback(corrupt)['checksum_verified'])

    def test_fragmented_stream_noise_and_partial_tail(self):
        parser=FeedbackFrames();frame=self.feedback()
        self.assertEqual(parser.feed(b'noise\xbf'),[])
        self.assertEqual(parser.feed(frame[1:8]),[])
        self.assertEqual(len(parser.feed(frame[8:]+frame+b'\xbf')),2)
        self.assertEqual(bytes(parser.pending),b'\xbf');self.assertEqual(parser.discarded,5)
        self.assertEqual(parser.feed(b'x'*10000),[]);self.assertLessEqual(len(parser.pending),1)


def goal(owner='call',index=0):
    return dict(request_id=owner+':'+str(index),task_id='preview-task',goal_revision=index,
        mode='mapped',frame_id='map',target_reference='base_link',goal=[1.,2.],
        map_snapshot_id='map-id',goal_behavior='pass_through')


class ManualReferenceTests(unittest.TestCase):
    def inbox(self,*,execute=False,live=True):
        inbox=object.__new__(CommandInbox)
        inbox.session=SimpleNamespace(live=live,execute=execute)
        inbox.lock=threading.Lock();inbox.manual_preview_owner=None
        inbox.agent_owner=None
        inbox.safety=SimpleNamespace(command=lambda *_:self.fail('preview entered safety command'))
        return inbox

    def test_only_observation_session_accepts_preview_and_lease_expires(self):
        inbox=self.inbox()
        with patch('runtime.command.time.monotonic',return_value=10.):
            self.assertTrue(inbox.manual_preview(dict(owner='call',request=goal()))['accepted'])
            self.assertEqual(inbox.manual_preview_snapshot()['request']['goal'],[1.,2.])
            with self.assertRaisesRegex(ValueError,'another session'):
                inbox.manual_preview(dict(owner='other',request=goal('other')))
            with self.assertRaisesRegex(ValueError,'bound mapped'):
                inbox.manual_preview(dict(owner='call',request=goal('different')))
        with patch('runtime.command.time.monotonic',return_value=13.1):
            self.assertIsNone(inbox.manual_preview_snapshot())
        for session in (self.inbox(execute=True),self.inbox(live=False)):
            with self.assertRaisesRegex(ValueError,'without hardware output'):
                session.manual_preview(dict(owner='call',request=goal()))

    def test_table_exclusion_survives_manual_start_retarget_and_preview_lease(self):
        from decision.agent.adapters.manual import ManualNavigation

        catalog = SimpleNamespace(value=dict(frame_id='map',map_snapshot_id='map-id'))
        nav = object.__new__(ManualNavigation)
        nav.handle = None
        handle = dict(call_id='call',task_id='task',goal_revision=1)
        circle = dict(center_xy_m=[2.,1.],radius_m=.35)
        place = dict(place_id='seat',pose=[1.,1.,0.],requirement={'stage_type':'seating'},
                     use_local_approach=True,map_keepout_circle=circle)
        nav.start(place,handle)
        next_handle = dict(handle,goal_revision=2)
        nav.retarget(dict(place,pose=[1.,.9,.1]),handle,next_handle)
        preview = reference_request(next_handle,nav.request['pose'],None,None,catalog,
            require_yaw=nav.request['require_yaw'],use_local_approach=nav.request['use_local_approach'],
            map_keepout_circle=nav.request['map_keepout_circle'])
        inbox = self.inbox()
        self.assertTrue(inbox.manual_preview(dict(owner='call',request=preview))['accepted'])
        self.assertEqual(inbox.manual_preview_snapshot()['request']['map_keepout_circle'],circle)

    def test_preview_ipc_does_not_submit_control(self):
        with tempfile.TemporaryDirectory() as root:
            commands=[]
            session=SimpleNamespace(live=True,execute=False,note_command=lambda *_:None)
            inbox=CommandInbox(Path(root)/'commands.sock',SimpleNamespace(command=lambda *v:commands.append(v)),session=session)
            try:
                result=request_preview(inbox.path,'call',goal())
                self.assertTrue(result['accepted']);self.assertEqual(commands,[]);self.assertEqual(inbox.drain(),[])
                self.assertEqual(inbox.manual_preview_snapshot()['owner'],'call')
                request_preview(inbox.path,'call',None)
                self.assertIsNone(inbox.manual_preview_snapshot());self.assertEqual(commands,[])
            finally:inbox.close()

    def test_control_tick_plans_preview_but_keeps_controller_idle(self):
        from runtime.control import ControlLoop
        loop=object.__new__(ControlLoop);loop.done=threading.Event();loop.error=None
        loop.scene_ready=threading.Event()
        loop.pose_socket=SimpleNamespace(recv=MagicMock(side_effect=BlockingIOError))
        loop.clock=dict(clock_s=10.,clock_mono=time.monotonic(),clock_rate=1.)
        loop.rows=[dict(stamp_s=10.,session_id='s',generation=0,frame_id='odom')]
        scene=SimpleNamespace(record=dict(prior=dict(valid=True,map_id='map'),as_of=10.))
        loop.scene=None;loop.pending=(scene,object());loop.lock=threading.Lock();loop.offered_mono=None
        loop.environment_epoch=0;loop.environment_fault=None
        loop.session=SimpleNamespace(epoch=0,pause_requested=False,paused=False,source_ended=False,bag_shadow=None,lock=threading.RLock(),
            command_generation=0,record_goal_enabled=False,publish_observation=lambda *a,**k:None)
        loop.session_epoch=0;loop.follow=None;loop.route_replay=None;loop.request=None;loop.manual_preview_key=None
        loop.direct_goal_evidence=None
        loop.scene_settings={'max_association_age_s':.5}
        loop.settings=dict(control_period_s=.1);loop.metrics=SimpleNamespace(trace_path=None,add=lambda *a:None,span=lambda *_:nullcontext())
        loop.reference=SimpleNamespace(observe=MagicMock(),invalidate=MagicMock(),update=MagicMock(),tick=MagicMock(return_value=dict(
            status='reference_ready',reason=None,waiting={},start_evidence=None)),current=dict(as_of=9.9),
            reference=object(),display_map=None,reason=None,blocked=False,note_control=MagicMock(),drain_events=lambda:[])
        packet=dict(request=None,stamp_s=10.,clock_domain='runtime_live',feedback={},sequence_id=1,reason='no_active_goal')
        controller=SimpleNamespace(result=None,clear=MagicMock())
        loop.controller=SimpleNamespace(controller=controller,clear=controller.clear,geometry=object(),
                                      motion={'state_max_age_s':.1},step=MagicMock(return_value=packet))
        preview=dict(owner='call',request=goal(),expires_mono=time.monotonic()+3.)
        state=SimpleNamespace(goal_evidence=object(),publish_control=MagicMock())
        loop.commands=SimpleNamespace(drain=lambda:[],manual_preview_snapshot=lambda:preview,agent_state=state)
        loop.safety=SimpleNamespace(packet=MagicMock());loop.record=lambda *a:None
        loop.batch=SimpleNamespace(bind=lambda *_:None);loop.planning_recorder=None;loop.cancelled_request=None
        def publish(*args,**kwargs):loop.done.set()
        loop.display=SimpleNamespace(navigation=MagicMock(side_effect=publish));loop.asset=None;loop.count=0
        loop.clock_domain='runtime_live';loop.device=None
        fake_torch=SimpleNamespace(cuda=SimpleNamespace(set_device=lambda *_:None,Stream=lambda **_:object(),stream=lambda *_:nullcontext()))
        idle=dict(status='valid',velocity=[0.,0.])
        with patch.dict('sys.modules',{'torch':fake_torch}),patch('navigation.control.shadow.observed_feedback',return_value=idle):
            loop._work()
        self.assertIsNone(loop.error)
        self.assertEqual(loop.reference.update.call_args.args[0],preview['request'])
        self.assertIsNone(loop.controller.step.call_args.args[0])
        self.assertIsNone(loop.controller.step.call_args.args[3])
        self.assertIsNone(loop.safety.packet.call_args.args[0]['request'])
        self.assertEqual(state.publish_control.call_args.kwargs['idle_feedback'],idle)
        self.assertEqual(state.publish_control.call_args.kwargs['manual_preview']['status'],'reference_ready')
        self.assertEqual(loop.display.navigation.call_args.args[2],preview['request'])
