"""Applying follow decisions to current tracks and the control loop."""

import copy
import json
import threading
import time
import unittest
from collections import deque
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from decision.agent.adapters.runtime import FollowAgentFrame, follow_observation
from decision.agent.core.session import AgentSession
from decision.vlm.t2.online import observation_options, prepare
from navigation.planning.inputs import load_config
from perception.environment.context import fingerprint
from runtime.command import AgentState
from runtime.control import ControlLoop
from runtime.decision import DecisionBuffer
from runtime.follow import FollowRunner
from runtime.follow_decision import FollowDecisionWorker

from tests.fixtures.decision import follow_client, observation, two_person_window
from tests.fixtures.follow import candidate_observation, frame, reference, scene
from tests.fixtures.navigation import square_vehicle_geometry
from tests.fixtures.tracking import track, tracked_scene


def request(window, images, handle):
    search=dict(clock_domain=window['clock_domain'],source_stamp_s=window['stamp_s'],
                candidates=[dict(id=0,kind='wait',pose=None)])
    search['binding']=fingerprint(search)
    return prepare(window,images,'red jacket',search,task=handle)


def response(prepared,letter):
    kind=prepared['choices'][letter]['kind']
    value=dict(target=letter if kind=='person' else None,observation=letter if kind=='observation' else None)
    return dict(status='complete',request_binding=prepared['binding'],raw_content=json.dumps(value),selection=letter,
                choice=copy.deepcopy(prepared['choices'][letter]))


class FollowT2ApplicationTests(unittest.TestCase):
    def setUp(self):
        geometry=square_vehicle_geometry()
        self.runner=FollowRunner(load_config(),geometry)
        self.handle=dict(task_id='mission',goal_id='g',plan_revision=1,goal_revision=1,call_id='call')
        self.scene,self.window,self.images=two_person_window(include_predicted=True,second_y=3.5)
        self.runner.observe(self.scene)
        self.prepared=request(self.window,self.images,self.handle)

    def test_selection_starts_with_original_observation_and_rejects_late_result(self):
        outcome=self.runner.apply_t2(self.handle,self.prepared,response(self.prepared,'P0'),self.window,self.scene,now=11.1)
        self.assertEqual(outcome['operation'],'plan')
        self.assertEqual(outcome['target_identity'],['tracker_session',7,'a'])
        self.assertEqual(self.runner.policy.last_visual,11.08)
        self.runner.clear();self.runner.observe(self.scene)
        with self.assertRaisesRegex(ValueError,'expired'):
            self.runner.apply_t2(self.handle,self.prepared,response(self.prepared,'P0'),self.window,self.scene,now=15.2)
        self.assertIsNone(self.runner.policy)

    def test_visual_conflict_keeps_continuous_3d_observation(self):
        self.runner.apply_t2(self.handle,self.prepared,response(self.prepared,'P0'),self.window,self.scene,now=11.1)
        covered,source,images=two_person_window(10.1,include_predicted=True,second_y=3.5);self.runner.observe(covered)
        latest,_,_=two_person_window(10.2,include_predicted=True,second_y=3.5);self.runner.observe(latest)
        pending=request(source,images,self.handle)
        wait=next(k for k,v in pending['choices'].items() if v['kind']=='observation')
        result=self.runner.apply_t2(self.handle,pending,response(pending,wait),source,latest,now=11.3)
        self.assertEqual(result['phase'],'tracking_3d')
        self.assertEqual(self.runner.policy.last_visual,11.08)
        self.assertEqual(self.runner.update_reid(latest,now=11.3)['phase'],'tracking_3d')

    def test_replacement_requires_original_loss_and_two_matching_visual_results(self):
        self.runner.apply_t2(self.handle,self.prepared,response(self.prepared,'P0'),self.window,self.scene,now=11.1)
        current,source,images=two_person_window(10.1,include_predicted=True,second_y=3.5);self.runner.observe(current)
        pending=request(source,images,self.handle)
        person=next(k for k,v in pending['choices'].items() if v.get('identity')==['tracker_session',7,'b'])
        outcome=self.runner.apply_t2(self.handle,pending,response(pending,person),source,current,now=11.2)
        self.assertEqual(outcome['target_identity'],['tracker_session',7,'a'])
        for start, now, expected in ((10.2,11.3,'a'),(10.3,11.4,'b')):
            current,source,images=two_person_window(start,include_predicted=True,missing_last=True,second_y=3.5)
            self.runner.observe(current)
            pending=request(source,images,self.handle)
            person=next(k for k,v in pending['choices'].items() if v.get('identity')==['tracker_session',7,'b'])
            outcome=self.runner.apply_t2(self.handle,pending,response(pending,person),source,current,now=now)
            self.assertEqual(outcome['target_identity'],['tracker_session',7,expected])

    def test_pedestrian_occlusion_waits_for_visual_confirmation(self):
        self.runner.apply_t2(self.handle,self.prepared,response(self.prepared,'P0'),self.window,self.scene,now=11.1)
        old,source,images=two_person_window(10.1,include_predicted=True,missing_last=True,second_y=3.5);self.runner.observe(old)
        latest,_,_=two_person_window(10.2,include_predicted=True,second_y=3.5);self.runner.observe(latest)
        pending=request(source,images,self.handle)
        wait=next(k for k,v in pending['choices'].items() if v['kind']=='observation')
        result=self.runner.apply_t2(self.handle,pending,response(pending,wait),source,latest,now=11.3)
        self.assertEqual(result['operation'],'wait')
        self.assertEqual(self.runner.policy.last_visual,11.08)
        self.assertEqual(self.runner.policy.target,('tracker_session',7,'a'))

    def test_task_change_and_mutated_choice_do_not_replace_active_target(self):
        self.runner.apply_t2(self.handle,self.prepared,response(self.prepared,'P0'),self.window,self.scene,now=11.1)
        wrong=dict(self.handle,call_id='other')
        with self.assertRaises(ValueError):
            self.runner.apply_t2(wrong,self.prepared,response(self.prepared,'P1'),self.window,self.scene,now=11.1)
        changed=response(self.prepared,'P1');changed['choice']['identity']=['fake']
        with self.assertRaises(ValueError):
            self.runner.apply_t2(self.handle,self.prepared,changed,self.window,self.scene,now=11.1)
        self.assertEqual(self.runner.policy.target,('tracker_session',7,'a'))


class ControlT2Tests(unittest.TestCase):
    def setUp(self):
        self.events=[];self.follow_states=[];self.goals=[];self.pauses=[]
        self.geometry=square_vehicle_geometry()
        self.handle=dict(task_id='mission',plan_revision=1,goal_id='g',goal_revision=1,call_id='call')
        self.choice='P0'
        def infer(request):
            return request.infer(client_factory=follow_client(self.choice))
        self.worker=FollowDecisionWorker(observation_options,inference=infer,buffer=DecisionBuffer(max_frames=16,slot_bytes=32768))
        from decision.vlm.t2.target import reference
        obs=candidate_observation(10.)
        ref,_,crop=reference(obs,0,'red jacket',task_id='mission',revision=1,goal_id='g')
        self.worker.begin(self.handle,'red jacket',reference=ref,crop=crop)
        control=object.__new__(ControlLoop);self.control=control
        from runtime.metrics import Metrics
        control.metrics=Metrics()
        control.lock=threading.Lock();control.follow=FollowRunner(load_config(),self.geometry)
        control.follow.handle=copy.deepcopy(self.handle)
        control.follow_pending=dict(handle=self.handle,intent=dict(target_description='red jacket'))
        control.follow_visual_pending=[];control.follow_visual_review=None
        control.follow_decision=self.worker;control.follow_search_anchor=control.follow_search_choice=None
        control.request=None;control.cancelled_request=None;control.asset=None;control.clock_domain='synthetic'
        control.record=lambda name,event:self.events.append((name,event))
        control.reference=SimpleNamespace(planning=load_config(),invalidate=lambda *_:None,cancel=lambda *_:None)
        control.controller=SimpleNamespace(controller=SimpleNamespace(geometry=self.geometry,clear=lambda:None))
        def follow_goal(handle,request):
            self.goals.append(copy.deepcopy(request));return True
        def pause(handle):
            self.pauses.append(copy.deepcopy(handle))
            return dict(task_id='follow:call',goal_revision=self.goals[-1]['goal_revision'] if self.goals else 0)
        control.commands=SimpleNamespace(follow_goal=follow_goal,pause_follow=pause,follow_owner_valid=lambda _:True,
            follow_motion_paused=lambda _:False,
            follow_failed=lambda *_args,**_kw:dict(target=dict(task_id='follow:call',goal_revision=0),retained=False),
            agent_state=SimpleNamespace(publish_follow=lambda value:self.follow_states.append(copy.deepcopy(value))))

    def tearDown(self):
        self.worker.close()

    def feed(self,start,end):
        for i in range(start,end):
            stamp=round(10+i/10,1)
            row,arrays,association,scene=observation(stamp)
            self.control.follow.observe(scene);self.control.scene=scene
            self.worker.submit(row,arrays,scene=scene,image_metadata=None,association=association,
                               context=self.control.follow_context())
            if i>=10:self.control._update_follow(stamp)
            time.sleep(.001)

    def drain(self, stamp):
        deadline=time.monotonic()+6
        while self.worker.snapshot()['inflight'] and time.monotonic()<deadline:time.sleep(.01)
        self.control._update_follow(stamp)

    def test_visual_wait_does_not_interrupt_continuous_tracking(self):
        self.feed(0,12);self.drain(11.1)
        self.assertEqual(self.follow_states[-1]['status'],'running')
        self.assertEqual(self.follow_states[-1]['target_identity'],['tracker_session',7,'a'])
        self.assertEqual(self.control.request['request_id'],'call')
        self.assertFalse(self.goals)

        self.assertTrue(self.worker.snapshot()['reference_fixed'])
        first_revision=self.control.request['goal_revision']
        self.choice='A'
        self.feed(12,34);self.drain(13.3)
        self.assertEqual(self.follow_states[-1]['status'],'running')
        self.assertFalse(self.pauses)
        self.assertEqual(self.control.request['goal_revision'],first_revision)
        self.assertEqual(self.control.request['request_id'],'call')

    def test_vlm_completion_evidence_matches_only_the_accepted_associated_frame(self):
        state=AgentState()
        state.reserve_follow_observations(self.handle)
        state.publish_follow(dict(status='starting',handle=self.handle))
        self.control.commands.agent_state=state
        def publish(_handle,scene,pixels,association,camera_info,**options):
            state.offer_follow_frame(FollowAgentFrame(scene,pixels,association,self.geometry,camera_info,**options),_handle)
        self.worker.publish_agent_frame=publish
        def submit(stamp):
            people,arrays,association,scene=frame(stamp)
            self.control.follow.observe(scene)
            self.control.scene=scene
            state.publish_control(dict(stamp_s=stamp,clock_domain='synthetic'))
            return self.worker.submit(people,arrays,scene=scene,image_metadata=None,association=association)
        for i in range(11):
            submit(round(10+i/10,1))
        self.drain(11.)
        snapshot=state.snapshot(with_image=True)
        status=snapshot['follow']
        self.assertEqual(status['status'],'running')
        matched=SimpleNamespace(record=snapshot['observation'])
        earlier=SimpleNamespace(observation=matched)
        self.assertIsNotNone(AgentSession._observed_follow_target(earlier,status))
        changed=copy.deepcopy(status)
        changed['vlm_confirmation']['rgb_pixel_sha256']='different_pixels'
        self.assertIsNone(AgentSession._observed_follow_target(SimpleNamespace(observation=matched),changed))
        _,arrays,association,scene=frame(11.1)
        newer=follow_observation(scene,arrays['rgb'],association,self.geometry,None)
        self.assertIsNone(AgentSession._observed_follow_target(SimpleNamespace(observation=newer),status))

        entered,release=threading.Event(),threading.Event()
        infer=self.worker.inference
        def blocked(request):
            entered.set()
            release.wait(3.)
            return infer(request)
        self.worker.inference=blocked
        self.assertTrue(submit(11.1))
        try:
            self.assertTrue(entered.wait(3.))
            during=state.snapshot(with_image=True)
            self.assertEqual(during['observation']['scene_binding'],status['vlm_confirmation']['scene_binding'])
        finally:
            release.set()
        self.drain(11.1)
        after=state.snapshot(with_image=True)
        self.assertEqual(after['observation']['scene_binding'],newer.record['scene_binding'])
        matched=SimpleNamespace(record=after['observation'])
        latest_status=after['follow']
        self.assertIsNotNone(AgentSession._observed_follow_target(SimpleNamespace(observation=matched),latest_status))
        self.assertIsNotNone(AgentSession._observed_follow_target(earlier,latest_status))

        spoofed=SimpleNamespace(observation=SimpleNamespace(record=copy.deepcopy(after['observation'])))
        spoofed.observation.record['rgb']['source']['vlm']=status['vlm_confirmation']
        self.assertIsNone(AgentSession._observed_follow_target(spoofed,latest_status))
        switched=dict(latest_status,target_identity=['tracker_session',7,'b'])
        self.assertIsNone(AgentSession._observed_follow_target(earlier,switched))
        self.assertIsNone(AgentSession._observed_follow_target(earlier,dict(latest_status,target_generation=8)))
        restarted=dict(latest_status,handle=dict(self.handle,call_id='different_call'))
        self.assertIsNone(AgentSession._observed_follow_target(earlier,restarted))

        state.publish_follow(dict(status='stopped',handle=self.handle))
        self.assertIsNone(state.snapshot()['follow_frame'])

    def test_vlm_failure_preserves_response_and_only_submits_fresh_images(self):
        self.feed(0,11)
        self.drain(11.)
        accepted=self.follow_states[-1]['vlm_confirmation']
        successful_inference=self.worker.inference
        calls=[]
        def malformed(request):
            calls.append(request.binding)
            return dict(status='complete',raw_content='broken response',request_binding='not-this-request')
        self.worker.inference=malformed
        self.feed(11,12)
        self.drain(11.1)
        failure=self.events[-1][1]
        self.assertEqual(failure['status'],'unavailable')
        self.assertEqual(failure['reported_status'],'complete')
        self.assertEqual(failure['result_request_binding'],'not-this-request')
        self.assertEqual(failure['raw_content'],'broken response')
        self.assertEqual(failure['reason'],'t2_inference_result_binding_invalid')
        self.assertEqual(self.follow_states[-1]['vlm_confirmation'],accepted)

        people,arrays,association,scene=observation(11.2)
        association['image_input']['rgb_stamp_ns']=11_080_000_000
        self.control.follow.observe(scene)
        self.control.scene=scene
        self.assertTrue(self.worker.submit(people,arrays,scene=scene,association=association,image_metadata=None))
        self.drain(11.2)
        self.assertEqual(len(calls),1)
        self.assertIsNone(self.worker.snapshot()['error'])

        def timeout(_request):
            raise TimeoutError()
        self.worker.inference=timeout
        self.feed(13,14)
        self.drain(11.3)
        self.assertEqual(self.worker.snapshot()['last_vlm_error'],'t2_inference_TimeoutError')
        self.assertEqual(self.follow_states[-1]['vlm_confirmation'],accepted)

        self.worker.inference=successful_inference
        self.feed(14,15)
        self.drain(11.4)
        self.assertIsNone(self.worker.snapshot()['last_vlm_error'])
        self.assertGreater(self.follow_states[-1]['vlm_confirmation']['rgb_stamp_ns'],accepted['rgb_stamp_ns'])

    def test_waiting_owner_loss_stops_worker(self):
        self.control.commands.follow_owner_valid=lambda _:False
        self.control._update_follow(10.)
        self.assertEqual(self.follow_states[-1]['status'],'failed')
        self.assertEqual(self.follow_states[-1]['reason'],'follow_owner_arming_or_agent_heartbeat_lost')
        self.assertFalse(self.worker.snapshot()['active'])


class FollowRunnerTests(unittest.TestCase):
    def setUp(self):
        geometry=square_vehicle_geometry()
        self.runner=FollowRunner(load_config(),geometry)
        self.handle=dict(task_id='f',plan_revision=1,goal_id='g',call_id='call')
        self.initial=scene(10.);self.ref=reference(self.initial)
        self.ref.update(task_revision=1,goal_id='g')
        self.ref['reference_id']=fingerprint({k:v for k,v in self.ref.items() if k!='reference_id'})
        self.runner.observe(self.initial)

    def test_updates_keep_handle_but_advance_internal_goal_revision(self):
        first=self.runner.start(self.handle,self.ref,self.initial,now=10.)
        self.assertEqual(first['request']['task_id'],'follow:call')
        self.assertEqual(first['request']['request_id'],'call')
        later=scene(10.1,x=4.4);self.runner.observe(later)
        second=self.runner.update(later,now=10.1)
        self.assertGreater(second['request']['goal_revision'],first['request']['goal_revision'])
        self.assertEqual(second['request']['request_id'],'call')
        self.assertEqual(self.runner.update(None,now=10.2)['operation'],'stop')
        self.runner.clear();self.assertIsNone(self.runner.update(later,now=10.2))

    def test_wrong_task_or_revision_never_starts(self):
        for handle in (dict(self.handle,plan_revision=2),dict(self.handle,goal_id='other')):
            with self.assertRaisesRegex(ValueError,'mismatch'):
                self.runner.start(handle,self.ref,self.initial,now=10.)
        self.assertIsNone(self.runner.policy)

    def test_visual_occlusion_has_a_fixed_deadline_and_visible_can_clear_it(self):
        self.runner.start(self.handle,self.ref,self.initial,now=10.)
        def review(value,state):
            return dict(state=state,identity=['tracker_session',7,'a'],
                        scene_binding=value.record['input_fingerprint'],rgb_stamp_s=value.record['as_of']-.02)
        first=scene(10.1);self.runner.observe(first)
        self.runner.visual(review(first,'occluded'),first,now=10.1)
        self.runner.update(first,now=10.1)
        for i in range(2,62):
            current=scene(10.+i*.1);self.runner.observe(current)
            if i==20:self.runner.visual(review(current,'occluded'),current,now=12.)
            result=self.runner.update(current,now=10.+i*.1)
        self.assertEqual(result['reason'],'follow_visual_occlusion_expired')
        self.runner.clear();self.runner.history.rows.clear();self.runner.observe(self.initial)
        self.runner.start(self.handle,self.ref,self.initial,now=10.)
        first=scene(10.1);self.runner.observe(first)
        self.runner.visual(review(first,'occluded'),first,now=10.1)
        current=scene(10.2);self.runner.observe(current)
        self.runner.visual(review(current,'visible'),current,now=10.2)
        self.assertIsNone(self.runner.occluded_since)
        self.assertEqual(self.runner.policy.last_visual,10.18)
        with self.assertRaisesRegex(ValueError,'out_of_order'):
            self.runner.visual(review(first,'occluded'),current,now=10.2)

    def test_visual_review_cannot_change_identity_or_use_future_input(self):
        self.runner.start(self.handle,self.ref,self.initial,now=10.)
        value=dict(state='visible',identity=['tracker_session',7,'other'],
                   scene_binding=self.initial.record['input_fingerprint'],rgb_stamp_s=9.98)
        with self.assertRaisesRegex(ValueError,'identity_mismatch'):
            self.runner.visual(value,self.initial,now=10.)
        value.update(identity=['tracker_session',7,'a'],rgb_stamp_s=10.01)
        with self.assertRaisesRegex(ValueError,'source_unavailable'):
            self.runner.visual(value,self.initial,now=10.)

    def test_retarget_rejects_stale_or_changed_source_without_mutating_target(self):
        self.runner.start(self.handle,self.ref,self.initial,now=10.)
        current=scene(10.1);self.runner.observe(current)
        ref=reference(current);ref.update(task_revision=1,goal_id='g')
        ref['reference_id']=fingerprint({k:v for k,v in ref.items() if k!='reference_id'})
        altered=dict(ref,stamp_s=10.2)
        with self.assertRaisesRegex(ValueError,'reference_invalid'):
            self.runner.retarget(altered,current,now=10.1)
        self.assertEqual(self.runner.policy.target,('tracker_session',7,'a'))
        with self.assertRaisesRegex(ValueError,'expired'):
            self.runner.retarget(ref,current,now=12.2)
        self.runner.retarget(ref,current,now=10.1)
        self.assertEqual(self.runner.policy.last_visual,10.08)
        self.assertEqual(self.runner.update(current,now=10.1)['operation'],'plan')

    def test_delayed_occlusion_does_not_override_newer_observed_track(self):
        self.runner.start(self.handle,self.ref,self.initial,now=10.)
        covered=scene(10.1,state='predicted',support=10.);self.runner.observe(covered)
        returned=scene(10.2);self.runner.observe(returned)
        result=self.runner.visual(dict(state='occluded',identity=['tracker_session',7,'a'],
            scene_binding=covered.record['input_fingerprint'],rgb_stamp_s=10.08),returned,now=10.2)
        self.assertEqual(result,'superseded')
        self.assertIsNone(self.runner.occluded_since)
        self.assertEqual(self.runner.policy.last_visual,9.98)
        self.assertEqual(self.runner.update(returned,now=10.2)['operation'],'plan')

    def test_retarget_switches_to_distinct_continuous_track(self):
        self.runner.start(self.handle,self.ref,self.initial,now=10.)
        def two(stamp):
            values=[]
            for name,x in [('a',4.),('b',3.)]:
                value=track(x,2.,stamp=stamp,id=name)
                value.update(state='observed',lifecycle_generation=7)
                values.append(value)
            return tracked_scene(values,stamp=stamp)
        source=two(10.1);self.runner.observe(source)
        record=source.record['people']['data']
        ref=reference(source);ref['track']['identity']=[record['session_id'],record['generation'],'b']
        ref.update(task_revision=1,goal_id='g')
        ref['reference_id']=fingerprint({k:v for k,v in ref.items() if k!='reference_id'})
        current=two(10.2);self.runner.observe(current)
        self.runner.retarget(ref,current,now=10.2)
        self.assertIsNone(self.runner.request)
        self.assertIsNone(self.runner.last_evidence)
        switched=self.runner.update(current,now=10.2)
        self.assertEqual(switched['target_identity'],['tracker_session',7,'b'])
        np.testing.assert_allclose(switched['request']['goal'],[2.,2.])

    def test_moving_person_drives_planner_control_and_synthetic_plant(self):
        from navigation.control.runtime import DwaNavigationControl
        from navigation.kinematics import advance,velocity_step
        from navigation.planning.continuity import goal_binding,reference_envelope
        from navigation.planning.motion import load_motion_config
        from navigation.planning.planner import Planner
        from navigation.planning.reference import planning_config
        from navigation.simulation import PlanarWorld
        cfg=planning_config(load_config());motion=load_motion_config();motion['collision_backend']='cpu'
        geometry=self.runner.geometry;world=PlanarWorld('follow');pose=np.array([2.,2.,0.]);velocity=np.zeros(2)
        first=world.scene(.2,pose,geometry);ref=reference(first);ref.update(task_revision=1,goal_id='g')
        ref['reference_id']=fingerprint({k:v for k,v in ref.items() if k!='reference_id'})
        runner=FollowRunner(cfg,geometry);runner.observe(first)
        planner=Planner(cfg,geometry,require_actual_start=True)
        controller=DwaNavigationControl(cfg,motion,geometry,simulation=True)
        previous=None;envelope=None;allowed=0
        for i in range(15):
            t=round(.2+i*.1,3);now=10.+t;current=world.scene(t,pose,geometry)
            if i:runner.observe(current);action=runner.update(current,now=now)
            else:action=runner.start(self.handle,ref,current,now=now)
            self.assertEqual(action['operation'],'plan')
            request=action['request'];binding=goal_binding(request)
            if binding!=previous or i%10==0:
                result=planner.query(request,scene=current,now=now,clock_domain='simulation')
                envelope=reference_envelope(result,request,current,None);previous=binding
            feedback=dict(status='valid',source='synthetic_differential_drive_plant',pose=pose.tolist(),
                velocity=velocity.tolist(),stamp_s=now,clock_domain='simulation',local_identity=['follow',0,'sim_odom'])
            packet=controller.step(request,current,feedback,now=now,clock_domain='simulation',dt=.1,result=envelope)
            allowed+=packet['command']['state']=='allowed'
            after=velocity_step(velocity,np.asarray(packet['command']['velocity']),motion,.1)
            pose=advance(pose,(velocity+after)/2,.1);velocity=after
        self.assertGreater(allowed,0)
        self.assertGreater(pose[0],2.)
        self.assertEqual(runner.update(None,now=11.7)['operation'],'stop')


class FollowOwnershipTests(unittest.TestCase):
    def setUp(self):
        from runtime.command import CommandInbox
        self.events=[];self.chassis=dict(state='armed',status_fresh=True,arm_revision=1)
        self.control=dict(request=None,map_binding=dict(valid=True))
        self.inbox=object.__new__(CommandInbox)
        self.inbox.follow_enabled=True;self.inbox.agent_execution=True;self.inbox.agent_owner=None
        self.inbox.follow_observer=None
        self.inbox.direct_goal_owner=None;self.inbox.direct_goal_revisions={}
        self.inbox.live_goal_revisions={}
        self.inbox.live_follow_calls=set()
        self.inbox.operator_rearm_required=False
        self.inbox.operator_cancel_arm_revision=None
        self.inbox.lock=threading.Lock();self.inbox.pending=deque();self.inbox.route_preempted=False
        self.inbox.session=SimpleNamespace(live=True,execute=True,commissioning=None,
            status=lambda:dict(chassis=self.chassis),note_command=lambda *_:None)
        self.inbox.safety=SimpleNamespace(command=lambda *args:self.events.append(args))
        self.handle=dict(task_id='f',goal_id='g',plan_revision=1,goal_revision=1,call_id='call')
        from decision.vlm.t2.target import reference as visual_reference
        import base64
        obs=candidate_observation(10.,mapped=True)
        self.ref,_,_=visual_reference(obs,0,'red jacket',task_id='f',revision=1,goal_id='g')
        self.control.update(stamp_s=10.,clock_domain=obs.record['clock_domain'],map_binding=obs.record['map_binding'])
        self.inbox.agent_state=SimpleNamespace(snapshot=lambda:dict(control=self.control,received_age_s=.01),
            follow_candidate=lambda *_:(obs.record,base64.b64encode(obs.image).decode()),
            clear_follow_observations=lambda **_:None,reserve_follow_observations=lambda *_:None)
        self.req=dict(task_id='follow:call',request_id='call',goal_revision=1,frame_id='odom',mode='local',
                      target_reference='base_link',goal=[2.5,2.],valid_until_s=10.5)

    def start(self):
        return self.inbox.agent_follow('start',dict(handle=self.handle,intent=dict(target_description='red jacket',reference=self.ref)),live=True)

    def test_search_pose_scoped_to_active_owner_and_map(self):
        self.start()
        inbox=self.inbox
        inbox.follow_backend='reid'
        inbox.asset=SimpleNamespace(manifest=dict(snapshot_id='floor',frame_id='map'),ramp_polygons=[])
        inbox.geometry=None
        inbox.agent_state.lock=threading.Lock()
        inbox.agent_state.follow=dict(handle=self.handle,status='running',search_pose=dict(state='empty'))
        pose=dict(self.req,mode='mapped',frame_id='map',map_snapshot_id='floor',goal=[1.,2.,.5])
        for bad in (dict(call_id='other',pose=pose),dict(call_id='call',pose=dict(pose,map_snapshot_id='other'))):
            with self.assertRaises(ValueError):inbox.follow_search_pose(bad)
        for choice in (pose,None):
            self.assertTrue(inbox.follow_search_pose(dict(call_id='call',pose=choice))['accepted'])
        self.assertEqual(inbox.pending[-2][1]['pose']['goal'],pose['goal'])
        self.assertIsNone(inbox.pending[-1][1]['pose'])
        self.assertEqual(inbox.agent_owner['request_id'],'call')
        self.assertFalse(self.events)

    def test_operator_cancel_removes_follow_owner_and_its_queued_goal(self):
        self.assertTrue(self.start()['accepted'])
        self.assertTrue(self.inbox.follow_goal(self.handle,self.req))
        self.assertTrue(self.inbox.operator_cancel({})['accepted'])
        self.assertIsNone(self.inbox.agent_owner)
        self.assertEqual(self.events[-1],('operator_cancel',{}))
        self.assertEqual(self.inbox.drain()[-1],('operator_cancel',
            dict(target=dict(task_id='follow:call',goal_revision=1),follow_call='call')))
        self.assertFalse(self.inbox.follow_goal(self.handle,dict(self.req,goal_revision=2)))
        with self.assertRaisesRegex(ValueError,'retired_or_superseded'):
            self.start()

    def test_follow_finish_blocks_later_goal_renewal_and_preserves_owner(self):
        self.assertTrue(self.start()['accepted'])
        self.assertTrue(self.inbox.follow_goal(self.handle,self.req))
        self.inbox.agent_follow('finish',dict(call_id='call'),live=True)
        self.assertEqual(self.events[-1],('goal_hold',dict(task_id='follow:call',goal_revision=1)))
        self.assertFalse(self.inbox.follow_goal(self.handle,dict(self.req,goal_revision=2)))
        self.assertTrue(self.inbox.agent_owner['held'])

    def test_follow_finish_requires_observed_stop_before_next_goal(self):
        self.start();self.inbox.follow_goal(self.handle,self.req)
        self.inbox.agent_follow('finish',dict(call_id='call'),live=True)
        next_goal=dict(request_id='next',task_id='f',goal_revision=2,frame_id='map',mode='mapped',
                       target_reference='base_link',goal=[3.,2.,0.],map_snapshot_id='static')
        with self.assertRaisesRegex(ValueError,'previous_agent_goal_not_completed'):
            self.inbox.agent_live('goal',next_goal)
        self.control.update(request=None,stamp_s=10.,cancelled_request=dict(task_id='follow:call',goal_revision=1),
            localization=dict(health=0,session_id='s',generation=0,frame_id='odom'),
            idle_feedback=dict(status='valid',source='causal_algorithm_poses_not_chassis_feedback',
                local_identity=['s',0,'odom'],stamp_s=10.,velocity=[0.,0.]))
        self.assertTrue(self.inbox.agent_live('goal',next_goal)['accepted'])
        self.assertEqual(self.events[-1],('goal',next_goal))

    def test_cancel_after_follow_hold_still_disarms(self):
        self.start();self.inbox.follow_goal(self.handle,self.req)
        self.inbox.agent_follow('finish',dict(call_id='call'),live=True)
        self.inbox.agent_follow('cancel',dict(call_id='call'),live=True)
        self.assertEqual(self.events[-1],('cancel',dict(task_id='follow:call',goal_revision=1)))
        self.assertIsNone(self.inbox.agent_owner)

    def test_follow_goal_expires_if_agent_stops_polling(self):
        with patch('runtime.command.time.monotonic',return_value=10.):
            self.start();self.assertTrue(self.inbox.follow_goal(self.handle,self.req))
        with patch('runtime.command.time.monotonic',return_value=13.1):
            self.assertFalse(self.inbox.follow_goal(self.handle,self.req))
            self.inbox.follow_failed(self.handle)
        self.assertEqual(self.events[-1][0],'cancel')

    def test_manual_preemption_and_disarm_never_allow_a_late_follow_goal(self):
        self.start();self.assertTrue(self.inbox.follow_goal(self.handle,self.req))
        manual=dict(self.req,request_id='manual',task_id='operator')
        self.inbox.offer('goal',manual)
        self.assertFalse(self.inbox.follow_goal(self.handle,dict(self.req,goal_revision=2)))
        self.assertEqual(self.events[-1],('goal',manual))
        self.assertIsNone(self.inbox.follow_failed(self.handle))
        self.control['request']=None
        with self.assertRaisesRegex(ValueError,'retired_or_superseded'):
            self.start()
        self.handle=dict(self.handle,goal_revision=2,call_id='next')
        self.req=dict(self.req,request_id='next',task_id='follow:next')
        self.start()
        self.chassis['state']='disarmed'
        self.assertFalse(self.inbox.follow_goal(self.handle,self.req))
        self.inbox.follow_failed(self.handle)
        self.assertEqual(self.events[-1][0],'cancel')

    def test_start_requires_arm_and_valid_description(self):
        self.chassis['state']='disarmed'
        with self.assertRaisesRegex(ValueError,'manual_arming_required'):self.start()
        self.chassis['state']='armed'
        with self.assertRaisesRegex(ValueError,'intent_invalid'):
            self.inbox.agent_follow('start',dict(handle=self.handle,intent=dict(target_description='')),live=True)
        self.assertEqual(self.events,[])
