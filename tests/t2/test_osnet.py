"""Exercise single-frame ReID through the normal T2 worker and control consumer."""

import copy
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from decision.agent.adapters.runtime import follow_observation
from decision.agent.passage_site import PassageSite
from decision.osnet.reid import FollowReid
from decision.vlm.t2.target import reference
from navigation.planning.footprint import VehicleGeometry
from navigation.planning.inputs import load_config
from perception.environment.context import fingerprint
from runtime.control import ControlLoop
from runtime.decision import DecisionBuffer
from runtime.follow import FollowRunner
from runtime.follow_decision import FollowDecisionWorker
from runtime.follow_passage import FollowPassage
from runtime.metrics import Metrics

from tests.fixtures.decision import follow_search
from tests.fixtures.follow import frame
from tests.fixtures.navigation import asset


def encode(crops):
    return [np.asarray(crop).mean(axis=(0, 1)) for crop in crops]


class LocalFollowRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.states = []
        self.pauses = []
        self.frames = []
        self.handle = dict(task_id='mission', goal_id='person', plan_revision=1, goal_revision=1, call_id='call')
        _, arrays, association, source = frame(10.)
        observation = follow_observation(source, arrays['rgb'], association, None, None)
        self.reference, _, self.crop = reference(observation, 0, 'red shirt', task_id='mission', revision=1, goal_id='person')
        self.worker = FollowDecisionWorker(follow_search, backend='reid', reid_factory=self.matcher,
            buffer=DecisionBuffer(max_frames=16, slot_bytes=32768), publish_agent_frame=self.publish)
        self.addCleanup(self.worker.close)
        self.addCleanup(self.worker.stop)
        self.begin()
        geometry = VehicleGeometry([[-.2, -.2], [.2, -.2], [.2, .2], [-.2, .2]], np.eye(4), source='test')
        self.control = control = object.__new__(ControlLoop)
        control.metrics = Metrics()
        control.lock = threading.Lock()
        control.follow = FollowRunner(load_config(), geometry)
        control.follow.handle = copy.deepcopy(self.handle)
        control.follow.reid_reference_id = self.reference['reference_id']
        control.follow_pending = dict(handle=self.handle, intent=dict(reference=self.reference))
        control.follow_decision = self.worker
        control.follow_search_anchor = control.follow_search_choice = None
        control.request = control.cancelled_request = control.asset = None
        control.clock_domain = 'synthetic'
        control.record = lambda name, event: self.events.append(event)
        control.reference = SimpleNamespace(planning=load_config(), invalidate=lambda *_: None, cancel=lambda *_: None)
        control.controller = SimpleNamespace(controller=SimpleNamespace(geometry=geometry, clear=lambda: None))
        control.commands = SimpleNamespace(follow_goal=lambda *_: True, pause_follow=self.pause,
            follow_owner_valid=lambda _: True, follow_failed=lambda *args, **kwargs: dict(target=self.pause(self.handle)),
            follow_motion_paused=lambda _:False,
            agent_state=SimpleNamespace(publish_follow=lambda state: self.states.append(copy.deepcopy(state))))

    def begin(self):
        self.worker.begin(self.handle, 'red shirt', reference=self.reference, crop=self.crop)

    def pause(self, handle):
        self.pauses.append(handle)
        return dict(task_id='follow:call', goal_revision=0)

    def matcher(self, crop, record, **options):
        return FollowReid(encode, crop, record, **options)

    def publish(self, handle, scene, pixels, association, camera_info, **options):
        result = follow_observation(scene, pixels, association, None, camera_info,**options)
        self.frames.append((handle, result))

    def drain(self):
        deadline = time.monotonic()+3.
        while self.worker.snapshot()['inflight'] and time.monotonic() < deadline:
            time.sleep(.005)
        self.assertFalse(self.worker.snapshot()['inflight'])

    def feed(self, stamp, *, apply=True, submit=True, **options):
        people, arrays, association, scene = frame(stamp, **options)
        self.control.follow.observe(scene)
        self.control.scene = scene
        if submit:
            self.assertTrue(self.worker.submit(people, arrays, scene=scene, image_metadata=None,
                                               association=association, context=self.control.follow_context()))
            self.drain()
        if apply:
            self.control._update_follow(stamp)
        return scene

    def test_operator_pause_keeps_identity_and_suppresses_new_goals(self):
        for stamp in (10.1,10.2,10.3):self.feed(stamp)
        revision=self.control.request['goal_revision']
        self.control.commands.follow_motion_paused=lambda _:True
        for stamp in (10.4,10.5):
            self.feed(stamp,submit=False)
            self.assertIsNone(self.control.request)
            self.assertTrue(self.states[-1]['motion_paused'])
            self.assertEqual(self.control.follow.reid_reference_id,self.reference['reference_id'])
        self.control.commands.follow_motion_paused=lambda _:False
        self.feed(10.6,submit=False)
        self.assertGreater(self.control.request['goal_revision'],revision)

    def test_replaced_scan_retains_pose_without_becoming_a_visual_observation(self):
        from runtime.environment import LatestMapWorker
        entered=threading.Event()
        release=threading.Event()
        def process(job):
            entered.set()
            release.wait(3)
            return job['people']['stamp_s']
        published=[]
        def publish(stamp,job):
            for people in job.get('prior_people',()):
                self.worker.submit(people,{},scene=None,image_metadata=None)
            published.append(stamp)
            self.feed(stamp)
        worker=LatestMapWorker(process,publish,lambda:None)
        try:
            for stamp in (10.1,10.2,10.3,10.4):
                worker.submit(dict(people=frame(stamp)[0]),identity='a',on_replace=self.worker.carry_pose_history)
                self.assertTrue(entered.wait(1))
            release.set()
            worker.flush(3)
            self.assertEqual(published,[10.1,10.4])
            self.assertEqual([r['result']['stamp_s'] for r in self.worker.buffer.association_history],
                             [10.1,10.2,10.3,10.4])
        finally:
            release.set()
            worker.close()

    def test_visual_reconfirmation_preserves_issued_goal_source_until_goal_changes(self):
        from navigation.planning.continuity import follow_lease_extended

        for stamp in (10.1,10.2,10.3):
            self.feed(stamp)
        old=self.control.request
        self.feed(10.4)
        current=self.control.request
        policy=self.control.follow.policy
        self.assertNotEqual(policy.response_binding,old['decision_source'])
        self.assertTrue(follow_lease_extended(old,current))
        moved=policy._follow_goal(np.asarray(old['goal'])+[1.,0.],self.control.scene)
        self.assertGreater(moved['goal_revision'],old['goal_revision'])
        self.assertEqual(moved['decision_source'],policy.response_binding)

    def test_only_measured_still_live_follow_can_renew_between_ticks(self):
        for stamp in (10.1,10.2,10.3):
            self.feed(stamp)
        control=self.control
        old=control.request
        control.last_follow_pair=(control.follow_target,old)
        sent=[]
        control.commands.follow_goal=lambda handle,request:sent.append(request) or True
        control.environment_fault=None
        for stamp,predicted in ((10.4,False),(10.5,True),(11.1,False)):
            scene=self.feed(stamp,apply=False,submit=False,predicted=predicted)
            control.pending=(scene,None)
            control._renew_supported_follow(scene,stamp)
        self.assertEqual(sent,[dict(old,valid_until_s=10.9)])

    def test_association_recovery_keeps_continuous_measured_track_only(self):
        for stamp in (10.1,10.2,10.3):
            self.feed(stamp,associated=True)
        control=self.control
        old=control.request
        policy=control.follow.policy
        control.follow_passage=None
        control._suspend_follow(self.handle,'goal_association_waiting')
        self.assertIsNone(control.request)
        for stamp in (10.4,10.5,10.6):
            self.feed(stamp,associated=True,apply=False,submit=False)
        control.rows=[control.scene.record]
        control._recover_follow_support(10.65)
        self.assertIs(control.follow.policy,policy)
        self.assertIsNone(control.request)
        control._update_follow(10.65)
        self.assertGreater(control.request['goal_revision'],old['goal_revision'])
        control._suspend_follow(self.handle,'goal_association_waiting')
        self.feed(10.7,associated=True,track_generation=8,apply=False,submit=False)
        control._recover_follow_support(10.75)
        self.assertIsNone(control.follow.policy)

    def test_follow_recovery_requires_fresh_identity_before_restarting(self):
        for stamp in (10.1,10.2,10.3):
            self.feed(stamp)
        control=self.control
        old=control.request
        control.follow_passage=None
        control._suspend_follow(self.handle,'goal_association_waiting')
        self.assertIsNone(control.request)
        control.rows=[control.scene.record]
        control._recover_follow_support(10.35)
        self.assertEqual(control.follow.handle,self.handle)
        self.assertIsNone(control.follow.policy)
        self.feed(10.4,submit=False)
        self.assertIsNone(control.request)
        for stamp in (10.5,10.6,10.7):
            self.feed(stamp)
        self.assertGreater(control.request['goal_revision'],old['goal_revision'])

    def test_stable_track_skips_camera_only_until_next_review(self):
        from runtime.follow_reid import can_defer_visual

        self.worker.metrics = self.control.metrics
        for stamp in (10.1, 10.2, 10.3, 10.4):
            self.feed(stamp)
        context = self.control.follow_context()
        for options in (dict(predicted=True), dict(competitor=(4., 2.4)), dict(position=(7., 3.)),
                        dict(track_generation=8), dict(generation=1)):
            people, _, _, scene = frame(10.5, **options)
            self.assertFalse(can_defer_visual(people, scene, context))
        people, arrays, association, scene = frame(10.5)
        self.assertFalse(self.worker.submit(people, arrays, scene=scene, image_metadata=None,
                                            association=association, context=context))
        self.feed(10.5, submit=False)
        self.assertEqual(self.control.metrics.events['t2_reid_stable_skipped'], 1)
        self.assertEqual(self.control.follow_context()['last'], context['last'])
        self.assertEqual(self.worker.buffer.association_history[-1]['stamp_ns'], 10500000000)
        self.feed(10.7)
        self.assertGreater(self.control.follow_context()['last']['stamp_s'], context['last']['stamp_s'])

    def test_single_frame_selection_without_vlm_and_ordinary_completion_evidence(self):
        with patch('runtime.follow_decision.render_window', side_effect=AssertionError('rendered VLM window')), \
                patch('runtime.follow_decision.FollowRequest', side_effect=AssertionError('called VLM')):
            self.feed(10.1)
            self.assertIsNone(self.control.request)
            self.feed(10.2)
        self.assertEqual(self.states[-1]['status'], 'running')
        self.assertEqual(self.states[-1]['target_identity'], ['tracker_session', 7, 'a'])
        self.assertEqual(self.control.request['request_id'], self.handle['call_id'])
        published_handle, agent_frame = self.frames[-1]
        self.assertEqual(published_handle, self.handle)
        self.assertEqual(agent_frame.record['follow_candidates']['binding'], self.events[-1]['candidate_binding'])
        self.assertEqual(self.control.follow.last_evidence['scene_binding'], agent_frame.record['scene_binding'])

    def test_saved_crop_waits_for_new_observed_identity_in_the_current_context(self):
        self.feed(10.1)
        self.feed(10.2)
        old_evidence=copy.deepcopy(self.control.follow.reid_last_evidence)
        feature=np.array([.8,.6,0.],dtype=np.float32)
        feature.setflags(write=False)
        self.worker.gallery=(feature,)
        self.worker.stop()
        self.control.follow.clear()
        self.control.request=None
        self.control.follow_target=None
        self.handle=dict(self.handle,goal_id='meet_again',goal_revision=2,call_id='later')
        _,_,_,current=frame(20.,generation=2)
        scope=(current.record['clock_domain'],tuple(current.record[k] for k in ('session_id','generation','frame_id')))
        activation=(scope,20_000_000_000)
        self.worker.begin(self.handle,'red shirt',reference=self.reference,crop=self.crop,reid_activation=activation)
        self.control.follow.handle=copy.deepcopy(self.handle)
        self.control.follow.reid_activation=activation
        self.control.follow.reid_reference_id=self.reference['reference_id']
        self.control.follow_pending=dict(handle=self.handle,intent=dict(reference=self.reference,use_saved_reference=True))

        for stamp,options in ((20.,dict(generation=2)),(20.1,dict(generation=0)),
                              (20.2,dict(generation=2,lost=True)),(36.,dict(generation=2,lost=True)),
                              (36.1,dict(generation=2,predicted=True)),(36.2,dict(generation=2,ambiguous=True)),
                              (36.3,dict(generation=2,position=[6.,2.]))):
            self.feed(stamp,**options)
            self.assertEqual(self.states[-1]['status'],'starting')
            self.assertIsNone(self.control.request)
            self.assertIsNone(self.control.follow.reid_last_evidence)
        self.feed(36.4,generation=2,position=[6.,2.])
        self.assertIs(self.worker.reid.gallery[0],feature)
        self.assertEqual(self.states[-1]['status'],'running')
        self.assertEqual(self.control.request['request_id'],'later')
        self.assertEqual(self.control.follow.reid_last_evidence['position_xy_m'],[6.,2.])
        self.assertNotEqual(self.control.follow.reid_last_evidence['local_identity'],old_evidence['local_identity'])

    def test_loaded_model_provenance_reaches_control_and_timing(self):
        self.worker.reid_factory = None
        self.worker.reid_weights = '/tmp/osnet.engine'
        self.worker.reid_device = 'cuda:0'
        trace = Path(self.enterContext(tempfile.TemporaryDirectory())) / 'trace.jsonl'
        self.worker.metrics = Metrics(trace_path=trace)
        self.addCleanup(self.worker.metrics.write_trace)
        model = dict(backend='tensorrt_cuda', path=self.worker.reid_weights, sha256='1' * 64,
                     onnx_sha256='2' * 64, device='cuda:0', tensorrt_version='10.13.3')
        encoder = Mock(side_effect=encode, **model)
        encoder.path = Path(encoder.path)
        self.assertIsNone(self.worker.snapshot()['reid_model'])
        with patch('decision.osnet.reid.OsnetEmbedder', return_value=encoder) as loader:
            self.feed(10.1)
            self.feed(10.2)
        loader.assert_called_once_with(self.worker.reid_weights, device='cuda:0')
        self.assertEqual(self.worker.snapshot()['reid_model'], model)
        self.assertEqual(self.events[-1]['reid_model'], model)
        self.assertEqual(self.events[-1]['reid_model_sha256'], model['sha256'])
        self.worker.metrics.write_trace()
        loaded, = [row for row in map(json.loads, trace.read_text().splitlines()) if row['event'] == 't2_reid_model_loaded']
        self.assertEqual(loaded['reid_model'], model)

    def test_engine_load_failure_stops_follow_without_cpu_fallback(self):
        self.worker.reid_factory = None
        self.worker.reid_weights = '/tmp/osnet.engine'
        with patch('decision.osnet.reid.OsnetEmbedder', side_effect=ValueError('engine mismatch')) as loader:
            self.feed(10.1)
        loader.assert_called_once_with(self.worker.reid_weights, device=None)
        self.assertIsNone(self.worker.snapshot()['reid_model'])
        self.assertIsNone(self.control.request)
        self.assertEqual(self.states[-1]['status'], 'failed')
        self.assertEqual(self.states[-1]['reason'], 'follow_t2_engine mismatch')

    def test_ambiguous_and_missing_pixels_keep_continuous_3d_track(self):
        self.feed(10.1)
        self.feed(10.2)
        self.feed(10.3, ambiguous=True)
        self.assertEqual(self.states[-1]['phase'], 'tracking_3d')
        self.assertFalse(self.pauses)
        self.feed(10.4)
        self.assertEqual(self.states[-1]['phase'], 'tracking_3d')
        self.feed(10.5)
        self.assertEqual(self.states[-1]['status'], 'running')
        self.feed(10.6, corrupt=True)
        self.assertIsNotNone(self.control.request)
        self.assertEqual(self.states[-1]['phase'], 'tracking_3d')
        self.assertEqual(self.events[-1]['event'], 'follow_t2_input_unavailable')
        self.feed(10.7)
        self.assertEqual(self.states[-1]['phase'], 'tracking_3d')
        self.feed(10.8)
        self.assertEqual(self.states[-1]['phase'], 'tracking_3d')

    def test_stale_and_cancelled_results_cannot_acquire_owner(self):
        self.feed(10.1)
        self.feed(10.2, apply=False)
        self.control._update_follow(11.)
        self.assertIsNone(self.control.request)
        self.assertIn('expired', self.events[-1]['reason'])
        self.feed(11.1)
        self.assertIsNone(self.control.request)
        self.feed(11.2, apply=False)
        self.worker.stop()
        self.assertIsNone(self.worker.poll())

    def test_interruption_discards_an_inflight_match_before_it_can_confirm(self):
        self.feed(10.1)
        people, arrays, association, scene = frame(10.2)
        self.control.follow.observe(scene)
        self.control.scene = scene
        entered, resume = threading.Event(), threading.Event()
        step = self.worker.reid.step

        def blocked_step(*args, **kwargs):
            entered.set()
            resume.wait(2.)
            return step(*args, **kwargs)

        with patch.object(self.worker.reid, 'step', side_effect=blocked_step):
            self.assertTrue(self.worker.submit(people, arrays, scene=scene, image_metadata=None,
                                               association=association, context=self.control.follow_context()))
            try:
                self.assertTrue(entered.wait(2.))
                self.worker.interrupt_reid()
            finally:
                resume.set()
            self.drain()
        self.assertIsNone(self.worker.poll())
        self.assertEqual(len(self.frames),1)
        self.feed(10.3)
        self.assertIsNone(self.control.request)
        self.feed(10.4)
        self.assertEqual(self.states[-1]['status'],'running')

    def test_idle_preview_uses_one_frame_without_creating_the_matcher(self):
        self.worker.stop()
        self.feed(10.1, apply=False)
        self.assertIsNone(self.frames[-1][0])
        self.assertIsNone(self.worker.reid)
        self.assertIsNone(self.worker.poll())

    def test_bound_result_checks_original_reference_and_lifecycle(self):
        self.feed(10.1)
        scene = self.feed(10.2, apply=False)
        evidence = self.worker.poll()['local']
        for field in ('reference_id', 'lifecycle_generation'):
            with self.subTest(field=field):
                altered = copy.deepcopy(evidence)
                if field == 'reference_id':
                    altered[field] = 'wrong'
                else:
                    altered['decision'][field] += 1
                altered['binding'] = fingerprint({k: v for k, v in altered.items() if k != 'binding'})
                with self.assertRaises(ValueError):
                    self.control.follow.apply_reid(self.handle, altered, scene, now=10.2)
                self.assertIsNone(self.control.follow.policy)

    def test_waiting_for_new_visual_result_and_short_dropout_advance_measured_goal(self):
        self.feed(10.1)
        self.feed(10.2)
        issued = copy.deepcopy(self.control.request)
        _, _, _, newer = frame(10.3, position=[4.5, 2.])
        self.control.follow.observe(newer)
        self.control.scene = newer
        self.control._update_follow(10.3)
        self.assertEqual(self.control.request['goal'], [3., 2.])
        self.assertGreater(self.control.request['goal_revision'], issued['goal_revision'])
        self.assertGreater(self.control.request['valid_until_s'], issued['valid_until_s'])
        self.assertEqual(self.states[-1]['phase'], 'tracking_3d')
        self.feed(10.4, lost=True, position=[4.8, 2.])
        np.testing.assert_allclose(self.control.request['goal'], [3.3, 2.])
        self.assertEqual(self.states[-1]['phase'], 'tracking_3d')
        held=copy.deepcopy(self.control.request)
        self.feed(10.5, lost=True, predicted=True)
        self.assertEqual(self.states[-1]['phase'], 'holding_prediction')
        for field in ('goal','goal_revision'):
            self.assertEqual(self.control.request[field],held[field])
        self.feed(10.6, submit=False, position=[5.,2.])
        self.assertEqual(self.states[-1]['phase'], 'tracking_3d')
        self.assertFalse(self.control.follow.reid_track_lost)

    def test_measured_out_of_view_trail_outlives_visual_anchor_and_rechecks_on_return(self):
        self.control.follow.history.seconds = .6
        self.feed(10.1, lost=True, proposal=dict(visibility='outside'))
        self.assertIsNone(self.control.request)
        self.feed(10.2)
        self.feed(10.3)
        visual = copy.deepcopy(self.control.follow.reid_last_evidence)
        outside = dict(visibility='outside')
        for i in range(1, 13):
            position = [4.+.3*min(i,5), 2.+.3*max(0,i-5)]
            self.feed(round(10.3+.2*i,2), lost=True, proposal=outside, position=position)
            self.assertEqual(self.states[-1]['phase'], 'tracking_3d')
            self.assertEqual(self.states[-1]['visual_stamp_ns'], visual['rgb_stamp_ns'])
            self.assertEqual(self.control.request['completion_policy'], 'continuous')
        np.testing.assert_allclose(self.control.request['goal'], [5.5, 2.6])
        self.assertEqual(self.control.follow.reid_last_evidence, visual)
        self.assertNotIn(visual['scene_binding'], [row['scene_binding'] for row in self.control.follow.history.rows])
        self.assertFalse(self.pauses)

        self.feed(12.8, position=position)
        self.assertEqual(self.states[-1]['phase'], 'tracking_3d')
        self.assertEqual(self.states[-1]['visual_stamp_ns'], visual['rgb_stamp_ns'])
        self.feed(12.9, position=position)
        self.assertEqual(self.states[-1]['phase'], 'tracking_3d')
        self.assertGreater(self.states[-1]['visual_stamp_ns'], visual['rgb_stamp_ns'])

    def prepare_crossing(self):
        self.feed(10.1, associated=True)
        self.feed(10.2, associated=True)
        follow=self.control.follow
        site=PassageSite('a-06','ridge',((2.,2.),(4.,2.)),('southeast','northwest'))
        passage=FollowPassage(site,dict(intent=dict(reference=self.reference,follow_passage=dict(target_id='a-06')),
                                       reference_crop=self.crop))
        self.control.follow_passage = passage
        return follow, passage

    def test_passage_observer_keeps_measured_track_after_the_visual_history_expires(self):
        follow, passage = self.prepare_crossing()
        follow.history.seconds=.4
        original=copy.deepcopy(follow.reid_last_evidence)
        passage.begin_observation(dict(handle=self.handle),follow)
        follow.clear()
        follow.handle=self.handle
        self.control.request=None
        self.worker.observation_factory=Mock(side_effect=AssertionError('local passage invoked the VLM'))
        for i in range(1,26):
            now=round(10.2+.2*i,2)
            current=self.feed(now,apply=False,associated=True,lost=True,
                              proposal=dict(visibility='outside'),position=[4.,2.+.04*i])
            passage.verify_measured(follow,current,now)
            evidence=self.worker.poll()['local']
            passage.accept_observation(evidence,follow,current,now)
            self.assertTrue(passage.continuous)
            self.assertIsNone(self.control.request)
        self.assertNotIn(original['scene_binding'],[row['scene_binding'] for row in follow.history.rows])
        proof=passage.measured_resume()
        self.assertEqual(proof['last_visual'],original)
        resumed=dict(self.handle,call_id='new-call',goal_revision=2)
        follow.resume_measured_passage(resumed,proof,current,now=now)
        action=follow.update_reid(current,now=now)
        self.assertEqual(action['request']['request_id'],'new-call')
        self.assertEqual(action['phase'],'tracking_3d')
        self.assertEqual(follow.reid_last_evidence,original)
        self.worker.observation_factory.assert_not_called()
        self.assertEqual(follow.policy.last_visual,original['rgb_stamp_s'])

        self.worker.stop()
        self.handle=resumed
        self.begin()
        follow.reid_reference_id=self.reference['reference_id']
        for step in (1,2):
            returning_stamp=round(now+.1*step,2)
            returned=self.feed(returning_stamp,apply=False,associated=True,position=[4.,3.])
            evidence=self.worker.poll()['local']
            action=follow.apply_reid(resumed,evidence,returned,now=returning_stamp)
            self.assertEqual(action['phase'],'tracking_3d')
        self.assertEqual(follow.policy.last_visual,evidence['source']['rgb_stamp_s'])

    def test_passage_observer_cannot_reacquire_a_broken_continuity_proof(self):
        follow, passage = self.prepare_crossing()
        passage.begin_observation(dict(handle=self.handle),follow)
        follow.clear()
        follow.handle=self.handle
        self.control.request=None
        self.feed(10.3,apply=False,submit=False,associated=True,missing=True)
        current=self.feed(10.4,apply=False,associated=True)
        passage.verify_measured(follow,current,10.4)
        passage.accept_observation(self.worker.poll()['local'],follow,current,10.4)
        self.assertFalse(passage.continuous)
        self.assertIsNone(passage.measured_resume())
        self.assertIsNone(passage.direct_reference(dict(self.handle,call_id='new-call')))

    def test_passage_observer_discards_a_match_with_conflicting_loss_evidence(self):
        follow, passage = self.prepare_crossing()
        passage.begin_observation(dict(handle=self.handle),follow)
        current=self.feed(10.3,apply=False,associated=True)
        evidence=self.worker.poll()['local']
        self.assertEqual(evidence['decision']['status'],'same')
        evidence['camera_state']='conflict'
        evidence.pop('binding')
        evidence['binding']=fingerprint(evidence)
        passage.verify_measured(follow,current,10.3)
        passage.accept_observation(evidence,follow,current,10.3)
        self.assertFalse(passage.continuous)
        self.assertIsNone(passage.direct_reference(dict(self.handle,call_id='new-call')))

    def test_passage_observer_waits_through_a_temporary_pose_gap_without_granting_motion(self):
        follow, passage = self.prepare_crossing()
        control = self.control
        control.environment_epoch=0
        prior=control.scene.record['prior']
        binding={k:prior.get(k) for k in ('valid','map_id','map_frame','map_revision','association_session','association_generation')}
        identity=[control.scene.record[k] for k in ('session_id','generation','frame_id')]
        observer=dict(handle=self.handle,context=('synthetic',identity,binding,0),release_arm_revision=4)
        passage.begin_observation(observer,follow)
        passage.exit_stop_stamp_s=10.2
        follow.clear()
        follow.handle=self.handle
        control.request=None
        control.rows=[]
        control.session=SimpleNamespace(status=lambda:dict(chassis=dict(state='disarmed',arm_revision=5,status_fresh=True)))
        control.commands.follow_observer_state=lambda handle: 'observing' if handle==self.handle else None
        control.commands.agent_state.snapshot=lambda: {}
        control._follow_passage_mapped=lambda now: None
        control.controller.geometry=follow.geometry
        control._update_follow(10.3)
        self.assertEqual(self.states[-1]['status'],'observing_passage')
        self.assertIsNone(passage.exit_stop_stamp_s)
        self.assertFalse(passage.continuous)
        self.assertIsNone(control.request)
        self.assertIsNone(follow.policy)
        control.rows.append(dict(zip(('session_id','generation','frame_id'),('test',1,'odom'))))
        with self.assertRaisesRegex(ValueError,'context_changed'):
            control._update_follow_passage_idle(passage,self.handle,self.worker,10.4)

    def test_passage_guard_preserves_far_follow_and_latches_a_mapped_revision(self):
        site=PassageSite('a-06','ridge',((2.,2.),(4.,2.)),('southeast','northwest'))
        passage=FollowPassage(site,dict(intent=dict(reference=self.reference,follow_passage=dict(target_id='a-06')),
                                       reference_crop=self.crop))
        guard_asset=asset()
        geometry=VehicleGeometry([[-.2,-.2],[.2,-.2],[.2,.2],[-.2,.2]],np.eye(4),source='test',assumed=False)
        local=dict(task_id='follow:call',request_id='call',goal_revision=1,mode='local',frame_id='odom',
                   goal=[3.,2.1],target_reference='base_link',valid_until_s=11.)
        frame_=frame(10.2,associated=True)[3]
        far=dict(pose=[30.,1.,0.])
        passage.update_proximity(far,geometry)
        self.assertEqual(passage.guard(local,frame_,guard_asset,geometry,far,guard_asset.snapshot),local)
        ordinary=passage.bind_motion(local,0)
        entry=dict(pose=[3.,-2.1,0.])
        passage.update_proximity(entry,geometry)
        first=passage.guard(local,frame_,guard_asset,geometry,entry,guard_asset.snapshot)
        checked=passage.bind_motion(first,0)
        self.assertGreater(checked['goal_revision'],ordinary['goal_revision'])
        self.assertEqual(checked['goal'][0],3.)
        self.assertLess(checked['goal'][1],2.)
        self.assertTrue(checked['allow_follow_goal_adjustment'])
        self.assertIn('map_keepout_segments',checked)
        renewed=passage.guard(dict(local,goal_revision=2,valid_until_s=11.1),frame_,guard_asset,geometry,entry,guard_asset.snapshot)
        self.assertEqual(passage.bind_motion(renewed,0)['goal_revision'],checked['goal_revision'])
        passage.retire_motion(checked['goal_revision'])
        self.assertGreater(passage.bind_motion(renewed,0)['goal_revision'],checked['goal_revision'])
        waiting=dict(pose=[3.,-.7,0.])
        self.assertIsNone(passage.guard(local,frame_,guard_asset,geometry,waiting,guard_asset.snapshot))
        self.assertEqual(passage.phase,'stopping')

    def test_persistent_rgb_dropout_and_silence_keep_measured_tracking(self):
        self.feed(10.1)
        self.feed(10.2)
        visual=self.states[-1]['visual_stamp_ns']
        for i in range(1, 12):
            self.feed(round(10.2+.2*i,2), lost=True, submit=i<=5, position=[4.+.1*i,2.])
            self.assertIsNotNone(self.control.request)
            self.assertEqual(self.states[-1]['phase'],'tracking_3d')
            self.assertEqual(self.states[-1]['visual_stamp_ns'],visual)
        self.assertFalse(self.pauses)
        self.assertGreater(self.control.request['goal'][0],3.)

    def test_crossing_preserves_lock_but_jump_after_prediction_stops(self):
        self.feed(10.1, competitor=[4.7,2.])
        self.feed(10.2, competitor=[4.7,2.])
        self.assertIsNotNone(self.control.request)
        self.feed(10.3, submit=False, position=[4.7,2.], competitor=[4.,2.])
        self.assertIsNotNone(self.control.request)
        self.feed(10.4,submit=False,position=[4.7,2.],competitor=[4.8,2.])
        self.assertFalse(self.pauses)
        self.feed(10.5,submit=False,predicted=True)
        self.feed(10.6,submit=False,position=[8.,2.])
        self.assertIsNone(self.control.request)
        self.assertEqual(self.states[-1]['reason'], 'follow_reid_track_position_inconsistent')

    def test_confirmed_foreground_track_stops_after_original_track_is_lost(self):
        self.feed(10.1)
        self.feed(10.2)
        self.feed(10.3, missing=True, competitor=[3.,2.], competitor_matched=True, wrong_appearance=True)
        self.assertIsNone(self.control.request)
        self.assertEqual(self.states[-1]['reason'], 'follow_reid_pedestrian_occlusion')
        self.feed(10.4, missing=True, lost=True)
        self.assertIsNone(self.control.request)
        self.feed(10.5)
        self.assertIsNone(self.control.request)
        self.feed(10.6)
        self.assertEqual(self.states[-1]['phase'], 'tracking_3d')

    def test_foreground_track_cannot_become_target_by_similar_appearance(self):
        self.feed(10.1)
        self.feed(10.2)
        for stamp in (10.3,10.4):
            self.feed(stamp,missing=True,competitor=[3.4,2.],competitor_matched=True)
            self.assertIsNone(self.control.request)
            self.assertEqual(self.states[-1]['reason'],'follow_reid_pedestrian_occlusion')
            self.assertEqual(self.events[-1]['selection']['confirmation_count'],0)
        self.assertEqual(self.control.follow.policy.target,('tracker_session',7,'a'))
        self.feed(10.5)
        self.assertIsNone(self.control.request)
        self.feed(10.6)
        self.assertEqual(self.states[-1]['phase'],'tracking_3d')

    def test_same_track_recovery_needs_two_new_images_after_unseen_loss(self):
        self.feed(10.1)
        self.feed(10.2)
        accepted=self.states[-1]['visual_stamp_ns']
        self.feed(10.3,submit=False,missing=True)
        fixed=copy.deepcopy(self.control.request)
        self.feed(10.4)
        self.assertEqual(self.events[-1]['selection']['reason'],'awaiting_confirmation')
        self.assertEqual(self.states[-1]['visual_stamp_ns'],accepted)
        self.assertEqual(self.control.request['goal_revision'],fixed['goal_revision'])
        self.assertTrue(self.control.request['allow_follow_goal_adjustment'])
        self.feed(10.5)
        self.assertEqual(self.states[-1]['phase'],'tracking_3d')
        self.assertGreater(self.states[-1]['visual_stamp_ns'],accepted)
        self.assertGreater(self.control.request['goal_revision'],fixed['goal_revision'])
        self.assertNotIn('allow_follow_goal_adjustment',self.control.request)
        self.assertEqual(len(self.control.request['goal']), 2)

    def test_track_generation_cannot_change_without_another_visual_lock(self):
        self.feed(10.1)
        self.feed(10.2)
        self.feed(10.3, submit=False, lost=True, track_generation=8, proposal=dict(visibility='outside'))
        self.assertEqual(self.states[-1]['phase'],'holding_visual_goal')
        self.assertEqual(self.states[-1]['target_generation'],7)
        self.feed(10.4, track_generation=8)
        self.assertEqual(self.states[-1]['target_generation'],7)
        self.feed(10.5, track_generation=8)
        self.assertEqual(self.states[-1]['target_generation'], 8)

    def test_stale_map_stops_motion_but_fresh_continuous_track_needs_no_new_crop(self):
        self.feed(10.1)
        self.feed(10.2)
        old=self.control.request['goal_revision']
        self.control._update_follow(10.72)
        self.assertIsNone(self.control.request)
        self.assertFalse(self.control.follow.reid_track_lost)
        for stamp in (10.4,10.6,10.8):
            self.feed(stamp,submit=False,apply=False)
        current=self.control.scene
        self.control.follow.observe(frame(10.9)[3])
        self.control._update_follow(10.91)
        self.assertEqual(self.states[-1]['phase'],'tracking_3d')
        self.assertGreater(self.control.request['goal_revision'],old)
        self.assertEqual(self.control.follow.last_evidence['scene_binding'],current.record['input_fingerprint'])

    def test_same_3d_track_survives_low_appearance_score(self):
        self.feed(10.1)
        self.feed(10.2)
        goal=copy.deepcopy(self.control.request)
        self.feed(10.3, wrong_appearance=True)
        self.assertFalse(self.pauses)
        self.assertEqual(self.states[-1]['phase'], 'tracking_3d')
        self.assertEqual(self.control.request['goal_revision'],goal['goal_revision'])

    def test_only_repeated_clear_alternative_triggers_identity_conflict(self):
        matcher=self.matcher(self.crop,self.reference)
        pixels=np.zeros((48,64,3),np.uint8)
        pixels[:,:32,1]=245
        pixels[:,32:,0]=245
        record=dict(clock_domain=self.reference['clock_domain'],local_identity=self.reference['local_identity'],
                    association_status='complete',candidates=[
                        dict(id=name,box=[x,0,x+24,44],score=.95,
                             track=dict(identity=['tracker_session',7,name],lifecycle_generation=7))
                        for name,x in [('a',0),('b',32)]])
        for i in range(1,4):
            result=matcher.step(pixels,dict(record,rgb_stamp_ns=10000000000+i*100000000),
                                track_positions={'a':(4.,2.),'b':(4.,3.)},
                                locked_track=(('tracker_session',7,'a'),7))
            self.assertEqual(result['reason'],'other_track_while_locked' if i<3 else 'persistent_identity_conflict')
            self.assertFalse(matcher.gallery)

    def test_map_lifecycle_change_blocks_measured_continuation(self):
        self.feed(10.1, associated=True)
        self.feed(10.2, associated=True)
        self.feed(10.3, submit=False, lost=True, associated=True, position=[4.1,2.])
        self.assertIsNotNone(self.control.request)
        self.feed(10.4, submit=False, associated=True, map_id='map-b', position=[4.2,2.])
        self.assertIsNone(self.control.request)
        self.assertEqual(self.states[-1]['reason'], 'follow_reid_map_or_history_changed')

    def test_last_position_uses_visual_source_even_when_3d_is_newer(self):
        self.feed(10.1)
        self.feed(10.2, apply=False)
        _, _, _, newer = frame(10.3, position=[4.5, 2.])
        self.control.follow.observe(newer)
        self.control.scene = newer
        self.control._update_follow(10.3)
        self.assertEqual(self.control.follow.reid_last_evidence['stamp_s'], 10.2)
        self.assertEqual(self.control.follow.reid_last_evidence['position_xy_m'], [4., 2.])
        self.assertEqual(self.control.follow.last_evidence['position_xy_m'], [4.5, 2.])

    def test_loss_faces_latest_measured_person_not_older_rgb(self):
        self.feed(10.1)
        self.feed(10.2)
        self.feed(10.3, submit=False, position=[4., 2.2])
        x, y = self.control.request['goal']
        self.feed(10.4, submit=False, missing=True)
        np.testing.assert_allclose(self.control.request['goal'],
                                   [x, y, np.arctan2(2.2 - y, 4. - x)], atol=1e-6)

    def test_camera_only_and_total_loss_keep_last_standoff_request(self):
        self.feed(10.1, associated=True)
        self.feed(10.2, associated=True)
        self.feed(10.4, associated=True, position=[4.5, 2.])
        issued=copy.deepcopy(self.control.request)
        self.feed(10.5, missing=True, associated=True)
        self.assertEqual(self.states[-1]['phase'],'holding_visual_goal')
        fixed=copy.deepcopy(self.control.request)
        self.assertGreater(fixed['goal_revision'],issued['goal_revision'])
        self.assertTrue(fixed['allow_follow_goal_adjustment'])
        self.assertGreater(fixed['follow_face_distance_m'],0)
        self.feed(10.6, lost=True, missing=True, associated=True)
        self.assertEqual(self.states[-1]['phase'],'approaching_last_goal')
        for check in ('request_id','goal_revision','goal','allow_follow_goal_adjustment'):
            self.assertEqual(fixed[check],self.control.request[check])
        self.assertEqual(self.control.request['goal'], [*issued['goal'], 0.])
        self.assertFalse(self.pauses)
        self.assertGreater(self.control.request['valid_until_s'],issued['valid_until_s'])
        self.feed(10.8, associated=True, position=[4.7,2.])
        self.feed(11., associated=True, position=[4.9,2.])
        self.assertEqual(self.states[-1]['phase'],'tracking_3d')
        self.assertEqual(self.control.request['request_id'],issued['request_id'])

    def test_prediction_preserves_measured_corner_only_across_short_gap(self):
        from navigation.tasks import FollowTrail
        from types import SimpleNamespace
        key=('person',)
        trail=FollowTrail(1.5,.15,.5)
        geometry=SimpleNamespace(pose=lambda _: [0.,0.,0.])
        def advance(stamp,y):
            observations={} if y is None else {key:([2.,y],None)}
            row=dict(people_stamp_s=stamp,observations=observations,world_from_lidar=None)
            return trail.advance([row],key,geometry)
        advance(10.,0.)
        before=advance(10.2,.4)
        self.assertIs(advance(10.3,None),before)
        self.assertEqual(trail.last_stamp,10.2)
        self.assertAlmostEqual(advance(10.4,.8)[0],1.3)
        self.assertGreater(advance(11.,.8)[1],0.)

    def test_short_prediction_gap_does_not_count_as_measured_still_time(self):
        from runtime.follow import target_motion
        key=('person',)
        rows=[dict(people_stamp_s=10+i*.1,map_identity='map',tracks={key:(1,'observed')},
                   observations={key:([2.,3.],[0.,0.])}) for i in range(19)]
        def measure():
            return target_motion(rows,key,1,10.,rows[-1]['people_stamp_s'],.5)
        rows[8].update(tracks={key:(1,'predicted')},observations={})
        self.assertAlmostEqual(measure()['stationary_s'],1.6)
        self.assertTrue(measure()['stopped'])
        rows[-1].update(tracks={key:(1,'predicted')},observations={})
        self.assertIsNone(measure())
        motion=target_motion(rows,key,1,10.,11.8,.5,through=rows[-2])
        self.assertAlmostEqual(motion['stamp_s'],11.7)
        self.assertTrue(motion['stopped'])
        rows.pop()
        rows[8]['tracks'][key]=(2,'predicted')
        self.assertFalse(measure()['stopped'])
        rows[-1]['tracks'][key]=(1,'predicted')
        self.assertIsNone(measure())

    def test_motion_requires_continuous_measurements_and_recent_identity(self):
        for i in range(20):
            self.feed(10.1+i*.1,associated=True,submit=i<3,velocity=[0.,0.,0.])
        motion=self.states[-1]['target_motion']
        self.assertTrue(motion['stopped'])
        self.assertGreaterEqual(motion['follow_goal_distance_m'],0.)
        self.assertGreaterEqual(motion['stationary_s'],1.5)
        self.assertGreater(motion['stamp_s']-motion['visual_stamp_s'],1.)
        self.feed(12.1,associated=True,submit=False,position=[4.35,2.],velocity=[0.,0.,0.])
        self.assertFalse(self.states[-1]['target_motion']['stopped'])
        for i in range(1,16):
            self.feed(12.1+i*.1,associated=True,submit=False,position=[4.35,2.])
        self.assertNotIn('target_motion',self.states[-1])
        self.feed(13.7,associated=True,submit=False,predicted=True)
        self.assertNotIn('target_motion',self.states[-1])

    def test_search_pose_waits_for_total_loss_then_retires_on_reacquisition(self):
        self.feed(10.1, associated=True)
        self.feed(10.2, associated=True)
        runner=self.control.follow
        hint=dict(mode='mapped',frame_id='map',map_snapshot_id='floor',goal=[5.,3.,1.])
        runner.set_search_pose(hint)
        self.feed(10.4, associated=True)
        self.assertEqual(self.states[-1]['search_pose']['state'],'standby')
        self.assertEqual(self.control.request['mode'],'local')
        self.feed(10.5, missing=True, associated=True)
        self.assertEqual(self.states[-1]['phase'],'holding_visual_goal')
        old=self.control.request
        self.feed(10.6, lost=True, missing=True, associated=True)
        active=self.control.request
        self.assertEqual(active['goal'],hint['goal'])
        self.assertTrue(active['manual_follow_search'])
        self.assertEqual(active['request_id'],old['request_id'])
        self.assertGreater(active['goal_revision'],old['goal_revision'])
        self.assertFalse(active['allow_follow_goal_adjustment'])
        self.assertNotIn('follow_face_distance_m',active)
        self.assertEqual(runner.request['goal'],old['goal'])
        self.feed(10.7, lost=True, missing=True, associated=True)
        self.assertEqual(self.control.request['goal_revision'],active['goal_revision'])
        self.feed(10.8, associated=True)
        self.feed(11., associated=True)
        self.assertEqual(self.states[-1]['phase'],'tracking_3d')
        self.assertEqual(self.control.request['mode'],'local')
        self.assertGreater(self.control.request['goal_revision'],active['goal_revision'])
        self.assertIsNone(runner.search_pose)

    def test_search_after_loss_replace_cancel_and_reselect(self):
        self.feed(10.1, associated=True)
        self.feed(10.2, associated=True)
        runner=self.control.follow
        hint=dict(mode='mapped',frame_id='map',map_snapshot_id='floor',goal=[5.,3.,1.])
        runner.set_search_pose(hint)
        runner.set_search_pose(None)
        def lost(stamp):
            self.feed(stamp,lost=True,missing=True,associated=True)
        lost(10.3)
        self.assertEqual(self.states[-1]['phase'],'approaching_last_goal')
        runner.set_search_pose(hint)
        lost(10.4)
        first=self.control.request
        runner.set_search_pose(dict(hint,goal=[6.,4.,0.]))
        lost(10.5)
        self.assertGreater(self.control.request['goal_revision'],first['goal_revision'])
        self.assertEqual(self.control.request['goal'],[6.,4.,0.])
        runner.set_search_pose(None)
        lost(10.6)
        lost(10.7)
        self.assertIsNone(self.control.request)
        self.assertEqual(self.states[-1]['reason'],'follow_search_cancelled')
        runner.set_search_pose(hint)
        lost(10.8)
        self.assertEqual(self.control.request['goal'],hint['goal'])
        runner.clear()
        self.assertEqual(runner.search_status()['state'],'empty')

    def test_last_goal_lease_requires_fresh_navigation_geometry(self):
        self.feed(10.1, associated=True)
        self.feed(10.2, associated=True)
        self.feed(10.3, lost=True, missing=True, associated=True)
        self.assertEqual(self.states[-1]['phase'],'approaching_last_goal')
        self.control._update_follow(self.control.request['valid_until_s']+.01)
        self.assertIsNone(self.control.request)
        self.assertEqual(self.states[-1]['reason'],'follow_reid_scene_unavailable')

    def test_manual_preview_keeps_standoff_goal_after_visual_ambiguity(self):
        self.control.asset=asset()
        self.control.manual_follow=True
        previews=[]
        self.control.commands.follow_preview=lambda handle,request:previews.append(copy.deepcopy(request))
        self.feed(10.1, associated=True)
        self.feed(10.2, associated=True)
        first=previews[-1]
        self.feed(10.3, lost=True, missing=True, associated=True)
        self.assertIsNone(self.control.request)
        self.assertEqual(previews[-1]['goal'], [*first['goal'], 0.])
        self.assertGreater(previews[-1]['goal_revision'],first['goal_revision'])
        self.assertTrue(previews[-1]['allow_follow_goal_adjustment'])
        self.feed(10.4, ambiguous=True, associated=True)
        self.assertFalse(self.pauses)
        self.assertEqual(previews[-1]['goal'], [*first['goal'], 0.])
