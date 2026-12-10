"""Exercise single-frame ReID through the normal T2 worker and control consumer."""
import copy
import hashlib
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
from navigation.search import follow_candidates
from perception.environment.context import fingerprint
from perception.environment.layers import load_config as environment_config
from perception.environment.scene import assemble_scene
from runtime.control import ControlLoop
from runtime.decision import DecisionBuffer
from runtime.follow import FollowRunner
from runtime.follow_decision import FollowDecisionWorker
from runtime.follow_passage import FollowPassage
from runtime.metrics import Metrics
from tests.decision_fixtures import follow_search, observation
from tests.navigation_fixtures import asset
from tests.test_navigation_prediction import track


def frame(stamp, *, ambiguous=False, corrupt=False, lost=False, associated=False,
          box=None, position=None, vehicle=None, occupied=None, predicted=False, generation=0,
          missing=False, proposal=None, track_generation=None, competitor=None, wrong_appearance=False,
          rgb_stamp_ns=None, map_id='map-a'):
    people, arrays, association, scene = observation(stamp,generation=generation)
    pixels = arrays['rgb']
    pixels[:] = (245, 10, 10)
    if corrupt:
        pixels[:] = (10, 245, 10)
    else:
        if wrong_appearance:
            pixels[:] = (10, 245, 10)
        association['image_input']['raw_rgb_sha256'] = hashlib.sha256(pixels.tobytes()).hexdigest()
    if rgb_stamp_ns is not None:
        association['image_input']['rgb_stamp_ns'] = rgb_stamp_ns
    association['image_input']['camera_frame'] = 'camera'
    box = [20., 5., 40., 45.] if box is None else box
    association.update(detector_identity='synthetic', detections=[dict(box=box, score=.9, class_id=0)])
    association['result']['tracks']['a/g7'].update(detection_index=0, rgb_box=box)
    if ambiguous:
        association['detections'].append(dict(box=[40., 5., 60., 45.], score=.9, class_id=0))
    if lost:
        association['detections'].clear()
        association['result']['tracks']['a/g7'] = dict(status='unmatched')
    if proposal is not None:
        association['result']['tracks']['a/g7'].update(proposal)
    if associated or position is not None or predicted or missing or track_generation is not None or competitor is not None:
        grid = scene.geometry
        if vehicle is not None:
            pose = np.eye(4)
            pose[:2, 3] = vehicle
            grid.metadata['world_from_lidar'] = pose.tolist()
            people['world_from_lidar'] = pose.tolist()
        if occupied is not None:
            cells = grid.layers['occupancy'].copy()
            cells[occupied] = 100
            grid.layers['occupancy'] = cells
        if associated:
            grid.metadata['association'] = dict(valid=True, map_id=map_id, map_frame='map', local_frame='odom',
                local_session_id='test', local_generation=generation, stamp_s=stamp, measurement_stamp_s=stamp,
                map_from_local=np.eye(4).tolist(), association_session='association', association_generation=0)
        if position is not None:
            people['tracks'][0]['box'][:2] = position
        if predicted:
            people['tracks'][0].update(state='predicted',last_observed_stamp_s=stamp-.1)
        if track_generation is not None:
            people['tracks'][0]['lifecycle_generation'] = track_generation
            association['result']['tracks'][f'a/g{track_generation}'] = association['result']['tracks'].pop('a/g7')
        if missing:
            people['tracks'].clear()
            association['result']['tracks'].clear()
        if competitor is not None:
            people['tracks'].append(dict(track(*competitor, id='b', stamp=stamp),
                                         lifecycle_generation=7, state='observed'))
            association['result']['tracks']['b/g7'] = dict(status='unmatched')
        people['input_fingerprint'] = fingerprint({key: value for key, value in people.items()
                                                    if key != 'input_fingerprint'})
        association['perception_input_fingerprint'] = people['input_fingerprint']
        scene = assemble_scene(grid, clock_domain='synthetic', settings=environment_config()['scene'], people=people)
    return people, arrays, association, scene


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
        self.assertEqual(self.states[-1]['status'],'running')
        self.assertEqual(self.control.request['request_id'],'later')
        self.assertEqual(self.control.follow.reid_last_evidence['position_xy_m'],[6.,2.])
        self.assertNotEqual(self.control.follow.reid_last_evidence['local_identity'],old_evidence['local_identity'])

    def test_loaded_model_provenance_reaches_control_and_timing(self):
        self.worker.reid_factory = None
        self.worker.reid_weights = '/tmp/osnet.engine'
        self.worker.reid_device = 'cuda:0'
        self.worker.metrics = Metrics(trace_path='/tmp/reid-provenance-test.jsonl')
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
        loaded, = [row for row in self.worker.metrics.trace_rows if row['event'] == 't2_reid_model_loaded']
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

    def test_ambiguous_and_missing_pixels_pause_and_require_new_confirmations(self):
        self.feed(10.1)
        self.feed(10.2)
        self.feed(10.3, ambiguous=True)
        self.assertIsNone(self.control.request)
        self.assertEqual(self.states[-1]['reason'], 'target_region_ambiguous')
        self.assertTrue(self.pauses)
        self.feed(10.4)
        self.assertIsNone(self.control.request)
        self.feed(10.5)
        self.assertEqual(self.states[-1]['status'], 'running')
        self.feed(10.6, corrupt=True)
        self.assertIsNotNone(self.control.request)
        self.assertEqual(self.states[-1]['reason'], 'follow_reid_3d_awaiting_image')
        self.assertEqual(self.events[-1]['event'], 'follow_t2_input_unavailable')
        self.feed(10.7)
        self.assertEqual(self.states[-1]['reason'], 'follow_reid_3d_visual_recheck')
        self.feed(10.8)
        self.assertIsNone(self.states[-1]['reason'])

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
        self.assertEqual(self.states[-1]['reason'], 'follow_reid_3d_awaiting_image')
        self.feed(10.4, lost=True, position=[4.8, 2.])
        np.testing.assert_allclose(self.control.request['goal'], [3.3, 2.])
        self.assertEqual(self.states[-1]['reason'], 'follow_reid_3d_detector_dropout')
        self.feed(10.5, lost=True, predicted=True)
        self.assertIsNone(self.control.request)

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
            self.assertEqual(self.states[-1]['reason'], 'follow_reid_3d_out_of_view')
            self.assertEqual(self.states[-1]['visual_stamp_ns'], visual['rgb_stamp_ns'])
            self.assertEqual(self.control.request['completion_policy'], 'continuous')
        np.testing.assert_allclose(self.control.request['goal'], [5.5, 2.6])
        self.assertEqual(self.control.follow.reid_last_evidence, visual)
        self.assertNotIn(visual['scene_binding'], [row['scene_binding'] for row in self.control.follow.history.rows])
        self.assertFalse(self.pauses)

        self.feed(12.8, position=position)
        self.assertEqual(self.states[-1]['reason'], 'follow_reid_3d_visual_recheck')
        self.assertEqual(self.states[-1]['visual_stamp_ns'], visual['rgb_stamp_ns'])
        self.feed(12.9, position=position)
        self.assertIsNone(self.states[-1]['reason'])
        self.assertGreater(self.states[-1]['visual_stamp_ns'], visual['rgb_stamp_ns'])

    def test_passage_observer_keeps_measured_track_after_the_visual_history_expires(self):
        self.feed(10.1, associated=True)
        self.feed(10.2, associated=True)
        follow=self.control.follow
        follow.history.seconds=.4
        original=copy.deepcopy(follow.reid_last_evidence)
        site=PassageSite('a-06','ridge',((2.,2.),(4.,2.)),('southeast','northwest'))
        passage=FollowPassage(site,dict(intent=dict(reference=self.reference,follow_passage=dict(target_id='a-06')),
                                       reference_crop=self.crop))
        self.control.follow_passage=passage
        passage.begin_observation(dict(handle=self.handle),follow)
        follow.clear()
        follow.handle=self.handle
        self.control.request=None
        self.worker.search_factory=Mock(side_effect=AssertionError('passage asked for a recovery goal'))
        for i in range(1,26):
            now=round(10.2+.2*i,2)
            current=self.feed(now,apply=False,associated=True,lost=True,
                              proposal=dict(visibility='outside'),position=[4.,2.+.04*i])
            passage.verify_measured(follow,current,now)
            evidence=self.worker.poll()['local']
            passage.accept_observation(evidence,follow,current,now)
            self.assertTrue(passage.continuous)
            self.assertIsNone(evidence['selected'])
            self.assertIsNone(self.control.request)
        self.assertNotIn(original['scene_binding'],[row['scene_binding'] for row in follow.history.rows])
        proof=passage.measured_resume()
        self.assertEqual(proof['last_visual'],original)
        resumed=dict(self.handle,call_id='new-call',goal_revision=2)
        follow.resume_measured_passage(resumed,proof,current,now=now)
        action=follow.update_reid(current,now=now)
        self.assertEqual(action['request']['request_id'],'new-call')
        self.assertEqual(action['reason'],'follow_reid_3d_out_of_view')
        self.assertEqual(follow.reid_last_evidence,original)
        self.worker.search_factory.assert_not_called()

    def test_passage_observer_cannot_reacquire_a_broken_continuity_proof(self):
        self.feed(10.1, associated=True)
        self.feed(10.2, associated=True)
        follow=self.control.follow
        site=PassageSite('a-06','ridge',((2.,2.),(4.,2.)),('southeast','northwest'))
        passage=FollowPassage(site,dict(intent=dict(reference=self.reference,follow_passage=dict(target_id='a-06')),
                                       reference_crop=self.crop))
        self.control.follow_passage=passage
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
        self.feed(10.1, associated=True)
        self.feed(10.2, associated=True)
        follow=self.control.follow
        site=PassageSite('a-06','ridge',((2.,2.),(4.,2.)),('southeast','northwest'))
        passage=FollowPassage(site,dict(intent=dict(reference=self.reference,follow_passage=dict(target_id='a-06')),
                                       reference_crop=self.crop))
        self.control.follow_passage=passage
        passage.begin_observation(dict(handle=self.handle),follow)
        current=self.feed(10.3,apply=False,associated=True)
        evidence=self.worker.poll()['local']
        self.assertEqual(evidence['decision']['status'],'same')
        evidence['loss']['state']='occluded'
        evidence.pop('binding')
        evidence['binding']=fingerprint(evidence)
        passage.verify_measured(follow,current,10.3)
        passage.accept_observation(evidence,follow,current,10.3)
        self.assertFalse(passage.continuous)
        self.assertIsNone(passage.direct_reference(dict(self.handle,call_id='new-call')))

    def test_passage_observer_waits_through_a_temporary_pose_gap_without_granting_motion(self):
        self.feed(10.1, associated=True)
        self.feed(10.2, associated=True)
        control=self.control
        follow=control.follow
        site=PassageSite('a-06','ridge',((2.,2.),(4.,2.)),('southeast','northwest'))
        passage=FollowPassage(site,dict(intent=dict(reference=self.reference,follow_passage=dict(target_id='a-06')),
                                       reference_crop=self.crop))
        control.follow_passage=passage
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
        entry=dict(pose=[3.,.7,0.])
        passage.update_proximity(entry,geometry)
        first=passage.guard(local,frame_,guard_asset,geometry,entry,guard_asset.snapshot)
        checked=passage.bind_motion(first,0)
        self.assertGreater(checked['goal_revision'],ordinary['goal_revision'])
        self.assertEqual(checked['goal'][0],3.)
        self.assertLess(checked['goal'][1],2.)
        self.assertFalse(checked['allow_follow_goal_adjustment'])
        self.assertIn('map_keepout_segments',checked)
        renewed=passage.guard(dict(local,valid_until_s=11.1),frame_,guard_asset,geometry,entry,guard_asset.snapshot)
        self.assertEqual(passage.bind_motion(renewed,0)['goal_revision'],checked['goal_revision'])
        passage.retire_motion(checked['goal_revision'])
        self.assertGreater(passage.bind_motion(renewed,0)['goal_revision'],checked['goal_revision'])

    def test_fresh_rgb_with_persistent_in_view_dropout_stops_even_with_3d_updates(self):
        self.feed(10.1)
        self.feed(10.2)
        self.feed(10.4, position=[4.4, 2.], box=[0., 5., 22., 45.])
        for i in range(1, 11):
            self.feed(round(10.4+.2*i,2), lost=True, position=[4.4+.1*i,2.])
            if i<=3:
                self.assertEqual(self.states[-1]['reason'], 'follow_reid_3d_detector_dropout')
            else:
                self.assertIsNone(self.control.request)
                self.assertIsNone(self.control.follow_search_choice)
        self.assertEqual(self.states[-1]['reason'], 'follow_reid_track_still_observed')

    def test_no_rgb_submission_or_repeated_source_cannot_renew_camera_expiry(self):
        self.feed(10.1)
        self.feed(10.2)
        outside = dict(visibility='outside')
        self.feed(10.4, lost=True, proposal=outside, position=[4.4,2.])
        visual = self.states[-1]['visual_stamp_ns']
        self.feed(10.5, lost=True, proposal=outside, position=[4.5,2.], rgb_stamp_ns=10_380_000_000)
        for i in range(6, 13):
            self.feed(10.+.1*i, submit=False, position=[4.+.1*i, 2.])
            if i<=11:
                self.assertIsNotNone(self.control.request)
                self.assertLessEqual(self.control.request['valid_until_s'], 11.13)
                self.assertEqual(self.states[-1]['visual_stamp_ns'], visual)
        self.assertIsNone(self.control.request)
        self.assertEqual(self.states[-1]['reason'], 'follow_reid_camera_or_detection_expired')
        self.feed(11.3, position=[5.3,2.])
        self.assertIsNone(self.control.request)
        self.feed(11.4, position=[5.4,2.])
        self.assertEqual(self.states[-1]['status'], 'running')

    def test_swept_crossing_stops_before_waiting_for_the_camera_worker(self):
        self.feed(10.1, competitor=[4.7,2.])
        self.feed(10.2, competitor=[4.7,2.])
        self.assertIsNotNone(self.control.request)
        self.feed(10.3, submit=False, position=[4.7,2.], competitor=[4.,2.])
        self.assertIsNone(self.control.request)
        self.assertEqual(self.states[-1]['reason'], 'follow_reid_track_crossing')

    def test_track_generation_cannot_change_without_another_visual_lock(self):
        self.feed(10.1)
        self.feed(10.2)
        self.feed(10.3, submit=False, lost=True, track_generation=8, proposal=dict(visibility='outside'))
        self.assertIsNone(self.control.request)
        self.feed(10.4, track_generation=8)
        self.assertIsNone(self.control.request)
        self.feed(10.5, track_generation=8)
        self.assertEqual(self.states[-1]['target_generation'], 8)

    def test_same_3d_track_with_ordinary_in_view_appearance_conflict_pauses(self):
        self.feed(10.1)
        self.feed(10.2)
        self.feed(10.3, wrong_appearance=True)
        self.assertIsNone(self.control.request)
        self.assertEqual(self.states[-1]['reason'], 'target_region_ambiguous')

    def test_map_lifecycle_change_blocks_measured_continuation(self):
        self.feed(10.1, associated=True)
        self.feed(10.2, associated=True)
        self.feed(10.3, submit=False, lost=True, position=[4.1,2.])
        self.assertIsNotNone(self.control.request)
        self.feed(10.4, submit=False, associated=True, map_id='map-b', position=[4.2,2.])
        self.assertIsNone(self.control.request)
        self.assertEqual(self.states[-1]['reason'], 'follow_reid_map_changed')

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

    def test_manual_preview_uses_the_same_fixed_recovery_goal_and_withdraws_it_on_ambiguity(self):
        self.control.manual_follow = True
        previews = []
        self.control.commands.follow_preview = lambda handle, request: previews.append(copy.deepcopy(request))
        self.start_recovery()
        self.assertIsNone(self.control.request)
        first = previews[-1]
        self.assertEqual(first['goal'], [4.5,2.])
        self.assertEqual(first['mode'], 'mapped')
        self.feed(11.8, lost=True, missing=True, associated=True)
        self.assertEqual(previews[-1]['goal_revision'],first['goal_revision'])
        self.assertGreater(previews[-1]['valid_until_s'],first['valid_until_s'])
        pauses = len(self.pauses)
        self.feed(12., ambiguous=True, associated=True)
        self.assertEqual(len(self.pauses),pauses+1)
        self.assertIsNone(self.control.follow_search_intent)

    def start_recovery(self):
        self.control.asset = asset()
        self.worker.search_factory = lambda scene, context: follow_candidates(
            scene, self.control.asset, self.control.follow.geometry, context['last'],
            planning=self.control.reference.planning, local_reid=True, loss=context['loss'],
            continuation=context['continuation'])
        self.feed(10.1, associated=True)
        self.feed(10.2, associated=True)
        self.feed(10.4, associated=True, position=[4.5, 2.], box=[0., 5., 22., 45.])
        for i in range(6):
            self.feed(10.6+.2*i, lost=True, missing=True, associated=True)
            if i < 5:
                self.assertIsNone(self.control.request)

    def test_fresh_loss_renews_same_safe_search_and_silence_expires_it(self):
        invalidations = []
        self.control.reference.invalidate = invalidations.append
        self.start_recovery()
        first = copy.deepcopy(self.control.request)
        self.assertEqual(first['goal'], [4.5, 2.])
        self.assertEqual(first['completion_policy'], 'goal')
        for i in range(26):
            stamp=round(11.8+.2*i, 2)
            self.feed(stamp, lost=True, missing=True, associated=True, vehicle=[2.+i*.08, 2.])
            renewed = self.control.request
            self.assertEqual(first['goal_revision'], renewed['goal_revision'])
            self.assertEqual(first['goal'], renewed['goal'])
        self.assertGreater(renewed['valid_until_s'], first['valid_until_s']+4.)
        self.assertEqual(invalidations, ['follow_search_goal'])
        self.control._update_follow(renewed['valid_until_s']+.01)
        self.assertIsNone(self.control.request)
        self.assertEqual(self.states[-1]['reason'], 'follow_reid_search_observation_expired')

    def test_recovery_pauses_after_new_endpoint_occupancy(self):
        self.start_recovery()
        self.feed(11.8, lost=True, missing=True, associated=True, occupied=(20, 45), apply=False)
        with patch.object(self.worker, 'poll', return_value=None):
            self.control._update_follow(11.8)
        self.assertIsNone(self.control.request)
        self.assertEqual(self.states[-1]['reason'], 'follow_last_position_currently_occupied')

    def test_recovery_arrival_waits_and_new_visual_confirmation_resumes_follow(self):
        self.start_recovery()
        self.feed(11.8, lost=True, missing=True, associated=True, vehicle=[4.48, 2.])
        self.assertIsNone(self.control.request)
        self.feed(12., associated=True, position=[4.8, 2.], vehicle=[4.48, 2.])
        self.feed(12.2, associated=True, position=[5., 2.], vehicle=[4.48, 2.])
        self.assertEqual(self.states[-1]['status'], 'running')
        self.assertEqual(self.control.request['completion_policy'], 'continuous')

    def test_recovery_turn_uses_observed_exit_direction_then_renews_in_place(self):
        self.control.asset = asset()
        self.worker.search_factory = lambda scene, context: follow_candidates(
            scene, self.control.asset, self.control.follow.geometry, context['last'],
            planning=self.control.reference.planning, local_reid=True, loss=context['loss'],
            continuation=context['continuation'])
        self.feed(10.1, associated=True)
        self.feed(10.2, associated=True)
        self.feed(10.4, associated=True, position=[4.25, 2.])
        self.feed(10.6, associated=True, position=[4.25, 2.22], box=[31., 5., 51., 45.])
        self.feed(10.8, associated=True, position=[4.25, 2.45], box=[39., 5., 59., 45.])
        for i in range(6):
            self.feed(round(11.+.2*i,2), lost=True, missing=True, associated=True)
        first = copy.deepcopy(self.control.request)
        np.testing.assert_allclose(first['goal'],[4.25,2.45,np.pi/2])
        self.feed(12.2, lost=True, missing=True, associated=True, vehicle=[4.25,2.45])
        self.assertEqual(first['goal'],self.control.request['goal'])
        self.assertEqual(first['goal_revision'],self.control.request['goal_revision'])
        self.assertGreater(self.control.request['valid_until_s'],first['valid_until_s'])
