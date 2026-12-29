"""Identity continuity, re-identification and search after target loss."""

import copy
import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from decision.osnet.reid import FollowReid, OsnetEmbedder
from navigation.planning.continuity import reference_envelope
from navigation.planning.footprint import VehicleGeometry, swept_check
from navigation.planning.inputs import load_config
from navigation.planning.motion import load_motion_config
from navigation.planning.planner import Planner
from navigation.search import bounds_status
from navigation.tasks import FollowTrackHistory, TaskPolicy

from tests.fixtures import POSE_SEARCH_LIBRARY
from tests.fixtures.follow import reference, scene
from tests.fixtures.navigation import FakeWorker, asset, bundle, request, square_vehicle_geometry
from tests.fixtures.reference import reference_fixture


class FollowContinuityTests(unittest.TestCase):
    def setUp(self):
        self.config=load_config()
        self.geometry=square_vehicle_geometry()
        self.history=FollowTrackHistory(self.config)

    def test_delayed_selection_and_continuous_updates_do_not_refresh_image_time(self):
        initial=scene(10.);ref=reference(initial,'follow');self.history.add(initial)
        for i in range(1,51):
            current=scene(10.+i*.1,4.+i*.02);self.history.add(current)
        policy=TaskPolicy('follow','follow',self.config,self.geometry)
        result=policy.start_continuous_follow(ref,current,self.history,now=15.)
        self.assertEqual(result['operation'],'plan')
        self.assertEqual(policy.last_visual,9.98)
        self.assertEqual(policy.response_stamp,10.)
        self.assertEqual(result['request']['completion_policy'],'continuous')
        self.assertAlmostEqual(result['request']['valid_until_s'], 15. + self.config['max_geometry_age_s'])
        ticket=policy.observe(current,pid_to_track={0:['tracker_session',7,'a']})
        with self.assertRaisesRegex(ValueError,'structured_t2'):
            policy.respond(ticket,dict(id=0,state='visible'),scene=current,now=15.)
        later=scene(15.1,5.4);self.history.add(later);updated=policy.update(later,now=15.1,history=self.history)
        self.assertEqual(updated['operation'],'plan')
        self.assertGreater(updated['request']['goal_revision'],result['request']['goal_revision'])
        self.assertFalse(updated['task_completed'])

    def test_person_waits_for_selection_then_starts_walking(self):
        initial=scene(10.,velocity=(0.,0.,0.));ref=reference(initial);self.history.add(initial)
        for i in range(1,51):
            current=scene(10.+i*.1,velocity=(0.,0.,0.));self.history.add(current)
        policy=TaskPolicy('f','follow',self.config,self.geometry)
        waiting=policy.start_continuous_follow(ref,current,self.history,now=15.)
        self.assertEqual(waiting['operation'],'plan')
        moving=scene(15.1,x=4.4,velocity=(.5,0.,0.));self.history.add(moving)
        following=policy.update(moving,now=15.1,history=self.history)
        self.assertEqual(following['operation'],'plan')
        self.assertGreater(following['request']['goal_revision'],waiting['request']['goal_revision'])
        self.assertEqual(policy.last_visual,9.98)

    def test_predicted_track_expires_and_cannot_resume_automatically(self):
        initial=scene(10.);self.history.add(initial);policy=TaskPolicy('f','follow',self.config,self.geometry)
        first=policy.start_continuous_follow(reference(initial),initial,self.history,now=10.)
        brief=scene(10.3,x=6.,support=10.,state='predicted')
        self.history.add(brief)
        held=policy.update(brief,now=10.3,history=self.history)['request']
        self.assertEqual(held['goal'],first['request']['goal'])
        self.assertEqual(held['goal_revision'],first['request']['goal_revision'])
        late=scene(10.9,support=10.,state='predicted')
        self.history.add(late)
        self.assertEqual(policy.update(late,now=10.9,history=self.history)['operation'],'stop')
        self.assertEqual(policy.update(scene(11.),now=11.,history=self.history)['operation'],'stop')

    def test_gap_identity_reuse_and_missing_source_refuse_start(self):
        initial=scene(10.);ref=reference(initial);self.history.add(initial)
        changed=scene(10.1,generation=8);self.history.add(changed)
        with self.assertRaisesRegex(ValueError,'continuity'):
            TaskPolicy('f','follow',self.config,self.geometry).start_continuous_follow(ref,changed,self.history,now=10.1)
        history=FollowTrackHistory(self.config);history.add(initial);later=scene(11.);history.add(later)
        with self.assertRaisesRegex(ValueError,'continuity'):
            history.validate(ref,later,now=11.)
        history=FollowTrackHistory(self.config);history.add(later)
        with self.assertRaisesRegex(ValueError,'history_unavailable'):
            history.validate(ref,later,now=11.)
        modified=copy.deepcopy(ref);modified['stamp_s']+=1
        with self.assertRaisesRegex(ValueError,'reference_invalid'):
            history.validate(modified,later,now=11.)

    def test_intermediate_track_loss_is_not_hidden_by_later_reappearance(self):
        initial=scene(10.);self.history.add(initial);policy=TaskPolicy('f','follow',self.config,self.geometry)
        policy.start_continuous_follow(reference(initial),initial,self.history,now=10.)
        missing=scene(10.1,present=False);self.history.add(missing)
        returned=scene(10.2);self.history.add(returned)
        result=policy.update(returned,now=10.2,history=self.history)
        self.assertEqual(result['reason'],'follow_track_continuity_lost')
        self.assertEqual(policy.update(returned,now=10.2,history=self.history)['operation'],'stop')

    def test_turning_cancellation_and_expiry(self):
        from navigation.planning.inputs import request_status
        initial=scene(10.);self.history.add(initial);policy=TaskPolicy('f','follow',self.config,self.geometry)
        result=policy.start_continuous_follow(reference(initial),initial,self.history,now=10.)
        self.assertIsNone(request_status(result['request'],initial,10.,'synthetic'))
        deadline = 10. + self.config['max_geometry_age_s']
        self.assertIsNone(request_status(result['request'], initial, deadline - .01, 'synthetic'))
        self.assertEqual(request_status(result['request'], initial, deadline + .01, 'synthetic'), 'request_expired')
        turning=scene(10.1,velocity=(0.,.5,0.));self.history.add(turning)
        unchanged=policy.update(turning,now=10.1,history=self.history)['request']
        self.assertEqual(unchanged['goal'],result['request']['goal'])
        self.assertEqual(unchanged['goal_revision'],result['request']['goal_revision'])
        self.assertFalse(policy.cancel()['task_completed'])
        self.assertEqual(policy.update(turning,now=10.1,history=self.history)['reason'],'task_cancelled')

    def test_close_start_and_recovery_after_predicted_gap(self):
        initial=scene(10.,x=2.4);self.history.add(initial)
        policy=TaskPolicy('f','follow',self.config,self.geometry)
        first=policy.start_continuous_follow(reference(initial),initial,self.history,now=10.)
        np.testing.assert_allclose(first['request']['goal'],[2.,2.])
        # The intervening prediction is observed by the runtime between two policy updates.
        self.history.add(scene(10.1,x=6.,support=10.,state='predicted'))
        current=scene(10.2,x=3.5,y=4.);self.history.add(current)
        recovered=policy.update(current,now=10.2,history=self.history)
        np.testing.assert_allclose(recovered['request']['goal'],[2.6,2.8])

    def test_continuous_request_uses_existing_planner_and_safety(self):
        from navigation.control.runtime import DwaNavigationControl
        from navigation.planning.reference import planning_config
        initial=scene(10.);self.history.add(initial);policy=TaskPolicy('f','follow',self.config,self.geometry)
        request=policy.start_continuous_follow(reference(initial),initial,self.history,now=10.)['request']
        config=planning_config(self.config)
        result=Planner(config,self.geometry,require_actual_start=True).query(request,scene=initial,now=10.,clock_domain='synthetic')
        self.assertEqual(result['status'],'path_found',result.get('reason'))
        envelope=reference_envelope(result,request,initial,None)
        feedback=dict(status='valid',source='synthetic',stamp_s=10.,clock_domain='synthetic',
                      local_identity=['test',0,'odom'],pose=[2,2,0],velocity=[0,0])
        control=DwaNavigationControl(config,load_motion_config(),self.geometry,simulation=True)
        outcome=control.step(request,initial,feedback,now=10.,clock_domain='synthetic',dt=.1,result=envelope)
        self.assertEqual(outcome['command']['state'],'allowed')
        self.assertFalse(outcome['goal']['task_completed'])


class LastPositionPlanningTests(unittest.TestCase):
    def setUp(self):
        self.planning = load_config()
        self.planning['algorithm'] = 'hybrid_astar'
        self.planning['pose_search']['native_library'] = str(POSE_SEARCH_LIBRARY)
        self.geometry = VehicleGeometry([[-.15,-.15],[.15,-.15],[.15,.15],[-.15,.15]], np.eye(4), source='synthetic')
        self.goal = request('mapped', goal=[4.5, 2.], goal_behavior='stop', completion_policy='goal',
                            follow_last_evidence_binding='confirmed-visual-source')

    def plan(self, scene, static):
        return Planner(self.planning,self.geometry,require_actual_start=True).query(
            self.goal, scene=scene, asset=static, now=10., clock_domain='synthetic')

    def test_wall_beyond_previous_step_requires_a_certified_detour(self):
        cells = np.zeros((60,60), dtype=np.int8)
        cells[16:28,32] = 100
        static = asset(cells)
        result = self.plan(bundle(), static)
        self.assertEqual(result['status'], 'path_found', result.get('search_attempts', result['reason']))
        np.testing.assert_allclose(result['path'][-1][:2], self.goal['goal'])
        self.assertEqual(swept_check(static.snapshot,self.geometry,result['path'],
            self.planning['safety_margin_m'],self.planning['max_path_samples'],prefix=False)['status'], 'free')
        self.assertGreater(result['path_length_m'], 2.5)

    def test_full_path_cannot_cross_unknown_and_occupied_endpoint_has_no_substitute(self):
        cells = np.zeros((60,60), dtype=np.int8)
        cells[:,38] = -1
        unknown = self.plan(bundle(np.zeros((60,35), dtype=np.int8)), asset(cells))
        self.assertNotEqual(unknown['status'], 'path_found')
        cells = np.zeros((60,60), dtype=np.int8)
        cells[20,45] = 100
        occupied = self.plan(bundle(cells), asset())
        self.assertEqual(occupied['reason'], 'goal_occupied')
        self.assertEqual(occupied['path'], [])
        self.assertNotIn('follow_goal_adjustment', occupied)

    def test_fixed_follow_goal_rejects_an_occupied_endpoint_without_relocation(self):
        self.goal.pop('follow_last_evidence_binding')
        self.goal.update(completion_policy='continuous', allow_follow_goal_adjustment=False)
        cells = np.zeros((60,60), dtype=np.int8)
        cells[20,45] = 100
        scene, static = bundle(cells), asset()
        locked = self.plan(scene, static)
        self.assertEqual(locked['reason'], 'goal_occupied')
        self.assertNotIn('follow_goal_adjustment', locked)
        self.goal.pop('allow_follow_goal_adjustment')
        self.assertGreater(self.plan(scene, static)['follow_goal_adjustment']['candidate_count'], 0)

    def test_pending_follow_goal_does_not_renew_previous_target_or_unlocked_reference(self):
        from navigation.planning.reference import ReferenceRuntime
        from navigation.planning.runtime import ReferenceQuery

        fixture = reference_fixture()
        scene, static = bundle(), asset()
        goal = request('mapped', goal=[3.3,2.], goal_behavior='stop', completion_policy='continuous',
                       valid_until_s=10.2)
        identity = ('call', ('tracker_session',7,'a'), 7)
        for new_identity, locked in ((('call', ('tracker_session',7,'b'), 7), False), (identity, True)):
            with self.subTest(locked=locked), ReferenceRuntime(
                    fixture.cfg, fixture.motion, self.geometry, worker_factory=FakeWorker) as runtime:
                self.assertTrue(runtime.update(goal,scene,None,static,now=10.,follow_key=identity))
                runtime.tick(now=10.,clock_domain='synthetic')
                job=runtime.worker.job
                query=ReferenceQuery(runtime.planning,self.geometry)
                runtime.worker.reply(query.query(job,scene,static))
                self.assertEqual(runtime.tick(now=10.,clock_domain='synthetic')['request']['goal'],goal['goal'])
                new_goal=dict(goal,goal_revision=goal['goal_revision']+1,goal=[3.5,2.],valid_until_s=10.3)
                if locked:
                    new_goal['allow_follow_goal_adjustment']=False
                self.assertTrue(runtime.update(new_goal,scene,None,static,now=10.,follow_key=new_identity,
                                               locked_follow_goal=locked))
                self.assertIsNone(runtime.tick(now=10.,clock_domain='synthetic')['request'])


class FollowSearchGeometryTests(unittest.TestCase):
    def setUp(self):
        self.geometry=square_vehicle_geometry()

    def test_independent_search_radius_checks_current_mapped_motion(self):
        from navigation.planning.continuity import goal_binding
        static=asset();request=dict(task_id='search',goal_revision=1,mode='mapped',frame_id='map',
            target_reference='base_link',goal=[2.5,2.,0.],map_snapshot_id='static-a',
            search_bounds=dict(anchor_xy_m=[2.,2.],radius_m=1.5,map_snapshot_id='static-a',loss_binding='loss'))
        self.assertIsNone(bounds_status(request,bundle(),static,load_config(),[[2.,2.,0.],[3.4,2.,0.]],margin=.05,geometry=self.geometry))
        self.assertEqual(bounds_status(request,bundle(),static,load_config(),[[2.,2.,0.],[3.48,2.,0.]],margin=.05,geometry=self.geometry),
                         'follow_search_radius_exceeded')
        modified=dict(request,search_bounds=dict(request['search_bounds'],radius_m=1.))
        self.assertNotEqual(goal_binding(request),goal_binding(modified))
        self.assertEqual(bounds_status(request,bundle(associated=False),static,load_config(),[[2.,2.,0.]],margin=0.,geometry=self.geometry),
                         'follow_search_map_association_invalid')

    def test_dwa_rejects_motion_outside_search_radius(self):
        from navigation.control.dwa import DwaController
        static=asset();scene=bundle();motion=load_motion_config();motion['collision_backend']='cpu'
        request=dict(task_id='search',request_id='r',goal_revision=1,mode='mapped',frame_id='map',
            target_reference='base_link',goal=[2.5,2.,0.],map_snapshot_id='static-a',
            search_bounds=dict(anchor_xy_m=[2.,2.],radius_m=.001,map_snapshot_id='static-a',loss_binding='loss'))
        feedback=dict(status='valid',source='synthetic',stamp_s=10.,clock_domain='synthetic',
                      local_identity=['test',0,'odom'],pose=[2.,2.,0.],velocity=[.2,0.])
        planning=load_config()
        searched=Planner(planning,self.geometry).query(request,scene=scene,asset=static,
                                                       now=10.,clock_domain='synthetic')
        bound=reference_envelope(searched,request,scene,static)
        controller=DwaController(planning,motion,self.geometry,asset=static)
        result=controller.command(request,scene,feedback,bound,now=10.,clock_domain='synthetic',dt=.1)
        self.assertGreater(result.get('rejections',{}).get('follow_search_radius_exceeded',0),0,result)
        self.assertEqual(result['velocity'],[0.,0.])


class OsnetEmbedderTest(unittest.TestCase):
    def test_gpu_chunks_keep_every_candidate_in_order(self):
        class Engine:
            max_batch_size = 2
            onnx_sha256 = 'source'
            device = 'cuda:0'
            tensorrt_version = 'test'

            def __init__(self):
                self.inputs = []

            def __call__(self, images):
                self.inputs.append(images)
                return np.repeat(images[:, 0, 0, :1], 512, axis=1)

        engine = Engine()
        with tempfile.TemporaryDirectory() as directory:
            plan = Path(directory) / 'osnet.engine'
            plan.write_bytes(b'example')
            with patch('decision.osnet.reid_trt.TensorRtOsnet', return_value=engine):
                encoder = OsnetEmbedder(plan)
        values = np.array([17, 82, 139, 198, 253], dtype=np.float32)
        crops = [Image.new('RGB', (17, 47), (int(red), 0, 0)) for red in values]
        features = encoder(crops)
        self.assertEqual(encoder.backend, 'tensorrt_cuda')
        self.assertEqual([images.shape for images in engine.inputs],
                         [(2, 3, 256, 128), (2, 3, 256, 128), (1, 3, 256, 128)])
        self.assertEqual(features.shape, (5, 512))
        self.assertEqual(features.dtype, np.float32)
        np.testing.assert_allclose(features[:, 0], (values / 255 - .485) / .229)
        self.assertEqual(encoder([]).shape, (0, 512))

    def test_engine_rejects_missing_or_mismatched_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            plan = Path(directory) / 'osnet.engine'
            plan.write_bytes(b'example')
            with self.assertRaisesRegex(ValueError, 'requires readable engine metadata'):
                OsnetEmbedder(plan)
            plan.with_suffix('.engine.json').write_text('{"engine_sha256": "wrong"}', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'metadata does not match'):
                OsnetEmbedder(plan)


class Encoder:
    def __init__(self):
        self.batches = []

    def __call__(self, crops):
        labels = [crop.getpixel((0, 0))[0] for crop in crops]
        self.batches.append(labels)
        vectors = {1: [1, 0, 0], 2: [.96, .28, 0], 3: [0, 0, 1], 4: [.8, .6, 0]}
        return np.asarray([vectors[label] for label in labels])


class FollowReidTest(unittest.TestCase):
    def setUp(self):
        self.encoder = Encoder()
        buf = io.BytesIO()
        Image.new('RGB', (24, 80), (1, 0, 0)).save(buf, format='PNG')
        crop = buf.getvalue()
        reference = dict(crop_sha256=hashlib.sha256(crop).hexdigest(), clock_domain='runtime_bag',
                         local_identity=['observer', 2, 'map'], rgb_stamp_s=1., rgb_stamp_ns=1_000_000_000)
        self.reid = FollowReid(self.encoder, crop, reference)

    def step(self, offset, items, *, scope=('observer', 2, 'map'), association_status='complete'):
        pixels = np.zeros((80, 24 * max(1, len(items)), 3), dtype=np.uint8)
        candidates = []
        positions = {}
        for i, (label, identity, lifecycle, position) in enumerate(items):
            pixels[:, i * 24:(i + 1) * 24, 0] = label
            track = None if identity is None else dict(identity=['observer', 2, identity],
                                                       lifecycle_generation=lifecycle)
            candidates.append(dict(id=i, box=[i * 24, 0, (i + 1) * 24, 80], score=.99, track=track))
            if position is not None:
                positions[i] = position
        record = dict(rgb_stamp_ns=1_000_000_000 + offset * 100_000_000,
                      clock_domain='runtime_bag', local_identity=scope, candidates=candidates,
                      association_status=association_status)
        return self.reid.step(pixels, record, track_positions=positions)

    def test_only_skip_encoding_when_all_candidates_are_unusable(self):
        pixels = np.ones((80, 48, 3), dtype=np.uint8)
        pixels[:, 24:, 0] = 4
        candidates = [dict(id=0, box=[0, 0, 24, 80], score=.2), dict(id=1, box=[24, 0, 48, 20], score=.9)]
        record = dict(rgb_stamp_ns=1_100_000_000, clock_domain='runtime_bag', local_identity=['observer', 2, 'map'],
                      candidates=candidates, association_status='complete')
        self.assertEqual(self.reid.step(pixels, record, track_positions={})['reason'], 'appearance_low_quality')
        self.assertEqual(self.encoder.batches, [[1]])
        candidates[1]['box'][-1] = 80
        record['rgb_stamp_ns'] += 100_000_000
        result = self.reid.step(pixels, record, track_positions={})
        self.assertEqual((result['reason'], result['best_candidate_id']), ('appearance_low_quality', 0))
        self.assertEqual(self.encoder.batches[-1], [1, 4])

    def test_rank_all_people_and_reject_unassociated_best_or_close_competition(self):
        runner_up = (4, 'a', 1, (0., 0.))
        similarly_dressed = (2, 'a', 1, (0., 0.))
        unassociated = (1, None, None, None)
        result = self.step(1, [runner_up, unassociated])
        self.assertEqual(self.encoder.batches, [[1], [4, 1]])
        self.assertEqual(result['reason'], 'appearance_without_track')
        self.assertIsNone(result['identity'])
        self.assertIsNone(result['candidate_id'])
        self.assertEqual(result['best_candidate_id'], 1)
        self.assertEqual(result['second_candidate_id'], 0)
        result = self.step(2, [similarly_dressed, unassociated])
        self.assertEqual(result['reason'], 'appearance_ambiguous')

    def test_unavailable_association_never_yields_identity(self):
        strong = (1, 'a', 1, (0., 0.))
        weak = (3, 'b', 1, (0., 0.))
        for offset, items in enumerate(([], [strong], [weak]), 1):
            result = self.step(offset, items, association_status='pose_unavailable')
            self.assertIsNone(result['identity'])

    def test_recovery_needs_a_new_source_and_same_exact_lifecycle(self):
        a = (1, 'a', 1, (0., 0.))
        b = (1, 'b', 2, (.5, 0.))
        recycled_b = (1, 'b', 3, (.5, 0.))
        self.assertEqual(self.step(1, [a])['reason'], 'awaiting_confirmation')
        self.assertEqual(self.step(1, [a])['reason'], 'source_not_new')
        self.assertEqual(self.step(2, [a])['status'], 'recovered')
        self.assertEqual(self.step(3, [a])['status'], 'same')
        self.assertEqual(self.step(4, [])['reason'], 'no_detections')
        self.assertEqual(self.step(5, [b])['reason'], 'awaiting_confirmation')
        self.assertEqual(self.step(6, [recycled_b])['confirmation_count'], 1)
        result = self.step(7, [recycled_b])
        self.assertEqual(result['status'], 'recovered')
        self.assertEqual(result['identity'], ['observer', 2, 'b'])
        self.assertEqual(result['lifecycle_generation'], 3)

    def test_missing_input_time_gap_scope_and_position_reset_continuity(self):
        a = (1, 'a', 1, (0., 0.))
        far = (1, 'b', 2, (10., 0.))
        self.step(1, [a])
        self.step(2, [a])
        self.assertEqual(self.step(3, [far])['reason'], 'position_inconsistent')
        self.assertEqual(self.step(4, [a])['confirmation_count'], 1)
        self.assertEqual(self.step(5, [a], scope=('observer', 3, 'map'))['reason'], 'source_scope_changed')
        self.assertEqual(self.step(6, [a])['confirmation_count'], 1)
        self.reid.interrupt()
        self.assertEqual(self.step(7, [a])['confirmation_count'], 1)
        self.assertEqual(self.step(18, [a])['confirmation_count'], 1)

    def test_gallery_preserves_original_and_excludes_ambiguous_observations(self):
        a = (1, 'a', 1, (0., 0.))
        hard_negative = (2, 'b', 1, (0., 0.))
        original = self.reid.anchor.copy()
        for offset in range(1, 5):
            self.step(offset, [a, hard_negative])
        self.assertEqual(len(self.reid.gallery), 0)
        for offset in range(5, 30):
            self.step(offset, [(4, 'a', 1, (0.,0.))])
        self.assertEqual(len(self.reid.gallery), 1)
        self.assertFalse(self.reid.gallery[0].flags.writeable)
        np.testing.assert_equal(self.reid.anchor, original)
        self.assertFalse(self.reid.anchor.flags.writeable)
        result = self.step(30, [(3, 'b', 1, (.5, 0.))])
        self.assertEqual(result['reason'], 'below_similarity')
        self.assertIsNone(result['candidate_id'])
