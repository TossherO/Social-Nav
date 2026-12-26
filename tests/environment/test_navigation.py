"""Navigation geometry and alignment with a prior map."""

import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

from navigation.planning.continuity import reference_envelope
from navigation.planning.inputs import scene_status
from navigation.planning.planner import Planner
from perception.environment.layers import GridSnapshot, load_config
from perception.environment.navigation import navigation_geometry
from perception.environment.prior import StaticPriorView, map_digest
from perception.environment.scene import SceneInputs, assemble_scene
from perception.environment.storage import content_hash

from tests.fixtures.maps import historical_support, observation, prior_asset, scene
from tests.fixtures.navigation import FakeWorker, dwa_inputs, shadow_inputs
from tests.fixtures.scenes import person, rgb, snapshot, wire_grid_layers


class NavigationConsumerTests(unittest.TestCase):
    def setUp(self):
        self.prior = prior_asset()

    @staticmethod
    def apply(raw, prior, **options):
        return historical_support(raw, prior, **options)

    def unknown(self):
        cells = np.zeros((60, 60), np.int8); cells[18:23, 18:23] = -1
        return cells

    def test_retrospective_fixed_map_requires_opt_in_and_bag_clock(self):
        raw = observation(self.unknown())
        legacy = self.apply(raw, self.prior)
        self.assertNotIn('replay_fixed_map', legacy.metadata['navigation_fusion'])
        navigation_geometry(scene(legacy, clock_domain='runtime_live'), asset=self.prior, check_asset=True)
        self.prior.snapshot.layers['last_observed'].fill(12.)
        strict = self.apply(raw, self.prior)
        self.assertNotIn('navigation_fusion', strict.metadata)
        self.assertEqual(navigation_geometry(scene(strict, clock_domain='runtime_bag')).layers['occupancy'][20, 20], -1)

        result = self.apply(raw, self.prior, replay_fixed_map=True)
        proof = result.metadata['navigation_fusion']
        self.assertIs(proof['replay_fixed_map'], True)
        self.assertEqual(proof['floor_reference']['source_stamp_s'], 12.)
        self.assertEqual(result.layers['navigation_source'][20, 20], 3)
        self.assertEqual(result.layers['navigation_source_stamp'][20, 20], 12.)
        self.assertEqual(result.layers['last_observed'][20, 20], 10.)
        current = scene(result, clock_domain='runtime_bag')
        current.verify()
        view = navigation_geometry(current, asset=self.prior, check_asset=True)
        self.assertEqual(view.layers['occupancy'][20, 20], 0)
        with self.assertRaisesRegex(ValueError, 'navigation_prior_future_or_stale'):
            navigation_geometry(current, now=11., asset=self.prior, check_asset=True)
        with self.assertRaisesRegex(ValueError, 'navigation_fixed_map_replay_policy_mismatch'):
            navigation_geometry(scene(result, clock_domain='synthetic'))
        current.record['clock_domain'] = 'runtime_live'
        with self.assertRaisesRegex(ValueError, 'navigation_fixed_map_replay_policy_mismatch'):
            navigation_geometry(current, asset=self.prior, check_asset=True)

    def test_cached_verification_rechecks_age_geometry_and_asset_bytes(self):
        from unittest.mock import patch
        import perception.environment.support as module
        current=scene(self.apply(observation(self.unknown()),self.prior))
        with patch.object(module,'static_support',wraps=module.static_support) as support:
            navigation_geometry(current,now=10.,asset=self.prior,check_asset=True)
            calls=support.call_count
            self.assertGreater(calls,0)
            navigation_geometry(current,now=10.01,asset=self.prior,check_asset=True)
            self.assertEqual(support.call_count,calls)
        with self.assertRaisesRegex(ValueError,'stale'):
            navigation_geometry(current,now=20.,asset=self.prior,check_asset=True)
        self.prior.snapshot.layers['occupancy'][20,20]=100
        with self.assertRaises(ValueError):navigation_geometry(current,now=10.,asset=self.prior,check_asset=True)
        current.geometry.layers['navigation_occupancy'].flags.writeable=True
        current.geometry.layers['navigation_occupancy'][20,20]=100
        with self.assertRaises(ValueError):current.verify()

    def test_safety_uses_pose_arriving_during_first_static_support_check(self):
        from unittest.mock import patch
        from navigation.safety.shadow import ShadowSafety
        from perception.environment import support

        fixture = shadow_inputs()
        fixture.geometry.assumed = False
        motion = dict(fixture.motion, parameters_assumed=False,
                      execution_max_longitudinal_speed_mps=fixture.motion['max_forward_mps'],
                      execution_max_angular_rps=fixture.motion['max_angular_rps'])
        safety = ShadowSafety(fixture.config, motion, fixture.geometry, clock_domain='runtime_live',
                              asset=self.prior, execution=True)
        snapshot = self.apply(observation(self.unknown()), self.prior)
        safety.push_grid(snapshot, mono=1.)
        for row in fixture.rows:
            safety.push_state(row, mono=1.)
        newest = dict(fixture.rows[-1], stamp_s=10.1)
        verify = support.verify

        def pose_arrives(*args, **kwargs):
            safety.push_state(newest, mono=1.1)
            return verify(*args, **kwargs)

        with patch.object(support, 'verify', side_effect=pose_arrives) as checked:
            current, _, rows, _, received = safety._current_scene()
            # Reuse the spatial check with its original observation and expiry.
            navigation_geometry(current, now=10.1, asset=self.prior, check_asset=True)
            checked.assert_called_once()
        self.assertEqual(rows[-1], newest)
        self.assertEqual(received, 1.1)
        with self.assertRaisesRegex(ValueError, 'navigation_prior_future_or_stale'):
            navigation_geometry(current, now=10.51, asset=self.prior, check_asset=True)

    def test_association_ages_at_consumption_and_safety_rechecks_its_asset(self):
        from navigation.safety.shadow import _association_remaining
        current = scene(self.apply(observation(self.unknown()), self.prior))
        consumer = load_config()['consumer']
        self.assertIsNone(scene_status(current, 10.45, 'synthetic', consumer))
        self.assertAlmostEqual(_association_remaining(current, 10.45), .05)
        with self.assertRaisesRegex(ValueError, 'association_expired_during_gate'):
            _association_remaining(current, 10.51)
        self.assertEqual(scene_status(current, 10.51, 'synthetic', consumer),
                         'navigation_prior_future_or_stale')
        other = prior_asset(); other.manifest['layers_sha256'] = 'different'
        with self.assertRaisesRegex(ValueError, 'asset mismatch'):
            navigation_geometry(current, asset=other, check_asset=True)
        other = prior_asset(); other.snapshot.layers['occupancy'][20, 20] = 100
        with self.assertRaisesRegex(ValueError, 'floor support absent'):
            navigation_geometry(current, asset=other, check_asset=True)

    def test_persistence_ipc_and_corrupted_priority(self):
        current = scene(self.apply(observation(self.unknown()), self.prior))
        with tempfile.TemporaryDirectory() as directory:
            current.save(directory); loaded = SceneInputs.load(directory)
            np.testing.assert_array_equal(loaded.geometry.layers['navigation_occupancy'], current.geometry.layers['navigation_occupancy'])
        from perception.environment.shared_scene import ScenePool, read_scene
        pool = ScenePool(1, 1048576); reader = pool.pool.reader()
        try:
            description = pool.publish(current, 'reference'); loaded = read_scene(reader, description)
            navigation_geometry(loaded, asset=self.prior, check_asset=True)
            del loaded; pool.release(description, 'reference')
        finally:
            reader.close(); pool.close()
        bad = copy.deepcopy(current.geometry)
        bad.layers['navigation_source'].flags.writeable = True
        bad.layers['navigation_source'][20, 20] = 1
        with self.assertRaisesRegex(ValueError, 'obstacle/source policy'):
            scene(bad).verify()

    def test_invalid_grid_and_navigation_codes_remain_rejected(self):
        from navigation.planning.inputs import validate_grid
        from perception.environment.support import verify
        invalid = observation()
        invalid.layers['occupancy'][0, 0] = 1
        with self.assertRaisesRegex(ValueError, 'Invalid environment grid'):
            validate_grid(invalid)
        current = scene(self.apply(observation(self.unknown()), self.prior))
        for name, value in (('navigation_source', 4), ('navigation_occupancy', 1)):
            bad = copy.deepcopy(current)
            bad.geometry.layers[name].flags.writeable = True
            bad.geometry.layers[name][0, 0] = value
            with self.subTest(layer=name), self.assertRaisesRegex(ValueError, 'obstacle/source policy'):
                verify(bad)

    def test_planner_reference_dwa_and_cpu_safety_share_the_fused_geometry(self):
        from navigation.planning.reference import ReferenceRuntime
        from navigation.control.dwa import DwaController
        from navigation.safety.guard import LocalSafety
        fixture = dwa_inputs()
        cfg, motion, geometry = fixture.cfg, fixture.motion, fixture.geometry
        req, feedback = fixture.req, fixture.feedback
        current = scene(self.apply(observation(self.unknown()), self.prior))
        result = Planner(cfg, geometry).query(req, scene=current, asset=self.prior, now=10., clock_domain='synthetic')
        self.assertEqual(result['status'], 'path_found', result)
        reference = reference_envelope(result, req, current, self.prior)
        runtime = ReferenceRuntime(cfg, motion, geometry, worker_factory=FakeWorker)
        try:
            self.assertTrue(runtime.update(req, current, None, self.prior, now=10.))
            self.assertFalse(runtime.blocked)
        finally: runtime.close()
        controller = DwaController(cfg, motion, geometry, asset=self.prior)
        proposal = controller.command(req, current, feedback, reference, now=10., clock_domain='synthetic')
        self.assertEqual(proposal['status'], 'candidate', proposal)
        self.assertGreater(proposal['velocity'][0], 0.)
        safety = LocalSafety(geometry, motion, cfg['safety_margin_m'], people_settings=cfg['people'], shadow=True, asset=self.prior)
        approved = safety.gate(proposal, req, current, feedback, now=10., clock_domain='synthetic', dt=.1)
        self.assertEqual(approved['state'], 'allowed', approved)
        # Removing the asset cannot silently preserve permission from the producer.
        safety.asset = None
        self.assertEqual(safety.gate(proposal, req, current, feedback, now=10., clock_domain='synthetic', dt=.1)['state'], 'stop_request')

    def test_shadow_rejoins_fused_geometry_and_new_contact_still_stops(self):
        from navigation.control.shadow import DwaShadowController
        from navigation.safety.shadow import ShadowSafety
        fixture = dwa_inputs()
        current = scene(self.apply(observation(self.unknown()), self.prior))
        result = Planner(fixture.cfg, fixture.geometry).query(fixture.req, scene=current,
            asset=self.prior, now=10., clock_domain='synthetic')
        reference = reference_envelope(result, fixture.req, current, self.prior)
        rows = [dict(stamp_s=t, health=0, session_id='test', generation=0, frame_id='odom',
            position=[2.,2.,0.], quaternion_xyzw=[0.,0.,0.,1.]) for t in (9.7,9.8,9.9,10.)]
        control = DwaShadowController(fixture.cfg, fixture.motion, fixture.geometry, asset=self.prior)
        packet = control.step(fixture.req, current, rows, reference, now=10., clock_domain='synthetic', mono=0.)
        safety = ShadowSafety(fixture.cfg, fixture.motion, fixture.geometry, clock_domain='synthetic', asset=self.prior)
        safety.command('goal', fixture.req); safety.push_grid(current.geometry, mono=0.)
        safety.push_record(current.record)
        for row in rows: safety.push_state(row)
        safety.push_packet(packet, mono=0.)
        self.assertEqual(safety.tick(10., mono=0.)['state'], 'allowed')
        hit = self.unknown(); hit[20,20] = 100
        newer = self.apply(observation(hit, stamp=10.05), self.prior)
        safety.push_grid(newer, mono=.05); safety.push_state(dict(rows[-1], stamp_s=10.05))
        result = safety.tick(10.05, mono=.05)
        self.assertEqual(result['state'], 'stop_request', result)
        self.assertEqual(result['reason'], 'motion_sweep_occupied')

    def test_ros_wire_preserves_derived_states_source_and_historical_time(self):
        import io
        import json
        try:
            from social_nav_environment.msg import EnvironmentGrid
        except ImportError: self.skipTest('Generated ROS messages unavailable')
        from perception.environment.scene import snapshot_from_message
        raw = observation(self.unknown())
        for name in ('ground_z','obstacle_min_z','obstacle_max_z','clearance','unknown_distance'):
            raw.layers[name] = np.full((60,60), np.nan, np.float32)
        raw.layers['observed'] = raw.layers['occupancy'] != -1
        raw.layers['frontier'] = np.zeros((60,60), bool)
        fused = self.apply(raw, self.prior); meta = fused.metadata
        message = EnvironmentGrid(); message.snapshot_id = meta['snapshot_id']
        message.session_id = meta['session_id']; message.generation = meta['generation']
        message.header.frame_id = meta['frame_id']; message.header.stamp.secs = 10
        message.info.height, message.info.width = meta['shape']; message.info.resolution = meta['resolution']
        message.info.origin.position.x, message.info.origin.position.y = meta['origin_xy']
        message.metadata_json = json.dumps(meta); wire_grid_layers(message, fused.layers)
        stream = io.BytesIO(); message.serialize_numpy(stream, np)
        restored = snapshot_from_message(EnvironmentGrid().deserialize_numpy(stream.getvalue(), np))
        current = scene(restored); current.verify()
        navigation_geometry(current, asset=self.prior, check_asset=True)
        self.assertEqual(restored.layers['occupancy'][20,20], -1)
        self.assertEqual(restored.layers['navigation_occupancy'][20,20], 0)
        self.assertEqual(restored.layers['navigation_source_stamp'][20,20], 1.)


class PriorTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name)
        self.settings = load_config()['scene']
        current = snapshot()
        meta = dict(current.metadata,frame_id='map',snapshot_id='static',time_scope='offline_final_prior',
                    stamp_s=1.,geometry_status='STATIC_SCAN_OBSERVED')
        GridSnapshot(meta,current.layers).save(self.path/'layers.npz')
        self.source = {'geometry':{'sha256':'synthetic_map'}}
        manifest = dict(kind='static_environment',snapshot_id='static',frame_id='map',
            layers_sha256=content_hash(self.path/'layers.npz'),
            time_scope='offline_final_prior',source=dict(map_fingerprint=self.source))
        (self.path/'manifest.yaml').write_text(yaml.safe_dump(manifest))
        self.prior = StaticPriorView(self.path,expected_map=self.source)

    def scene(self, changes=None, local=None):
        current = local or snapshot()
        association = dict(valid=True,status='PRIOR_ASSOCIATED',stamp_s=10.,measurement_stamp_s=9.9,
            local_session_id='local',local_generation=0,local_frame='odom',map_frame='map',
            asset_fingerprint=map_digest(self.source),map_id='roll:'+map_digest(self.source),
            association_session='association',association_generation=0,map_from_local=np.eye(4).tolist())
        association.update(changes or {})
        current.metadata['association'] = association
        return assemble_scene(current,clock_domain='synthetic',settings=self.settings,rgb=rgb(),people=person())

    def test_invalid_stale_and_mismatched_lifecycle_keep_only_local_geometry(self):
        for changes in (dict(valid=False),dict(measurement_stamp_s=9.),dict(local_generation=1),
                        dict(local_frame='other'),dict(measurement_stamp_s=10.1)):
            source = self.scene(changes)
            bound = self.prior.attach(source,self.settings)
            self.assertIsNone(bound.prior_geometry)
            self.assertIs(bound.geometry,source.geometry)
            self.assertEqual(source.record.get('prior_geometry'),None)
            self.assertEqual(bound.record['people']['status'],'valid')
            bound.verify()

    def test_crop_uses_full_se3_and_clips_without_inventing_cells(self):
        current = snapshot()
        current.metadata['world_from_lidar'][2][3] = 2.
        angle = .3
        transform = np.array([[1,0,0,0],[0,np.cos(angle),-np.sin(angle),0],
                              [0,np.sin(angle),np.cos(angle),0],[0,0,0,1]])
        source = self.scene(dict(map_from_local=transform.tolist()),local=current)
        bound = self.prior.attach(source,self.settings)
        self.assertEqual(bound.record['prior_geometry']['entity_type'],'view')
        self.assertEqual(bound.prior_geometry.metadata['view_type'],'static_prior_view')
        self.assertNotIn('map_type',bound.prior_geometry.metadata)
        self.assertAlmostEqual(bound.record['prior_geometry']['map_from_lidar'][1][3],-2*np.sin(angle))
        np.testing.assert_array_equal(bound.prior_geometry.layers['occupancy'],self.prior.snapshot.layers['occupancy'])
        clipped = self.prior.attach(source,dict(self.settings,prior_max_cells=9))
        self.assertEqual(clipped.prior_geometry.layers['occupancy'].size,9)
        far = transform.copy();far[0,3] = 1000
        outside = self.prior.attach(self.scene(dict(map_from_local=far.tolist())),self.settings)
        self.assertEqual(outside.record['prior_geometry']['reason'],'outside_prior_raster')
        with self.assertRaises(ValueError):self.prior.attach(source,dict(self.settings,prior_max_cells=1))
