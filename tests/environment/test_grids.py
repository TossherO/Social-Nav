"""Pose association, grid construction and use of recorded maps."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import yaml

from decision.agent.tools.environment import query_environment
from decision.vlm.environment_inputs import prepare_environment_context
from perception.environment.context import layer_binding
from perception.environment.geometry import interpolate_origins
from perception.environment.layers import GridSnapshot, load_config
from perception.environment.maps import static_geometry
from perception.environment.occupancy import OccupancyTree
from perception.environment.poses import PoseTimeline
from perception.environment.storage import StaticEnvironmentMap, content_hash, export_map_server_grid
from perception.mapping_localization.context import LocalizationContext
from perception.mapping_localization.results import read_pcd

from tests.fixtures.scenes import match, pose, snapshot as historical_grid


class AssociationTests(unittest.TestCase):
    def test_frozen_match_binding_is_checked_once_without_trusting_caller_cache(self):
        from perception.mapping_localization.context import pose_matrix
        context=LocalizationContext('roll_fast_lio',confirm_matches=1)
        context.update(pose(1))
        measured=match(1);measured['_local_binding']=True
        context.add_match(measured)
        measured['position'][0]=99;measured['map_position'][0]=99
        with patch('perception.mapping_localization.context.pose_matrix',wraps=pose_matrix) as compute:
            for stamp in (1.1,1.2,1.3):
                row,binding=context.update(pose(stamp))
                self.assertTrue(binding['valid'])
                self.assertAlmostEqual(row['map_matrix'][0,3],stamp+20)
            calls=[c for c in compute.call_args_list if c.args[0]==[1,0,0]]
            self.assertEqual(len(calls),1)
        wrong=match(1.3);wrong.update(position=[99,0,0],_local_binding=True)
        context.add_match(wrong)
        self.assertEqual(context.update(pose(1.4))[1]['measurement_stamp_s'],1)
        self.assertFalse(context.update(pose(1.5))[1]['valid'])

    def test_map_loss_retains_continuous_pose_and_reassociation_does_not_reset_local_identity(self):
        context = LocalizationContext('roll_fast_lio',requires_map=True,allow_local_only=True)
        for stamp in [1,1.1]:
            context.update(pose(stamp))
            context.add_match(match(stamp))
        row,binding = context.update(pose(1.2))
        self.assertTrue(row['has_map_pose'])
        self.assertAlmostEqual(binding['measurement_stamp_s'],1.1)
        self.assertAlmostEqual(row['map_matrix'][0,3],21.2)
        context.add_match(match(1.2,health=2))
        row,binding = context.update(pose(1.3))
        self.assertEqual((row['health'],binding['status'],row['has_map_pose']),(0,'LOCAL_ONLY',False))
        for stamp in [1.3,1.4]:
            if stamp == 1.4:
                context.update(pose(stamp))
            context.add_match(match(stamp,generation=1))
        row,binding = context.update(pose(1.5))
        self.assertEqual((row['session_id'],row['generation']),('front',0))
        self.assertTrue(binding['valid'])
        self.assertEqual(binding['association_generation'],1)

    def test_retired_sessions_duplicates_and_mismatched_pose_binding(self):
        context = LocalizationContext('roll_fast_lio',allow_local_only=True,confirm_matches=1)
        context.update(pose(1))
        wrong = match(1); wrong['position']=[99,0,0]
        context.add_match(wrong)
        self.assertFalse(context.update(pose(1.1))[1]['valid'])
        self.assertIsNone(context.update(pose(1.1)))
        context.update(pose(2,session='new'))
        self.assertIsNone(context.update(pose(2.1)))
        context.add_match(match(2))
        self.assertFalse(context.update(pose(2.1,session='new'))[1]['valid'])


class GeometryTests(unittest.TestCase):
    def test_moving_ray_origins_are_causal_and_never_extrapolated_across_a_gap(self):
        times=np.array([0,50,100.])
        samples=[(1.,[0,0,0]),(1.1,[.1,0,0])]
        origins=interpolate_origins(times,1.1,samples,.2)
        np.testing.assert_allclose(origins[:,0],[0,.05,.1],atol=1e-6)
        # RS organized firings can precede point zero. A reference shift must
        # not change physical ray origins or discard the whole scan.
        np.testing.assert_allclose(interpolate_origins(times-.53,1.1,samples,.2),origins,atol=1e-6)
        for selection in ([0, 1], [1], [1, 2]):
            retained = interpolate_origins(times[selection], 1.1, samples, .2,
                                          source_offset_bounds_ms=(0, 100))
            np.testing.assert_array_equal(retained, origins[selection])
        self.assertIsNone(interpolate_origins(times,1.,samples,.2))
        self.assertIsNone(interpolate_origins(times,1.3,[(1.,[0,0,0]),(1.3,[.3,0,0])],.2))
        self.assertIsNone(interpolate_origins([0,0],1.1,samples,.2))

    def test_native_hit_wins_over_free_ray_and_expiration_returns_unknown(self):
        config=load_config()
        tree=OccupancyTree(.15)
        self.addCleanup(tree.close)
        bounds=np.array([-3,-3,-3,3,3,3],float)
        cloud=np.array([[1.05,0,0],[2.05,0,0]],np.float32)
        voxels=tree.update(cloud,[0,0,0],bounds,1,config,rays=True)
        closest=np.argmin(np.linalg.norm(voxels[:,:3]-cloud[0],axis=1))
        self.assertGreater(voxels[closest,3],.65)
        empty=tree.update(np.empty((0,3)),[0,0,0],bounds,2+config['voxel_ttl_s'],config,rays=False)
        self.assertEqual(len(empty),0)


class ConsumerTests(unittest.TestCase):

    def test_immutable_layers_preserve_binding_and_detach_writable_source(self):
        current = historical_grid()
        source = current.layers['occupancy']
        expected = layer_binding(current)
        immutable = current.with_immutable_layers()
        self.assertEqual(layer_binding(immutable), expected)
        self.assertIsNotNone(immutable._binding_cache)
        with self.assertRaises(ValueError):
            immutable.layers['occupancy'].flags.writeable = True
        source[0, 0] = 100
        self.assertNotEqual(layer_binding(current), expected)
        self.assertEqual(layer_binding(immutable), expected)
        immutable.metadata['stamp_s'] += 0.1
        self.assertNotEqual(layer_binding(immutable), expected)

    def context(self, current, rgb_stamp_s=9.9):
        return prepare_environment_context(current,np.zeros((20,30,3),np.uint8),
            rgb_stamp_s=rgb_stamp_s,as_of=10.,observation_id='camera_observation',clock_domain='synthetic',
            rgb_reference=dict(kind='synthetic'))

    def test_context_is_source_bound_and_rejects_future_stale_or_final_map_input(self):
        current=historical_grid()
        context=self.context(current)
        self.assertEqual(context['protocol'],'environment_context')
        self.assertFalse(context['navigation_reachability_verified'])
        self.assertEqual(context['geometry']['cell_counts']['-1'],4)
        wrong=GridSnapshot(dict(current.metadata,time_scope='offline_final_prior'),current.layers)
        with self.assertRaises(ValueError):self.context(wrong)
        old=GridSnapshot(dict(current.metadata,stamp_s=8.),current.layers)
        with self.assertRaises(ValueError):self.context(old)
        with self.assertRaises(ValueError):self.context(current,10.1)
        with self.assertRaises(ValueError):self.context(current,8.)

    def test_agent_tools_preserve_unknown_and_reject_writes_and_unbound_queries(self):
        current=historical_grid()
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory);current.save(path/'layers.npz')
            manifest=dict(kind='static_environment',snapshot_id=current.metadata['snapshot_id'],frame_id='odom',
                layers_sha256=content_hash(path/'layers.npz'),
                time_scope='offline_final_prior',source={'kind':'synthetic'})
            (path/'manifest.yaml').write_text(yaml.safe_dump(manifest))
            package=StaticEnvironmentMap(path)
            try:
                req=dict(operation='query_geometry',snapshot_id=manifest['snapshot_id'],frame='odom',points=[[-.5,-.5]])
                answer=query_environment(package,req)
                self.assertEqual(answer['data'][0]['state'],'unknown')
                self.assertFalse(answer['navigation_reachability_verified'])
                with self.assertRaises(ValueError):query_environment(package,dict(req,operation='move_robot'))
                with self.assertRaises(KeyError):query_environment(package,dict(req,snapshot_id='other'))
                with self.assertRaises(ValueError):query_environment(package,dict(req,frame='map'))
            finally:package.close()


def timeline_pose(stamp, *, x=0., health=0, session='local'):
    return dict(stamp_s=stamp, position=[x, 0, 0], quaternion_xyzw=[0, 0, 0, 1],
                session_id=session, generation=0, frame_id='odom', health=health)


class PoseTimelineTests(unittest.TestCase):
    def test_pose_queries_are_causal_do_not_bridge_failures_and_bind_final_corrections(self):
        settings = load_config()['poses']
        rows = [timeline_pose(1), timeline_pose(1.1, x=.1), timeline_pose(1.2, health=2), timeline_pose(1.3, x=.3), timeline_pose(1.4, x=.4)]
        keys = np.array([[1, 10, 0, 0, 0, 0, 0, 0, 0], [1.4, 12, 0, 0, 0, 0, 0, 1, 0]])
        timeline = PoseTimeline(rows, settings, keys)
        self.assertIsNone(timeline.at(.99))
        chosen = timeline.at(1.15)
        self.assertAlmostEqual(chosen['pose_stamp_s'], 1.1)
        self.assertAlmostEqual(chosen['world_from_lidar'][0][3], 10.1)
        self.assertEqual(chosen['final_keyframe'], 0)
        self.assertIsNone(timeline.at(1.25))
        self.assertIsNone(timeline.at(1.35))  # New valid segment has no final anchor yet.
        self.assertEqual(timeline.at(1.4)['final_keyframe'], 1)
        self.assertIsNone(timeline.at(2.))

    def test_local_pose_lookup_does_not_invent_a_map(self):
        timeline = PoseTimeline([timeline_pose(1), timeline_pose(1.1)], load_config()['poses'])
        row = timeline.at(1.15)
        self.assertEqual(row['pose_source'], 'recorded_local_pose')
        self.assertIsNone(row['final_keyframe'])
        self.assertEqual(row['local_frame'], 'odom')
        with self.assertRaises(ValueError):
            PoseTimeline([timeline_pose(1), timeline_pose(1)], load_config()['poses'])


class StaticMapTests(unittest.TestCase):

    def test_ground_relative_projection_filters_height_and_keeps_unsupported_points(self):
        from perception.environment.projection import ground_relative_projection
        config = load_config()
        config.update(resolution=.1, min_obstacle_height_m=.12, max_height_m=1.8)
        # Each pair survives the 3-D neighbor filter. The last column has no
        # reliable ground estimate and must retain its endpoint as occupied.
        cloud = np.array([[.05,.05,0], [.051,.05,0], [.15,.05,.5], [.151,.05,.5],
                          [.25,.05,2.8], [.251,.05,2.8], [.35,.05,2.8], [.351,.05,2.8]], np.float32)
        floor = np.array([[0., 0., 0., np.nan, 0.]], np.float32)
        base = GridSnapshot(dict(shape=[1,5], origin_xy=[0.,0.], resolution=.1, snapshot_id='base'),
            dict(ground_z=floor, ground_support=np.isfinite(floor),
                 obstacle_min_z=np.full((1,5),np.nan), obstacle_max_z=np.full((1,5),np.nan)))
        with patch('perception.environment.projection.static_geometry', return_value=base):
            result = ground_relative_projection(cloud, [[0,0,1]], config, map_id='test', frame='map',
                                                stamp=1., radius=.02, min_neighbors=1)
        np.testing.assert_array_equal(result.layers['occupancy'], [[0,100,0,100,0]])
        np.testing.assert_array_equal(result.layers['assumed_free'], result.layers['occupancy']==0)
        self.assertEqual(result.metadata['projection_counts']['missing_ground_points'], 2)
        self.assertEqual(result.metadata['projection_counts']['height_band_points'], 2)
        self.assertTrue(np.isnan(result.layers['last_observed']).all())
        self.assertFalse(result.metadata['free_space_supported'])
        with self.assertRaises(ValueError):
            ground_relative_projection(cloud, [[0,0,1]], config, map_id='test', frame='map',
                                       stamp=1., height_min=.9, height_max=.2)

    def geometry(self):
        config = load_config()
        axis = np.arange(-2.5, 2.5, .15)
        x, y = np.meshgrid(axis, axis)
        ground = np.c_[x.ravel(), y.ravel(), np.full(x.size, -1.)]
        wall = np.c_[np.full(30, 1.5), np.linspace(-1, 1, 30), np.linspace(-.85, .7, 30)]
        points = np.r_[ground, wall].astype(np.float32)
        return static_geometry(points, [[0, 0, 0]], config, map_id='prior', frame='map', stamp=10)

    def test_budget_rejection_cannot_silently_discard_obstacles(self):
        config = load_config(); config['static']['max_cells'] = 4
        with self.assertRaises(ValueError):
            static_geometry([[0, 0, -1], [2, 2, -1]], [[0, 0, 0]], config,
                            map_id='prior', frame='map', stamp=1)
        with tempfile.TemporaryDirectory() as directory:
            pcd = Path(directory)/'large.pcd'
            pcd.write_text('FIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\nPOINTS 9\nDATA binary\n')
            with self.assertRaises(ValueError):
                read_pcd(pcd, 4, strict=True)

    def test_standard_navigation_export_preserves_unknown_and_row_orientation(self):
        snapshot = self.geometry()
        with tempfile.TemporaryDirectory() as directory:
            export_map_server_grid(snapshot, directory)
            path = Path(directory)
            pixels = (path/'map.pgm').read_bytes().split(b'\n', 3)[3]
            original = snapshot.layers['occupancy']
            expected = np.flipud(np.where(original == -1, 205, np.where(original == 100, 0, 254))).astype(np.uint8)
            self.assertEqual(pixels, expected.tobytes())
            self.assertEqual(yaml.safe_load((path/'map.yaml').read_text())['origin'], [*snapshot.metadata['origin_xy'], 0.])
            with self.assertRaises(FileExistsError):
                export_map_server_grid(snapshot, directory)
