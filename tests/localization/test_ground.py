"""Ground height estimation and slope priors."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from perception.environment.layers import GridSnapshot, load_config
from perception.environment.offline_ground import scan_ground
from perception.mapping_localization import ground_constraints as constraints
from perception.mapping_localization.context import pose_matrix
from perception.mapping_localization.level_map import floor_rotation, transform_row
from perception.mapping_localization.surveyed_slope import bind_surveyed_slopes


class LevelMapTests(unittest.TestCase):
    def test_robust_floor_fit_and_rigid_pose_transform(self):
        y, x = np.mgrid[:90, :90]*.1
        ground = (.03*x-.04*y+.8).astype(np.float32)
        ground[20:24, 30:34] += 2.0
        rotation, report = floor_rotation(ground, np.ones_like(ground, bool), [0, 0], .1)
        expected = np.array([-.03, .04, 1.]); expected /= np.linalg.norm(expected)
        self.assertLess(np.linalg.norm(rotation@expected-np.array([0., 0., 1.])), .002)
        self.assertLess(abs(np.linalg.det(rotation)-1), 1e-10)
        self.assertEqual(report['assumption'], 'single_approximately_horizontal_floor')
        row = {'has_map_pose': True, 'map_position': [3., 2., 1.],
               'map_quaternion_xyzw': [0., 0., 0., 1.], 'position': [9., 8., 7.]}
        after = transform_row(row, rotation)
        original = pose_matrix(row['map_position'], row['map_quaternion_xyzw'])
        changed = pose_matrix(after['map_position'], after['map_quaternion_xyzw'])
        point = np.array([.2, -.3, .4, 1.])
        np.testing.assert_allclose((changed@point)[:3], rotation@(original@point)[:3], atol=1e-8)
        self.assertEqual(after['position'], row['position'])
        self.assertEqual(row['map_position'], [3., 2., 1.])

    def test_missing_or_steep_floor_fails(self):
        ground = np.zeros((100, 100), np.float32)
        with self.assertRaisesRegex(ValueError, 'Insufficient'):
            floor_rotation(ground, np.zeros_like(ground, bool), [0, 0], .1)
        ground[:] = np.arange(100)[None, :]*.1*.3
        with self.assertRaisesRegex(ValueError, 'tilt'):
            floor_rotation(ground, np.ones_like(ground, bool), [0, 0], .1)


class SyntheticTracker:
    def __init__(self, _settings):self.observed_ground=None
    def fit(self, cloud, _sensor, _config):
        self.observed_ground=cloud
        return None,dict(status='tracked')


class OfflineGroundTests(unittest.TestCase):
    def test_conflicting_cells_withdraw_support_and_sparse_cells_remain_marked(self):
        config=load_config();config['resolution']=1.;config['ground_support_radius_m']=1.5
        grid=GridSnapshot(dict(shape=[3,3],origin_xy=[0.,0.],resolution=1.,snapshot_id='old',map_id='map'),
            dict(occupancy=np.full((3,3),-1,np.int8),ground_z=np.full((3,3),np.nan,np.float32),
                 ground_support=np.zeros((3,3),bool)))
        observations=[np.array([[.5,.5,0.],[1.5,.5,0.],[.5,1.5,0.],[1.5,1.5,.5]]),
                      np.array([[.5,.5,0.],[1.5,.5,.5]]),
                      np.array([[.5,.5,0.],[1.5,.5,.5]])]
        records=[(dict(stamp_ns=int((1+i*.25)*1e9)),dict(cloud=value)) for i,value in enumerate(observations)]
        def geometry(record,data,_timeline):
            pose=dict(session_id='s',generation=0,segment=1)
            return record['stamp_ns']/1e9,pose,None,np.eye(4),data['cloud'],None
        with patch('perception.environment.offline_ground.sampled_scan_stamps',return_value=(3,[r[0]['stamp_ns'] for r in records])), \
             patch('perception.environment.offline_ground.read_scans',return_value=iter(records)), \
             patch('perception.environment.offline_ground._scan_geometry',side_effect=geometry), \
             patch('perception.environment.offline_ground.GroundTracker',SyntheticTracker):
            result=scan_ground(grid,'unused',None,config,{'source':'synthetic'})
        self.assertTrue(result.layers['ground_support'][0,0])
        self.assertFalse(result.layers['ground_support'][0,1])
        self.assertTrue(result.layers['ground_support'][1,0])
        self.assertTrue(result.layers['ground_scan_undersampled'][1,0])
        self.assertFalse(result.layers['ground_support'][1,1])
        self.assertTrue(result.layers['ground_scan_unreliable'][1,1])
        self.assertTrue(np.isnan(result.layers['ground_z'][0,1]))
        self.assertTrue(result.layers['ground_scan_unreliable'][0,1])
        self.assertEqual(result.metadata['ground_scan_diagnostics']['conflicting_cells'],1)
        self.assertEqual(result.metadata['ground_scan_diagnostics']['undersampled_cells'],2)
        self.assertEqual(result.metadata['ground_scan_diagnostics']['contradictory_sparse_cells'],1)
        self.assertFalse(grid.layers['ground_support'].any())

    def test_neighboring_reliable_but_incompatible_surfaces_are_unknown_at_boundary(self):
        config=load_config();config['resolution']=1.;config['ground_support_radius_m']=.1
        grid=GridSnapshot(dict(shape=[1,4],origin_xy=[0.,0.],resolution=1.,snapshot_id='old',map_id='map'),
            dict(occupancy=np.full((1,4),-1,np.int8),ground_z=np.full((1,4),np.nan,np.float32),
                 ground_support=np.zeros((1,4),bool)))
        observations=[np.array([[.5,.5,0.],[1.5,.5,.4],[3.5,.5,0.]]) for _ in range(3)]
        records=[(dict(stamp_ns=int((1+i*.25)*1e9)),dict(cloud=value)) for i,value in enumerate(observations)]
        def geometry(record,data,_timeline):
            return record['stamp_ns']/1e9,dict(session_id='s',generation=0,segment=1),None,np.eye(4),data['cloud'],None
        with patch('perception.environment.offline_ground.sampled_scan_stamps',return_value=(3,[r[0]['stamp_ns'] for r in records])), \
             patch('perception.environment.offline_ground.read_scans',return_value=iter(records)), \
             patch('perception.environment.offline_ground._scan_geometry',side_effect=geometry), \
             patch('perception.environment.offline_ground.GroundTracker',SyntheticTracker):
            result=scan_ground(grid,'unused',None,config,{'source':'synthetic'})
        self.assertFalse(result.layers['ground_support'][0,:2].any())
        self.assertTrue(result.layers['ground_support'][0,3])
        self.assertTrue(result.layers['ground_scan_unreliable'][0,:2].all())
        self.assertEqual(result.metadata['ground_scan_diagnostics']['discontinuous_cells'],2)


class GroundConstraintsTests(unittest.TestCase):
    @staticmethod
    def floor(gradient=0., step=0.):
        x = (np.arange(80)+.5)*.05
        z = np.broadcast_to(gradient*x+step*(x >= .5), (80, len(x)))
        return SimpleNamespace(layers=dict(ground_z=z, ground_support=np.ones_like(z, dtype=bool)),
                               metadata=dict(origin_xy=[0., 0.], resolution=.05))

    @staticmethod
    def view(index, x, y, z):
        return (*np.floor(np.array([x, y])/constraints.CELL_M), index, x, y, z)

    def test_reversed_ramp_traversal_corrects_drift_and_retains_grade(self):
        ramp_x = np.linspace(.36, 3.36, 11)
        trajectory_x = np.r_[ramp_x, ramp_x[::-1]]
        times = np.arange(len(trajectory_x))*8.
        gradient = .14
        drift = .065*np.sin(times/39.)
        poses = np.column_stack((times, trajectory_x, np.full_like(times, .75),
                                 1+gradient*trajectory_x+drift))
        views = []
        for index, error in enumerate(drift):
            for x in ramp_x+(.015 if index % 2 == 0 else -.015):
                for y in [.55, 1.15, 1.75]:
                    views.append(self.view(index, x, y, gradient*x+error))
        pairs = constraints.match_views(np.asarray(views), times, self.floor(gradient=gradient))
        revisits = constraints.revisit_pairs(poses)
        for options, max_drift, max_grade_error in (({}, .002, .002),
                                                    ({'increment_prior_sigma_m': .07}, .004, .004)):
            with self.subTest(prior=options):
                correction, _ = constraints.solve_offsets(poses, pairs, revisits, **options)
                self.assertLess(np.std(drift+correction), max_drift)
                corrected_z = poses[:, 3]+correction
                for x, z in ((ramp_x, corrected_z[:11]), (ramp_x[::-1], corrected_z[11:])):
                    self.assertAlmostEqual(np.polyfit(x, z, 1)[0], gradient, delta=max_grade_error)

    def test_rejects_distinct_views_near_steep_or_unsupported_cells(self):
        steep = self.floor(gradient=.4)
        views = np.array([self.view(0, .41, .5, .164), self.view(1, .45, .5, .180)])
        times = np.array([0., 90.])
        self.assertFalse(len(constraints.match_views(views, times, steep)))
        unknown = self.floor()
        unknown.layers['ground_support'][10, 9] = False
        self.assertFalse(len(constraints.match_views(views, times, unknown)))


class SurveyedSlopePriorTests(unittest.TestCase):
    def setUp(self):
        resolution = .1
        y, x = (np.indices((60, 20)) + .5) * resolution
        self.prior = SimpleNamespace(resolution=resolution, origin=np.array([0., 0.]),
                                     floor=.06*y, measured=np.ones(x.shape, bool),
                                     dates=np.full(x.shape, 21.5))
        self.config = {'roll': dict(mapFrame='map', localizationMode=True, localizationVerticalPriorTimeConstant=1.2,
                                    saveKeyframeMapDirectory='/tmp/map/keyframes')}
        self.asset = SimpleNamespace(flat_prior=self.prior,
                                     ramp_polygons=[np.array([[0., 0.], [2., 0.], [2., 6.], [0., 6.]])],
                                     snapshot=SimpleNamespace(metadata={'frame_id': 'map'}),
                                     manifest={'source': {'map_fingerprint': {'map': 'matching'}}})

    def test_requires_matching_map_identity(self):
        with patch('perception.mapping_localization.surveyed_slope.map_fingerprint',
                   return_value={'map': 'matching'}):
            bind_surveyed_slopes(self.config, self.asset)
        slope, = self.config['roll']['localizationSlopePatches']
        np.testing.assert_array_equal(slope['polygon_xy'], self.asset.ramp_polygons[0])
        region = np.array(slope['gravity_polygon_xy'])
        np.testing.assert_allclose(region.min(axis=0), [-.5, -1.], atol=1e-5)
        np.testing.assert_allclose(region.max(axis=0), [2.5, 7.], atol=1e-5)
        np.testing.assert_allclose(slope['gradient'], [0., .06], atol=1e-12)
        self.assertEqual(slope['measured_through_s'], 21.5)
        self.assertEqual(self.config['roll']['localizationVerticalPriorTimeConstant'], 1.2)
        with patch('perception.mapping_localization.surveyed_slope.map_fingerprint',
                   return_value={'map': 'other'}):
            bind_surveyed_slopes(self.config, self.asset)
        self.assertNotIn('localizationSlopePatches', self.config['roll'])
        self.asset.snapshot.metadata['frame_id'] = 'other_floor'
        with patch('perception.mapping_localization.surveyed_slope.map_fingerprint',
                   return_value={'map': 'matching'}):
            bind_surveyed_slopes(self.config, self.asset)
        self.assertNotIn('localizationSlopePatches', self.config['roll'])

    def test_rejects_flat_sparse_and_discontinuous_floor(self):
        floor = self.prior.floor.copy()
        with patch('perception.mapping_localization.surveyed_slope.map_fingerprint',
                   return_value={'map': 'matching'}):
            self.prior.floor[:] = 0.
            bind_surveyed_slopes(self.config, self.asset)
            self.assertNotIn('localizationSlopePatches', self.config['roll'])
            self.prior.floor[30:] = .3
            bind_surveyed_slopes(self.config, self.asset)
            self.assertNotIn('localizationSlopePatches', self.config['roll'])
            self.prior.floor[:] = floor
            self.prior.measured[10:] = False
            bind_surveyed_slopes(self.config, self.asset)
            self.assertNotIn('localizationSlopePatches', self.config['roll'])
            self.prior.measured[-5:] = True
            bind_surveyed_slopes(self.config, self.asset)
            self.assertNotIn('localizationSlopePatches', self.config['roll'])
