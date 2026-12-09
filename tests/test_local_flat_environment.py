"""Measured scan columns on a rolling local grid without a static asset."""
import unittest

import numpy as np

from perception.environment.context import query_geometry
from perception.environment.flat_map import CURRENT_HIT, LOCAL_FREE, PENDING, RETAINED
from perception.environment.layers import GridSnapshot, load_config
from perception.environment.local_flat import LocalFlatEnvironment
from perception.environment.scene import assemble_scene


class LocalFlatEnvironmentTest(unittest.TestCase):
    def setUp(self):
        self.config = load_config()
        self.config['window_m'] = 4.
        self.config['ground_tracking']['min_observations'] = 2
        self.config['dynamic']['enabled'] = False
        self.environment = LocalFlatEnvironment(self.config)
        axis = np.arange(-15, 16)*.1+.05
        x, y = np.meshgrid(axis, axis)
        self.floor = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]
        # Leave one cell under this fan with no measured floor.
        hole = np.isclose(self.floor[:, 0], .65) & np.isclose(self.floor[:, 1], .05)
        self.floor = self.floor[~hole]

    def update(self, stamp, *, heights=(), pose_x=0., pose_y=0., generation=0, floor=True, hit=False, association=None):
        pose = np.eye(4)
        pose[:3, 3] = [pose_x, pose_y, 1.]
        returns = np.asarray([[1.75, .05, z] for z in heights]).reshape(-1, 3)
        origins = np.asarray([[.05, .05, z] for z in heights]).reshape(-1, 3)
        if floor:
            returns = np.concatenate((returns, self.floor))
            origins = np.concatenate((origins, self.floor+[0., 0., 1.]))
        if hit:
            returns = np.vstack((returns, [.55, .05, .6]))
            origins = np.vstack((origins, pose[:3, 3]))
        return self.environment.update(returns-pose[:3, 3], pose, stamp, ('test', generation), frame='odom',
            association={} if association is None else association, ray_origins=origins,
            localization_source='roll_fast_lio', sensor_frame='lidar')

    @staticmethod
    def cell(grid, x=.55, y=.05, field='navigation_occupancy'):
        ix, iy = np.floor((np.asarray([x, y])-grid.metadata['origin_xy'])/grid.metadata['resolution']).astype(int)
        return grid.layers[field][iy, ix]

    def test_free_requires_measured_ground_and_all_collision_heights(self):
        warming = self.update(1.)
        self.assertEqual(warming.metadata['geometry_status'], 'GROUND_UNAVAILABLE')
        self.assertTrue((warming.layers['occupancy'] == -1).all())
        cell = query_geometry(warming, [[.55, .05]], frame='odom')[0]
        self.assertEqual((cell['state'], cell['coverage'], cell['last_observed_s']), ('unknown', None, None))
        high_only = self.update(1.1, heights=[1.77])
        self.assertTrue(self.cell(high_only, field='ground_support'))
        self.assertEqual(self.cell(high_only), -1)
        covered = self.update(1.2, heights=(.26,.54,.82,1.1,1.38))
        self.assertNotIn('map_evidence', covered.layers)
        self.assertNotIn('map_evidence_window', covered.metadata)
        self.assertEqual(self.cell(covered, field='navigation_source'), LOCAL_FREE)
        self.assertEqual(self.cell(covered, field='navigation_source_stamp'), 1.1)
        self.assertEqual(self.cell(covered, field='occupancy'), -1)
        self.assertEqual(self.cell(covered, x=.65), -1)
        self.assertFalse(self.cell(covered, x=.65, field='ground_support'))
        self.assertEqual(self.cell(covered, x=1.85, y=.05), -1)

        shifted = self.update(1.3, pose_x=.25)
        scene = assemble_scene(shifted, clock_domain='runtime_bag', settings=self.config['scene'])
        self.assertEqual(self.cell(scene.verify_navigation(check_asset=True), field='occupancy'), 0)
        self.assertEqual(self.cell(shifted, field='navigation_source_stamp'), 1.1)
        # A cached local verification cannot authorize the same snapshot against a map.
        scene.verify_navigation()
        with self.assertRaisesRegex(ValueError, 'static asset'):
            scene.verify_navigation(asset=object())

        with_hit = self.update(1.4, pose_x=.25, hit=True)
        self.assertEqual(self.cell(with_hit, field='navigation_source'), CURRENT_HIT)
        retained = self.update(1.5, pose_x=.25)
        self.assertEqual(self.cell(retained, field='navigation_source'), RETAINED)
        expired = self.update(1.8, pose_x=.25)
        self.assertEqual(self.cell(expired), -1)
        reset = self.update(1.9, pose_x=.25, generation=1)
        self.assertEqual(reset.metadata['geometry_status'], 'GROUND_UNAVAILABLE')

    def test_local_fusion_preserves_an_optional_3d_localization_association(self):
        self.update(1.)
        association = dict(status='PRIOR_ASSOCIATED', valid=True, local_session_id='test', local_generation=0,
                           stamp_s=1.1, measurement_stamp_s=1.1, map_from_local=np.eye(4).tolist())
        grid = self.update(1.1, heights=np.arange(.16, 1.78, .1), association=association)
        self.assertEqual(grid.metadata['association'], association)
        scene = assemble_scene(grid, clock_domain='runtime_bag', settings=self.config['scene'])
        self.assertEqual(scene.record['prior'], association)
        self.assertEqual(self.cell(scene.verify_navigation(check_asset=True), field='occupancy'), 0)

        layers = {name: array.copy() for name, array in grid.layers.items()}
        layers['ground_support'].fill(False)
        altered = assemble_scene(GridSnapshot(grid.metadata, layers).with_immutable_layers(),
                                 clock_domain='runtime_bag', settings=self.config['scene'])
        with self.assertRaisesRegex(ValueError, 'source policy'):
            altered.verify_navigation()

    def test_revisiting_a_long_obstacle_preserves_hit_time_and_requires_new_rays(self):
        heights = np.arange(.16, 1.78, .1)
        self.update(1.)
        initial = self.update(1.05, heights=heights)
        self.assertEqual(self.cell(initial, x=.45), 0)
        for index in range(8):
            self.update(1.1+index*.3, hit=True)
        away = self.update(3.3, pose_x=-2.)
        self.assertLess(away.metadata['origin_xy'][0]+self.config['window_m'], .55)
        returned = self.update(3.4)
        self.assertEqual(self.cell(returned, field='navigation_source'), RETAINED)
        self.assertAlmostEqual(self.cell(returned, field='navigation_source_stamp'), 3.2)
        self.assertEqual(self.cell(returned, x=.45), -1)

        self.update(3.5, pose_x=-2.)
        partial = self.update(5.3, heights=(.59,))
        self.assertEqual(self.cell(partial, field='navigation_source'), PENDING)
        self.update(5.4, pose_x=-2.)
        returned = self.update(5.5, heights=heights[-1:])
        self.assertEqual(self.cell(returned, field='navigation_source'), PENDING)
        self.assertTrue(self.cell(returned, field='obstacle_expiry_unknown'))
        self.assertTrue(np.isnan(self.cell(returned, field='navigation_source_stamp')))
        reviewed = self.update(5.6, heights=(.26,.54,.6,.82,1.1,1.38))
        self.assertFalse(self.cell(reviewed, field='obstacle_expiry_unknown'))
        self.assertEqual(self.cell(reviewed, field='navigation_source'), LOCAL_FREE)
        self.assertEqual(self.cell(reviewed, field='navigation_source_stamp'), 5.5)

    def test_generation_change_discards_long_obstacles_outside_the_window(self):
        self.update(1.)
        for index in range(8):
            self.update(1.1+index*.3, hit=True)
        self.update(3.3, pose_y=-2.)
        self.update(3.4, pose_y=-2., generation=1)
        returned = self.update(3.5, generation=1)
        self.assertEqual(returned.metadata['geometry_status'], 'OBSERVED')
        self.assertEqual(self.cell(returned), -1)
        self.assertFalse(self.cell(returned, field='obstacle_expiry_unknown'))


if __name__ == '__main__':
    unittest.main()
