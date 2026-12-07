"""Local collision columns can be cropped to the swept body without losing hazards."""
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from navigation.planning.footprint import polygon_status
from perception.environment.footprint_evidence import prepare_footprint_evidence
from perception.environment.layers import GridSnapshot, load_config
from perception.environment.scene import assemble_scene
from tests.navigation_fixtures import mapped_scan, square_vehicle_geometry, surveyed_asset


class FootprintEvidenceTests(unittest.TestCase):
    @staticmethod
    def observation(asset, cells, transform):
        config = dict(load_config(), window_m=3.)
        raw = mapped_scan(asset, config=config, cells=cells,
                          association={'map_from_local':transform.tolist()})
        scene = assemble_scene(raw, clock_domain='synthetic', settings=config['scene'])
        return raw, prepare_footprint_evidence(scene, asset)

    def test_off_axis_swept_polygons_match_direct_map_collision(self):
        cells = np.zeros((60,60), np.int8)
        cells[19:26,25] = 100
        cells[19:23,15] = -1
        observed = np.full_like(cells, -1)
        observed[26,20:25] = 100
        asset = surveyed_asset(cells)
        transform = np.eye(4)
        transform[:3,:3] = Rotation.from_euler('z', .26).as_matrix()
        transform[:2,3] = [.615,-.372]
        raw, exact = self.observation(asset, observed, transform)
        source = GridSnapshot(asset.snapshot.metadata, {'occupancy':np.maximum(cells, observed)})
        local = GridSnapshot(raw.metadata, {'occupancy':raw.layers['navigation_occupancy']})
        rng = np.random.default_rng(10)
        improved = 0
        for i in range(90):
            pose = [*rng.uniform(1.65,2.55,2), rng.uniform(-2.,2.)]
            polygon = square_vehicle_geometry().polygon(pose)
            if i % 2:
                vertices = np.vstack((polygon, polygon + [.05,.135]))
                polygon = vertices[ConvexHull(vertices).vertices]
            margin = (i % 3)*.01
            padded = np.vstack([polygon+[a,b] for a in (-margin,margin) for b in (-margin,margin)])
            padded = padded[ConvexHull(padded).vertices]
            mapped = padded @ transform[:2,:2].T + transform[:2,3]
            expected = polygon_status(source, mapped, 0.)
            status = exact.status(polygon if i % 2 else polygon[::-1], margin)
            self.assertEqual(status, expected, (i,pose))
            improved += expected == 'free' and polygon_status(local, polygon, margin) != 'free'
        self.assertGreater(improved, 0)

    def test_tilted_collision_column_sees_a_high_obstacle_outside_ground_polygon(self):
        observed = np.full((60,60), -1, np.int8)
        observed[22,25] = 100
        transform = np.eye(4)
        transform[:3,:3] = Rotation.from_euler('y', .08).as_matrix()
        asset = surveyed_asset(ground_z=-.85)
        _, exact = self.observation(asset, observed, transform)
        # The horizontal projection at floor height misses x=2.50. The upper
        # end of the tilted collision column extends into that occupied cell.
        polygon = np.array([[2.43,2.21],[2.45,2.21],[2.45,2.28],[2.43,2.28]])
        self.assertEqual(exact.status(polygon,0.),'occupied')
        self.assertEqual(exact.status(polygon-[.25,0.],0.),'free')
        self.assertEqual(exact.status(polygon+[4.,0.],0.),'outside')

    def test_unobserved_or_future_free_source_cannot_certify_a_vehicle(self):
        asset = surveyed_asset(survey_stamp=12.)
        # Keep an eligible patch under the LiDAR for initial association.
        dates = asset.snapshot.layers['last_observed'].copy()
        dates[18:22,18:22] = 1.
        asset.snapshot.layers['last_observed'] = dates
        from perception.environment.flat_map import FlatPrior
        asset.flat_prior = FlatPrior.prepare(asset.snapshot)
        observed = np.full((60,60), -1, np.int8)
        raw, exact = self.observation(asset, observed, np.eye(4))
        polygon = np.array([[2.41,2.01],[2.44,2.01],[2.44,2.07],[2.41,2.07]])
        self.assertEqual(exact.status(polygon,0.),'unknown')
        scene = assemble_scene(raw, clock_domain='synthetic', settings=load_config()['scene'])
        with patch.dict(raw.metadata, {'map_evidence_window':[0,0,1,1]}):
            with self.assertRaises(ValueError):
                prepare_footprint_evidence(scene,asset)
