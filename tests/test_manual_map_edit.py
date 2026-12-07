"""Exercise manual edits without changing the source maps."""
from copy import deepcopy
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import yaml

from perception.environment.export import _save_package
from perception.environment.context import REGISTERED_GROUND_ESTIMATES, query_geometry
from perception.environment.layers import GridSnapshot, finish_evidence, load_config
from perception.environment.projection import docker_projection
from perception.environment.storage import StaticEnvironmentMap, content_hash
from perception.environment import manual_edit as static_edit
from perception.mapping_localization import manual_edit as roll_edit
from perception.visualization.edit_geometry import grid_polygon_mask


class ManualMapEditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def static_map(self):
        config = load_config()
        cloud = np.array([[0, 0, 0], [.01, 0, 0], [0, .01, 0], [.01, .01, 0], [.005, .005, 0],
                          [1, 1, 0], [1.01, 1, 0], [1, 1.01, 0], [1.01, 1.01, 0], [1.005, 1.005, 0]])
        snapshot = docker_projection(cloud, [[0, 0, 1]], config, map_id='test', frame='map', stamp=10.)
        source = self.root/'static'
        _save_package(snapshot, source, {'map_fingerprint': {'test': 'original'}}, config, 'map', 0, True, [])
        return source

    def roll_map(self):
        source = self.root/'roll'
        keys = source/'keyframes'
        keys.mkdir(parents=True)
        (source/'manifest.yaml').write_text(yaml.safe_dump({'format': 'roll_keyframes_v1', 'keyframes': 2,
                                                            'frame': 'map', 'visualization_resolution': .1}))
        (source/'COMPLETE').write_text('roll_keyframes_v1\n')
        np.savetxt(keys/'poses.txt', [[1, 0, 0, 0, 0, 0, 0, 0, 0],
                                     [2, 0, 0, 0, 0, 0, math.pi/2, 1, 0]])
        clouds = [np.array([[0, 0, 0, 1], [1, 1, .5, 2]], np.float32),
                  np.array([[1, 0, .5, 3], [2, 0, .5, 4]], np.float32)]
        for i, cloud in enumerate(clouds):
            roll_edit.write_xyzi(keys/f'surf{i}.pcd', cloud)
            roll_edit.write_xyzi(keys/f'corner{i}.pcd', np.empty((0, 4), np.float32))
        roll_edit.write_xyzi(source/'GlobalMap.pcd', clouds[0])
        return source

    def test_static_edit_preserves_source_and_assumption_semantics(self):
        source = self.static_map()
        before = StaticEnvironmentMap(source).snapshot
        binding = static_edit.source_binding(source)
        occupancy = before.layers['occupancy'].copy()
        occupied = tuple(np.argwhere(occupancy == 100)[0])
        free = tuple(np.argwhere(occupancy == 0)[0])
        occupancy[occupied], occupancy[free] = 0, -1
        output = self.root/'static_edited'
        static_edit.save_manual_map(source, output, occupancy, expected_binding=binding)
        asset = StaticEnvironmentMap(output)
        result = asset.snapshot
        self.assertEqual(asset.manifest['source']['map_fingerprint'], {'test': 'original'})
        self.assertEqual(before.layers['occupancy'][occupied], 100)
        self.assertTrue(result.layers['manual_edit'][occupied])
        self.assertTrue(result.layers['assumed_free'][occupied])
        self.assertTrue(np.isnan(result.layers['last_observed']).all())
        self.assertFalse(result.layers['observed'][occupied])
        self.assertEqual(result.layers['occupancy'][free], -1)
        self.assertFalse(result.layers['unknown_distance'].any())
        self.assertFalse(result.layers['frontier'].any())
        self.assertTrue((output/'map.pgm').is_file())
        y, x = occupied
        xy = np.asarray(result.metadata['origin_xy']) + (np.array([x, y])+.5)*result.metadata['resolution']
        self.assertEqual(asset.query_geometry([xy], frame='map')[0]['free_source'], 'manual_edit')
        with self.assertRaises(FileExistsError):
            static_edit.save_manual_map(source, output, occupancy, expected_binding=binding)
        with self.assertRaises(ValueError):
            static_edit.save_manual_map(source, source/'nested', occupancy, expected_binding=binding)

    def test_rotated_keyframes_remove_only_selected_height_and_keep_original(self):
        source = self.roll_map()
        binding = roll_edit.source_binding(source)
        selections = [dict(vertices_xy=[[-.1, .9], [.1, .9], [.1, 1.1], [-.1, 1.1]],
                           z_min_m=.4, z_max_m=.6)]
        output = self.root/'roll_edited'
        report = roll_edit.save_manual_map(source, output, selections, expected_binding=binding)
        self.assertEqual(report['removed_points'], {'corner': 0, 'surf': 1})
        self.assertEqual(len(roll_edit.read_xyzi(source/'keyframes/surf1.pcd')), 2)
        np.testing.assert_array_equal(roll_edit.read_xyzi(output/'keyframes/surf1.pcd'), [[2, 0, .5, 4]])
        self.assertNotEqual(roll_edit.source_binding(output)['map_fingerprint'], binding['map_fingerprint'])
        self.assertTrue((output/'manual_edit.json').exists())
        with self.assertRaises(FileExistsError):
            roll_edit.save_manual_map(source, output, selections, expected_binding=binding)
        all_first = [dict(vertices_xy=[[-1, -1], [2, -1], [2, 2], [-1, 2]], z_min_m=-1, z_max_m=1)]
        with self.assertRaisesRegex(ValueError, '清空表面关键帧'):
            roll_edit.save_manual_map(source, self.root/'invalid', all_first, expected_binding=binding)
        self.assertFalse((self.root/'invalid').exists())
        with (source/'keyframes/surf0.pcd').open('ab') as stream:
            stream.write(b'changed')
        with self.assertRaisesRegex(ValueError, '源定位地图已改变'):
            roll_edit.save_manual_map(source, self.root/'stale', selections, expected_binding=binding)

    def test_manual_free_does_not_inherit_observed_evidence(self):
        from perception.environment.maps import static_geometry
        config = load_config()
        snapshot = static_geometry(np.array([[0, 0, 0], [.1, 0, .5], [.2, 0, .6]], np.float32),
                                   [[0, 0, 1]], config, map_id='test', frame='map', stamp=10.)
        layers = {name: value.copy() for name, value in snapshot.layers.items()}
        cells = layers['occupancy']
        y, x = 0, 0
        cells[y, x] = 100
        layers['observed'][y, x] = True
        layers['last_observed'][y, x] = 9.
        layers['coverage'][y, x] = 1.
        layers['conditional_obstacle'] = np.zeros(cells.shape, bool)
        layers['conditional_obstacle'][y, x] = True
        layers['survey_index'] = np.zeros(cells.shape, np.int16)
        snapshot = GridSnapshot(dict(snapshot.metadata, conditional_obstacle_cells=1), layers)
        source = self.root/'observed'
        _save_package(snapshot, source, {'map_fingerprint': {'test': 'original'}}, config, 'map', 0, True, [])
        edited = cells.copy(); edited[y, x] = 0
        output = self.root/'observed_edited'
        selection=dict(rule='restore_previous_free',previous_snapshot_id='previous-map')
        static_edit.save_manual_map(source, output, edited, expected_binding=static_edit.source_binding(source),
                                    selection_provenance=selection)
        edited_map = StaticEnvironmentMap(output)
        layers = edited_map.snapshot.layers
        self.assertTrue(layers['assumed_free'][y, x])
        self.assertFalse(layers['observed'][y, x])
        self.assertTrue(np.isnan(layers['last_observed'][y, x]))
        self.assertEqual(layers['coverage'][y, x], 0.)
        self.assertEqual(layers['survey_index'][y, x], -2)
        self.assertEqual(edited_map.manifest['source']['manual_edit']['selection_provenance'], selection)
        self.assertEqual(edited_map.snapshot.metadata['conditional_obstacle_cells'], 0)
        self.assertEqual(edited_map.snapshot.metadata['manual_free_cells_total'], 1)
        self.assertEqual(edited_map.manual_free_cells, 1)
        np.testing.assert_array_equal(layers['ground_support'], snapshot.layers['ground_support'])
        np.testing.assert_allclose(layers['ground_z'], snapshot.layers['ground_z'], equal_nan=True)
        second_cells = layers['occupancy'].copy(); second_cells[y, x] = -1
        second = self.root/'observed_edited_again'
        static_edit.save_manual_map(output, second, second_cells, expected_binding=static_edit.source_binding(output))
        twice = StaticEnvironmentMap(second)
        self.assertEqual(twice.manual_free_cells, 0)
        self.assertEqual(twice.snapshot.metadata['manual_free_cells_total'], 0)
        self.assertEqual(twice.manifest['limitations'].count('manual_free_not_sensor_observation'), 1)

    def test_plane_fit_estimates_manual_free_without_claiming_observed_ground(self):
        from perception.environment.layers import finish_evidence
        from perception.visualization.surface import sample_ground
        shape=(40,40);y,x=np.mgrid[:40,:40];ground=(1+.02*x*.1-.03*y*.1).astype(np.float32)
        cells=np.zeros(shape,np.int8);cells[17:23,17:23]=100
        support=np.ones(shape,bool);support[17:23,17:23]=False;ground[~support]=np.nan
        nan=np.full(shape,np.nan);layers=finish_evidence(cells,np.ones(shape,bool),np.full(shape,9.),
            np.ones(shape,np.float32),nan.copy(),nan.copy(),ground,support,.1)
        metadata=dict(snapshot_id='plane-source',map_id='map-a',frame_id='map',stamp_s=10.,
                      shape=list(shape),origin_xy=[0.,0.],resolution=.1,geometry_status='STATIC_SCAN_OBSERVED')
        source=self.root/'plane_source'
        _save_package(GridSnapshot(metadata,layers),source,{'map_fingerprint':{}},load_config(),'map',0,True,[])
        edited=cells.copy();edited[17:23,17:23]=0
        out=self.root/'plane_edited'
        static_edit.save_manual_map(source,out,edited,expected_binding=static_edit.source_binding(source),fit_ground=True)
        asset=StaticEnvironmentMap(out);actual=asset.snapshot.layers;mask=actual['ground_estimated']
        self.assertEqual(int(mask.sum()),36)
        self.assertFalse(actual['ground_support'][mask].any())
        self.assertTrue(np.isnan(actual['last_observed'][mask]).all())
        np.testing.assert_allclose(actual['ground_z'][mask],(1+.02*x*.1-.03*y*.1)[mask],atol=.01)
        self.assertIn('estimated_ground_not_sensor_observation',asset.manifest['limitations'])
        query=asset.query_geometry([[1.75,1.75]],frame='map')[0]
        self.assertTrue(query['ground_estimated']);self.assertEqual(query['ground_height_source'],'estimated_manual_plane')
        heights,kind=sample_ground(asset.snapshot,[[1.75,1.75]])
        self.assertTrue(np.isfinite(heights[0]));self.assertEqual(kind[0],5)
        from decision.agent.workflows.manual import display_points
        points,approximate=display_points(asset.snapshot,[[1.75,1.75]])
        self.assertEqual(approximate,[0]);self.assertTrue(np.isfinite(points[0][2]))
        from perception.environment.navigation import static_support
        local=GridSnapshot(dict(shape=list(shape),resolution=.1,origin_xy=[0.,0.],stamp_s=10.),{})
        selected=np.zeros(shape,bool);selected[20,20]=True;selected[25,25]=True
        supported,_=static_support(local,asset.snapshot,np.eye(4),np.array([0.,0.,1.]),
                                   [.12,1.8],selected,.2)
        np.testing.assert_array_equal(supported,[False,True])
        existing=self.root/'already_edited';static_edit.save_manual_map(source,existing,edited,
            expected_binding=static_edit.source_binding(source))
        filled=self.root/'filled_existing'
        static_edit.save_manual_map(existing,filled,edited,expected_binding=static_edit.source_binding(existing),fit_ground=True)
        self.assertEqual(int(StaticEnvironmentMap(filled).snapshot.layers['ground_estimated'].sum()),36)
        with self.assertRaisesRegex(ValueError, '没有需要另存的变更'):
            static_edit.save_manual_map(filled, self.root/'duplicate', edited,
                                        expected_binding=static_edit.source_binding(filled), fit_ground=True)

    def test_plane_fit_requires_existing_supported_ground(self):
        layers=dict(occupancy=np.zeros((3,3),np.int8),ground_z=np.full((3,3),np.nan,np.float32),
                    ground_support=np.zeros((3,3),bool),manual_edit=np.ones((3,3),bool))
        with self.assertRaisesRegex(ValueError,'参考点不足'):
            static_edit.fit_manual_ground(layers,.1)
        self.assertTrue(np.isnan(layers['ground_z']).all())

    def registered_ground_edit(self):
        shape = (65, 65)
        origin = np.array([-2., 1.])
        resolution = .1
        cells = np.full(shape, -1, np.int8)
        cells[16:25, 16:25] = 0
        support = cells == 0
        targets = ((20, 20), (45, 48), (46, 48))
        for target in targets:
            cells[target] = 100
            support[target] = False
        ground = np.where(support, .2, np.nan)
        nan = np.full(shape, np.nan)
        layers = finish_evidence(cells, cells >= 0, np.where(cells >= 0, 9., np.nan),
                                 (cells >= 0).astype(np.float32), nan, nan, ground, support, resolution)
        binding = dict(snapshot_id='ground-source', map_id='map-a', frame_id='map')
        metadata = dict(**binding, stamp_s=10., shape=list(shape), origin_xy=origin.tolist(),
                        resolution=resolution, geometry_status='STATIC_SCAN_OBSERVED')
        source = self.root/'registered_ground_source'
        _save_package(GridSnapshot(metadata, layers), source, {'map_fingerprint': {}}, load_config(), 'map', 0, True, [])
        artifact = self.root/'registered_points.txt'
        edited = cells.copy()
        estimates = []
        for row, col in targets:
            edited[row, col] = 0
            xy = (origin + (np.array([col, row]) + .5) * resolution).tolist()
            estimates.append(dict(xy=xy, ground_z=.61, point_count=5, nearest_distance_m=.01, rmse_m=.006))
        estimates[2]['between_pass_rms_m'] = .085
        estimates[2]['point_count'] = 10
        offsets = np.array([[-.02, 0], [.02, 0], [0, -.02], [0, .02], [.01, 0]])
        residual = .006 * np.sqrt(5 / 4) * np.array([1, 1, -1, -1, 0])
        samples = [np.column_stack((offsets + entry['xy'], entry['ground_z'] + shift + residual))
                   for entry, shifts in zip(estimates, ((0.,), (0.,), (-.085, .085))) for shift in shifts]
        np.savetxt(artifact, np.concatenate(samples))
        evidence = dict(**binding, source=dict(path=str(artifact), sha256=content_hash(artifact),
                        method='Test registered ground patch', details=dict(input='registered test points')),
                        cells=estimates)
        return source, artifact, layers, edited, targets, evidence

    def test_registered_ground_estimates_remain_fallbacks_on_reopen_and_refit(self):
        source, artifact, original, edited, targets, evidence = self.registered_ground_edit()
        output = self.root/'registered_ground_edited'
        static_edit.save_manual_map(source, output, edited, expected_binding=static_edit.source_binding(source),
                                    fit_ground=True, ground_evidence=evidence)
        asset = StaticEnvironmentMap(output)
        snapshot = asset.snapshot
        queries = [entry['xy'] for entry in evidence['cells']]
        result = asset.query_geometry(queries, frame='map')
        self.assertEqual([row['ground_height_source'] for row in result],
                         ['estimated_manual_plane', 'estimated_registered_point_cloud', 'estimated_registered_point_cloud'])
        self.assertTrue(all(row['free_source'] == 'manual_edit' for row in result))
        self.assertTrue(all(row['last_observed_s'] is None and row['coverage'] == 0 for row in result))
        np.testing.assert_array_equal(snapshot.layers['ground_support'], original['ground_support'])
        np.testing.assert_allclose([row['ground_z'] for row in result], [.2, .61, .61])
        record = snapshot.metadata[REGISTERED_GROUND_ESTIMATES]
        self.assertEqual(record['source']['sha256'], content_hash(artifact))
        self.assertEqual(record['source']['details'], evidence['source']['details'])
        self.assertEqual([entry['applied'] for entry in record['cells']], [False, True, True])
        self.assertEqual(record['cells'][2]['rmse_m'], .006)
        self.assertEqual(record['cells'][2]['between_pass_rms_m'], .085)
        self.assertAlmostEqual(snapshot.layers['ground_estimate_rmse_m'][targets[1]], .006)
        self.assertAlmostEqual(snapshot.layers['ground_estimate_rmse_m'][targets[2]], math.hypot(.006, .085))
        self.assertEqual(asset.manifest['source']['manual_edit']['ground_estimation']['registered_point_cloud_cells'], 2)
        self.assertGreater(asset.navigation_window[0], 0)
        self.assertEqual(query_geometry(asset.navigation_snapshot, queries, frame='map')[1]['ground_height_source'],
                         'estimated_registered_point_cloud')

        artifact.unlink()
        edited[targets[1]] = 100
        second = self.root/'registered_ground_refit'
        static_edit.save_manual_map(output, second, edited, expected_binding=static_edit.source_binding(output),
                                    fit_ground=True)
        twice = StaticEnvironmentMap(second)
        result = twice.query_geometry(queries, frame='map')
        self.assertIsNone(result[1]['ground_z'])
        self.assertEqual(result[1]['ground_height_source'], 'unavailable')
        self.assertEqual(result[2]['ground_height_source'], 'estimated_registered_point_cloud')
        self.assertAlmostEqual(result[2]['ground_z'], .61)
        self.assertAlmostEqual(twice.snapshot.layers['ground_estimate_rmse_m'][targets[2]], math.hypot(.006, .085))
        self.assertEqual([entry['cell_yx'] for entry in twice.snapshot.metadata[REGISTERED_GROUND_ESTIMATES]['cells']],
                         [list(targets[0]), list(targets[2])])

        edited[targets[0]] = edited[targets[2]] = -1
        third = self.root/'registered_ground_removed'
        static_edit.save_manual_map(second, third, edited, expected_binding=static_edit.source_binding(second))
        removed = StaticEnvironmentMap(third)
        self.assertNotIn(REGISTERED_GROUND_ESTIMATES, removed.snapshot.metadata)
        self.assertTrue(np.isnan(removed.snapshot.layers['ground_z'][targets[2]]))
        self.assertFalse(removed.snapshot.layers['ground_estimated'][targets[2]])

    def test_registered_ground_estimates_validate_binding_and_quality(self):
        source, _, _, edited, _, evidence = self.registered_ground_edit()
        output = self.root/'invalid_ground_evidence'
        binding = static_edit.source_binding(source)
        cases = (
            ('root', 'snapshot_id', 'previous-snapshot', '不匹配'),
            ('root', 'map_id', 'map-b', '不匹配'),
            ('root', 'frame_id', 'odom', '不匹配'),
            ('source', 'sha256', '0' * 64, 'SHA-256 不匹配'),
            ('cell', 'xy', [2.851, 5.55], '地图格中心'),
            ('cell', 'xy', evidence['cells'][1]['xy'], '互不重复'),
            ('cell', 'xy', [.15, 3.05], '无实测地面'),
            ('cell', 'point_count', 4, '点数'),
            ('cell', 'ground_z', float('nan'), '拟合误差'),
            ('cell', 'nearest_distance_m', .56, '拟合误差'),
            ('cell', 'rmse_m', .041, '拟合误差'),
            ('cell', 'between_pass_rms_m', -.085, '采集趟间偏差'),
        )
        for part, key, value, message in cases:
            with self.subTest(part=part, key=key, value=value):
                bad = deepcopy(evidence)
                target = {'root': bad, 'source': bad['source'], 'cell': bad['cells'][0]}[part]
                target[key] = value
                with self.assertRaisesRegex(ValueError, message):
                    static_edit.save_manual_map(source, output, edited, expected_binding=binding,
                                                fit_ground=True, ground_evidence=bad)
                self.assertFalse(output.exists())

    def test_plane_fit_clears_inconsistent_support_without_creating_evidence(self):
        layers=dict(occupancy=np.zeros((5,5),np.int8),ground_z=np.zeros((5,5),np.float32),
                    ground_support=np.ones((5,5),bool),manual_edit=np.zeros((5,5),bool))
        layers['manual_edit'][2,2]=True;layers['ground_z'][2,2]=np.nan
        report=static_edit.fit_manual_ground(layers,.1)
        self.assertEqual(report['invalid_support_cleared'],1)
        self.assertFalse(layers['ground_support'][2,2])
        self.assertTrue(layers['ground_estimated'][2,2])
        self.assertTrue(np.isfinite(layers['ground_z'][2,2]))

    def test_plane_fit_uses_a_single_better_supported_height_at_a_step(self):
        shape = (17, 17)
        y, x = np.indices(shape)
        surface = (1 + .025 * (x - 8) + .01 * (y - 8)).astype(np.float32)
        surface[y < 8] += .18
        cells = np.zeros(shape, np.int8)
        supported = np.ones(shape, bool)
        manual = np.zeros(shape, bool)
        manual[8, 8] = True
        supported[8, 8] = False
        surface[8, 8] = np.nan
        layers = dict(occupancy=cells, ground_z=surface, ground_support=supported, manual_edit=manual)

        report = static_edit.fit_manual_ground(layers, .1)

        self.assertEqual(report['estimated_cells'], 1)
        self.assertAlmostEqual(float(surface[8, 8]), 1., places=4)
        self.assertLess(float(layers['ground_estimate_rmse_m'][8, 8]), 1e-5)

    def test_plane_fit_rejects_ambiguous_steps_and_isolated_height_patches(self):
        shape = (17, 17)
        cells = np.zeros(shape, np.int8)
        supported = np.ones(shape, bool)
        supported[8] = False
        manual = np.zeros(shape, bool)
        manual[8, 8] = True
        surface = np.full(shape, np.nan, np.float32)
        surface[:8] = 1.
        surface[9:] = 0.
        layers = dict(occupancy=cells, ground_z=surface, ground_support=supported, manual_edit=manual)

        report = static_edit.fit_manual_ground(layers, .1)

        self.assertEqual(report['unestimated_cells'], 1)
        self.assertFalse(layers['ground_estimated'][8, 8])
        self.assertTrue(np.isnan(surface[8, 8]))

        supported[3:14, 6:11] = False
        surface[supported] = 0.
        supported[7:9, 9:11] = True
        surface[7:9, 9:11] = -1.
        report = static_edit.fit_manual_ground(layers, .1)

        self.assertEqual(report['estimated_cells'], 1)
        self.assertAlmostEqual(float(surface[8, 8]), 0., places=4)

    def test_plane_fit_interpolates_across_a_wider_gap_from_reliable_surfaces(self):
        shape = (19, 19)
        cells = np.zeros(shape, np.int8)
        supported = np.ones(shape, bool)
        supported[7:12] = False
        manual = np.zeros(shape, bool)
        manual[9, 9] = True
        surface = np.full(shape, np.nan, np.float32)
        surface[:7] = 1.
        surface[12:] = 1.2
        unreliable = np.zeros(shape, bool)
        layers = dict(occupancy=cells, ground_z=surface, ground_support=supported, manual_edit=manual,
                      ground_scan_unreliable=unreliable)

        report = static_edit.fit_manual_ground(layers, .1)

        self.assertEqual(report['interpolated_cells'], 1)
        self.assertAlmostEqual(float(surface[9, 9]), 1.1, places=4)
        self.assertAlmostEqual(float(layers['ground_estimate_rmse_m'][9, 9]), .1, places=4)

        third_patch = np.s_[7:12, 5:7]
        supported[third_patch] = True
        surface[third_patch] = 1.5
        supported[7, 6] = False
        surface[7, 6] = np.nan
        report = static_edit.fit_manual_ground(layers, .1, refit=True)

        self.assertEqual(report['interpolated_cells'], 0)
        self.assertEqual(report['unestimated_cells'], 1)
        self.assertTrue(np.isnan(surface[9, 9]))

        supported[third_patch] = False
        surface[third_patch] = np.nan
        surface[12:] = 2.
        report = static_edit.fit_manual_ground(layers, .1, refit=True)

        self.assertEqual(report['interpolated_cells'], 0)
        self.assertEqual(report['unestimated_cells'], 1)
        self.assertTrue(np.isnan(surface[9, 9]))

        surface[12:] = 1.2
        unreliable[:7] = True
        report = static_edit.fit_manual_ground(layers, .1, refit=True)

        self.assertEqual(report['interpolated_cells'], 0)
        self.assertAlmostEqual(float(surface[9, 9]), 1.2, places=4)
        self.assertTrue(supported[:7].all())
        self.assertTrue((surface[:7] == 1.).all())

    def test_plane_refit_clears_unreachable_or_distant_estimates(self):
        shape = (19, 19)
        cells = np.zeros(shape, np.int8)
        cells[:, 8] = 100
        supported = np.zeros(shape, bool)
        supported[:, 9:] = True
        surface = np.full(shape, np.nan, np.float32)
        surface[supported] = 0.
        manual = np.zeros(shape, bool)
        near, across_wall = (3, 10), (7, 7)
        far = (16, 16)
        supported[11:, 11:] = False
        surface[11:, 11:] = np.nan
        for cell in (near, across_wall, far):
            manual[cell] = True
            supported[cell] = False
            surface[cell] = 10.
        distance = np.full(shape, np.nan, np.float32)
        distance[manual] = .1
        layers = dict(occupancy=cells, ground_z=surface, ground_support=supported, manual_edit=manual,
                      ground_estimated=manual.copy(), ground_estimate_distance_m=distance,
                      ground_estimate_rmse_m=distance.copy())

        self.assertIsNone(static_edit.fit_manual_ground(layers, .1))
        report = static_edit.fit_manual_ground(layers, .1, refit=True)

        self.assertEqual(report['refit_cells'], 3)
        self.assertEqual(report['estimated_cells'], 1)
        self.assertAlmostEqual(float(surface[near]), 0., places=4)
        self.assertEqual(report['unestimated_cells'], 2)
        for cell in (across_wall, far):
            self.assertFalse(layers['ground_estimated'][cell])
            for name in ('ground_z', 'ground_estimate_distance_m', 'ground_estimate_rmse_m'):
                self.assertTrue(np.isnan(layers[name][cell]))

    def test_saved_manual_map_is_not_certified_as_observed_static_path(self):
        from perception.environment.layers import finish_evidence
        from navigation.planning.footprint import VehicleGeometry
        from navigation.planning.inputs import load_config as planning_config
        from navigation.planning.planner import Planner
        from tests.navigation_fixtures import request

        config = load_config()
        shape = (60, 60)
        cells = np.zeros(shape, np.int8); cells[30, 30] = 100
        ground = np.zeros(shape, np.float32); nan = np.full(shape, np.nan)
        layers = finish_evidence(cells, np.ones(shape, bool), np.full(shape, 9.), np.ones(shape, np.float32),
                                 nan.copy(), nan.copy(), ground, np.ones(shape, bool), .1)
        layers['endpoint_count'] = np.zeros(shape, np.int32)
        layers['conditional_obstacle'] = cells == 100
        metadata = dict(snapshot_id='before', map_id='map-a', frame_id='map', stamp_s=10.,
                        shape=list(shape), origin_xy=[0., 0.], resolution=.1, geometry_status='STATIC_SCAN_OBSERVED',
                        conditional_obstacle_cells=1)
        source = self.root/'planning_source'
        _save_package(GridSnapshot(metadata, layers), source, {'map_fingerprint': {'test': 'original'}},
                      config, 'map', 0, True, [])
        edited = cells.copy(); edited[30, 30] = 0
        output = self.root/'planning_edited'
        static_edit.save_manual_map(source, output, edited, expected_binding=static_edit.source_binding(source))
        asset = StaticEnvironmentMap(output)
        settings = planning_config()
        if not Path(settings['native_library']).is_file():
            self.skipTest('Native global planner is not available')
        geometry = VehicleGeometry([[-.1,-.1],[.1,-.1],[.1,.1],[-.1,.1]], np.eye(4), source='synthetic')
        result = Planner(settings, geometry).query(request(map_snapshot_id=asset.manifest['snapshot_id']), asset=asset)
        self.assertEqual(result['status'], 'path_found', result)
        self.assertTrue(result['manual_free_present'])
        self.assertTrue(result['unobserved_free_assumed'])
        self.assertFalse(result['current_path_valid'])
        self.assertTrue(result['global_reference_only'])
        self.assertTrue(result['needs_observation'])
        self.assertEqual(asset.summary()['manual_free_cells'], 1)
        legacy_metadata = dict(asset.snapshot.metadata)
        legacy_metadata.pop('manual_free_cells_total')
        legacy = self.root/'legacy_edited'
        _save_package(GridSnapshot(legacy_metadata, asset.snapshot.layers), legacy,
                      asset.manifest['source'], config, 'map', 0, True, [])
        legacy_asset = StaticEnvironmentMap(legacy)
        self.assertEqual(legacy_asset.manual_free_cells, 1)
        legacy_result = Planner(settings, geometry).query(
            request(map_snapshot_id=legacy_asset.manifest['snapshot_id']), asset=legacy_asset)
        self.assertTrue(legacy_result['manual_free_present'])
        self.assertFalse(legacy_result['current_path_valid'])
        from perception.environment.navigation import static_support
        local = GridSnapshot(dict(shape=list(shape), resolution=.1, origin_xy=[0., 0.], stamp_s=10.), {})
        selected = np.zeros(shape, bool); selected[30, 30:32] = True
        supported, _ = static_support(local, asset.snapshot, np.eye(4), np.zeros(3),
                                      [.12, 1.8], selected, .15)
        np.testing.assert_array_equal(supported, [False, True])

    def test_polygon_uses_grid_cell_centers(self):
        mask = grid_polygon_mask((3, 4), [0, 0], 1, [[.1, .1], [1.9, .1], [1.9, 1.9], [.1, 1.9]])
        np.testing.assert_array_equal(mask, [[1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 0, 0]])


if __name__ == '__main__':
    unittest.main()
