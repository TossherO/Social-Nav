"""Fixed navigation windows derived from immutable static map packages."""
from pathlib import Path
import json
import tempfile
import threading
import unittest

import numpy as np
import yaml

from decision.agent.tools.spatial import display_extent
from perception.environment.layers import GridSnapshot
from perception.environment.storage import StaticEnvironmentMap, content_hash


class FixedNavigationExtentTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.path = Path(workspace.name)

    def save_map(self, *, known=True, origin=(-4.3, 7.3), resolution=.3, invalid=False):
        cells = np.full((28, 36), -1, np.int8)
        if known:
            cells[8, 10] = 0
            cells[9, 14] = 100
        if invalid:
            cells[0, 0] = 50
        metadata = dict(snapshot_id='fixed:source', frame_id='map', stamp_s=5., origin_xy=list(origin),
                        resolution=resolution, shape=list(cells.shape), map_type='static_environment_map')
        grid = GridSnapshot(metadata, dict(occupancy=cells, ground_z=np.arange(cells.size).reshape(cells.shape)))
        grid.save(self.path/'layers.npz')
        manifest = dict(kind='static_environment', time_scope='offline_final_prior', snapshot_id=metadata['snapshot_id'],
                        frame_id='map', layers_sha256=content_hash(self.path/'layers.npz'))
        (self.path/'manifest.yaml').write_text(yaml.safe_dump(manifest))
        return grid, manifest

    def test_only_known_occupancy_sets_default_extent_and_view_preserves_source(self):
        grid, manifest = self.save_map()
        manifest_hash = content_hash(self.path/'manifest.yaml')
        asset = StaticEnvironmentMap(self.path)
        view = asset.navigation_snapshot
        self.assertIs(view, asset.navigation_snapshot)
        self.assertEqual(asset.navigation_window, (6, 4, 19, 14))
        self.assertIs(asset.get_snapshot(manifest['snapshot_id']), asset.snapshot)
        self.assertEqual(asset.snapshot.metadata, grid.metadata)
        self.assertEqual(asset.manifest, manifest)
        self.assertEqual(content_hash(self.path/'layers.npz'), manifest['layers_sha256'])
        self.assertEqual(content_hash(self.path/'manifest.yaml'), manifest_hash)
        self.assertNotEqual(view.metadata['snapshot_id'], manifest['snapshot_id'])
        self.assertEqual(view.metadata['source_snapshot_id'], manifest['snapshot_id'])
        self.assertEqual(view.metadata['source_layers_sha256'], manifest['layers_sha256'])
        self.assertEqual(view.metadata['source_window_xyxy'], [6, 4, 19, 14])
        self.assertEqual(view.metadata['shape'], [10, 13])
        np.testing.assert_allclose(view.metadata['origin_xy'], [-2.5, 8.5])
        for name, layer in view.layers.items():
            np.testing.assert_array_equal(layer, grid.layers[name][4:14, 6:19])
            self.assertTrue(np.shares_memory(layer, asset.snapshot.layers[name]))
            self.assertFalse(layer.flags.writeable)

    def test_marks_expand_source_window_but_live_and_off_map_positions_keep_agent_behavior(self):
        grid, _ = self.save_map()
        annotations = dict(points=[dict(place_id='mission_start', pose=[50., 50., 0.]),
                                   dict(place_id='desk', pose=[2.4, 9.7, 0.])],
                           regions=[dict(polygon=[[-3.6, 10.3], [-3.4, 10.3], [-3.6, 10.7]])])
        asset = StaticEnvironmentMap(self.path, navigation_annotations=annotations)
        self.assertEqual(asset.navigation_window, (0, 4, 26, 15))
        annotations['points'].append(dict(place_id='off_map', pose=[20., 10.]))
        self.assertEqual(asset.navigation_window, (0, 4, 26, 15))
        clipped = StaticEnvironmentMap(self.path, navigation_annotations=annotations)
        self.assertEqual(clipped.navigation_window, (0, 4, 36, 15))
        display = display_extent(grid, annotations, extras=[(10., 25.)])
        self.assertTrue(display['annotation_expanded'])
        self.assertTrue(display['live_positions_expanded'])
        np.testing.assert_allclose(display['bounds'], [-4.6, 8.7, 21., 26.])

    def test_worker_uses_same_view_and_rejects_bad_windows(self):
        self.save_map()
        original = StaticEnvironmentMap(self.path, navigation_window=(0, 0, 21, 15))
        worker = StaticEnvironmentMap(self.path, navigation_window=list(original.navigation_window))
        self.assertEqual(worker.navigation_snapshot.metadata, original.navigation_snapshot.metadata)
        self.assertNotEqual(worker.navigation_snapshot.metadata['snapshot_id'],
                            StaticEnvironmentMap(self.path, navigation_window=(1, 1, 22, 16))
                            .navigation_snapshot.metadata['snapshot_id'])
        for window in [(0, 0, 37, 28), (6, 4, 19, 13), (6, 4, 6, 14), (False, 0, 36, 28),
                       (0, 0, 36., 28)]:
            with self.subTest(window=window), self.assertRaises(ValueError):
                StaticEnvironmentMap(self.path, navigation_window=window)

    def test_registered_ramp_requires_matching_catalog_even_for_direct_runtime(self):
        from runtime.static_map import load_static_map

        scene = self.path/'scene.yaml'
        catalog = self.path/'semantics.json'
        self.path = self.path/'raster'
        self.path.mkdir()
        self.save_map()
        polygon = [[-4., 7.6], [-2., 7.6], [-3., 9.]]
        annotation = dict(frame_id='map', floor_id='test', map_snapshot_id='fixed:source',
                          places=[], regions=[dict(region_id='r', name='斜坡', polygon=polygon)])
        catalog.write_text(json.dumps(annotation))
        preset = dict(static_map=str(self.path), catalog=str(catalog), ramp_regions=['r'])
        scene.write_text(yaml.safe_dump(preset))
        for selected in (None, catalog):
            asset = load_static_map(self.path, selected)
            np.testing.assert_array_equal(asset.ramp_polygons[0], polygon)
            self.assertFalse(asset.ramp_polygons[0].flags.writeable)
        with self.assertRaisesRegex(ValueError, 'differ from the deployed'):
            load_static_map(self.path, catalog, ramp_regions=[])
        with self.assertRaisesRegex(ValueError, 'catalog differs'):
            load_static_map(self.path, self.path/'other.json')
        scene.write_text(yaml.safe_dump(dict(preset, ramp_regions=['missing'])))
        with self.assertRaisesRegex(ValueError, 'Missing registered ramp'):
            load_static_map(self.path)
        scene.write_text(yaml.safe_dump(preset))
        catalog.write_text(json.dumps(dict(annotation, map_snapshot_id='different')))
        with self.assertRaisesRegex(ValueError, 'map asset do not match'):
            load_static_map(self.path)

    def test_unknown_map_keeps_its_extent_even_with_off_map_annotation(self):
        self.save_map(known=False, origin=(-4.7, -5.1), resolution=.1)
        asset = StaticEnvironmentMap(self.path, navigation_annotations=dict(points=[dict(pose=[20., 10.])]))
        self.assertEqual(asset.navigation_window, (0, 0, 36, 28))
        self.assertEqual(asset.navigation_snapshot.metadata['origin_xy'], asset.snapshot.metadata['origin_xy'])

    def test_stitched_map_binds_both_passages_before_accepting_rviz_and_agent_goals(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        from runtime.static_map import load_static_map
        from runtime.command import CommandInbox
        from decision.agent.passage_site import NORTH_DOOR_ID, RIDGE_ID

        self.save_map(origin=(0., 0.), resolution=2.)
        door = dict(place_id=NORTH_DOOR_ID, name='北门', reference='base_link', pose=[8., 16.4])
        strip = dict(region_id=RIDGE_ID, name='地面凸起', polygon=[[6., 50.], [8., 50.], [8., 50.3], [6., 50.3]])
        catalog = self.path/'labels.json'
        data = dict(scope='development_prior', floor_id='floor1', frame_id='map', map_snapshot_id='fixed:source',
                    places=[door], regions=[strip])
        with patch('decision.agent.passage_site.NORTH_DOOR_MAP_SNAPSHOT_ID', 'fixed:source'), \
                patch('decision.agent.passage_site.NORTH_DOOR_LOCALIZATION_MAP_ID', None):
            with self.assertRaisesRegex(ValueError, 'semantic catalog'):
                load_static_map(self.path)
            catalog.write_text(json.dumps(dict(data, regions=[])))
            with self.assertRaisesRegex(ValueError, 'assisted passage annotations'):
                load_static_map(self.path, catalog)
            catalog.write_text(json.dumps(data))
            asset = load_static_map(self.path, catalog)
        self.assertEqual(len(asset.passage_keepout_segments), 2)
        self.assertEqual(asset.passage_keepout_segments[1], ((6., 50.15), (8., 50.15)))
        inbox = CommandInbox.__new__(CommandInbox)
        inbox.asset = asset
        inbox.lock = threading.Lock()
        inbox.pending = []
        inbox.session = inbox.agent_owner = inbox.direct_goal_owner = inbox.follow_observer = None
        inbox.safety = SimpleNamespace(command=lambda *_: None)
        for direct in (True, False):
            incoming = dict(request_id='test', task_id='test', goal_revision=1, frame_id='map', mode='mapped',
                            target_reference='base_link', goal=[8., 15.], map_snapshot_id='fixed:source',
                            map_keepout_segment=[[0., 0.], [1., 0.]])
            result = inbox.offer('goal', incoming, direct_rviz=direct)
            self.assertEqual(len(result['map_keepout_segments']), 3)
            self.assertNotIn('map_keepout_segments', incoming)
            self.assertEqual(inbox._bind_passage_keepouts(result), result)
        with self.assertRaisesRegex(ValueError, 'map_mismatch'):
            inbox.offer('goal', dict(incoming, map_snapshot_id='other'))

    def test_decimal_grid_lines_do_not_add_a_cell_to_one_metre_padding(self):
        self.save_map(origin=(-.6, -.8), resolution=.1)
        asset = StaticEnvironmentMap(self.path)
        self.assertEqual(asset.navigation_window, (0, 0, 25, 20))

    def test_invalid_occupancy_cannot_be_hidden_by_cropping(self):
        self.save_map(invalid=True)
        asset = StaticEnvironmentMap(self.path)
        with self.assertRaisesRegex(ValueError, 'Invalid static map occupancy'):
            asset.navigation_snapshot


if __name__ == '__main__':
    unittest.main()
