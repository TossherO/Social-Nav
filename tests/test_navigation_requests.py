"""Navigation goal validation and offline planning configuration."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np
import yaml
from navigation.planning.__main__ import main
from navigation.planning.inputs import goal_request, load_config
from navigation.planning.reference import load_config as reference_config
from tests.navigation_fixtures import request


class NavigationRequestTests(unittest.TestCase):
    def test_standalone_planning_loads_and_transports_registered_map_keepouts(self):
        from decision.agent.passage_site import (NORTH_DOOR_ID, NORTH_DOOR_LOCALIZATION_MAP_ID,
                                                 NORTH_DOOR_MAP_SNAPSHOT_ID, NORTH_DOOR_SEGMENT, RIDGE_ID)
        from navigation.planning.inputs import load_input
        from navigation.planning.map_keepout import asset_segment_records
        from navigation.planning.runtime import _asset_packet, _load_asset
        from perception.environment.layers import GridSnapshot
        from perception.environment.storage import content_hash

        with TemporaryDirectory() as directory:
            root = Path(directory)
            raster = root/'raster'
            raster.mkdir()
            layers = raster/'layers.npz'
            cells = np.zeros((80,120), np.int8)
            GridSnapshot(dict(snapshot_id=NORTH_DOOR_MAP_SNAPSHOT_ID, frame_id='map',
                map_id=NORTH_DOOR_LOCALIZATION_MAP_ID, stamp_s=5., origin_xy=[0.,14.],
                resolution=.1, shape=list(cells.shape), map_type='static_environment_map'),
                dict(occupancy=cells)).save(layers)
            manifest = dict(kind='static_environment',time_scope='offline_final_prior',
                snapshot_id=NORTH_DOOR_MAP_SNAPSHOT_ID,frame_id='map',layers_sha256=content_hash(layers))
            (raster/'manifest.yaml').write_text(yaml.safe_dump(manifest))
            catalog = root/'catalog.json'
            ridge = dict(region_id=RIDGE_ID,name='凸起',polygon=[[7.,18.],[10.,18.],[10.,18.4],[7.,18.4]])
            door = dict(place_id=NORTH_DOOR_ID,name='北门',pose=[8.,16.],reference='base_link')
            catalog.write_text(json.dumps(dict(frame_id='map',floor_id='floor1',
                map_snapshot_id=NORTH_DOOR_MAP_SNAPSHOT_ID,localization_map_id=NORTH_DOOR_LOCALIZATION_MAP_ID,
                places=[door],regions=[ridge])))
            with self.assertRaisesRegex(ValueError,'requires its semantic catalog'):
                load_input(static_map=raster)
            (root/'scene.yaml').write_text(yaml.safe_dump(dict(static_map=str(raster),catalog=str(catalog))))
            _, source = load_input(static_map=raster)
            worker = _load_asset(_asset_packet(source))
            expected = [[list(point) for point in NORTH_DOOR_SEGMENT], [[7.,18.2],[10.,18.2]]]
            np.testing.assert_allclose(asset_segment_records(source),expected)
            np.testing.assert_allclose(asset_segment_records(worker),expected)
            output=root/'plan'
            with patch('builtins.print'):
                main(['plan','--mode','static','--static-map',str(raster),'--catalog',str(catalog),
                      '--geometry','historical','--frame','map','--start','8','15.5','0',
                      '--goal','8','17.5','--output',str(output)])
            result=json.loads((output/'results.json').read_text())['queries'][0]['result']
            self.assertGreater(result['map_keepout_cells'],0)
            np.testing.assert_allclose(result['input_binding']['navigation_grid']['map_keepout_segments'],expected)

    def test_wire_keepout_segments_require_valid_mapped_coordinates(self):
        line=[[0.,0.],[1.,1.]]
        newer=request('mapped',map_keepout_segments=[line,[[1.,0.],[2.,1.]]])
        self.assertEqual(goal_request(newer),newer)
        legacy=request('mapped',map_keepout_segment=line)
        self.assertEqual(goal_request(legacy),legacy)
        for value in (dict(newer,mode='local'),dict(newer,map_keepout_segments=[]),
                      dict(newer,map_keepout_segments=[line,[[0.,0.],[0.,0.]]])):
            with self.subTest(value=value),self.assertRaises(ValueError):
                goal_request(value)

    def test_reference_settings_follow_config_and_explicit_override(self):
        planning, settings = load_config(), reference_config()
        combined = dict(settings, timeout_s=2.5)
        override = dict(settings, timeout_s=4.0)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            planning_path = root/'planning.yaml'
            override_path = root/'reference.yaml'
            planning_path.write_text(yaml.safe_dump(dict(planning, reference=combined)))
            override_path.write_text(yaml.safe_dump(override))
            self.assertEqual(reference_config(planning_path=planning_path), combined)
            self.assertEqual(reference_config(override_path, planning_path=planning_path), override)


if __name__=='__main__':unittest.main()
