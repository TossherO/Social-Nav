"""Static priors cannot replace local evidence or survive a changed association."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import yaml

from decision.agent.tools.environment import query_scene
from decision.vlm.environment_inputs import prepare_scene_context, render_environment_context
from perception.environment.layers import GridSnapshot, load_config
from perception.environment.prior import StaticPriorView, map_digest
from perception.environment.scene import SceneInputs, assemble_scene
from perception.environment.storage import content_hash
from tests.test_environment_consumers import snapshot
from tests.test_environment_scene import rgb, person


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

    def test_package_identity_and_query_frame_cannot_be_substituted(self):
        with self.assertRaises(ValueError):StaticPriorView(self.path,expected_map={'other':True})
        with self.assertRaises(ValueError):self.prior.attach(self.scene(dict(asset_fingerprint='other')),self.settings)
        with self.assertRaises(ValueError):self.prior.attach(self.scene(dict(map_frame='odom')),self.settings)
        bound = self.prior.attach(self.scene(),self.settings)
        request = dict(operation='query_prior_geometry',observation_id=bound.record['observation_id'],
                       frame='map',points=[[-.5,-.5],[100,100]])
        result = query_scene(bound,request)['data']['data']
        self.assertEqual(result['cells'][0]['entity_type'],'view')
        self.assertEqual(result['cells'][0]['state'],'unknown')
        self.assertEqual(result['cells'][1]['state'],'outside_coverage')
        self.assertFalse(result['current_free_space'])
        with self.assertRaises(ValueError):query_scene(bound,dict(request,frame='odom'))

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

    def test_default_prior_budget_accepts_a_ten_centimetre_static_map(self):
        meta = dict(self.prior.snapshot.metadata, snapshot_id='static_ten_cm',
                    resolution=load_config()['resolution'], origin_xy=[-20., -20.], shape=[400, 400])
        layers = {name:np.full(meta['shape'], values[0, 0], dtype=values.dtype)
                  for name, values in self.prior.snapshot.layers.items()}
        directory = self.path/'ten_cm'
        GridSnapshot(meta, layers).save(directory/'layers.npz')
        manifest = dict(self.prior.manifest, snapshot_id=meta['snapshot_id'],
                        layers_sha256=content_hash(directory/'layers.npz'))
        (directory/'manifest.yaml').write_text(yaml.safe_dump(manifest))
        prior = StaticPriorView(directory, expected_map=self.source)
        bound = prior.attach(self.scene(), self.settings)
        self.assertEqual(bound.prior_geometry.metadata['resolution'], .1)
        self.assertEqual(bound.prior_geometry.layers['occupancy'].shape, (300, 300))
        bound.verify()
        with self.assertRaises(ValueError):
            prior.attach(self.scene(), dict(self.settings, prior_max_cells=50000))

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

    def test_persistence_rendering_and_queries_bind_the_actual_prior_arrays(self):
        source = self.scene();old_fingerprint = source.record['input_fingerprint']
        bound = self.prior.attach(source,self.settings)
        self.assertEqual(old_fingerprint,source.record['input_fingerprint'])
        bound.save(self.path/'scene')
        loaded = SceneInputs.load(self.path/'scene')
        context = prepare_scene_context(loaded)
        preview = render_environment_context(loaded.geometry,context,loaded.rgb,prior_geometry=loaded.prior_geometry)
        self.assertEqual(preview.shape[2],3)
        with self.assertRaises(ValueError):render_environment_context(loaded.geometry,context,loaded.rgb)
        request = dict(operation='crop_prior_map',observation_id=bound.record['observation_id'],
                       bounds=[-1,-1,2,2],frame='map')
        with self.assertRaises(ValueError):query_scene(bound,request,settings={'tool_crop_cells':1})
        self.assertEqual(query_scene(bound,dict(request,operation='get_prior'))['data']['data']['status'],'valid')
        changed = {k:v.copy() for k,v in bound.prior_geometry.layers.items()}
        changed['occupancy'][0,0] = 0
        bad = SceneInputs(bound.record,bound.geometry,bound.rgb,GridSnapshot(bound.prior_geometry.metadata,changed))
        with self.assertRaises(ValueError):bad.verify()
        without = self.prior.attach(self.scene(dict(valid=False)),self.settings)
        with self.assertRaises(ValueError):query_scene(without,dict(request,operation='query_prior_geometry',points=[[0,0]]))
        # The new optional layer does not break loading old scenes.
        source.save(self.path/'old_scene')
        self.assertIsNone(SceneInputs.load(self.path/'old_scene').prior_geometry)

if __name__ == '__main__':
    unittest.main()
