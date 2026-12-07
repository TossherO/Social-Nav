from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from perception.mapping_localization.surveyed_slope import bind_surveyed_slopes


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
