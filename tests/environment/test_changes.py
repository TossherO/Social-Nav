"""Incremental map updates and invalidation after changes."""

import unittest

import numpy as np

from navigation.planning.footprint import VehicleGeometry
from navigation.planning.inputs import load_config as planning_config
from navigation.planning.planner import Planner
from perception.environment.changes import PriorRevisions
from perception.environment.incremental import _extend_parent, merge_survey_evidence, plan_survey_ground
from perception.environment.layers import GridSnapshot, load_config
from perception.environment.occupancy import OccupancyTree

from tests.fixtures import POSE_SEARCH_LIBRARY
from tests.fixtures.maps import evidence, historical_support, observation, prior_asset
from tests.fixtures.navigation import asset, bundle, request


class ChangeTests(unittest.TestCase):
    def setUp(self):
        self.config=load_config()
        self.association=dict(map_from_local=np.eye(4).tolist(),association_session='a',association_generation=0)

    def test_historical_confirmed_free_checks_time_and_identity(self):
        from perception.environment.free_memory import LAYER, remembered_free
        from perception.environment.scene import assemble_scene

        from navigation.planning.people import PeopleModel
        cells = np.zeros((60, 60), np.int8)
        cells[30, 30] = -1
        source = prior_asset(cells.copy())
        raw = historical_support(observation(cells), source)
        association = raw.metadata['association']
        identity = [raw.metadata['session_id'], raw.metadata['generation'], raw.metadata['frame_id'],
                    association['map_id'], association['map_frame'], association['association_session'],
                    association['association_generation'], association.get('map_revision'),
                    source.manifest['snapshot_id'], source.manifest['layers_sha256']]
        raw.metadata['confirmed_free_memory'] = dict(identity=identity, as_of=10.)
        raw.layers[LAYER] = np.full((60, 60), -np.inf)
        raw.layers[LAYER][30, 30] = 8.
        current = assemble_scene(raw, clock_domain='synthetic', settings=self.config['scene'])
        self.assertEqual(remembered_free(current, asset=source)[30, 30], 8.)
        model = PeopleModel(current, planning_config()['people'])
        for confirmed in (True, False, True):
            view = model.navigation_grid(current, include_confirmed_free=confirmed)
            self.assertEqual(view[0].layers['occupancy'][30, 30], 0 if confirmed else -1)
            self.assertIs(view, model.navigation_grid(current, include_confirmed_free=confirmed))
        self.assertIsNone(remembered_free(current, asset=source, now=11.))
        raw.layers[LAYER][30, 30] = 11.
        with self.assertRaisesRegex(ValueError, 'Invalid confirmed-free evidence'):
            remembered_free(current, asset=source)
        identity[1] = 1
        self.assertIsNone(remembered_free(current, asset=source))

    def test_working_map_revokes_partial_occupied_overlap_after_window_moves_away(self):
        cells = np.zeros((60, 60), np.int8)
        cells[30, 30] = cells[34, 30] = -1
        prior = evidence(cells)
        unknown = np.full_like(cells, -1)
        missing = np.full(cells.shape, -np.inf)
        for fusion in (True, False):
            with self.subTest(fusion=fusion):
                state = PriorRevisions()
                first = state.apply(prior, evidence(unknown, 10.), self.association,
                                    scene_binding='first', confirmed_free=np.full(cells.shape, 10.))
                self.assertEqual(first.layers['occupancy'][30, 30], 0)
                self.assertEqual(first.layers['occupancy'][34, 30], 0)

                obstacle = unknown.copy()
                obstacle[30, 0] = 100
                partial = evidence(obstacle, 11.)
                partial.metadata['origin_xy'] = [3.05, 0.]
                state.apply(prior, partial, self.association, scene_binding='partial', overlay_current=False,
                            confirmed_free=missing if fusion else None)

                obstacle = unknown.copy()
                obstacle[34, 0] = 100
                touching = evidence(obstacle, 12.)
                touching.metadata['origin_xy'] = [3.1, 0.]
                state.apply(prior, touching, self.association, scene_binding='touching', overlay_current=False,
                            confirmed_free=missing if fusion else None)

                moved = evidence(unknown, 13.)
                moved.metadata['origin_xy'] = [4., 0.]
                result = state.apply(prior, moved, self.association, scene_binding='moved',
                                     confirmed_free=missing)
                self.assertEqual(result.layers['occupancy'][30, 30], -1)
                self.assertTrue(np.isnan(result.layers['revised_free_stamp'][30, 30]))
                self.assertEqual(result.layers['occupancy'][34, 30], 0)
                self.assertEqual(result.layers['revised_free_stamp'][34, 30], 10.)

    def test_ordinary_obstacle_expires_but_free_rays_remain_and_observed_wall_refreshes(self):
        engine=OccupancyTree(.1);self.addCleanup(engine.close)
        bounds=[-3,-3,-3,3,3,3]; cloud=np.array([[1.05,.05,.55]],np.float32)
        for t in (1.,2.,3.,4.):
            voxels=engine.update(cloud,[0,.05,.55],bounds,t,self.config)
            self.assertTrue((voxels[:,3]>=self.config['occupied_probability']).any())
        voxels=engine.update(np.empty((0,3)),[0,.05,.55],bounds,6.1,self.config)
        self.assertFalse((voxels[:,3]>=self.config['occupied_probability']).any())
        self.assertTrue((voxels[:,3]<=self.config['free_probability']).any())
        self.assertFalse((voxels[:,0]>1).any()) # obstacle withdrawn, not marked free

    def test_historical_local_free_cannot_become_new_evidence_to_clear_prior(self):
        cells=np.zeros((60,60),np.int8);cells[20:25,30:35]=100
        prior=evidence(cells);prior.metadata.update(snapshot_id='static',frame_id='map')
        current=evidence(np.zeros_like(cells));current.layers['near_field_free']=np.ones(cells.shape,bool)
        revised=PriorRevisions().apply(prior,current,self.association,scene_binding='historical_only')
        self.assertEqual(revised.metadata['prior_revision']['free_corrections'],0)
        self.assertTrue((revised.layers['occupancy'][20:25,30:35]==100).all())

    def test_lifecycle_and_backward_seek_discard_free_corrections(self):
        cells=np.zeros((60,60),np.int8);cells[22,32]=100;prior=evidence(cells)
        state=PriorRevisions();free=evidence(np.zeros_like(cells))
        state.apply(prior,free,self.association,scene_binding='free')
        for stamp,generation in ((9.,0),(12.,1)):
            result=state.apply(prior,evidence(np.full_like(cells,-1),stamp,generation),
                               self.association,scene_binding='reset')
            self.assertEqual(result.layers['occupancy'][22,32],100)

    def test_assumed_free_reference_requires_observation_and_revision_preserves_provenance(self):
        cells=np.zeros((60,60),np.int8)
        source=asset(cells)
        source.snapshot.metadata.update(free_assumption='no_filtered_endpoint_in_cell',
                                        reference_policy='unobserved_cells_assumed_free')
        geometry=VehicleGeometry([[-.1,-.1],[.1,-.1],[.1,.1],[-.1,.1]],np.eye(4),source='synthetic')
        config=planning_config();config['algorithm']='hybrid_astar'
        config['pose_search']['native_library']=str(POSE_SEARCH_LIBRARY)
        result=Planner(config,geometry).query(request(start=[2.,3.,0],goal=[4.,3.]),asset=source)
        self.assertEqual(result['status'],'path_found',result)
        self.assertTrue(result['unobserved_free_assumed'])
        self.assertEqual(result['reference_policy'],'unobserved_cells_assumed_free')
        self.assertFalse(result['current_path_valid']);self.assertTrue(result['needs_observation'])

        prior=evidence(cells);prior.layers['assumed_free']=np.ones(cells.shape,bool)
        current=cells.copy();current[20,20]=100
        revised=PriorRevisions().apply(prior,evidence(current),self.association,scene_binding='observed')
        self.assertEqual(revised.layers['occupancy'][20,20],100)
        self.assertFalse(revised.layers['assumed_free'][20,20])
        self.assertTrue(revised.layers['assumed_free'][10,10])

    def test_manual_free_map_is_a_static_reference_and_mapped_checks_still_apply(self):
        cells = np.zeros((60, 60), np.int8)
        source = asset(cells)
        manual = np.zeros(cells.shape, bool); manual[50, 50] = True
        source.snapshot.layers['manual_edit'] = manual
        # Older edited packages have a per-cell mask but no aggregate metadata.
        geometry = VehicleGeometry([[-.1,-.1],[.1,-.1],[.1,.1],[-.1,.1]], np.eye(4), source='synthetic')
        planner = Planner(planning_config(), geometry)
        static = planner.query(request(), asset=source)
        self.assertEqual(static['status'], 'path_found', static)
        self.assertTrue(static['manual_free_present'])
        self.assertTrue(static['unobserved_free_assumed'])
        self.assertEqual(static['reference_policy'], 'unobserved_cells_assumed_free')
        self.assertFalse(static['current_path_valid'])
        self.assertTrue(static['global_reference_only'])
        self.assertTrue(static['needs_observation'])

        current = planner.query(request('mapped'), scene=bundle(), asset=source, now=10., clock_domain='synthetic')
        self.assertEqual(current['status'], 'path_found', current)
        self.assertTrue(current['manual_free_present'])
        self.assertTrue(current['current_path_valid'])
        self.assertEqual(current['local_check']['status'], 'free')

        # A manual occupied or unknown cell is not an assumed free cell.
        cells[50, 50] = 100
        result = planner.query(request(), asset=source)
        self.assertFalse(result['manual_free_present'])
        self.assertFalse(result['unobserved_free_assumed'])

    def test_global_background_and_current_collision_evidence_remain_distinct(self):
        cells=np.zeros((60,60),np.int8);prior=evidence(cells)
        local=cells.copy();local[20,20]=100;current=evidence(local)
        state=PriorRevisions()
        view=state.apply(prior,current,self.association,scene_binding='occupied')
        background=state.apply(prior,current,self.association,scene_binding='occupied',overlay_current=False)
        self.assertEqual(view.layers['occupancy'][20,20],100)
        self.assertEqual(background.layers['occupancy'][20,20],0)
        self.assertEqual(current.layers['occupancy'][20,20],100)


def _layers(cells, height):
    cells = np.atleast_2d(np.asarray(cells, np.int8))
    ground = np.atleast_2d(np.asarray(height, np.float32))
    return dict(occupancy=cells, ground_z=ground, ground_support=np.isfinite(ground),
        observed=(cells != -1), last_observed=np.where(cells != -1, 10., np.nan),
        coverage=(cells == 0).astype(np.float32), obstacle_min_z=np.where(cells == 100, .2, np.nan),
        obstacle_max_z=np.where(cells == 100, .8, np.nan), endpoint_count=(cells == 100).astype(np.int32))


class IncrementalEnvironmentTests(unittest.TestCase):
    def test_resurvey_requires_repeated_crossings_in_each_height_range(self):
        from unittest.mock import patch
        from perception.environment.flat_map import _warm_rays
        from perception.environment.incremental import _crossed_obstacles

        config = load_config()
        targets = np.array([[False, True, False]])
        layers = dict(ground_z=np.zeros((1, 3), np.float32),
                      obstacle_min_z=np.full((1, 3), .2, np.float32),
                      obstacle_max_z=np.full((1, 3), 1.4, np.float32))
        _warm_rays()
        for heights, expected in [([.3, .8, 1.3]*2 + [.3, .8], False), ([.3, .8, 1.3]*3, True)]:
            scans = [({'rays_used': True}, (float(i), None, None, None,
                      np.array([[1., .05, h]]), np.array([[.05, .05, h]])))
                     for i, h in enumerate(heights)]
            with patch('perception.environment.scans.read_scans', return_value=scans), \
                 patch('perception.environment.fusion._scan_geometry', side_effect=lambda _, data, timeline: data):
                result = _crossed_obstacles(dict(path='', timeline=None), np.zeros(2), layers, targets, config)
            self.assertEqual(result[0, 1], expected)

    def test_regional_replacement_needs_fresh_free_evidence_and_respects_bounds(self):
        from perception.mapping_localization.update_map import survey_masks
        policy = dict(bounds_xy=[0, 0, 5, 1], replacement_polygons={
            'parking': [[1,0],[6,0],[6,1],[1,1]]})
        _, replace = survey_masks(policy, np.c_[np.arange(6)+.5, np.full(6,.5)])
        np.testing.assert_array_equal(replace, [False, True, True, True, True, False])
        config = load_config()
        parent = _layers([100]*6, [0]*6)
        survey = _layers([0,0,-1,-1,100,0], [0]*6)
        survey['observed'][:] = True
        survey['last_observed'][:] = 20.
        survey['coverage'][0,2:4] = .5
        survey['ground_scan_column_observed'] = survey['ground_support'].copy()
        ground, masks = plan_survey_ground(parent, survey, config)
        masks.update(replacement_area=replace[None,:], probe_crossed=np.arange(6)[None,:]==2)
        merge_survey_evidence(parent, survey, ground, masks, config, survey_start=19.,
                              survey_index=1, protected_occupied=np.ones((1,6),bool))
        np.testing.assert_array_equal(parent['occupancy'], [[100,0,0,-1,100,100]])


    def test_merge_retains_times_and_manual_edits_and_only_accepts_supported_changes(self):
        config = load_config()
        parent = _layers(
            [0, 0, 100, 100, 0, -1, -1, 0, 100, -1, 100, 0],
            [0, 0, 0, 0, .3, 0, np.nan, np.nan, 0, np.nan, .02, 0])
        parent['last_observed'][0, 7] = np.nan
        parent['last_observed'][0, 8] = 30.
        parent['manual_edit'] = np.zeros((1,12), bool)
        parent['manual_edit'][0, 7] = True
        parent['assumed_free'] = parent['manual_edit'].copy()
        parent['ground_support'][0, 10] = False
        parent['ground_z'][0, 7] = .05
        parent['ground_estimated'] = parent['manual_edit'].copy()
        survey = _layers(
            [-1, 100, 0, 0, 0, 0, 0, 100, 0, -1, 100, 0],
            [np.nan, 0, .02, 0, 0, 0, 0, 0, 0, .4, .07, .02])
        survey['last_observed'][:] = 20.
        survey['ground_scan_column_observed'] = survey['ground_support'].copy()
        projection, masks = plan_survey_ground(parent, survey, config)
        protected = np.zeros((1,12), bool)
        protected[0, 3] = True
        masks, counts = merge_survey_evidence(parent, survey, projection, masks, config,
                                               survey_start=19., survey_index=1, protected_occupied=protected)
        np.testing.assert_array_equal(parent['occupancy'], [[0, 100, 0, 100, -1, 0, 0, 0, 100, -1, 100, 0]])
        np.testing.assert_allclose(parent['last_observed'], [[10,20,20,10,np.nan,20,20,np.nan,30,np.nan,10,10]])
        np.testing.assert_allclose(parent['ground_z'], [[0,0,0,0,.3,0,0,.05,0,np.nan,.07,0]])
        self.assertFalse(parent['observed'][0, 4])
        self.assertEqual(parent['coverage'][0, 4], 0.)
        self.assertTrue(masks['ground_seam_conflict'][0, 9])
        self.assertTrue(masks['manual_review'][0, 7])
        self.assertTrue(parent['ground_estimated'][0, 7])
        self.assertTrue(parent['assumed_free'][0, 7])
        self.assertAlmostEqual(parent['obstacle_min_z'][0, 10], .15)
        self.assertEqual(counts['cleared_occupied'], 1)

    def test_refines_weak_ground_with_direct_scan_support_and_unchanged_collision_bands(self):
        config = load_config()
        parent = _layers([0, 100, 0, 0, -1, -1, 100, -1, -1],
                         [0., 0., 0., 0., 0., 0., 0., .17, .15])
        parent['ground_weak_support'] = np.array([[1,1,0,1,1,1,1,0,1]], bool)
        parent['manual_edit'] = np.zeros((1,9), bool)
        parent['manual_edit'][0, 3] = True
        parent['ground_scan_undersampled'] = parent['ground_weak_support'].copy()
        survey = _layers([-1, -1, -1, -1, -1, 100, -1, -1, -1],
                         [.02, .02, .02, .02, .05, .05, -.06, .17, .11])
        survey['ground_scan_column_observed'] = np.ones((1,9), bool)
        survey['ground_scan_column_observed'][0, 8] = False
        survey['last_observed'][:] = 20.
        ground, masks = plan_survey_ground(parent, survey, config)
        masks, counts = merge_survey_evidence(parent, survey, ground, masks, config, survey_start=19., survey_index=1)

        # Same physical collision columns preserve original classifications
        # and timestamps. Unknown without any collision evidence can improve
        # even when its potential column changes.
        np.testing.assert_allclose(parent['ground_z'], [[.02,.02,0.,0.,.05,0.,0.,.17,.15]])
        np.testing.assert_allclose(parent['last_observed'], [[10,10,10,10,np.nan,20,10,np.nan,np.nan]])
        np.testing.assert_array_equal(parent['occupancy'], [[0,100,0,0,-1,100,100,-1,-1]])
        self.assertAlmostEqual(parent['obstacle_min_z'][0,1]+parent['ground_z'][0,1], .2)
        self.assertTrue(masks['ground_refinement_blocked_collision_band'][0, 5])
        self.assertTrue(masks['ground_refinement_blocked_collision_band'][0, 6])
        self.assertEqual(counts['ground_refined'], 3)

    def test_old_cell_lattice_and_values_survive_extension(self):
        cfg = load_config()
        parent = GridSnapshot(dict(origin_xy=[-.100003, .299997], shape=[2, 2], resolution=.1),
                              _layers([[0, -1], [-1, 100]], [[0, np.nan], [np.nan, .02]]))
        points = np.array([[-.205, .45, 0.], [.02, .34, .02]], np.float32)
        origin, extended, region = _extend_parent(parent, points, cfg)
        self.assertEqual(extended['occupancy'].shape, (2, 4))
        np.testing.assert_allclose(origin, [-.300003, .299997], atol=1e-12)
        for name, old in parent.layers.items():
            np.testing.assert_array_equal(extended[name][region], old)
        self.assertTrue(np.isnan(extended['last_observed'][0,0]))
