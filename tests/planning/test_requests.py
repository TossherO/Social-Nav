"""Planner requests, route input and path feasibility."""

import copy
import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import yaml

from navigation.planning.__main__ import main
from navigation.planning.continuity import context_binding
from navigation.planning.footprint import VehicleGeometry, compact_poses, footprint_status, swept_check
from navigation.planning.inputs import load_config
from navigation.planning.map_keepout import local_segments, sweep_hits_segments
from navigation.planning.planner import Planner, PlanningSession
from navigation.planning.route import RoutePlan, _lookahead
from perception.environment.layers import load_config as environment_config
from perception.environment.scene import assemble_scene

from tests.fixtures.navigation import asset, bundle, grid, request, square_vehicle_geometry
from tests.fixtures.reference import reference


class PlanningTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config()
        self.geometry = square_vehicle_geometry()
        self.planner = Planner(self.config, self.geometry)

    def query(self, req=None, **kwargs):
        return self.planner.query(req or request(), **kwargs)

    def test_retained_reference_is_rechecked_and_never_claims_the_old_start_is_actual(self):
        # Use a forward-facing reference so this case exercises tail reuse,
        # independent of the grid searcher's initial cell-centre heading.
        req=request('local',goal=[4.5,2.],algorithm='hybrid_astar')
        first=self.query(req,scene=bundle(),now=10.,clock_domain='synthetic')
        self.assertEqual(first['status'],'path_found',first)
        current=grid();current.metadata['world_from_lidar'][0][3]=2.06
        current.metadata['snapshot_id']='local:new'
        scene=assemble_scene(current,clock_domain='synthetic',settings=environment_config()['scene'])
        second=self.query(req,scene=scene,now=10.,clock_domain='synthetic')
        self.assertEqual(second['status'],'path_found',second)
        continuity=second['reference_continuity']
        self.assertEqual(continuity['origin_result'],first['result_binding'])
        self.assertEqual(continuity['current_scene_binding'],scene.record['input_fingerprint'])
        self.assertFalse(continuity['start_is_actual']);self.assertFalse(second['current_path_valid'])
        self.assertTrue(second['global_reference_only']);self.assertEqual(second['start'][0],2.06)
        earlier=grid();earlier.metadata['stamp_s']=9.9
        old_scene=assemble_scene(earlier,clock_domain='synthetic',settings=environment_config()['scene'])
        reversed_time=self.query(req,scene=old_scene,now=9.9,clock_domain='synthetic')
        self.assertNotIn('reference_continuity',reversed_time)
        changed=self.query(dict(req,goal_revision=1,goal=[4.,3.]),scene=scene,now=10.,clock_domain='synthetic')
        self.assertNotIn('reference_continuity',changed)

    def test_search_replacement_does_not_inherit_unusable_reference_lineage(self):
        scene=bundle()
        req=request('local',goal=[3.5,2.,0.],algorithm='hybrid_astar')
        planner=Planner(self.config,self.geometry,require_actual_start=True,retain_reference_prefix=True)
        planner._previous_reference=dict(context=context_binding(req,scene,None),
            path=[[2.,2.,0.],[2.8,2.02,0.],req['goal']],source_result='prior',
            origin_result='prior',origin_as_of=10.,verified_as_of=10.)
        result=planner.query(req,scene=scene,now=10.,clock_domain='synthetic',
            verified_reference_cursor=dict(result_binding='prior',path_index=0))
        self.assertEqual(result['search_backend'],'bounded_curvature_hybrid_astar',result)
        self.assertNotIn('reference_continuity',result)
        self.assertTrue(result['current_path_valid'])
        self.assertEqual(planner._previous_reference['origin_result'],result['result_binding'])

    def test_footprint_checks_unknown_occupied_exterior_and_rotation_sweep(self):
        cells = np.zeros((60, 60), np.int8); cells[20, 22] = -1
        self.assertEqual(footprint_status(grid(cells), self.geometry, [2.1, 2.1, 0], .01), 'unknown')
        cells[20, 22] = 100
        self.assertEqual(footprint_status(grid(cells), self.geometry, [2.1, 2.1, 0], .01), 'occupied')
        self.assertEqual(footprint_status(grid(), self.geometry, [0, 0, 0], .01), 'outside')
        long = VehicleGeometry([[-.7, -.12], [.7, -.12], [.7, .12], [-.7, .12]], np.eye(4), source='synthetic')
        cells = np.zeros((60, 60), np.int8); cells[24, 24] = 100
        checked = swept_check(grid(cells), long, np.array([[2, 2, 0], [2, 2, np.pi/2]]), .01, 2000)
        self.assertEqual(checked['status'], 'occupied')

    def test_unknown_start_is_not_cleared_and_input_is_not_modified(self):
        cells = np.zeros((60, 60), np.int8); cells[20, 20] = -1; before = cells.copy()
        result = self.query(asset=asset(cells))
        self.assertEqual(result['reason'], 'start_footprint_unknown')
        np.testing.assert_array_equal(cells, before)

    @unittest.skipUnless(Path(load_config()['native_library']).is_file(), 'Build official Noetic bridge to run native search')
    def test_both_real_searches_path_checks_and_disconnected_unknown_barrier(self):
        cells = np.zeros((60, 60), np.int8); cells[30, :40] = 100
        for algorithm in ('dijkstra', 'astar'):
            result = self.query(request(algorithm=algorithm), asset=asset(cells))
            self.assertEqual(result['status'], 'path_found', result)
            self.assertEqual(result['footprint_check']['status'], 'free')
            self.assertFalse(result['executable'])
            self.assertEqual(result['path'][0][:2], [2., 2.])
            self.assertEqual(result['path'][-1][:2], [4., 4.])
            cells[30, :] = -1
            self.planner._cost_binding = None
            self.assertIn(self.query(request(algorithm=algorithm), asset=asset(cells))['status'], ('no_path','unavailable'))
            cells[30, :] = 0; cells[30, :40] = 100

    @unittest.skipUnless(Path(load_config()['native_library']).is_file(), 'Native bridge absent')
    def test_current_unknown_withdraws_local_validity_but_keeps_static_reference(self):
        cells = np.zeros((60, 60), np.int8); cells[30, :] = -1
        result = self.query(request('mapped'), scene=bundle(cells), asset=asset(), now=10., clock_domain='synthetic')
        self.assertEqual(result['status'], 'path_found')
        self.assertFalse(result['current_path_valid'])
        self.assertEqual(result['local_check']['status'], 'unknown')
        self.assertGreater(result['local_check']['valid_distance_m'], 0.)

    def test_scene_requires_past_fresh_pose_and_same_clock_and_map(self):
        for now, clock, expected in [(9.9, 'synthetic', 'geometry_future_or_stale'),
                                      (11., 'synthetic', 'geometry_future_or_stale'),
                                      (10., 'wrong', 'clock_domain_mismatch')]:
            result = self.query(request('mapped'), scene=bundle(), asset=asset(), now=now, clock_domain=clock)
            self.assertEqual(result['reason'], expected)
        result = self.query(request('mapped'), scene=bundle(associated=False), asset=asset(), now=10., clock_domain='synthetic')
        self.assertEqual(result['reason'], 'association_unavailable')
        wrong = asset(); wrong.snapshot.metadata['map_id'] = 'other'
        self.assertEqual(self.query(request('mapped'), scene=bundle(), asset=wrong, now=10., clock_domain='synthetic')['reason'], 'association_map_mismatch')

    def test_map_keepout_segments_block_both_directions_with_live_free_evidence(self):
        source=asset()
        scene=bundle()
        lines=[[[1.2,0.],[1.2,6.]],[[3.,0.],[3.,6.]]]
        for goal,other_line in (([.6,2.],lines[1]),([4.,2.],lines[0])):
            with self.subTest(goal=goal):
                req=request('mapped',goal=goal,algorithm='hybrid_astar')
                allowed=self.query(dict(req,map_keepout_segment=other_line),scene=scene,
                                   asset=source,now=10.,clock_domain='synthetic')
                self.assertEqual(allowed['status'],'path_found',allowed)
                blocked=self.query(dict(req,map_keepout_segments=lines),scene=scene,
                                   asset=source,now=10.,clock_domain='synthetic')
                self.assertIn(blocked['status'],('no_path','unavailable'),blocked)
                self.assertFalse(blocked['current_path_valid'])
                self.assertFalse(blocked['path'])

    def test_local_requests_enforce_fixed_map_segments_and_fresh_association(self):
        source=asset()
        source.passage_keepout_segments=([[3.5,0.],[3.5,6.]],[[4.6,0.],[4.6,6.]])
        snapshot=bundle().geometry
        snapshot.metadata['association']['map_from_local'][0][3]=1.
        scene=assemble_scene(snapshot,clock_domain='synthetic',settings=environment_config()['scene'])
        req=request('local',goal=[4.,2.],algorithm='hybrid_astar')
        req.pop('map_snapshot_id')
        segments=local_segments(req,scene,source,self.geometry,self.config,now=10.)
        np.testing.assert_allclose(segments,[[[2.5,0.],[2.5,6.]],[[3.6,0.],[3.6,6.]]])
        self.assertTrue(sweep_hits_segments(segments,self.geometry,[[3.,2.,0.],[4.,2.,0.]],0.))
        result=self.query(req,scene=scene,asset=source,now=10.,clock_domain='synthetic')
        self.assertIn(result['status'],('no_path','unavailable'),result)
        self.assertFalse(result['path'])
        with self.assertRaisesRegex(ValueError,'association_future_or_stale'):
            local_segments(req,scene,source,self.geometry,self.config,now=10.41)
        unavailable=self.query(req,scene=bundle(associated=False),asset=source,
                               now=10.,clock_domain='synthetic')
        self.assertEqual(unavailable['reason'],'association_unavailable')

    def test_cancellation_seek_revisions_and_late_result_cannot_restore_path(self):
        session = PlanningSession(); req = request()
        first = session.begin(req)
        result = self.query(req, asset=asset())
        session.begin(request(request_id='new'))
        self.assertFalse(session.accept(first, result))
        session.invalidate('seek'); self.assertFalse(session.accept(first, result))
        session.begin(req)
        with self.assertRaises(ValueError): session.begin(request(goal=[3., 3.]))
        session.begin(request(goal_revision=1, goal=[3., 3.]))
        with self.assertRaises(ValueError): session.begin(req)

    def test_localization_reset_requires_new_goal_revision(self):
        session = PlanningSession(); req = request('local')
        session.begin(req, bundle())
        with self.assertRaises(ValueError): session.begin(req, bundle(generation=1))
        session.begin(request('local', goal_revision=1), bundle(generation=1))
        with self.assertRaises(ValueError): session.begin(request('local', goal_revision=2), bundle())
        session.invalidate('seek')
        session.begin(req, bundle())

    @unittest.skipUnless(Path(load_config()['native_library']).is_file(), 'Native bridge absent')
    def test_result_acceptance_binds_map_and_detects_changed_results(self):
        session = PlanningSession(); req = request(); original = asset()
        ticket = session.begin(req, asset=original)
        result = self.query(req, asset=original)
        self.assertTrue(session.accept(ticket, result))
        self.assertIsNotNone(session.current)
        changed = copy.deepcopy(result); changed['path'][0][0] += 1
        self.assertFalse(session.accept(ticket, changed))
        ticket = session.begin(req, asset=asset(np.ones((60,60),np.int8)*100))
        self.assertFalse(session.accept(ticket, result))

    def test_translation_checks_the_interior_and_preserves_a_safe_prefix(self):
        cells=np.zeros((60,60),np.int8);poses=np.array([[1.,2.5,0.],[5.,2.5,0.]])
        self.assertEqual(swept_check(grid(cells),self.geometry,poses,.01,3)['status'],'free')
        cells[24:27,30]=100
        result=swept_check(grid(cells),self.geometry,poses,.01,2000)
        self.assertEqual(result['status'],'occupied')
        self.assertGreater(result['valid_distance_m'],1.)
        self.assertLess(result['valid_distance_m'],1.8)
        # Compaction must preserve a reverse segment and an in-place rotation.
        original=np.array([[1,2,0],[2,2,0],[3,2,0],[2,2,0],[2,2,1.]])
        np.testing.assert_allclose(compact_poses(original),original[[0,2,3,4]])

    @unittest.skipUnless(Path(load_config()['native_library']).is_file(), 'Native bridge absent')
    def test_local_replanning_keeps_global_goal_and_refuses_an_unknown_barrier(self):
        def tilted_scene(cells):
            # Rotate about the start so only the global occupancy overlay is gated.
            snapshot=bundle(cells).geometry
            cos,sin=np.cos(.2),np.sin(.2)
            snapshot.metadata['association']['map_from_local']=[
                [1,0,0,0],[0,cos,-sin,2*(1-cos)],[0,sin,cos,-2*sin],[0,0,0,1]]
            return assemble_scene(snapshot,clock_domain='synthetic',settings=environment_config()['scene'])

        cells=np.zeros((60,60),np.int8);cells[18:23,35:38]=100
        self.planner.config['local_replanning']['lookahead_m']=4.
        lines=[[[0.,.8],[6.,.8]],[[0.,3.2],[6.,3.2]]]
        req=request('mapped',goal=[5.2,2.],map_keepout_segments=lines)
        scene=tilted_scene(cells)
        result=self.query(req,scene=scene,asset=asset(),now=10.,clock_domain='synthetic')
        self.assertEqual(result['status'],'path_found',result)
        self.assertEqual(result['reference_overlay']['reason'],'map_local_tilt_exceeds_planar_limit')
        self.assertEqual(result['local_check']['status'],'occupied')
        self.assertEqual(swept_check(scene.geometry,self.geometry,result['path'],
                                     self.config['safety_margin_m'],10000)['status'],'occupied')
        self.assertEqual(result['local_replan']['status'],'path_found',result)
        self.assertEqual(len(result['local_replan']['request']['goal']),2)
        self.assertEqual(result['local_replan']['request']['map_keepout_segments'],lines)
        self.assertEqual(result['request']['goal'],req['goal'])
        current=result['current_local_path']
        self.assertEqual(current['source'],'local_replan')
        self.assertFalse(current['complete']);self.assertFalse(result['current_path_valid'])
        self.assertEqual(swept_check(scene.geometry,self.geometry,current['poses'],self.config['safety_margin_m'],10000)['status'],'free')
        config=copy.deepcopy(self.config);config['local_replanning']['lookahead_m']=5.
        hard=Planner(config,self.geometry).query(request('mapped',goal=[5.2,2.,0.]),scene=scene,asset=asset(),
                                               now=10.,clock_domain='synthetic')
        self.assertEqual(len(hard['local_replan']['request']['goal']),3)
        self.assertAlmostEqual(hard['local_replan']['request']['goal'][2],0.)
        cells=np.zeros_like(cells);cells[:,30]=-1
        scene=tilted_scene(cells)
        blocked=self.query(req,scene=scene,asset=asset(),now=10.,clock_domain='synthetic')
        self.assertEqual(blocked['local_check']['status'],'unknown')
        self.assertEqual(blocked['local_replan']['status'],'no_path')
        self.assertEqual(blocked['current_local_path']['source'],'static_reference_prefix')
        self.assertFalse(blocked['current_path_valid'])

    @unittest.skipUnless(Path(load_config()['native_library']).is_file(), 'Native bridge absent')
    def test_full_footprint_search_recovers_narrow_routes_without_clearing_unknown(self):
        geometry=VehicleGeometry.historical(self.config['geometry_reference'])
        cells=np.full((60,60),-1,np.int8);cells[20:30,5:55]=0
        req=request(start=[1.5,2.5,0.],goal=[4.,2.5,0.])
        result=Planner(self.config,geometry).query(req,asset=asset(cells))
        self.assertEqual(result['status'],'path_found',result)
        self.assertEqual(result['search_backend'],'bounded_curvature_hybrid_astar')
        np.testing.assert_allclose(result['path'][0],req['start'])
        np.testing.assert_allclose(result['path'][-1],req['goal'])
        self.assertEqual(result['footprint_check']['status'],'free')
        moved=Planner(self.config,geometry)
        moved.query(req,asset=asset(cells))
        second=dict(req,start=[1.55,2.5,0.])
        next_result=moved.query(second,asset=asset(cells))
        self.assertEqual(next_result['status'],'path_found',next_result)
        self.assertTrue(next_result['search_attempts'][-1]['geometry_cache_reused'])
        np.testing.assert_allclose(next_result['path'][0],second['start'])
        legacy=copy.deepcopy(self.config);legacy['search_geometry']='circle';legacy['pose_search']['enabled']=False
        self.assertEqual(Planner(legacy,geometry).query(req,asset=asset(cells))['status'],'no_path')
        cells[20:30,30]=-1
        self.assertNotEqual(Planner(self.config,geometry).query(req,asset=asset(cells))['status'],'path_found')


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
            source.ramp_polygons = (np.array([[1.,16.],[2.,16.],[2.,20.],[1.,20.]]),)
            source.surveyed_slopes = (dict(polygon_xy=source.ramp_polygons[0].tolist(),
                gravity_polygon_xy=[[.5,15.],[2.5,15.],[2.5,21.],[.5,21.]]),)
            worker = _load_asset(_asset_packet(source))
            from perception.environment.navigation import planar_projection_allowed
            tilt = np.eye(4)
            tilt[:2,3] = [1.5, 15.5]
            tilt[1:3,1:3] = [[np.cos(.16), -np.sin(.16)], [np.sin(.16), np.cos(.16)]]
            self.assertTrue(planar_projection_allowed(tilt, worker, np.eye(4)))
            source.surveyed_slopes = ()
            worker = _load_asset(_asset_packet(source), worker)
            self.assertFalse(planar_projection_allowed(tilt, worker, np.eye(4)))
            tilt[1,3] = 17.
            self.assertTrue(planar_projection_allowed(tilt, worker, np.eye(4)))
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


class RouteTests(unittest.TestCase):
    def setUp(self):
        self.route=RoutePlan(reference());self.config=load_config()
        self.geometry=square_vehicle_geometry()
        self.args=dict(task_id='task',goal_revision=1,now=10.,clock_domain='synthetic',config=self.config)

    def test_route_requests_stop_only_at_an_explicit_stopping_endpoint(self):
        record=reference();record['segments'][0]['goal_behavior']='stop';route=RoutePlan(record)
        result=route.request('inside',bundle(),self.geometry,asset=asset(),**self.args)
        self.assertEqual(result['request']['goal_behavior'],'pass_through')
        result=route.request('inside',bundle(),self.geometry,asset=asset(),lookahead_m=4.,**self.args)
        self.assertEqual(result['request']['goal_behavior'],'stop')

    def test_anchor_rejects_reset_future_wrong_route_and_clock(self):
        scene=bundle();anchor=self.route.bind_anchor('door',scene,now=10.,clock_domain='synthetic',config=self.config)
        for target in (bundle(generation=1),):
            with self.assertRaises(ValueError):self.route.request('outside',target,self.geometry,anchor=anchor,**self.args)
        with self.assertRaises(ValueError):self.route.bind_anchor('door',bundle(associated=False),now=10.,clock_domain='synthetic',config=self.config)
        other=reference();other['source']='different';changed=RoutePlan(other)
        with self.assertRaises(ValueError):changed.request('outside',scene,self.geometry,anchor=anchor,**self.args)
        with self.assertRaises(ValueError):self.route.request('outside',scene,self.geometry,anchor=anchor,**dict(self.args,clock_domain='other'))
        with self.assertRaises(ValueError):self.route.request('outside',scene,self.geometry,anchor=replace(anchor,stamp_s=11.),**self.args)
        wrong=asset();wrong.snapshot.metadata['map_id']='other'
        with self.assertRaises(ValueError):self.route.request('inside',scene,self.geometry,asset=wrong,**self.args)

    def test_floor_transition_never_advances_from_a_timestamp(self):
        result=self.route.request('lift',bundle(),self.geometry,**self.args)
        self.assertEqual(result['status'],'waiting_for_external_confirmation');self.assertIsNone(result['request'])

    def test_matching_does_not_jump_to_end_of_loop_or_go_backwards(self):
        points=np.array([[0,0],[10,0],[10,10],[0,10],[0,0],[0,-10]])
        _,progress,_,_=_lookahead(points,np.array([0,0]),0.,2.,5.,2.)
        self.assertEqual(progress,0.)
        with self.assertRaises(ValueError):_lookahead(points,np.array([8,8]),0.,2.,5.,2.)
        _,progress,_,_=_lookahead(points,np.array([2,0]),3.,2.,5.,2.)
        self.assertEqual(progress,3.)
