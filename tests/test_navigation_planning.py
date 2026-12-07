"""Geometry safety, real upstream searches, and stale-result/lifecycle boundaries."""
import copy
import json
from pathlib import Path
import unittest
import numpy as np
from perception.environment.layers import load_config as environment_config
from perception.environment.scene import assemble_scene
from navigation.kinematics import advance
from navigation.planning.continuity import context_binding
from navigation.planning.inputs import load_config
from navigation.planning.footprint import VehicleGeometry, footprint_status, swept_check, path_poses, compact_poses
from navigation.planning.map_keepout import local_segments, sweep_hits_segments
from navigation.planning.motion import twists
from navigation.planning.planner import Planner, PlanningSession
from navigation.planning.rollout import reference_actions
from tests.navigation_fixtures import grid, bundle, asset, request


class PlanningTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config()
        self.geometry = VehicleGeometry([[-.2, -.2], [.2, -.2], [.2, .2], [-.2, .2]], np.eye(4), source='synthetic')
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

    def test_retained_reference_does_not_clear_new_unknown_or_occupied_cells(self):
        req=request('local',goal=[4.5,2.])
        self.query(req,scene=bundle(),now=10.,clock_domain='synthetic')
        cells=np.zeros((60,60),np.int8);cells[:,30]=-1
        r=self.query(req,scene=bundle(cells),now=10.,clock_domain='synthetic')
        self.assertNotIn('reference_continuity',r)
        self.assertNotEqual(r['status'],'path_found');self.assertEqual(cells[20,30],-1)

    def test_reference_revalidation_preserves_arc_curvature_and_pending_cusp(self):
        scene=bundle()
        measured=np.array([2.,2.,0.])
        for gear in (1,-1):
            for turn in (.45,-.45):
                with self.subTest(gear=gear,turn=turn):
                    travel=gear*.5
                    origin=advance(measured,(-travel,-turn),.55)+[0.,.03,0.]
                    cusp=advance(origin,(travel,turn),1.)
                    goal=advance(cusp,(-gear,0.),1.)
                    path=np.vstack([origin,cusp,goal])
                    req=request('local',goal=goal.tolist(),algorithm='hybrid_astar')
                    planner=Planner(self.config,self.geometry,require_actual_start=True,retain_reference_prefix=True)
                    planner._previous_reference=dict(context=context_binding(req,scene,None),path=path,
                        source_result='prior',origin_result='prior',origin_as_of=10.,verified_as_of=10.)
                    updated=planner.query(req,scene=scene,now=10.,clock_domain='synthetic',
                        verified_reference_cursor=dict(result_binding='prior',path_index=0))
                    self.assertEqual(updated['search_backend'],'revalidated_curvature_reference',updated)
                    clipped,directions,cuts=reference_actions(updated['path'])
                    np.testing.assert_allclose(clipped[1:],path[1:])
                    np.testing.assert_array_equal(directions,[gear,-gear])
                    np.testing.assert_array_equal(cuts,[0,1,2])
                    vx,vy,yaw=twists(clipped[:2],1.)[0]
                    self.assertAlmostEqual(yaw/vx,turn/travel)
                    self.assertAlmostEqual(vy,0.)
                    self.assertFalse(updated['current_path_valid'])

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

    def test_historical_lidar_is_not_the_base_origin(self):
        geometry = VehicleGeometry.historical(self.config['geometry_reference'])
        pose = geometry.pose(np.eye(4))
        np.testing.assert_allclose(pose, [-.67, -.33, 0.])
        self.assertGreater(geometry.radius, .8)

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

    def test_unknown_xy_goal_returns_serializable_unavailability(self):
        cells=np.zeros((60,60),np.int8);cells[40,40]=-1
        result=self.query(asset=asset(cells))
        self.assertEqual(result['reason'],'goal_unknown')
        self.assertIs(result['needs_observation'],True)
        json.dumps(result,allow_nan=False)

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

    def test_metadata_tampering_and_nonfinite_goal_fail_closed(self):
        scene = bundle(); scene.record['as_of'] = 12.
        self.assertEqual(self.query(request('local'), scene=scene, now=12., clock_domain='synthetic')['status'], 'invalid_input')
        # Nonfinite values must be rejected before JSON binding, with a clear exception.
        with self.assertRaises(ValueError): self.query(request(goal=[np.nan, 2.]), asset=asset())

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

    def test_swept_check_budget_and_single_point_path(self):
        self.assertEqual(swept_check(grid(), self.geometry, path_poses([[2, 2]], 0.), .01, 100)['status'], 'free')
        self.assertEqual(swept_check(grid(), self.geometry, path_poses([[2, 2], [4, 4]], 0.), .01, 1)['status'], 'budget_exceeded')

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

    def test_adaptive_sweep_preserves_real_margin_in_a_tight_straight_passage(self):
        cells=np.zeros((60,60),np.int8);cells[:,18]=100
        # Actual gap is 0.055m, enough for the requested 0.05m margin.
        poses=np.array([[2.155,2.,np.pi/2],[2.155,4.,np.pi/2]])
        self.assertEqual(swept_check(grid(cells),self.geometry,poses,.05,20000)['status'],'free')
        cells[:,19]=100
        self.assertEqual(swept_check(grid(cells),self.geometry,poses,.05,20000)['status'],'occupied')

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
    def test_reference_already_avoiding_local_obstacle_needs_no_local_replan(self):
        cells=np.zeros((60,60),np.int8);cells[18:23,35:38]=100
        scene=bundle(cells)
        req=request('mapped',goal=[5.2,2.])
        result=self.query(req,scene=scene,asset=asset(),now=10.,clock_domain='synthetic')
        self.assertEqual(result['reference_overlay']['current_occupied_added'],15)
        self.assertEqual(result['local_check']['status'],'free')
        self.assertTrue(result['current_path_valid'])
        self.assertNotIn('local_replan',result)
        self.assertEqual(swept_check(scene.geometry,self.geometry,result['path'],
                                     self.config['safety_margin_m'],10000)['status'],'free')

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


if __name__ == '__main__': unittest.main()
