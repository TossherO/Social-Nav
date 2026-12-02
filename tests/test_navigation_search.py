"""Native search reuse must preserve input ownership and no-path semantics."""
from pathlib import Path
import unittest
from unittest.mock import patch
import weakref

import numpy as np

from navigation.planning.backend import FootprintSearch
from navigation.planning.footprint import VehicleGeometry, swept_check, wrap
from navigation.planning.inputs import load_config
from navigation.planning.motion import twists
from navigation.planning.planner import Planner
from navigation.planning.pose_grid import PoseGrid
from navigation.planning.reference import planning_config
from navigation.planning.rollout import reference_actions
from perception.environment.layers import GridSnapshot
from tests.navigation_fixtures import asset, bundle, request


POSE_SEARCH_LIBRARY = Path(__file__).resolve().parents[1] / 'outputs/runtime/build/planning/libsocial_nav_pose_search.so'


class RoundTableReferenceTests(unittest.TestCase):
    def test_approach_and_observation_replan_around_table_on_empty_lidar_grid(self):
        from navigation.planning.continuity import goal_binding
        from perception.environment.layers import load_config as environment_config
        from perception.environment.scene import assemble_scene

        geometry = VehicleGeometry([[-.2,-.2],[.2,-.2],[.2,.2],[-.2,.2]], np.eye(4), source='fixture')
        planner = Planner(load_config(),geometry,require_actual_start=True)
        scan, prior = bundle().geometry, asset()
        transform = np.eye(4)
        transform[1,3] = 1.
        scan.metadata['association']['map_from_local'] = transform.tolist()
        scene = assemble_scene(scan,clock_domain='synthetic',settings=environment_config()['scene'])
        # Independent map of the tabletop for checking the entire returned footprint.
        y,x = np.indices((60,60))
        table = ((x+.5)*.1-2.9)**2 + ((y+.5)*.1-3.)**2 <= .28**2
        audit_grid = GridSnapshot(prior.snapshot.metadata,dict(occupancy=(100*table).astype(np.int8)))
        circle = dict(center_xy_m=[2.9,3.],radius_m=.28)
        for parking in (False,True):
            with self.subTest(parking=parking):
                goal = request('mapped',goal=[3.8,3.,0.],goal_behavior='stop')
                if parking:
                    goal['use_local_approach'] = True
                def query(fields):
                    result = planner.query(fields,scene=scene,asset=prior,now=10.,clock_domain='synthetic')
                    self.assertEqual(result['status'],'path_found',result['reason'])
                    return swept_check(audit_grid,geometry,result['path'],0.,10000,prefix=False)['status']
                self.assertEqual(query(goal),'occupied')
                constrained = dict(goal,map_keepout_circle=circle)
                self.assertNotEqual(goal_binding(goal),goal_binding(constrained))
                self.assertEqual(query(constrained),'free')
        self.assertFalse(scene.geometry.layers['occupancy'].any())
        self.assertFalse(prior.snapshot.layers['occupancy'].any())


@unittest.skipUnless(POSE_SEARCH_LIBRARY.is_file(), 'Build the standalone native pose-search library')
class SearchCacheTests(unittest.TestCase):
    def setUp(self):
        self.config=load_config()
        self.config['pose_search'].update(max_expansions=10000,max_search_s=.08)
        self.cells=np.zeros((64,64),np.int8);self.cells[:,32]=100
        self.costs=np.where(self.cells==0,0,254).astype(np.uint8)
        self.clearance=np.zeros(self.cells.shape,np.float32)
        self.grid=GridSnapshot(dict(shape=[64,64],origin_xy=[0.,0.],resolution=.1),dict(occupancy=self.cells))
        self.geometry=VehicleGeometry([[-.15,-.15],[.15,-.15],[.15,.15],[-.15,.15]],np.eye(4),source='synthetic')
        self.backend=FootprintSearch(POSE_SEARCH_LIBRARY);self.addCleanup(self.backend.close)

    def search(self,goal=(4.8,3.2)):
        return self.backend.search(self.grid,self.geometry,self.config,self.clearance,self.costs,[1.6,3.2,0.],goal)

    def test_complete_field_proves_disconnection_and_reuse_checks_actual_inputs(self):
        path,first=self.search()
        self.assertIsNone(path);self.assertEqual(first['reason'],'disconnected_search_region')
        self.assertEqual(first['expanded'],0);self.assertFalse(first['heuristic_cache_reused'])
        self.assertTrue(self.search()[1]['heuristic_cache_reused'])
        self.cells[2,2]=-1
        self.assertFalse(self.search()[1]['heuristic_cache_reused'])
        self.assertTrue(self.search()[1]['heuristic_cache_reused'])
        self.costs[4,4]=35
        self.assertFalse(self.search()[1]['heuristic_cache_reused'])
        self.clearance[4,4]=.8
        self.assertFalse(self.search()[1]['heuristic_cache_reused'])
        self.assertTrue(self.search()[1]['heuristic_cache_reused'])
        self.config['pose_search']['comfort_clearance_weight'] *= .9
        self.assertFalse(self.search()[1]['heuristic_cache_reused'])
        self.assertFalse(self.search(goal=(5.,3.2))[1]['heuristic_cache_reused'])
        self.grid.metadata['origin_xy']=[.1,0.]
        self.assertFalse(self.search(goal=(5.,3.2))[1]['heuristic_cache_reused'])

    def test_partial_wavefront_is_neither_cached_nor_a_disconnection_certificate(self):
        self.config['pose_search']['max_search_s']=1e-9
        for _ in range(2):
            path,detail=self.search()
            self.assertIsNone(path)
            self.assertEqual(detail['reason'],'curvature_search_time_budget')
            self.assertFalse(detail['heuristic_cache_reused'])

    def test_disconnection_shortcut_requires_base_centre_inside_footprint(self):
        self.geometry=VehicleGeometry(self.geometry.footprint+[.7,0.],np.eye(4),source='offset synthetic body')
        self.config['pose_search']['max_expansions']=1
        path,detail=self.search()
        self.assertIsNone(path);self.assertNotEqual(detail['reason'],'disconnected_search_region')
        self.assertEqual(detail['expanded'],1)

    def test_native_cache_keeps_owned_data_without_retaining_the_snapshot(self):
        reference=weakref.ref(self.grid)
        self.search();self.grid=None
        self.assertIsNone(reference())
        self.grid=GridSnapshot(dict(shape=[64,64],origin_xy=[0.,0.],resolution=.1),dict(occupancy=self.cells.copy()))
        self.assertTrue(self.search()[1]['heuristic_cache_reused'])


@unittest.skipUnless(POSE_SEARCH_LIBRARY.is_file(), 'Build the standalone native pose-search library')
class DifferentialSearchTests(unittest.TestCase):
    def setUp(self):
        config=planning_config(load_config())
        config['pose_search']['native_library']=str(POSE_SEARCH_LIBRARY)
        config['motion_constraints']=dict(allow_in_place_rotation=True,allow_reverse=True)
        geometry=VehicleGeometry([[-.2,-.2],[.2,-.2],[.2,.2],[-.2,.2]],np.eye(4),source='synthetic')
        self.planner=Planner(config,geometry,require_actual_start=True)

    def query(self,goal,cells=None):
        result=self.planner.query(request(start=[2.,2.,0.],goal=goal),asset=asset(cells))
        self.assertEqual(result['status'],'path_found',result)
        self.assertEqual(result['footprint_check']['status'],'free')
        path=np.asarray(result['path'])
        np.testing.assert_allclose(path[0],[2.,2.,0.])
        np.testing.assert_allclose(path[-1,:2],goal[:2],atol=1e-6)
        self.assertAlmostEqual(wrap(path[-1,2]-goal[2]),0.,places=6)
        detail=result['search_attempts'][-1]
        self.assertNotIn('min_turning_radius_m',detail)
        return twists(path,np.ones(len(path)-1)),detail

    def test_exact_endpoint_can_use_an_arc_tighter_than_the_search_samples(self):
        radius=.14;angle=.5
        for direction in (-1,1):
            with self.subTest(direction=direction):
                goal=[2.+direction*radius*np.sin(angle),2.+direction*radius*(1.-np.cos(angle)),angle]
                rates,_=self.query(goal)
                np.testing.assert_allclose(rates[:,1],0.,atol=1e-9)
                self.assertTrue(np.all(direction*rates[:,0]>0.))
                np.testing.assert_allclose(abs(rates[:,0]/rates[:,2]),radius,atol=1e-9)

    def test_coincident_heading_uses_a_spin_instead_of_a_driven_loop(self):
        from navigation.control.vehicle import load_observation_geometry
        geometry=load_observation_geometry(Path(__file__).resolve().parents[1]/'configs/wheelchair_vehicle.yaml')
        self.planner=Planner(self.planner.config,geometry,require_actual_start=True)
        rates,detail=self.query([2.,2.,np.pi/2])
        np.testing.assert_allclose(rates[:,:2],0.,atol=1e-9)
        self.assertTrue(np.all(rates[:,2]>0))
        self.assertEqual(detail['expanded'],0)

    def test_obstacle_detour_prefers_gentle_moving_arcs_when_clear(self):
        cells=np.zeros((60,60),np.int8)
        cells[31:35,12:34]=100
        rates,detail=self.query([2.,4.6,np.pi],cells)
        self.assertGreater(detail['expanded'],0)
        moving_arc=(abs(rates[:,0])>1e-7)&(abs(rates[:,2])>1e-7)
        radii=abs(rates[moving_arc,0]/rates[moving_arc,2])
        self.assertTrue(len(radii))
        self.assertTrue(np.all(radii>1.05),radii)


@unittest.skipUnless(POSE_SEARCH_LIBRARY.is_file(), 'Build the standalone native pose-search library')
class StartMotionTests(unittest.TestCase):
    start=[2.,2.,0.]
    motion=[1.,.8,.68,.544]

    def setUp(self):
        from navigation.control.vehicle import load_observation_geometry
        self.config=planning_config(load_config())
        self.config['motion_constraints']=dict(allow_in_place_rotation=True,allow_reverse=True)
        self.geometry=load_observation_geometry(Path(__file__).resolve().parents[1]/'configs/wheelchair_vehicle.yaml')
        self.backend=FootprintSearch(POSE_SEARCH_LIBRARY)
        self.addCleanup(self.backend.close)

    def grid(self,cells=None):
        return PoseGrid(asset(cells).snapshot,self.geometry,self.config,local=True,backend=self.backend)

    def check_path(self,grid,goal,**options):
        path,detail=grid.search(self.start,goal,**options)
        self.assertIsNotNone(path,detail)
        np.testing.assert_allclose(path[-1,:2],goal[:2],atol=1e-6)
        self.assertAlmostEqual(wrap(path[-1,2]-goal[2]),0.,places=6)
        self.assertEqual(swept_check(grid.snapshot,self.geometry,path,self.config['safety_margin_m'],
            self.config['max_path_samples'],prefix=False)['status'],'free')
        return int(reference_actions(path)[1][0]), detail

    def test_analytic_connector_accounts_for_initial_braking(self):
        self.config['pose_search']['max_expansions']=1
        grid=self.grid()
        goal=[1.7,1.4,-np.pi/2]
        self.assertEqual(self.check_path(grid,goal)[0],-2)
        action,detail=self.check_path(grid,goal,start_motion=self.motion)
        self.assertEqual(detail['expanded'],1)
        self.assertEqual(detail['endpoint_connections_checked'],1)
        self.assertEqual(action,1)
        self.assertEqual(detail['start_motion'],self.motion)

    def test_search_accounts_for_braking_at_first_edge_and_leaves_required_reverse_available(self):
        goal=[1.7,2.,0.]
        grid=self.grid()
        self.assertEqual(self.check_path(grid,goal)[0],-1)
        self.assertEqual(self.check_path(grid,goal,start_motion=[0.,0.,0.,0.])[0],-1)
        action,detail=self.check_path(grid,goal,start_motion=self.motion)
        self.assertGreater(detail['expanded'],1)
        self.assertEqual(action,1)
        cells=np.full((60,60),100,np.int8)
        cells[16:24,7:29]=0
        self.assertEqual(self.check_path(self.grid(cells),goal,start_motion=self.motion)[0],-1)

    def test_start_motion_is_optional_and_requires_valid_data(self):
        grid=self.grid()
        goal=[1.7,2.,0.]
        for invalid in ([1.,0.], [1.,0.,np.inf,0.], [.2,0.,-.2,0.]):
            with self.assertRaisesRegex(ValueError,'signed braking travel'):
                grid.search(self.start,goal,start_motion=invalid)
        self.assertEqual(self.check_path(grid,goal)[0],-1)
        with patch('navigation.planning.backend.ctypes.CDLL', return_value=object()):
            with self.assertRaisesRegex(RuntimeError,'Rebuild .* ABI 2'):
                FootprintSearch(POSE_SEARCH_LIBRARY)

    def test_native_score_uses_speed_limits_and_simultaneous_arc_motion(self):
        self.config['motion_constraints'].update(max_forward_mps=.7, max_reverse_mps=.25, max_angular_rps=.6)
        grid = self.grid()
        angle, radius = .6, .4
        arc_goal = [2. + radius*np.sin(angle), 2. + radius*(1.-np.cos(angle)), angle]
        arc, detail = grid.search(self.start, arc_goal)
        self.assertIsNotNone(arc)
        score = grid.score_detail(arc)
        self.assertAlmostEqual(score['motion_time_s'], angle/.6)
        self.assertAlmostEqual(score['path_score_m'], detail['path_score_m'])
        for goal, seconds in (([2.5, 2., 0.], .5/.7), ([1.5, 2., 0.], .5/.25), ([2., 2., angle], angle/.6)):
            with self.subTest(goal=goal):
                self.assertAlmostEqual(grid.score_detail([self.start, goal])['motion_time_s'], seconds)

    def test_clearance_is_measured_from_the_oriented_footprint(self):
        cells = np.zeros((60, 60), dtype=np.int8)
        cells[:20] = 100
        grid = self.grid(cells)
        weight = self.config['pose_search']['comfort_clearance_weight']
        for clearance in (.02, .12, .22, .32, .36):
            y = 2. + .33 + clearance
            score = grid.score_detail([[1.2, y, 0.], [3.2, y, 0.]])
            expected = 2.*weight*max(0., 1.-clearance/.35)**2
            self.assertAlmostEqual(score['clearance_cost_m'], expected)

    def test_search_moves_clear_of_a_long_wall_on_either_side(self):
        start, goal = [2., 5., 0.], [10., 5., 0.]
        baseline = [start, goal]
        for rows in (slice(57,93), slice(107,143)):
            with self.subTest(rows=rows):
                cells = np.zeros((200,240), np.int8)
                cells[[0,-1]] = 100
                cells[:,[0,-1]] = 100
                cells[rows,75:165] = 100
                snapshot = GridSnapshot(dict(shape=list(cells.shape), origin_xy=[0.,0.], resolution=.05),
                                        dict(occupancy=cells))
                grid = PoseGrid(snapshot, self.geometry, self.config, backend=self.backend)
                route, detail = grid.search(start, goal)
                self.assertIsNotNone(route, detail)
                self.assertLess(grid.score(route), grid.score(baseline))
                self.assertEqual(swept_check(snapshot, self.geometry, baseline, 0., 200000,
                                             prefix=False)['status'], 'free')
                self.assertEqual(swept_check(snapshot, self.geometry, route, .25, 200000,
                                             prefix=False)['status'], 'free')

    def test_preferred_heading_biases_path_and_leaves_a_feasible_narrow_reverse(self):
        grid = self.grid()
        point = [1.7, 1.7]
        natural, _ = grid.search(self.start, point)
        steered, detail = grid.search(self.start, point, preferred_yaw=0.)
        np.testing.assert_allclose(steered[-1,:2], point)
        self.assertLess(abs(wrap(steered[-1,2])), abs(wrap(natural[-1,2])))
        self.assertLess(grid.score(steered, preferred_yaw=0.), grid.score(natural, preferred_yaw=0.))
        self.assertAlmostEqual(grid.score(steered, preferred_yaw=0.), detail['path_score_m'], places=4)
        self.assertGreater(abs(wrap(steered[-1,2])), .1)
        with self.assertRaisesRegex(ValueError, 'two-dimensional goal'):
            grid.search(self.start, [*point,0.], preferred_yaw=.2)
        cells = np.full((60, 60), 100, np.int8)
        cells[16:24, 7:29] = 0
        narrow, _ = self.grid(cells).search(self.start, [1.7, 2.], preferred_yaw=np.pi)
        self.assertIsNotNone(narrow)
        self.assertEqual(int(reference_actions(narrow)[1][0]), -1)

    def test_soft_heading_uses_gentle_arcs_for_a_lateral_shift(self):
        for side in (-1, 1):
            with self.subTest(side=side):
                point = [5.1, 2.+side*.275]
                route, detail = self.grid().search(self.start, point, preferred_yaw=0.)
                self.assertIsNotNone(route, detail)
                np.testing.assert_allclose(route[-1], [*point, 0.], atol=1e-6)
                rates = twists(route, np.ones(len(route)-1))
                self.assertTrue(np.all(rates[:, 0]>0.))
                self.assertLess(np.max(abs(rates[:, 2]/rates[:, 0])), .7)


@unittest.skipUnless(POSE_SEARCH_LIBRARY.is_file(), 'Build the standalone native pose-search library')
class ReferenceTangentTests(unittest.TestCase):
    def setUp(self):
        self.config=planning_config(load_config())
        self.config['pose_search']['native_library']=str(POSE_SEARCH_LIBRARY)
        self.config['motion_constraints']=dict(allow_in_place_rotation=False,allow_reverse=False,min_turning_radius_m=1.05)
        self.geometry=VehicleGeometry([[-.15,-.15],[.15,-.15],[.15,.15],[-.15,.15]],np.eye(4),source='synthetic')
        self.start=[2.,2.,0.]
        self.planner=Planner(self.config,self.geometry,require_actual_start=True)

    def query(self, snapshot, goal):
        result=self.planner.query(request(start=self.start,goal=goal),asset=snapshot)
        self.assertEqual(result['status'],'path_found',result)
        self.assertEqual(result['footprint_check']['status'],'free')
        path=np.asarray(result['path'])
        np.testing.assert_allclose(path[0],self.start)
        np.testing.assert_allclose(path[-1,:len(goal)],goal,atol=1e-6)
        return path,result['search_attempts'][-1]

    def test_xy_reference_finishes_with_a_tangent_straight(self):
        for side in (-1,1):
            with self.subTest(side=side):
                path,detail=self.query(asset(),[5.,2.+side*.35])
                turns=side*wrap(np.diff(path[:,2]))
                self.assertGreater(turns.sum(),.05)
                self.assertTrue(np.all(turns>=-1e-8))
                self.assertGreater(np.linalg.norm(path[-1,:2]-path[-2,:2]),2.)
                self.assertAlmostEqual(turns[-1],0.)
                self.assertEqual(detail['expanded'],0)

    def test_fixed_goal_yaw_keeps_the_required_final_turn(self):
        path,_=self.query(asset(),[5.,2.35,0.])
        turns=wrap(np.diff(path[:,2]))
        self.assertGreater(turns.max(),.01)
        self.assertLess(turns.min(),-.01)

    def test_coincident_goal_and_short_forward_goal(self):
        for goal in ([2.,2.],[2.005,2.000001]):
            with self.subTest(goal=goal):
                path,_=self.query(asset(),goal)
                self.assertTrue(np.isfinite(path).all())
                self.assertLess(np.linalg.norm(np.diff(path[:,:2],axis=0),axis=1).sum(),.006)

    def test_original_connector_remains_available_under_output_capacity(self):
        goal=[3.166,2.507]
        roomy,_=self.query(asset(),goal)
        self.config['max_path_samples']=27
        self.planner=Planner(self.config,self.geometry,require_actual_start=True)
        bounded,_=self.query(asset(),goal)
        self.assertGreater(roomy[-1,2]-bounded[-1,2],.1)

    def test_obstructed_tangent_keeps_a_certified_detour(self):
        clear,_=self.query(asset(),[5.,2.35])
        cells=np.zeros((60,60),np.int8)
        cells[21,34]=100
        blocked=asset(cells)
        self.assertEqual(swept_check(blocked.snapshot,self.geometry,clear,
            self.config['safety_margin_m'],self.config['max_path_samples'],prefix=False)['status'],'occupied')
        self.query(blocked,[5.,2.35])
        self.query(blocked,[5.,2.35,0.])

    def test_sealed_boundary_and_search_deadline(self):
        cells=np.zeros((60,60),np.int8)
        cells[:,34]=-1
        for seconds,expected in ((.8,'disconnected_search_region'),(1e-9,'curvature_search_time_budget')):
            with self.subTest(timeout=seconds):
                config=planning_config(load_config())
                config['pose_search'].update(native_library=str(POSE_SEARCH_LIBRARY),max_search_s=seconds)
                planner=Planner(config,self.geometry,require_actual_start=True)
                result=planner.query(request(start=self.start,goal=[5.,2.35]),asset=asset(cells))
                self.assertEqual(result['search_attempts'][-1]['reason'],expected,result)
                self.assertEqual(result['path'],[])
