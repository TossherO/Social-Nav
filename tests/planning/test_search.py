"""Native search reuse must preserve input ownership and no-path semantics."""

import unittest

import numpy as np

from navigation.planning.backend import FootprintSearch
from navigation.planning.costmap import build_costmap
from navigation.planning.footprint import VehicleGeometry, swept_check, wrap
from navigation.planning.inputs import load_config
from navigation.planning.motion import twists
from navigation.planning.planner import Planner
from navigation.planning.pose_grid import PoseGrid
from navigation.planning.reference import planning_config
from navigation.planning.rollout import reference_actions
from perception.environment.layers import GridSnapshot

from tests.fixtures import POSE_SEARCH_LIBRARY, VEHICLE_CONFIG
from tests.fixtures.navigation import asset, bundle, request, square_vehicle_geometry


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

    def test_wavefront_excludes_only_provably_too_narrow_openings(self):
        self.config.update(safety_margin_m=.06)
        self.config['pose_search']['comfort_clearance_weight']=0.
        # A point can pass through either doorway. A 30 cm body with
        # 6 cm margins fits the second, despite its inflated grid cost.
        self.cells[31:33,32]=0
        self.costs,self.clearance=build_costmap(self.grid,.15,self.config,return_clearance=True)
        path,detail=self.search()
        self.assertIsNone(path)
        self.assertEqual((detail['reason'],detail['expanded']),('disconnected_search_region',0))
        self.clearance.fill(0.)
        self.assertNotEqual(self.search()[1]['reason'],'disconnected_search_region')
        self.cells[29:35,32]=0
        self.costs,self.clearance=build_costmap(self.grid,.15,self.config,return_clearance=True)
        self.assertGreaterEqual(self.costs[32,32],253)
        self.assertIsNotNone(self.search()[0])

    def test_partial_wavefront_is_neither_cached_nor_a_disconnection_certificate(self):
        self.config['pose_search']['max_search_s']=1e-9
        for _ in range(2):
            path,detail=self.search()
            self.assertIsNone(path)
            self.assertEqual(detail['reason'],'curvature_search_time_budget')
            self.assertFalse(detail['heuristic_cache_reused'])


@unittest.skipUnless(POSE_SEARCH_LIBRARY.is_file(), 'Build the standalone native pose-search library')
class DifferentialSearchTests(unittest.TestCase):
    def setUp(self):
        config=planning_config(load_config())
        config['pose_search']['native_library']=str(POSE_SEARCH_LIBRARY)
        config['motion_constraints']=dict(allow_in_place_rotation=True,allow_reverse=True)
        geometry=square_vehicle_geometry()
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
        self.geometry=load_observation_geometry(VEHICLE_CONFIG)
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
