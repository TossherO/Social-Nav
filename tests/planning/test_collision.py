"""Vehicle footprints and collision checks in local and mapped coordinates."""

import os
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from navigation.planning.collision import CertificationBudget, SweepChecker
from navigation.planning.footprint import VehicleGeometry, footprint_status, polygon_status, swept_check
from navigation.planning.mapped_footprint import FootprintView
from perception.environment.context import layer_binding
from perception.environment.footprint_evidence import prepare_footprint_evidence
from perception.environment.layers import GridSnapshot, load_config
from perception.environment.scene import assemble_scene

from tests.fixtures import CUDA_COLLISION_LIBRARY, VEHICLE_CONFIG
from tests.fixtures.navigation import (
    dwa_inputs, grid, mapped_scan, request, square_vehicle_geometry, surveyed_asset,
)


class FootprintEvidenceTests(unittest.TestCase):
    @staticmethod
    def observation(asset, cells, transform):
        config = dict(load_config(), window_m=3.)
        raw = mapped_scan(asset, config=config, cells=cells,
                          association={'map_from_local':transform.tolist()})
        scene = assemble_scene(raw, clock_domain='synthetic', settings=config['scene'])
        return raw, prepare_footprint_evidence(scene, asset)

    def test_off_axis_swept_polygons_match_direct_map_collision(self):
        cells = np.zeros((60,60), np.int8)
        cells[19:26,25] = 100
        cells[19:23,15] = -1
        observed = np.full_like(cells, -1)
        observed[26,20:25] = 100
        asset = surveyed_asset(cells)
        transform = np.eye(4)
        transform[:3,:3] = Rotation.from_euler('z', .26).as_matrix()
        transform[:2,3] = [.615,-.372]
        raw, exact = self.observation(asset, observed, transform)
        source = GridSnapshot(asset.snapshot.metadata, {'occupancy':np.maximum(cells, observed)})
        local = GridSnapshot(raw.metadata, {'occupancy':raw.layers['navigation_occupancy']})
        rng = np.random.default_rng(10)
        improved = 0
        for i in range(90):
            pose = [*rng.uniform(1.65,2.55,2), rng.uniform(-2.,2.)]
            polygon = square_vehicle_geometry().polygon(pose)
            if i % 2:
                vertices = np.vstack((polygon, polygon + [.05,.135]))
                polygon = vertices[ConvexHull(vertices).vertices]
            margin = (i % 3)*.01
            padded = np.vstack([polygon+[a,b] for a in (-margin,margin) for b in (-margin,margin)])
            padded = padded[ConvexHull(padded).vertices]
            mapped = padded @ transform[:2,:2].T + transform[:2,3]
            expected = polygon_status(source, mapped, 0.)
            status = exact.status(polygon if i % 2 else polygon[::-1], margin)
            self.assertEqual(status, expected, (i,pose))
            improved += expected == 'free' and polygon_status(local, polygon, margin) != 'free'
        self.assertGreater(improved, 0)

    def test_tilted_collision_column_sees_a_high_obstacle_outside_ground_polygon(self):
        observed = np.full((60,60), -1, np.int8)
        observed[22,25] = 100
        transform = np.eye(4)
        transform[:3,:3] = Rotation.from_euler('y', .08).as_matrix()
        asset = surveyed_asset(ground_z=-.85)
        _, exact = self.observation(asset, observed, transform)
        # The horizontal projection at floor height misses x=2.50. The upper
        # end of the tilted collision column extends into that occupied cell.
        polygon = np.array([[2.43,2.21],[2.45,2.21],[2.45,2.28],[2.43,2.28]])
        self.assertEqual(exact.status(polygon,0.),'occupied')
        self.assertEqual(exact.status(polygon-[.25,0.],0.),'free')
        self.assertEqual(exact.status(polygon+[4.,0.],0.),'outside')

        # Cancel the frame tilt with the measured body orientation. The same
        # overhang no longer intersects, but a forward sweep still reaches it.
        config = dict(load_config(), window_m=3.)
        upright = mapped_scan(asset, config=config, cells=observed,
                              association={'map_from_local':transform.tolist()},
                              lidar_rotation=transform[:3,:3].T)
        scene = assemble_scene(upright, clock_domain='synthetic', settings=config['scene'])
        exact = prepare_footprint_evidence(scene, asset)
        self.assertEqual(exact.status(polygon,0.), 'free')
        self.assertEqual(exact.status(polygon+[.16,0.],0.), 'occupied')

    def test_unobserved_or_future_free_source_cannot_certify_a_vehicle(self):
        asset = surveyed_asset(survey_stamp=12.)
        # Keep an eligible patch under the LiDAR for initial association.
        dates = asset.snapshot.layers['last_observed'].copy()
        dates[18:22,18:22] = 1.
        asset.snapshot.layers['last_observed'] = dates
        from perception.environment.flat_map import FlatPrior
        asset.flat_prior = FlatPrior.prepare(asset.snapshot)
        observed = np.full((60,60), -1, np.int8)
        raw, exact = self.observation(asset, observed, np.eye(4))
        polygon = np.array([[2.41,2.01],[2.44,2.01],[2.44,2.07],[2.41,2.07]])
        self.assertEqual(exact.status(polygon,0.),'unknown')
        scene = assemble_scene(raw, clock_domain='synthetic', settings=load_config()['scene'])
        with patch.dict(raw.metadata, {'map_evidence_window':[0,0,1,1]}):
            with self.assertRaises(ValueError):
                prepare_footprint_evidence(scene,asset)


class CollisionTests(unittest.TestCase):
    def setUp(self):
        self.geometry=VehicleGeometry([[-.25,-.2],[.35,-.2],[.35,.2],[-.25,.2]],np.eye(4),source='synthetic')

    def scenarios(self):
        paths=[np.array([[2.,2.,0.],[2.5,2.,0.],[3.,2.,0.]]),
            np.array([[2.,2.,0.],[2.3,2.1,.2],[2.6,2.2,.4]]),
            np.array([[.1,.1,0.],[.2,.2,.1]])]
        for value in [0,-1,100]:
            cells=np.zeros((60,60),np.int8);cells[19:22,25]=value
            for path in paths:yield grid(cells),path
        rng=np.random.default_rng(42)
        for _ in range(24):
            cells=np.zeros((60,60),np.int8)
            y,x=rng.integers(10,45,(2,12));cells[y,x]=rng.choice([-1,100],12)
            yaw=rng.uniform(-np.pi,np.pi);t=np.linspace(0,1,12)
            path=np.c_[2.+t*np.cos(yaw),2.+t*np.sin(yaw),yaw+.15*t]
            yield grid(cells),path

    def compare(self,backend):
        checker=SweepChecker(backend, library=str(CUDA_COLLISION_LIBRARY) if backend=='cuda' else None)
        self.addCleanup(checker.close)
        for snapshot,path in self.scenarios():
            expected=swept_check(snapshot,self.geometry,path,.05,2000,prefix=False)
            actual=checker.check(snapshot,self.geometry,path,.05,2000,binding=layer_binding(snapshot))
            self.assertEqual(actual['status'],expected['status'],(backend,path.tolist(),actual,expected))

    def test_cpu_batch_matches_adaptive_reference(self):self.compare('cpu')

    def test_exact_polygon_checks_only_overlapping_nonfree_cells(self):
        cells = np.zeros((60, 60), np.int8)
        snapshot = grid(cells)
        polygon = np.array([[1., 2.], [2., 1.], [3., 2.], [2., 3.]])
        cells[10, 10] = 100  # Inside the bounding box, outside the diamond.
        self.assertEqual(polygon_status(snapshot, polygon, 0.), 'free')
        cells[20, 22] = -1
        self.assertEqual(polygon_status(snapshot, polygon, 0.), 'unknown')
        cells[19, 21] = 100
        self.assertEqual(polygon_status(snapshot, polygon, 0.), 'occupied')
        self.assertEqual(polygon_status(snapshot, polygon - [1.01, 0.], 0.), 'outside')

    def test_exact_polygon_reads_strided_occupancy_without_a_copy(self):
        from navigation.planning import footprint

        source = np.zeros((64, 72), np.int8)
        cells = source[2:62, 5:65]
        snapshot = grid(cells)
        snapshot.metadata['resolution'] = .125
        polygon = np.array([[.5, .5], [1., .5], [1., 1.], [.5, 1.]])
        self.assertFalse(cells.flags.c_contiguous)
        footprint.warm_polygon_status()
        signatures = tuple(footprint._polygon_grid_status.signatures)
        with patch.object(footprint, '_polygon_grid_status', wraps=footprint._polygon_grid_status) as check:
            self.assertEqual(polygon_status(snapshot, polygon, 0.), 'free')
            self.assertTrue(cells.flags.writeable)
            cells[7, 8] = -1  # Touches the polygon's right edge.
            self.assertEqual(polygon_status(snapshot, polygon, 0.), 'unknown')
            cells[8, 8] = 100  # Touches its upper right corner.
            cells.flags.writeable = False
            self.assertEqual(polygon_status(snapshot, polygon, 0.), 'occupied')
            self.assertEqual(polygon_status(snapshot, polygon - [.5, 0.], 0.), 'free')
            self.assertEqual(polygon_status(snapshot, polygon - [.5, 0.], .01), 'outside')
            for args, _ in check.call_args_list:
                query_cells = args[0]
                self.assertTrue(np.shares_memory(query_cells, source))
                self.assertEqual(query_cells.strides, cells.strides)
                self.assertFalse(query_cells.flags.writeable)
        self.assertEqual(tuple(footprint._polygon_grid_status.signatures), signatures)

    def test_warmup_covers_vehicle_footprint_diagnostics(self):
        from navigation.control.vehicle import load_observation_geometry
        from navigation.planning import footprint

        geometry = load_observation_geometry(VEHICLE_CONFIG)
        cells = np.zeros((64, 72), np.int8)[2:62, 5:65]
        cells[20, 20] = 100
        snapshot = grid(cells)
        footprint.warm_polygon_status()
        signatures = tuple(footprint.polygon_cells.signatures)
        details = footprint.footprint_details(snapshot, geometry, [2., 2., .3], .05)
        self.assertEqual(details['occupied'], 1)
        self.assertEqual(details['occupied_intersecting_footprint'], 1)
        self.assertEqual(tuple(footprint.polygon_cells.signatures), signatures)

    def test_rebound_same_grid_object_invalidates_cached_free_certificate(self):
        snapshot=grid();checker=SweepChecker();path=np.array([[2.,2.,0.],[3.,2.,0.]])
        self.assertEqual(checker.check(snapshot,self.geometry,path,.05,2000,binding=layer_binding(snapshot))['status'],'free')
        snapshot.layers['occupancy'][20,25]=100
        self.assertEqual(checker.check(snapshot,self.geometry,path,.05,2000,binding=layer_binding(snapshot))['status'],'occupied')

    def test_partial_enclosures_reuse_free_prefix_without_hiding_a_late_unknown(self):
        cells=np.zeros((60,60),np.int8);cells[19:22,42]=-1;snapshot=grid(cells)
        t=np.linspace(0,1,160);path=np.c_[2.+2*t,2.+.05*t,.1*t]
        expected=swept_check(snapshot,self.geometry,path,.05,2000,prefix=False)
        checker=SweepChecker();self.addCleanup(checker.close)
        result=checker.check(snapshot,self.geometry,path,.05,2000,binding=layer_binding(snapshot))
        self.assertEqual(result['status'],expected['status']);self.assertEqual(result['status'],'unknown')
        self.assertGreater(result['reused_segments'],100)
        self.assertLess(result['checked_samples'],expected['checked_samples']//2)
        self.assertTrue(result['adaptive_fallback'])
        self.assertEqual(result['batch_certificate'], 'cpu')

    def test_deadline_rejects_before_starting_any_geometry(self):
        checker=SweepChecker();snapshot=grid();path=np.array([[2.,2.,0.],[3.,2.,0.]])
        budget=CertificationBudget(time.perf_counter()-1,2000)
        with patch.object(checker,'_grid',side_effect=AssertionError('expired work must not start')):
            result=checker.check(snapshot,self.geometry,path,.05,2000,binding='test',budget=budget)
        self.assertEqual(result['status'],'budget_exceeded')
        self.assertEqual(budget.reason,'certification_time_budget_exceeded')

    def test_shared_work_budget_cannot_be_reset_for_a_second_sweep(self):
        cells=np.zeros((60,60),np.int8);cells[20,25]=100;snapshot=grid(cells)
        path=np.array([[2.,2.,0.],[3.,2.,0.]])
        budget=CertificationBudget(time.perf_counter()+10,2)
        first=swept_check(snapshot,self.geometry,path,.05,2000,prefix=False,budget=budget)
        second=swept_check(snapshot,self.geometry,path,.05,2000,prefix=False,budget=budget)
        self.assertEqual(first['status'],'occupied');self.assertEqual(second['status'],'budget_exceeded')
        self.assertEqual(budget.checked,2);self.assertEqual(budget.reason,'certification_work_budget_exceeded')

    def test_adaptive_loop_checks_deadline_internally(self):
        from navigation.planning import footprint
        clock=[0.];original=footprint.footprint_status
        def slow_query(*args):
            result=original(*args);clock[0]+=.02;return result
        # An intentionally unprovable enclosure needs subdivision even though
        # each exact pose is free; expiry must stop within this single sweep.
        with patch('navigation.planning.collision.time.perf_counter',side_effect=lambda:clock[0]), \
                patch.object(footprint,'footprint_status',side_effect=slow_query):
            budget=CertificationBudget(.05,2000)
            snapshot=grid();snapshot.layers['occupancy'][26,25]=-1
            path=np.array([[2.,2.,0.],[3.,2.,.1]])
            result=swept_check(snapshot,self.geometry,path,.3,2000,prefix=False,budget=budget)
        self.assertEqual(result['status'],'budget_exceeded')
        self.assertEqual(budget.reason,'certification_time_budget_exceeded')
        self.assertLessEqual(budget.checked,3)

    def test_single_pose_cannot_return_free_after_its_query_exceeds_deadline(self):
        clock=[0.]
        def late(*args):clock[0]=.1;return 'free'
        with patch('navigation.planning.collision.time.perf_counter',side_effect=lambda:clock[0]), \
                patch('navigation.planning.footprint.footprint_status',side_effect=late):
            budget=CertificationBudget(.05,2000)
            result=swept_check(grid(),self.geometry,np.array([[2.,2.,0.]]),.05,2000,budget=budget)
        self.assertEqual(result['status'],'budget_exceeded')

    def test_gpu_refinement_requires_all_covering_leaves_to_be_free(self):
        checker=SweepChecker();path=np.array([[2.,2.,0.],[3.,2.,.2],[3.5,2.1,.3]])
        for value in (0,-1,100):
            cells=np.zeros((60,60),np.int8);cells[20,27]=value;snapshot=grid(cells)
            certified=np.array([True,False,False])
            def oracle(snapshot,polygons,margins):
                return np.array([0 if polygon_status(snapshot,p,float(m))=='free' else 1 for p,m in zip(polygons,margins)])
            with patch.object(checker,'_cuda_batch',side_effect=oracle):
                batches,count=checker._refine(snapshot,self.geometry,path,.05,certified,2000,None)
            self.assertLessEqual(batches,4);self.assertLessEqual(count,4*2000)
            if value==0:self.assertTrue(certified.all())
            else:self.assertFalse(certified.all())
            actual=swept_check(snapshot,self.geometry,path,.05,2000,prefix=False,certified=certified)
            expected=swept_check(snapshot,self.geometry,path,.05,2000,prefix=False)
            self.assertEqual(actual['status'],expected['status'])

    def test_gpu_refinement_checks_deadline_between_bounded_batches(self):
        checker=SweepChecker();clock=[0.];certified=np.array([True,False])
        def unresolved(snapshot,polygons,margins):
            clock[0]+=.02;return np.ones(len(polygons),np.int32)
        with patch('navigation.planning.collision.time.perf_counter',side_effect=lambda:clock[0]), \
                patch.object(checker,'_cuda_batch',side_effect=unresolved):
            budget=CertificationBudget(.025,2000)
            batches,_=checker._refine(grid(),self.geometry,np.array([[2.,2.,0.],[3.,2.,.2]]),.05,certified,2000,budget)
        self.assertEqual(batches,2);self.assertFalse(certified.all())
        self.assertEqual(budget.reason,'certification_time_budget_exceeded')

    @unittest.skipUnless(os.environ.get('SOCIAL_NAV_TEST_CUDA')=='1','Explicit CUDA test required')
    def test_cuda_batch_matches_adaptive_reference(self):self.compare('cuda')


class MappedFootprintTests(unittest.TestCase):
    def setUp(self):
        cells = np.zeros((20, 20), np.int8)
        cells[6, 8] = 100
        self.grid = GridSnapshot(dict(origin_xy=[0., 0.], resolution=.1, shape=[20, 20]),
                                 dict(occupancy=cells))
        self.raw = GridSnapshot(self.grid.metadata, dict(navigation_occupancy=cells))
        self.geometry = VehicleGeometry([[-.07, -.07], [.07, -.07], [.07, .07], [-.07, .07]],
                                        np.eye(4), source='synthetic')
        self.evidence = Mock()
        self.evidence.status.return_value = 'free'
        self.pose = [.79, .65, 0.]

    def test_only_the_selected_sweep_can_clear_projected_contact(self):
        view = FootprintView(self.grid, self.raw, self.evidence, ())
        self.assertEqual(footprint_status(self.grid, self.geometry, self.pose, 0.), 'occupied')
        self.assertEqual(footprint_status(view.direct, self.geometry, self.pose, 0.), 'free')
        self.evidence.status.assert_not_called()
        self.assertIs(view.coarse_grid(np.array([.65, .65]), .10), self.grid)
        self.assertIs(view.coarse_grid(np.array([.65, .65]), .20), view.direct)
        poses = [[.65, .65, 0.], self.pose, [.83, .65, .02]]
        checker = SweepChecker()
        for state in ('free', 'occupied', 'unknown'):
            with self.subTest(state=state):
                self.evidence.status.return_value = state
                self.assertEqual(checker.check(self.grid, self.geometry, poses, .01, 100,
                                               binding='same-map', polygon_check=view.check)['status'], state)
        self.assertGreater(self.evidence.status.call_count, 3)

    def test_mapped_reference_dwa_and_independent_safety_share_source_geometry(self):
        from navigation.control.dwa import DwaController
        from navigation.control.tracking import goal_feedback, load_config as load_tracking
        from navigation.planning.continuity import reference_envelope
        from navigation.planning.planner import Planner
        from navigation.safety.guard import LocalSafety

        cells = np.zeros((60, 60), np.int8)
        cells[20:34, 22] = 100
        asset = surveyed_asset(cells)
        transform = np.eye(4)
        transform[0, 3] = .057
        pose = [2.055, 2.2, 0.]
        raw = mapped_scan(asset, position=pose, association={'map_from_local': transform.tolist()})
        scene = assemble_scene(raw, clock_domain='synthetic', settings=load_config()['scene'])
        profile = dwa_inputs()
        geometry = VehicleGeometry([[-.065,-.065],[.065,-.065],[.065,.065],[-.065,.065]],
                                   np.eye(4), source='synthetic')
        contact = scene.verify_navigation(asset=asset, check_asset=True)
        margin = profile.cfg['safety_margin_m']
        self.assertEqual(footprint_status(contact, geometry, pose, margin), 'occupied')
        req = request('mapped', goal=[2.112, 3.25], goal_behavior='stop')
        result = Planner(profile.cfg, geometry).query(req, scene=scene, asset=asset, now=10.,
                                                      clock_domain='synthetic')
        self.assertEqual(result['status'], 'path_found', result)
        self.assertEqual(result['local_start_footprint'], 'free')
        self.assertTrue(result['current_local_path']['valid'], result['local_check'])
        ref = reference_envelope(result, req, scene, asset)
        controller = DwaController(profile.cfg, profile.motion, geometry, asset=asset)
        feedback = dict(profile.feedback, pose=pose)
        candidate = controller.command(req, scene, feedback, ref, now=10., clock_domain='synthetic')
        self.assertEqual(candidate['status'], 'candidate', candidate)
        if os.environ.get('SOCIAL_NAV_TEST_CUDA') == '1':
            import torch
            from navigation.control.device import DeviceDwaBatch
            from perception.environment.device import DeviceGridSnapshot

            batch = DeviceDwaBatch()
            batch.bind(DeviceGridSnapshot.seal(raw.metadata, {name:torch.tensor(raw.layers[name], device='cuda')
                                                            for name in ('occupancy', 'navigation_occupancy')}))
            motion = dict(profile.motion, collision_backend='cuda', collision_library=str(CUDA_COLLISION_LIBRARY))
            gpu_controller = DwaController(profile.cfg, motion, geometry, asset=asset, device_batch=batch)
            gpu = gpu_controller.command(req, scene, feedback, ref, now=10., clock_domain='synthetic')
            self.assertEqual(gpu['status'], 'candidate', gpu)
            np.testing.assert_allclose(gpu['velocity'], candidate['velocity'], atol=1e-10)
            np.testing.assert_array_equal(batch.navigation_occupancy.cpu().numpy(),
                                          raw.layers['navigation_occupancy'])
        guard = LocalSafety(geometry, profile.motion, margin, shadow=True, asset=asset)
        allowed = guard.gate(candidate, req, scene, feedback, now=10., clock_domain='synthetic', dt=.1)
        self.assertEqual(allowed['state'], 'allowed', allowed)
        arrival = dict(req, goal=[2.112, 2.2, 0.])
        reached = goal_feedback(arrival, scene, feedback, load_tracking(), now=10., clock_domain='synthetic',
                                active=True, geometry=geometry, asset=asset, planning=profile.cfg)
        self.assertTrue(reached['criteria_met'], reached)
        # A newer pose can bring the actual footprint into the source wall.
        contact_feedback = dict(feedback, pose=[2.125, 2.2, 0.])
        blocked = guard.gate(candidate, req, scene, contact_feedback, now=10., clock_domain='synthetic', dt=.1)
        self.assertEqual(blocked['reason'], 'motion_sweep_occupied', blocked)

    def test_independent_contact_on_projected_cell_cannot_be_refined(self):
        human = dict(xy=[.85, .65], radius_m=.04)
        view = FootprintView(self.grid, self.raw, self.evidence, [human])
        self.assertEqual(footprint_status(self.grid, self.geometry, self.pose, 0., polygon_check=view.check),
                         'occupied')
        self.evidence.status.assert_not_called()

    def test_missing_evidence_and_outside_are_closed(self):
        view = FootprintView(self.grid, self.raw, None, ())
        self.assertEqual(footprint_status(self.grid, self.geometry, self.pose, 0., polygon_check=view.check),
                         'occupied')
        view = FootprintView(self.grid, self.raw, self.evidence, ())
        self.assertEqual(footprint_status(self.grid, self.geometry, [.03, .65, 0.], 0., polygon_check=view.check),
                         'outside')
        self.evidence.status.assert_not_called()
