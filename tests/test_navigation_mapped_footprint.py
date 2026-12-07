"""Check that mapped source refinement leaves local exclusions in force."""

import os
from pathlib import Path
import unittest
from unittest.mock import Mock

import numpy as np

from navigation.planning.collision import SweepChecker
from navigation.planning.footprint import VehicleGeometry, footprint_status
from navigation.planning.mapped_footprint import FootprintView
from perception.environment.layers import GridSnapshot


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
        from perception.environment.layers import load_config
        from perception.environment.scene import assemble_scene
        from tests.navigation_fixtures import dwa_inputs, mapped_scan, request, surveyed_asset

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
            library = Path(__file__).resolve().parents[1] / 'outputs/runtime/build/planning/libsocial_nav_collision_cuda.so'
            motion = dict(profile.motion, collision_backend='cuda', collision_library=str(library))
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
