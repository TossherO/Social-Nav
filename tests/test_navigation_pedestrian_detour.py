"""Check the timed pedestrian corridor choice and its reference lifecycle."""
import unittest
from unittest.mock import Mock, patch

import numpy as np

from navigation.planning.collision import CertificationBudget
from navigation.planning.footprint import VehicleGeometry
from navigation.planning.inputs import load_config
from navigation.planning.motion import load_motion_config
from navigation.planning.pedestrian_detour import PedestrianDetour
from navigation.planning.people import PeopleModel
from navigation.planning.rollout import project_action
from perception.environment.layers import GridSnapshot
from tests.test_navigation_prediction import track, tracked_scene


class PedestrianDetourTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config()
        foot = [[-.54, -.33], [.56, -.33], [.56, .33], [-.54, .33]]
        self.geometry = VehicleGeometry(foot, np.eye(4), source='synthetic')
        self.motion = dict(load_motion_config(), max_forward_mps=.8)
        self.detour = PedestrianDetour(self.config['pedestrian_detour'], self.config, self.motion, self.geometry, 512)
        self.pose = np.array([2., 4., 0.])
        self.path = np.c_[np.linspace(2., 10.5, 70), np.full(70, 4.), np.zeros(70)]
        self.cells = np.zeros((80, 140), np.int8)
        self.grid = self.snapshot(self.cells)

    @staticmethod
    def snapshot(cells, *, origin_y=0.):
        return GridSnapshot(dict(resolution=.1, origin_xy=[0., origin_y], shape=list(cells.shape)),
                            dict(occupancy=cells))

    @staticmethod
    def person(*, stamp=10.):
        return track(4.8, 4.65, stamp=stamp)

    def select(self, tracks, *, stamp=10., grid=None, prior=None, context=('goal', 0), source='original',
               retained=False, path=None, now=None, stopping_prefix=False, initial_speed=.45, map_transform=None,
               **geometry_checks):
        model = PeopleModel(tracked_scene(tracks, stamp=stamp), self.config['people'])
        path = self.path if path is None else path
        # Keep operation-count budgets and control wall time explicitly in the deadline test.
        with patch('navigation.planning.pedestrian_detour.CertificationBudget',
                   side_effect=lambda _deadline, checks: CertificationBudget(np.inf, checks)):
            return self.detour.select(path, project_action(self.pose, path, 1), self.pose, np.array([initial_speed, 0.]),
                model=model, grid=self.grid if grid is None else grid, binding='original' if grid is None else 'changed',
                now=stamp if now is None else now, context=context, source=source, retained=retained,
                map_transform=np.eye(3) if map_transform is None else map_transform,
                prior=self.grid if prior is None else prior, margin=0., deadline=np.inf,
                stopping_prefix=stopping_prefix, **geometry_checks)

    def test_nominally_clear_path_can_shift_to_reduce_timed_risk(self):
        person = track(5.55, 4.9)
        model = PeopleModel(tracked_scene([person]), self.config['people'])
        times = self.detour._times(self.detour.lookahead)
        direct = next(self.detour._time_options(self.path, self.pose, np.array([.45, 0.]), times))
        check = model.check(np.c_[times, direct.timed], self.geometry)
        self.assertTrue(check['valid'])
        self.assertLess(check['minimum_clearance_m'], .3)
        path, _, decision = self.select([person])
        self.assertEqual(decision['status'], 'selected')
        self.assertEqual(decision['side'], -1)
        self.assertTrue(decision['track_checked_side'])
        self.assertLess(abs(path[:, 1]-4.).max(), .7)
        self.assertLess(decision['candidates'][-1]['risk_peak'], model.risk(direct.timed, times, self.geometry)[0])

    def test_free_forward_reference_is_preferred_with_distant_or_symmetric_traffic(self):
        for people in ([track(5.55, 6.8)], [track(5.1, 3.), track(5.1, 5., id='b')]):
            with self.subTest(people=people):
                path, _, decision = self.select(people)
                self.assertIsNone(path)
                self.assertEqual(decision['reason'], 'direct_clear')
                self.assertNotIn('speed_limit_mps', decision)

    def test_irrelevant_tracks_are_removed_before_corridor_scoring(self):
        with patch.object(self.detour, '_rank', side_effect=AssertionError('unexpected forecast ranking')):
            path, _, decision = self.select([track(48., 50.)])
        self.assertIsNone(path)
        self.assertEqual(decision['reason'], 'people_outside_corridor')
        self.assertEqual(decision['comparison_tracks'], 0)

    def test_wall_and_unknown_prior_limit_the_side_search(self):
        blocked = self.cells.copy()
        blocked[:37] = 100
        blocked[45:] = 100
        for prior in (self.snapshot(blocked), self.snapshot(self.cells[37:45], origin_y=3.7)):
            with self.subTest(prior_shape=prior.metadata['shape']):
                path, _, decision = self.select([self.person()], prior=prior)
                self.assertIsNone(path)
                self.assertTrue(any(c.get('reason', '').startswith('static_') for c in decision['candidates']))

    def test_side_shift_respects_each_keepout_and_rechecks_on_projection_change(self):
        barrier = np.array([[3.5, 2.], [3.5, 6.]])
        distant = barrier + [7., 0.]
        path, _, decision = self.select([self.person()], map_keepout_segments=(distant, barrier))
        self.assertIsNone(path)
        self.assertTrue(any(candidate.get('reason')=='map_keepout_segment'
                            for candidate in decision['candidates']))
        path, _, decision = self.select([self.person()], map_keepout_segments=(distant,))
        self.assertEqual(decision['status'], 'selected')
        np.testing.assert_array_equal(path[-1], self.path[-1])

        path, _, decision = self.select([self.person()], map_keepout_segments=(distant, barrier))
        self.assertIsNone(path)
        self.assertEqual(decision['status'], 'blocked')
        self.assertEqual(decision['reason'], 'remaining_map_keepout_segment')

    def test_side_shift_can_refine_a_projected_hit_on_the_full_local_grid(self):
        cells = self.cells.copy()
        cells[20:60, 40] = 100
        local = self.snapshot(cells)
        path, _, _ = self.select([self.person()], grid=local)
        self.assertIsNone(path)

        def native_check(snapshot, polygon, margin):
            self.assertIs(snapshot, local)
            return 'free'

        checker = Mock(side_effect=native_check)
        path, _, decision = self.select([self.person()], grid=local, polygon_check=checker)
        self.assertEqual(decision['status'], 'selected')
        self.assertIsNotNone(path)
        checker.assert_called()

    def test_crossing_on_the_reference_slows_then_releases_the_speed_cap(self):
        cells = self.cells.copy()
        cells[:34] = 100
        cells[46:] = 100
        prior = self.snapshot(cells)
        person = track(4.7, 5.35, (0., -.65, 0.))
        path, _, slowing = self.select([person], prior=prior)
        self.assertIsNone(path)
        self.assertIn(slowing['reason'], ('yield_at_lower_speed', 'yield_to_stop'))
        self.assertLess(slowing['speed_limit_mps'], self.motion['max_forward_mps'])
        crossed = track(4.7, 3.075, (0., -.65, 0.), stamp=13.5)
        path, _, released = self.select([crossed], stamp=13.5, prior=prior)
        self.assertIsNone(path)
        self.assertEqual(released['reason'], 'direct_clear')
        self.assertNotIn('speed_limit_mps', released)

    def test_stop_candidate_brakes_measured_twist_before_holding_pose(self):
        times = self.detour._times(self.detour.lookahead)
        initial = np.array([.5, .2])
        brake = self.detour._brake_option(self.path, self.pose, initial, times)
        self.assertEqual(brake.kind, 'brake')
        self.assertEqual(brake.speed, 0.)
        np.testing.assert_array_equal(brake.timed[0], self.pose)
        self.assertGreater(brake.timed[-1, 0], self.pose[0])
        self.assertGreater(brake.timed[-1, 2], self.pose[2])
        np.testing.assert_array_equal(brake.timed[-1], brake.timed[-2])

    def test_single_terminal_edge_can_start_and_stop(self):
        path = np.vstack((self.pose, self.pose+[.175, 0., 0.]))
        times = self.detour._times(self.detour.lookahead)
        cruise = next(self.detour._time_options(path, self.pose, np.zeros(2), times))
        self.assertLess(cruise.arrival, 2.)
        np.testing.assert_allclose(cruise.timed[-1], path[-1])
        self.assertAlmostEqual(cruise.progress[-1], .175)

    def test_rejoin_preserves_endpoint_and_retained_reference_binding(self):
        path, _, decision = self.select([self.person()])
        self.assertEqual(decision['status'], 'selected')
        self.assertEqual(decision['side'], -1)
        np.testing.assert_array_equal(path[-1], self.path[-1])

        extended = np.vstack((self.path, [11., 4., 0.]))
        path, _, continued = self.select([self.person(stamp=10.3)], stamp=10.3,
                                         source='extended', retained=True, path=extended)
        self.assertEqual(continued['status'], 'active')
        self.assertEqual(continued['rejoin_pose'], decision['rejoin_pose'])
        np.testing.assert_array_equal(path[-1], extended[-1])

        path, _, replaced = self.select([], stamp=10.5, context=('other goal', 0),
                                        source='extended', retained=True, path=extended)
        self.assertIsNone(path)
        self.assertEqual(replaced['reason'], 'no_people')
        self.assertIsNone(self.detour.active)

    def test_missing_track_pauses_and_recovers_on_fresh_evidence(self):
        self.assertEqual(self.select([self.person()])[2]['status'], 'selected')
        for stamp, replan in ((10.3, False), (10.5, False), (11.2, True)):
            path, _, decision = self.select([], stamp=stamp)
            self.assertIsNone(path)
            self.assertEqual(decision['reason'], 'person_observation_missing')
            self.assertEqual(decision['request_replan'], replan)
        _, _, decision = self.select([self.person(stamp=11.3)], stamp=11.3)
        self.assertEqual(decision['status'], 'active')

    def test_other_pedestrian_can_rule_out_a_side_and_leaving_can_open_it(self):
        _, _, occupied = self.select([self.person(), track(4.8, 3.35, id='b')])
        self.assertNotEqual(occupied['side'], -1)
        self.assertTrue(any(c.get('conflicting_identity', [])[-1:] == ['b'] and c.get('side') == -1
                            for c in occupied['candidates']))
        self.detour.active = None
        _, _, departing = self.select([self.person(), track(4.8, 3.35, (0., -.65, 0.), id='b')])
        self.assertEqual(departing['side'], -1)

    def test_new_person_can_block_an_active_side_without_retiming_the_source(self):
        for include_far in (False, True):
            self.detour.active = None
            self.assertEqual(self.select([self.person()])[2]['status'], 'selected')
            people = [self.person(stamp=10.3), track(3.5, 3.86, (-.65, 0., 0.), id='entering', stamp=10.3)]
            if include_far:
                people.append(track(12., 7.5, id='distant', stamp=10.3))
            for now in (10.3, 10.65, 10.9):
                with self.subTest(include_far=include_far, now=now):
                    path, _, decision = self.select(people, stamp=now, now=now)
                    self.assertIsNone(path)
                    self.assertEqual(decision['reason'], 'person_conflict_on_selected_side')
                    self.assertEqual(decision['conflicting_identity'][-1], 'entering')
                    self.assertFalse(decision['request_replan'])

    def test_deadline_cannot_commit_an_unverified_side(self):
        def expired(path, grid, binding, margin, budget, **kwargs):
            budget.reason = 'certification_time_budget_exceeded'
            return budget.reason

        with patch.object(self.detour, '_map_check', side_effect=expired):
            guidance, _, decision = self.select([self.person()])
        self.assertIsNone(guidance)
        self.assertEqual(decision['reason'], 'certification_time_budget_exceeded')
        self.assertIsNone(self.detour.active)

    def test_expired_motion_evidence_allows_no_new_side(self):
        person = track(4.8, 4.65, stamp=9.65)
        path, _, stale = self.select([person], now=10.35)
        self.assertIsNone(path)
        self.assertFalse(any(c['kind']=='side' for c in stale['candidates']))
        _, _, fresh = self.select([person], now=10.1)
        self.assertEqual(fresh['status'], 'selected')

    def test_coasting_track_cannot_confirm_active_guidance_from_new_source_packet(self):
        path, _, selected = self.select([self.person()])
        self.assertEqual(selected['status'], 'selected')
        seen = self.detour.active.last_person_xy.copy()
        _, _, coasting = self.select([track(3., 4.65)], stamp=10.8)
        self.assertEqual(coasting['reason'], 'person_observation_missing')
        np.testing.assert_array_equal(self.detour.active.last_person_xy, seen)
        self.assertEqual(self.detour.active.last_person_observed_s, 10.)

        self.pose = next(pose for pose in path if pose[0]>5.8)
        self.detour.active.progress = project_action(self.pose, path, 1)[2]
        path, _, passed = self.select([track(3., 4.65)], stamp=10.9)
        self.assertIsNotNone(path)
        self.assertEqual(passed['status'], 'active')
        self.assertFalse(passed['track_checked_side'])
        self.assertNotIn('speed_limit_mps', passed)

    def test_retained_stopping_prefix_preserves_detour_until_rejoin_returns(self):
        path, _, selected = self.select([self.person()])
        for i, stamp in enumerate((10.1, 10.2, 10.3, 10.4), 1):
            self.pose = path[2*i]
            self.assertEqual(self.select([self.person(stamp=stamp)], stamp=stamp)[2]['status'], 'active')
        path, _, short = self.select([self.person(stamp=10.5)], stamp=10.5, source='trimmed',
                                     retained=True, path=self.path[:36], stopping_prefix=True)
        self.assertIsNone(path)
        self.assertEqual(short['reason'], 'reference_prefix_pending')
        self.assertNotIn('rejoin_pose', short)
        path, _, resumed = self.select([self.person(stamp=10.6)], stamp=10.6,
                                      source='restored', retained=True)
        self.assertIsNotNone(path)
        self.assertEqual(resumed['rejoin_pose'], selected['rejoin_pose'])


if __name__ == '__main__':
    unittest.main()
