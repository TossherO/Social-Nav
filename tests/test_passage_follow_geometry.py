"""Bidirectional follow geometry around the surveyed road strip."""

import math
import unittest

import numpy as np

from decision.agent.passage_site import (
    RIDGE_ID, passage_follow_keepout, passage_follow_near, passage_follow_resume_goal_allowed,
    passage_follow_waiting_goal, passage_sites, passage_waiting_area, passage_waiting_pose,
)
from decision.agent.tools.places import Catalog
from navigation.planning.footprint import VehicleGeometry
from navigation.planning.inputs import load_config
from navigation.planning.map_keepout import sweep_hits_segments
from navigation.planning.planner import Planner
from tests.navigation_fixtures import asset, request
from tests.test_agent_goals import stitched_catalog


class PassageFollowGeometryTests(unittest.TestCase):
    def setUp(self):
        catalog = stitched_catalog(Catalog(dict(places=[], frame_id='map')))
        self.site = passage_sites(catalog)[RIDGE_ID]
        self.body = VehicleGeometry([[-.35, -.30], [.65, -.30], [.65, .30], [-.35, .30]],
                                    np.eye(4), source='test_footprint', assumed=False)
        a, b = self.site.segment
        self.tangent = math.atan2(b[1] - a[1], b[0] - a[0])

    def test_waiting_goal_clamps_crossing_on_both_approach_sides(self):
        for sign, side in zip((-1., 1.), self.site.exit_sides):
            with self.subTest(side=side):
                current = [*self.site.map_point(0., 2.5 * sign), self.tangent - sign * math.pi / 2]
                safe = self.site.map_point(.4, 1.8 * sign)
                crossing = self.site.map_point(.4, -2. * sign)
                self.assertEqual(passage_follow_waiting_goal(self.site, current, safe, self.body,
                                                             entry_side=side), safe)
                waiting = passage_follow_waiting_goal(self.site, current, crossing, self.body, entry_side=side)
                area = passage_waiting_area(self.site, current)
                self.assertTrue(passage_waiting_pose(self.site, area, waiting, self.body,
                                                    minimum_clearance_m=.50 - 1e-9))
                self.assertIsNone(passage_follow_waiting_goal(
                    self.site, [*crossing, current[2]], waiting, self.body, entry_side=side))

    def test_resume_rejects_turning_back_and_accounts_for_body_heading(self):
        for sign, side in zip((-1., 1.), self.site.exit_sides):
            with self.subTest(side=side):
                current = [*self.site.map_point(0., 1.7 * sign), self.tangent + sign * math.pi / 2]
                self.assertTrue(passage_follow_near(self.site, current, self.body))
                for along, normal in ((0., 1.2), (0., -2.), (3.5, .12)):
                    goal = self.site.map_point(along, normal * sign)
                    self.assertFalse(passage_follow_resume_goal_allowed(self.site, current, goal, self.body,
                                                                       exit_side=side))
                for along, normal in ((0., 3.), (1.5, 1.7), (3.5, 1.2)):
                    goal = self.site.map_point(along, normal * sign)
                    self.assertTrue(passage_follow_resume_goal_allowed(self.site, current, goal, self.body,
                                                                      exit_side=side))
                near = self.site.map_point(0., .79 * sign)
                distant = self.site.map_point(0., 6. * sign)
                self.assertFalse(passage_follow_near(self.site, [*distant, current[2]], self.body))
                self.assertFalse(passage_follow_resume_goal_allowed(
                    self.site, [*near, current[2] + math.pi], distant, self.body, exit_side=side))
                self.assertTrue(passage_follow_resume_goal_allowed(
                    self.site, [*near, self.tangent], distant, self.body, exit_side=side))

    def test_planner_and_body_sweep_enforce_the_temporary_barrier_past_strip_ends(self):
        source = asset(np.zeros((155, 145), np.int8))
        source.snapshot.metadata['origin_xy'] = [0., 43.]
        source.passage_keepout_segments = (self.site.segment,)
        for sign, side in zip((-1., 1.), self.site.exit_sides):
            with self.subTest(side=side):
                start = [*self.site.map_point(2.9, 2. * sign), self.tangent - sign * math.pi / 2]
                goal = self.site.map_point(2.9, -2. * sign)
                req = request('static', start=start, goal=goal)
                self.assertEqual(Planner(load_config(), self.body).query(req, asset=source)['status'], 'path_found')
                keepout = passage_follow_keepout(self.site, side, source.snapshot.metadata)
                guarded = dict(req, map_keepout_segments=[keepout])
                result = Planner(load_config(), self.body).query(guarded, asset=source)
                self.assertEqual(result['status'], 'no_path', result['reason'])
                poses = [start, [*goal, start[2]]]
                self.assertTrue(sweep_hits_segments([np.asarray(keepout)], self.body, poses, .05))
                same_side = dict(guarded, goal=self.site.map_point(2.9, 1.2 * sign))
                result = Planner(load_config(), self.body).query(same_side, asset=source)
                self.assertEqual(result['status'], 'path_found', result['reason'])

    def test_guarded_continuous_request_keeps_the_checked_goal_when_it_is_occupied(self):
        cells = np.zeros((60, 60), np.int8)
        cells[20, 42] = 100
        source = asset(cells)
        req = request('static', goal=[4.25, 2.05], algorithm='hybrid_astar', completion_policy='continuous')
        normal = Planner(load_config(), self.body).query(req, asset=source)
        self.assertGreater(normal['follow_goal_adjustment']['candidate_count'], 0)
        guarded = Planner(load_config(), self.body).query(dict(req, allow_follow_goal_adjustment=False), asset=source)
        self.assertEqual((guarded['status'], guarded['reason']), ('no_path', 'goal_occupied'))
        self.assertNotIn('follow_goal_adjustment', guarded)
