"""Mapped loss recovery uses the exact endpoint and the normal curvature planner."""
from pathlib import Path
import unittest

import numpy as np

from navigation.planning.footprint import VehicleGeometry, swept_check
from navigation.planning.inputs import load_config
from navigation.planning.planner import Planner
from perception.environment.context import fingerprint
from perception.environment.layers import load_config as environment_config
from perception.environment.scene import assemble_scene
from tests.navigation_fixtures import asset, bundle, request


class LastPositionPlanningTests(unittest.TestCase):
    def setUp(self):
        self.planning = load_config()
        self.planning['algorithm'] = 'hybrid_astar'
        self.planning['pose_search']['native_library'] = str(
            Path(__file__).resolve().parents[1]/'outputs/runtime/build/planning/libsocial_nav_pose_search.so')
        self.geometry = VehicleGeometry([[-.15,-.15],[.15,-.15],[.15,.15],[-.15,.15]], np.eye(4), source='synthetic')
        self.goal = request('mapped', goal=[4.5, 2.], goal_behavior='stop', completion_policy='goal',
                            follow_last_evidence_binding='confirmed-visual-source')

    def plan(self, scene, static):
        return Planner(self.planning,self.geometry,require_actual_start=True).query(
            self.goal, scene=scene, asset=static, now=10., clock_domain='synthetic')

    def test_fixed_goal_beyond_current_local_window_has_one_complete_mapped_route(self):
        scene = bundle(np.zeros((60,35), dtype=np.int8))
        static = asset()
        result = self.plan(scene, static)
        self.assertEqual(result['status'], 'path_found', result['reason'])
        self.assertGreater(result['path_length_m'], 1.5)
        np.testing.assert_allclose(result['path'][-1][:2], self.goal['goal'])
        self.assertEqual(result['footprint_check']['status'], 'free')
        self.assertTrue(result['current_local_path']['valid'])
        self.assertFalse(result['current_local_path']['complete'])

    def test_wall_beyond_previous_step_requires_a_certified_detour(self):
        cells = np.zeros((60,60), dtype=np.int8)
        cells[16:28,32] = 100
        static = asset(cells)
        result = self.plan(bundle(), static)
        self.assertEqual(result['status'], 'path_found', result.get('search_attempts', result['reason']))
        np.testing.assert_allclose(result['path'][-1][:2], self.goal['goal'])
        self.assertEqual(swept_check(static.snapshot,self.geometry,result['path'],
            self.planning['safety_margin_m'],self.planning['max_path_samples'],prefix=False)['status'], 'free')
        self.assertGreater(result['path_length_m'], 2.5)

    def test_full_path_cannot_cross_unknown_and_occupied_endpoint_has_no_substitute(self):
        cells = np.zeros((60,60), dtype=np.int8)
        cells[:,38] = -1
        unknown = self.plan(bundle(np.zeros((60,35), dtype=np.int8)), asset(cells))
        self.assertNotEqual(unknown['status'], 'path_found')
        cells = np.zeros((60,60), dtype=np.int8)
        cells[20,45] = 100
        occupied = self.plan(bundle(cells), asset())
        self.assertEqual(occupied['reason'], 'goal_occupied')
        self.assertEqual(occupied['path'], [])
        self.assertNotIn('follow_goal_adjustment', occupied)

    def test_fixed_follow_goal_rejects_an_occupied_endpoint_without_relocation(self):
        self.goal.pop('follow_last_evidence_binding')
        self.goal.update(completion_policy='continuous', allow_follow_goal_adjustment=False)
        cells = np.zeros((60,60), dtype=np.int8)
        cells[20,45] = 100
        scene, static = bundle(cells), asset()
        locked = self.plan(scene, static)
        self.assertEqual(locked['reason'], 'goal_occupied')
        self.assertNotIn('follow_goal_adjustment', locked)
        self.goal.pop('allow_follow_goal_adjustment')
        self.assertGreater(self.plan(scene, static)['follow_goal_adjustment']['candidate_count'], 0)

    def test_pending_follow_goal_does_not_renew_previous_target_or_unlocked_reference(self):
        from navigation.planning.reference import ReferenceRuntime
        from navigation.planning.runtime import ReferenceQuery
        from tests.navigation_fixtures import FakeWorker
        from tests.test_runtime_reference import reference_fixture

        fixture = reference_fixture()
        scene, static = bundle(), asset()
        goal = request('mapped', goal=[3.3,2.], goal_behavior='stop', completion_policy='continuous',
                       valid_until_s=10.2)
        identity = ('call', ('tracker_session',7,'a'), 7)
        for new_identity, locked in ((('call', ('tracker_session',7,'b'), 7), False), (identity, True)):
            with self.subTest(locked=locked), ReferenceRuntime(
                    fixture.cfg, fixture.motion, self.geometry, worker_factory=FakeWorker) as runtime:
                self.assertTrue(runtime.update(goal,scene,None,static,now=10.,follow_key=identity))
                runtime.tick(now=10.,clock_domain='synthetic')
                job=runtime.worker.job
                query=ReferenceQuery(runtime.planning,self.geometry)
                runtime.worker.reply(query.query(job,scene,static))
                self.assertEqual(runtime.tick(now=10.,clock_domain='synthetic')['request']['goal'],goal['goal'])
                new_goal=dict(goal,goal_revision=goal['goal_revision']+1,goal=[3.5,2.],valid_until_s=10.3)
                if locked:
                    new_goal['allow_follow_goal_adjustment']=False
                self.assertTrue(runtime.update(new_goal,scene,None,static,now=10.,follow_key=new_identity,
                                               locked_follow_goal=locked))
                self.assertIsNone(runtime.tick(now=10.,clock_domain='synthetic')['request'])
