"""Mapped rolling planning through the actual native reference query."""
import time
import unittest

import numpy as np

from navigation.planning.reference import ReferenceRuntime
from navigation.planning.runtime import ReferenceQuery
from perception.environment.layers import load_config as environment_config
from perception.environment.scene import assemble_scene
from tests.navigation_fixtures import FakeWorker, asset, grid, request
from tests.test_runtime_reference import reference_fixture


def observation(pose, stamp, cells, generation=0):
    snapshot=grid(cells,generation=generation)
    matrix=np.eye(4)
    x,y,yaw=pose
    matrix[:2,:2]=[[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]]
    matrix[:2,3]=[x,y]
    snapshot.metadata.update(stamp_s=stamp,world_from_lidar=matrix.tolist(),
        association=dict(valid=True,map_id='map-a',map_frame='map',local_frame='odom',
            local_session_id='test',local_generation=generation,stamp_s=stamp,
            measurement_stamp_s=stamp-.05,map_from_local=np.eye(4).tolist(),
            association_session='association',association_generation=0))
    return assemble_scene(snapshot,clock_domain='simulation',settings=environment_config()['scene'])


class RollingReferenceTests(unittest.TestCase):
    def setUp(self):
        self.fixture=reference_fixture()
        self.cells=np.zeros((72,240),np.int8)
        self.asset=asset(self.cells)
        self.route=request('mapped',goal=[19.,3.,0.],goal_behavior='stop')
        self.reference=ReferenceRuntime(self.fixture.cfg,self.fixture.motion,self.fixture.geometry,worker_factory=FakeWorker)
        self.addCleanup(self.reference.close)
        self.query=ReferenceQuery(self.reference.planning,self.fixture.geometry)
        self.stamp=10.

    def update(self,pose=(2.,3.,0.),*,cells=None,index=0,velocity=(0.,0.),generation=0):
        self.scene=observation(pose,self.stamp,self.cells if cells is None else cells,generation)
        state=dict(status='valid',source='synthetic_actual_plant',velocity=list(velocity),
                   local_identity=['test',generation,'odom'],stamp_s=self.stamp,clock_domain='simulation')
        self.assertTrue(self.reference.update(self.route,self.scene,state,self.asset,now=self.stamp,
                                              clock_rate=.001,route_index=index))

    def tick(self):
        return self.reference.tick(now=self.stamp,clock_domain='simulation')

    def solve(self):
        self.reference.last_sent=-np.inf
        self.tick()
        job=self.reference.worker.job
        self.assertIsNotNone(job)
        envelope=self.query.query(job,job['scene'],job['asset'])
        self.reference.worker.reply(envelope)
        return envelope,job

    def test_long_goal_prepares_two_overlapping_uncut_paths(self):
        self.update()
        near,_=self.solve()
        status=self.tick()
        self.assertEqual(near,status['result'])
        self.assertFalse(near['result']['rolling_final'])
        horizon=self.reference.settings['rolling_horizon_m']
        overlap=self.reference.settings['rolling_overlap_m']
        self.assertAlmostEqual(near['result']['path_length_m'],horizon,delta=.2)
        tail,job=self.solve()
        self.assertEqual('path_found',tail['result']['status'],tail['result']['reason'])
        self.assertIn('prefix',job['rolling'])
        self.assertTrue(tail['result']['rolling_guide_reused'])
        self.assertAlmostEqual(tail['result']['path_length_m'],2*horizon-overlap,delta=.4)
        self.assertFalse(tail['result']['rolling_final'])
        self.assertEqual(tail,self.tick()['result'])
        self.assertEqual(self.route['goal'],tail['result']['request']['goal'])

    def test_new_distant_hit_crops_and_old_continuation_is_discarded(self):
        self.update(velocity=(.25,0.))
        near,_=self.solve()
        self.tick()
        self.solve()  # Reply from the initial observation is waiting in the worker.
        hit=self.cells.copy()
        hit[24:36,43]=100
        self.stamp+=.1
        self.update(cells=hit,velocity=(.25,0.))
        prefix=self.reference.reference
        self.assertIsNotNone(prefix)
        self.assertEqual('stopping_prefix',prefix['result']['rolling_stage'])
        self.assertFalse(prefix['result']['rolling_final'])
        self.assertLess(prefix['result']['path_length_m'],near['result']['path_length_m'])
        self.assertEqual(near['as_of'],prefix['as_of'])
        self.assertEqual(prefix,self.tick()['result'])
        self.assertIn('rolling_source_reference_changed',
                      [event.get('reason') for event in self.reference.drain_events()])

    def test_hit_inside_braking_distance_withdraws_the_reference(self):
        self.update(velocity=(.25,0.))
        self.solve()
        self.tick()
        hit=self.cells.copy()
        hit[24:36,25]=100
        self.stamp+=.1
        self.update(cells=hit,velocity=(.65,0.))
        self.assertIsNone(self.tick()['result'])

    def test_ordered_waypoint_is_not_replaced_by_final_goal(self):
        self.route['route_waypoints']=[[3.5,3.],[19.,3.]]
        self.update()
        first,job=self.solve()
        self.assertEqual(0,job['rolling']['route_index'])
        self.assertFalse(first['result']['rolling_final'])
        self.assertEqual([3.5,3.],first['result']['rolling_endpoint'])
        self.stamp+=.1
        self.update((3.5,3.,0.),index=1)
        self.assertIsNone(self.tick()['result'])
        self.assertIn('superseded_route_progress',
                      [event.get('reason') for event in self.reference.drain_events()])
        if self.reference.worker.job is None:
            self.reference.last_sent=-np.inf
            self.tick()
        job=self.reference.worker.job
        self.assertEqual(1,job['rolling']['route_index'])
        final=self.query.query(dict(job,sent_mono=time.monotonic()),self.scene,self.asset)
        self.assertEqual(self.route['goal'],final['result']['request']['goal'])
        self.assertFalse(final['result']['rolling_final'])

    def test_occupied_required_waypoint_is_reported_beyond_the_near_horizon(self):
        self.route['route_waypoints']=[[12.,3.],[19.,3.]]
        self.cells[29:32,119:122]=100
        self.update()
        failed,_=self.solve()
        self.assertEqual(failed['result']['reason'],'goal_occupied')
        outcome=self.tick()['planning_observation']
        self.assertEqual(outcome['kind'],'route_blocked')
        self.assertEqual(outcome['blocked_position'],[12.,3.])
        self.assertFalse(outcome['final_endpoint'])

    def test_prefetch_through_exact_waypoint_only_promotes_after_measured_visit(self):
        self.route['goal']=[4.5,3.,0.]
        self.route['route_waypoints']=[[3.5,3.],[4.5,3.]]
        self.update()
        first,_=self.solve()
        self.tick()
        combined,job=self.solve()
        self.assertEqual(1,job['rolling']['target_index'])
        result=combined['result']
        self.assertEqual('path_found',result['status'],result['reason'])
        self.assertEqual(first['result']['path'],result['path'][:len(first['result']['path'])])
        self.assertTrue(result['rolling_final_pending'])
        self.assertFalse(result['rolling_final'])
        self.assertEqual(combined,self.tick()['result'])
        self.stamp+=.1
        self.update((3.5,3.,0.),index=1)
        promoted=self.tick()['result']
        self.assertTrue(promoted['result']['rolling_final'])
        self.assertFalse(promoted['result']['rolling_final_pending'])
        self.assertEqual(result['path'],promoted['result']['path'])
        self.assertEqual(combined['as_of'],promoted['as_of'])
