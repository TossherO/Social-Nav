"""Mapped rolling planning through the actual native reference query."""

import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from navigation.planning.continuity import reference_envelope
from navigation.planning.curvature import terminal_arc
from navigation.planning.footprint import VehicleGeometry, base_path
from navigation.planning.reference import ReferenceRuntime
from navigation.planning.rollout import reference_actions
from navigation.planning.runtime import ReferenceQuery
from perception.environment.context import fingerprint
from perception.environment.layers import load_config as environment_config
from perception.environment.scene import assemble_scene, people_observation

from tests.fixtures.navigation import FakeWorker, asset, grid, request
from tests.fixtures.reference import reference_fixture
from tests.fixtures.tracking import track, tracked_scene


def observation(pose, stamp, cells, generation=0, tracks=None):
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
    people=None
    if tracks is not None:
        people=dict(people_observation(tracked_scene(tracks,stamp=stamp,generation=generation)),clock_domain='simulation')
    return assemble_scene(snapshot,clock_domain='simulation',settings=environment_config()['scene'],people=people)


class MotionCenterTests(unittest.TestCase):
    def test_shift_preserves_body_and_display_during_pivot(self):
        body=VehicleGeometry([[-.3,-.3],[.8,-.3],[.8,.3],[-.3,.3]],np.eye(4),
                             source='test',motion_center_xy_m=(-.08,.03))
        frame=body.motion_frame
        path=np.array([[1.,2.,angle] for angle in (0.,np.pi/2,-np.pi/2,np.pi)])
        public=base_path(dict(path=path,reference_point='motion_center',
                              motion_center_xy_m=body.motion_center_xy_m))
        np.testing.assert_allclose(frame.from_base(public),path)
        for center,base in zip(path,public):
            np.testing.assert_allclose(body.polygon(base),frame.polygon(center))
        self.assertAlmostEqual(np.linalg.norm(public[-1,:2]-public[0,:2]),2*np.hypot(.08,.03))

    def test_terminal_arc_requires_reachable_command_in_both_gears(self):
        limits=dict(max_angular_rps=.8,minimum_command_speeds=dict(forward_mps=.1,reverse_mps=.1))
        for gear in (-1,1):
            def arc(radius):
                goal=[gear*radius*np.sin(1.4),gear*radius*(1-np.cos(1.4)),1.4]
                return terminal_arc([0.,0.,0.],goal,.08,.12,limits)
            self.assertIsNone(arc(.07))
            self.assertIsNotNone(arc(.2))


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

    def update(self,pose=(2.,3.,0.),*,cells=None,index=0,velocity=(0.,0.),generation=0,tracks=None):
        self.scene=observation(pose,self.stamp,self.cells if cells is None else cells,generation,tracks)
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

    def test_reversed_goal_heading_uses_a_final_pivot_in_open_space(self):
        self.route=request('mapped',goal=[5.,3.,np.pi-.1],goal_behavior='stop')
        self.update()
        envelope,_=self.solve()
        path,actions,_=reference_actions(envelope['result']['path'])
        self.assertEqual(actions[0],1)
        self.assertEqual(actions[-1],2)
        self.assertNotIn(-1,actions)
        np.testing.assert_allclose(path[-1],self.route['goal'],atol=1e-6)

    def replace_worker_result(self,envelope,**changes):
        result=dict(envelope['result'],**changes)
        result.pop('result_binding')
        result['result_binding']=fingerprint(result)
        replacement=reference_envelope(result,self.route,self.scene,self.asset)
        self.reference.worker.reply(replacement)
        return replacement

    def test_short_docking_arc_avoids_gear_change_and_keeps_original_goal(self):
        self.route=request('mapped',goal=[1.879,2.924,.128],goal_behavior='stop')
        self.update()
        envelope,_=self.solve()
        result=envelope['result']
        self.assertTrue(result.get('terminal_arc'),result.get('reason'))
        self.assertEqual(result['request']['goal'],self.route['goal'])
        path=np.asarray(result['path'])
        self.assertTrue(np.all(np.diff(path[:,0])<0))
        self.assertLess(np.linalg.norm(path[-1,:2]-self.route['goal'][:2]),.08)
        self.assertLess(abs(path[-1,2]-self.route['goal'][2]),.12)

    def test_same_follow_point_keeps_approach_during_heading_change(self):
        def observe(goal,revision,key='person'):
            self.route=request('local',task_id='follow:r',goal=goal,goal_revision=revision,
                               goal_behavior='stop',completion_policy='continuous',valid_until_s=11.)
            fixed=len(goal)==3
            if fixed:self.route['allow_follow_goal_adjustment']=False
            scene=observation((2.,3.,0.),self.stamp,self.cells)
            self.assertTrue(self.reference.update(self.route,scene,None,self.asset,now=self.stamp,
                follow_key=key,locked_follow_goal=fixed))
        observe([4.,3.],1)
        envelope,_=self.solve()
        self.assertEqual(self.tick()['status'],'reference_ready',envelope['result']['reason'])
        self.stamp+=.1
        observe([4.,3.,.3],2)
        self.assertEqual(self.tick()['result'],envelope)
        self.stamp+=.1
        observe([4.,3.,.3],3,'other')
        self.assertIsNone(self.tick()['result'])

    def test_follow_crop_retries_with_full_map_on_search_failure(self):
        from navigation.planning.pose_grid import PoseGrid
        self.route=request('mapped',task_id='follow:r',goal=[4.,3.],goal_behavior='stop',
                           completion_policy='continuous',valid_until_s=11.)
        scene=observation((2.,3.,0.),self.stamp,self.cells)
        self.reference.update(self.route,scene,None,self.asset,now=self.stamp,follow_key='person')
        search=PoseGrid.search
        calls=[]
        def attempt(grid,*args,**kwargs):
            calls.append(grid)
            if len(calls)==1:return None,dict(reason='no_route')
            return search(grid,*args,**kwargs)
        with patch.object(PoseGrid,'search',attempt):
            envelope,_=self.solve()
        self.assertEqual(len(calls),2)
        self.assertEqual(envelope['result']['status'],'path_found')

    def test_locked_moving_follow_keeps_path_on_same_side_of_passage(self):
        for revision,x in enumerate((4.,4.1),1):
            self.route=request('mapped',task_id='follow:r',goal=[x,3.],goal_revision=revision,
                goal_behavior='stop',completion_policy='continuous',valid_until_s=11.,
                allow_follow_goal_adjustment=False,map_keepout_segments=[[[1.,0.],[1.,6.]]])
            scene=observation((2.,3.,0.),self.stamp,self.cells)
            self.assertTrue(self.reference.update(self.route,scene,None,self.asset,now=self.stamp,
                follow_key='person',locked_follow_goal=True))
            if revision==1:envelope,_=self.solve()
            self.assertEqual(self.tick()['result'],envelope)
            self.assertIsNone(self.reference.worker.job)
            self.stamp+=.1
        issued=envelope['result']['request']
        retains=self.reference.retains_follow_goal
        self.assertTrue(retains(issued,self.route,'person',self.stamp))
        self.assertFalse(retains(issued,self.route,'other',self.stamp))
        self.assertFalse(retains(dict(issued,goal=[4.01,3.]),self.route,'person',self.stamp))
        self.assertFalse(retains(issued,dict(self.route,goal_revision=3),'person',self.stamp))
        self.assertFalse(retains(issued,self.route,'person',self.stamp+10.))
        self.reference.blocked=True
        self.assertFalse(retains(issued,self.route,'person',self.stamp))

    def test_adjusted_follow_endpoint_requires_same_goal_and_person(self):
        self.route=request('local',task_id='follow:r',goal=[4.,3.],goal_behavior='stop',
                           completion_policy='continuous',valid_until_s=11.)
        self.cells[30,40]=100
        scene=observation((2.,3.,0.),10.,self.cells)
        self.assertTrue(self.reference.update(self.route,scene,None,self.asset,now=10.,follow_key='person'))
        envelope,_=self.solve()
        self.assertEqual(self.tick()['status'],'reference_ready',envelope['result']['reason'])
        def selected(req,key):
            return self.reference.adjusted_follow_endpoint(req,key,scene,self.asset,10.)
        self.assertEqual(selected(self.route,'person'),envelope['result']['follow_goal_adjustment']['selected_goal'])
        self.assertIsNone(selected(self.route,'other'))
        self.assertIsNone(selected(dict(self.route,goal_revision=2),'person'))

    def test_fixed_follow_retries_on_clear_footprint_before_failure_backoff(self):
        self.route=request('mapped',goal=[4.,3.,0.],goal_behavior='stop',completion_policy='continuous',
                           allow_follow_goal_adjustment=False,valid_until_s=11.)
        def observe(stamp,occupied):
            self.stamp=stamp
            cells=self.cells.copy()
            if occupied:cells[30,41]=100
            scene=observation((2.,3.,0.),stamp,cells)
            self.assertTrue(self.reference.update(self.route,scene,None,self.asset,now=stamp,
                follow_key='person',locked_follow_goal=True))
        observe(10.,True)
        envelope,_=self.solve()
        self.assertEqual(envelope['result']['reason'],'goal_footprint_occupied')
        self.tick()
        self.reference.last_sent-=.3
        observe(10.3,True)
        self.tick()
        self.assertIsNone(self.reference.worker.job)
        observe(10.4,False)
        self.tick()
        self.assertEqual(self.reference.worker.job['request']['goal'],self.route['goal'])
        # A merged-map rejection with an already clear local footprint
        # must not be retried on every subsequent clear scan.
        job=self.reference.worker.job
        self.scene=job['scene']
        reply=self.query.query(job,self.scene,self.asset)
        self.replace_worker_result(reply,status='no_path',reason='goal_footprint_occupied',path=[])
        self.tick()
        self.reference.last_sent-=.3
        observe(10.7,False)
        self.tick()
        self.assertIsNone(self.reference.worker.job)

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

    def test_continuation_has_priority_over_optional_shortcut(self):
        self.update()
        near,_=self.solve()
        self.reference.last_sent=-np.inf
        with patch.object(self.reference,'_reselection',side_effect=AssertionError('shortcut preempted splice')):
            self.assertEqual(near,self.tick()['result'])
        self.assertIn('prefix',self.reference.worker.job['rolling'])

    def test_free_corner_uses_visit_radius(self):
        self.route.update(route_waypoints=[[1.,3.],[5.,3.],[5.,6.],[19.,3.]])
        self.update(index=1)
        result=self.solve()[0]['result']
        self.assertEqual(result['status'],'path_found')
        x,y,yaw=result['path'][-1]
        self.assertLess(x,5.)
        self.assertGreater(y,3.)
        self.assertLessEqual(np.hypot(x-5.,y-3.),.250001)
        self.assertAlmostEqual(yaw,np.pi/4,delta=.2)

    def test_checkpoint_keeps_original_position_on_bend(self):
        self.route.update(route_waypoints=[[1.,3.],[5.,3.],[5.,6.],[19.,3.]],route_checkpoint_indices=[1])
        self.update(index=1)
        result=self.solve()[0]['result']
        self.assertEqual(result['status'],'path_found')
        np.testing.assert_allclose(result['path'][-1][:2],[5.,3.])

    def test_prefetch_cannot_cross_fixed_map_barrier_to_next_waypoint(self):
        self.asset.passage_keepout_segments=([[10.,0.],[10.,7.2]],[[16.,0.],[16.,7.2]])
        self.route.update(route_waypoints=[[5.,3.],[19.,3.]])
        self.update()
        near,_=self.solve()
        self.assertEqual(near['result']['status'],'path_found',near['result']['reason'])
        self.assertTrue(near['result']['rolling_reaches_waypoint'])
        self.assertEqual(near,self.tick()['result'])
        extension,job=self.solve()
        self.assertEqual(job['rolling']['target_index'],1)
        self.assertIn(extension['result']['status'],('no_path','unavailable'))
        self.assertFalse(extension['result']['path'])
        active=self.tick()['result']
        self.assertTrue(active is None or max(pose[0] for pose in active['result']['path'])<10.)

    def test_failed_continuation_retries_from_checked_overlap(self):
        self.update()
        self.solve()
        self.reference.last_sent=float('inf')
        self.tick()
        self.reference.rolling_attempt=1
        _,job=self.solve()
        self.assertIn('prefix',job['rolling'])

    def prepare_detour(self,blocked=None):
        if blocked is None:
            blocked=self.cells.copy()
            blocked[:38,43:45]=100
        self.update(cells=blocked)
        detour,_=self.solve()
        self.assertEqual('path_found',detour['result']['status'])
        self.reference.last_sent=float('inf')
        self.assertEqual(detour,self.tick()['result'])
        self.stamp+=.2
        return blocked,detour

    def advance_to_reselection(self,detour,cells=None):
        """Supply a subsequent measured pose and progress from the same reference."""
        poses=np.asarray(detour['result']['path'])
        cursor=0
        pose=poses[cursor]
        self.update(pose,cells=cells)
        record=self.scene.record
        observed=self.reference.note_control(dict(request=self.route,scene_binding=record['input_fingerprint'],
            clock_domain=record['clock_domain'],stamp_s=record['as_of'],feedback=dict(status='valid'),
            proposal=dict(reference_binding=detour['binding'],verified_path_index=cursor,status='candidate',
                          velocity=[.2,0.])))
        self.assertIsNotNone(observed)
        self.assertEqual((detour['binding'],cursor),self.reference.path_cursor)
        return pose

    def test_released_obstacle_replaces_only_after_a_better_reference_is_ready(self):
        self.route['goal']=[6.3,3.,0.]
        _,detour=self.prepare_detour()
        pose=self.advance_to_reselection(detour)
        self.reference.last_sent=-np.inf
        self.assertEqual(detour,self.tick()['result'])
        shortcut,job=self.solve()
        result=shortcut['result']
        self.assertEqual('reselection',result['rolling_stage'])
        np.testing.assert_allclose(detour['result']['path'][-1],result['path'][-1],atol=1e-6)
        self.assertNotIn('prefix',job['rolling'])
        np.testing.assert_allclose(pose,result['path'][0],atol=1e-6)
        self.assertEqual(detour['result']['path'],job['rolling']['reselect']['old_suffix'])
        scores=result['rolling_reselection_score']
        self.assertEqual(detour['result']['result_binding'],scores['source_result'])
        self.assertEqual(self.scene.record['input_fingerprint'],scores['scene_binding'])
        self.assertGreater(scores['old']['path_score_m'],scores['new']['path_score_m'])
        self.assertLess(scores['new']['motion_time_s'],scores['old']['motion_time_s'])
        self.assertEqual(shortcut,self.tick()['result'])
        self.stamp+=self.reference.settings['rolling_reselect_interval_s']+.1
        self.update(pose)
        self.reference.last_reselection=self.reference.last_sent=-np.inf
        self.assertEqual(shortcut,self.tick()['result'])
        self.assertIsNone(self.reference.worker.job)

    def test_fresh_route_consumes_only_releases_visible_at_submission(self):
        blocked = self.cells.copy()
        blocked[12, 45] = 100
        self.update(cells=blocked)
        # First cell had already cleared when the planner took its snapshot.
        self.reference.rolling_release = np.array([[3.05, 1.25, self.stamp]])
        result, _ = self.solve()
        self.stamp += .1
        self.update()
        self.assertEqual(len(self.reference.rolling_release), 2)
        self.reference.last_sent = float('inf')
        self.assertEqual(self.tick()['result'], result)
        np.testing.assert_allclose(self.reference.rolling_release, [[4.55, 1.25, self.stamp]])

    def test_transit_rechecks_people_on_optional_shortcuts(self):
        self.check_blocked_shortcut('transit')

    def test_interaction_rechecks_people_on_optional_shortcuts(self):
        self.check_blocked_shortcut('interaction')

    def check_blocked_shortcut(self,policy):
        self.route['goal']=[6.3,3.,0.]
        _,detour=self.prepare_detour()
        pose=self.advance_to_reselection(detour)
        self.note_control(detour,status='candidate',velocity=[.2,0.],pedestrian_policy=policy,
                          policy_epoch=0,verified_path_index=0)
        self.solve()
        self.stamp+=.1
        self.update(pose,tracks=[track(4.4,3.,stamp=self.stamp)])
        self.assertEqual(detour,self.tick()['result'])
        self.assertIn('rolling_reselection_person_blocked',[e.get('reason') for e in self.reference.drain_events()])
        self.reference.last_reselection=-np.inf
        self.stamp+=self.reference.settings['rolling_reselect_interval_s']
        self.update(pose,tracks=[track(4.4,1.,stamp=self.stamp)])
        shortcut,_=self.solve()
        self.assertEqual(shortcut,self.tick()['result'])

    def test_costly_detour_reconsidered_without_a_release_but_not_after_moving_away(self):
        self.route['goal']=[6.3,3.,0.]
        _,detour=self.prepare_detour()
        self.stamp+=self.reference.settings['rolling_reselect_interval_s']
        self.update()
        # A track can disappear without a released occupancy cell.
        self.reference.rolling_release=None
        shortcut,job=self.solve()
        self.assertEqual(job['rolling']['reselect']['trigger'],'route_cost')
        self.assertEqual(shortcut['result']['status'],'path_found')
        self.stamp+=.1
        self.update((2.,3.5,0.))
        self.assertEqual(detour,self.tick()['result'])
        self.assertIn('rolling_reselection_start_changed',
                      [e.get('reason') for e in self.reference.drain_events()
                       if e['event']=='reselection_discarded'])

    def test_late_shortcut_is_discarded_if_the_exclusion_returns(self):
        self.route['goal']=[6.3,3.,0.]
        blocked=self.cells.copy()
        blocked[27:29,24:55]=100
        _,detour=self.prepare_detour(blocked)
        pose=self.advance_to_reselection(detour)
        candidate,job=self.solve()
        self.assertIn('reselect',job['rolling'])
        self.assertEqual('path_found',candidate['result']['status'])
        self.stamp+=.1
        self.update(pose,cells=blocked)
        status=self.tick()
        self.assertEqual(detour,status['result'])
        self.assertEqual('clear',status['planning_observation']['status'])
        self.assertIn('rolling_reselection_release_unconfirmed',
                      [event.get('reason') for event in self.reference.drain_events()
                       if event['event']=='reselection_discarded'])

    def test_reoccupied_shortcut_is_forgotten_before_cooldown_ends(self):
        self.route['goal']=[6.3,3.,0.]
        blocked,detour=self.prepare_detour()
        self.reference.last_reselection=time.monotonic()
        pose=self.advance_to_reselection(detour)
        self.reference.last_sent=-np.inf
        self.assertEqual(detour,self.tick()['result'])
        self.assertIsNone(self.reference.worker.job)
        self.stamp+=.1
        self.update(pose,cells=blocked)
        self.reference.last_reselection=-np.inf
        self.assertEqual(detour,self.tick()['result'])
        self.assertIsNone(self.reference.worker.job)

    def test_release_churn_is_coalesced_without_losing_the_shortcut(self):
        self.route['goal']=[6.3,3.,0.]
        _,detour=self.prepare_detour()
        self.advance_to_reselection(detour)
        runtime=self.reference
        runtime.rolling_cost_attempt=detour['result']['result_binding']
        runtime.last_reselection=1.
        interval=runtime.settings['rolling_reselect_interval_s']
        attempt=lambda elapsed: runtime._reselection(runtime.latest,1.+elapsed,allow_clearance=True)
        self.assertIsNone(attempt(1.5*interval))
        self.assertIsNotNone(attempt(2.1*interval))

    def test_side_pass_off_stopping_prefix_replans_from_measured_pose(self):
        self.update()
        self.solve()
        self.reference.last_sent = float('inf')
        self.tick()
        blocked = self.cells.copy()
        blocked[24:36,56] = 100
        self.stamp += .1
        pose = (2.2, 2.2, 0.)
        self.update(pose, cells=blocked)
        retained = self.reference.reference
        self.assertEqual(retained['result']['rolling_stage'], 'stopping_prefix')
        replacement, job = self.solve()
        self.assertTrue(job['fresh_route'])
        self.assertNotIn('prefix', job['rolling'])
        self.assertNotIn('verified_reference_cursor', job)
        self.assertEqual(self.reference.reference, retained)
        self.assertEqual(replacement['result']['status'], 'path_found')
        np.testing.assert_allclose(replacement['result']['path'][0], pose)
        self.assertEqual(self.tick()['result'], replacement)

    def moving_side_pass(self):
        self.update()
        self.solve()
        self.reference.last_sent = float('inf')
        self.tick()
        blocked = self.cells.copy()
        blocked[24:36,56] = 100
        self.stamp += .1
        self.update((2.2, 2.2, 0.), cells=blocked, velocity=(.25, 0.))
        self.assertEqual(self.reference.reference['result']['rolling_stage'], 'stopping_prefix')
        _, job = self.solve()
        self.assertIn('prefix', job['rolling'])
        self.assertNotIn('fresh_route', job)
        self.tick()
        self.assertEqual(self.reference.reason, 'rolling_overlap_progress_unconfirmed')
        self.stamp += .2
        self.update((2.25, 2.2, 0.), cells=blocked, velocity=(.25, 0.))
        retained = self.reference.reference
        replacement, job = self.solve()
        self.assertTrue(job['fresh_route'])
        self.assertIn('off_prefix', job)
        self.assertNotIn('verified_reference_cursor', job)
        self.assertEqual(job['rolling']['route_index'], 0)
        self.assertEqual(self.reference.reference, retained)
        return replacement, blocked

    def test_moving_side_pass_can_still_rejoin_before_reply(self):
        replacement, blocked = self.moving_side_pass()
        self.stamp += .05
        self.update((2., 3., 0.), cells=blocked, velocity=(.25, 0.))
        self.assertNotEqual(self.tick()['result'], replacement)
        self.assertEqual(self.reference.reason, 'rolling_backup_superseded')

    def test_stopped_backup_is_discarded_when_prefix_becomes_reachable(self):
        self.update()
        self.solve()
        self.reference.last_sent = float('inf')
        self.tick()
        blocked = self.cells.copy()
        blocked[24:36, 56] = 100
        self.stamp += .1
        self.update((2.2, 2.81, 0.), cells=blocked)
        replacement, job = self.solve()
        self.assertTrue(job['fresh_route'])
        self.stamp += .18
        self.update((2.2, 2.83, 0.), cells=blocked, velocity=(.1, 0.))
        self.assertNotEqual(self.tick()['result'], replacement)
        self.assertEqual(self.reference.reason, 'rolling_backup_superseded')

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
        withdrawn=next(event for event in self.reference.drain_events() if event['event']=='reference_withdrawn')
        self.assertEqual(withdrawn['prefix_rejection'],'prefix_shorter_than_stopping_travel')

    def test_stopping_prefix_backs_off_after_three_failed_searches_until_release(self):
        clock=SimpleNamespace(now=0.)
        with (patch('navigation.planning.reference.time',SimpleNamespace(monotonic=lambda:clock.now)),
              patch('navigation.planning.runtime.query_time',lambda job:job['now'])):
            self.update()
            self.solve()
            self.tick()
            blocked=self.cells.copy()
            blocked[24:36,56]=100
            for attempt in range(3):
                self.stamp+=.25
                clock.now+=.25
                self.update(cells=blocked)
                envelope,job=self.solve()
                self.assertEqual(job['rolling']['detour'],attempt==2)
                self.replace_worker_result(envelope,status='unavailable',
                    reason='returned_path_search_budget_exceeded',path=[])
                prefix=self.tick()['result']
                self.assertEqual(prefix['result']['rolling_stage'],'stopping_prefix')
            for cells,retry in ((blocked,False),(self.cells,True)):
                self.stamp+=.25
                clock.now+=.25
                self.update(cells=cells)
                self.tick()
                self.assertEqual(self.reference.worker.job is not None,retry)

    def test_disconnected_rolling_crop_retries_on_a_nearby_release(self):
        blocked=self.cells.copy()
        blocked[:,43]=100
        blocked[29:31,43]=0
        blocked[65,3]=100
        self.update(cells=blocked)
        reply,_=self.solve()
        self.assertEqual(reply['result']['reason'],'rolling_search_region_disconnected')
        self.assertEqual(reply['result']['status'],'unavailable')
        self.tick()
        self.reference.next_retry=float('inf')
        self.reference.last_sent=-np.inf
        distant_release=blocked.copy()
        distant_release[65,3]=0
        for cells,retry in ((distant_release,False),(self.cells,True)):
            self.stamp+=.1
            self.update(cells=cells)
            self.assertIsNone(self.tick()['result'])
            self.assertEqual(self.reference.worker.job is not None,retry)

    def note_control(self,reference,**proposal):
        return self.reference.note_control(dict(request=self.route,scene_binding=self.scene.record['input_fingerprint'],
            clock_domain=self.scene.record['clock_domain'],stamp_s=self.stamp,feedback=dict(status='valid'),
            proposal=dict(reference_binding=reference['binding'],**proposal)))

    def test_crossing_wait_delays_search_but_cannot_retain_an_occupied_path(self):
        self.update(velocity=(.25,0.))
        initial,_=self.solve()
        self.tick()
        self.reference.set_policy_epoch(1)
        conflict=dict(blocking=True,allow_detour=False,section=0,strategy='wait',yield_until_s=11.)
        self.note_control(initial,status='candidate',velocity=[0.,0.],pedestrian_policy='interaction',
                          policy_epoch=1,pedestrian_conflict=conflict)
        hit=self.cells.copy()
        hit[24:36,25]=100
        self.stamp+=.1
        self.update(cells=hit,velocity=(.65,0.))
        self.reference.last_sent=-np.inf
        self.assertIsNone(self.tick()['result'])
        self.assertIsNone(self.reference.worker.job)
        self.stamp = conflict['yield_until_s'] + self.reference.planning['max_geometry_age_s']
        self.update(cells=hit)
        self.tick()
        self.assertIsNotNone(self.reference.worker.job)

    def test_crossing_stop_during_withdrawal_starts_search_only_on_new_measurements(self):
        self.update()
        initial,_=self.solve()
        self.tick()
        self.note_control(initial,status='candidate',velocity=[0.,0.],pedestrian_policy='interaction',
                          policy_epoch=0,pedestrian_conflict=dict(blocking=True,allow_detour=False,
                          section=0,strategy='wait',yield_until_s=12.2,
                          interaction_identity=['tracker_session',7,'a']))
        hit=self.cells.copy()
        hit[24:36,30]=100
        self.reference.last_sent=-np.inf
        for stamp,measured,identity in [(10.1,10.1,'b'),(10.5,10.5,'a'),(10.9,10.9,'a'),
                                        (11.3,11.3,'a'),(11.5,11.3,'a'),(11.6,11.6,'a')]:
            self.stamp=stamp
            self.update(cells=hit,tracks=[track(3.,3.,stamp=measured,id=identity)])
            self.assertIsNone(self.tick()['result'])
            self.assertEqual(self.reference.worker.job is not None,stamp==11.6)

    def test_crossing_requires_new_clear_geometry_to_resume_the_same_route(self):
        self.update()
        initial,_=self.solve()
        self.tick()
        self.reference.set_policy_epoch(1)
        self.note_control(initial,status='candidate',velocity=[0.,0.],pedestrian_policy='interaction',
                          policy_epoch=1,pedestrian_conflict=dict(blocking=True,allow_detour=False,
                          section=0,strategy='wait',yield_until_s=10.5))
        hit=self.cells.copy()
        hit[24:36,30]=100
        self.stamp=10.1
        self.update(cells=hit)
        self.assertIsNone(self.tick()['result'])
        self.stamp=10.5
        self.update(cells=hit)
        self.assertIsNone(self.tick()['result'])
        self.stamp=10.6
        self.update()
        restored=self.tick()['result']
        self.assertEqual(restored['result']['result_binding'],initial['result']['result_binding'])
        self.assertEqual(restored['as_of'],initial['as_of'])
        self.assertEqual(restored['revalidation']['as_of'],self.stamp)

    def test_departing_crosser_needs_fresh_support_and_an_open_route(self):
        self.update()
        initial,_=self.solve()
        self.tick()
        conflict=dict(blocking=True,allow_detour=False,section=0,strategy='yield',yield_until_s=12.,
                      interaction_identity=['tracker_session',7,'a'],yield_observed_s=10.)
        self.note_control(initial,status='candidate',velocity=[.1,0.],pedestrian_policy='interaction',
                          policy_epoch=0,pedestrian_conflict=conflict)
        hit=self.cells.copy()
        hit[24:36,30]=100
        for stamp,measured,cells in [(10.1,10.1,hit),(10.2,10.1,None),(10.3,10.3,None)]:
            self.stamp=stamp
            self.update(cells=cells,tracks=[track(3.,3.8,(0.,1.,0.),stamp=measured)])
            restored=self.tick()['result']
            self.assertEqual(restored is not None,stamp==10.3)
        self.assertEqual(restored['result']['result_binding'],initial['result']['result_binding'])

    def test_creeping_during_persistent_blockage_counts_only_distinct_observations(self):
        runtime=self.reference
        key=(('goal','waiting_for_person'),'reference',0)
        conflict=dict(blocking=True,allow_detour=True,position=[2.,3.],
                      progress_m=0.,reference_speed_mps=.6,action='adjust_speed')
        for stamp in (10.,10.,10.2,10.3):
            self.assertFalse(runtime._person_blockage(conflict,stamp,key))
        self.assertTrue(runtime._person_blockage(dict(conflict,progress_m=.04),10.4,key))
        runtime.set_policy_epoch(1)
        self.assertFalse(runtime._person_blockage(conflict,10.5,key))
        self.assertFalse(runtime._person_blockage(dict(conflict,action='wait',progress_m=.20),10.9,key))
        self.assertFalse(runtime._person_blockage(dict(conflict,allow_detour=False),11.,key))
        self.assertFalse(runtime.person_progress)

    def test_only_explicit_blockage_starts_person_progress_tracking(self):
        self.update()
        reference,_=self.solve()
        self.tick()
        conflict=dict(position=[2.,3.],section=0,progress_m=0.,reference_speed_mps=.6)
        def observe(**fields):
            return self.note_control(reference,status='candidate',velocity=[.2,0.],
                                     pedestrian_conflict=dict(conflict,**fields))
        self.assertIsNone(observe(allow_detour=True))
        self.assertEqual(observe(blocking=False,allow_detour=False)['status'],'clear')
        self.assertFalse(self.reference.person_progress)
        self.assertEqual(observe(blocking=True,allow_detour=True)['kind'],'waiting_for_person')
        self.assertEqual(len(self.reference.person_progress),1)

    def test_repeated_failed_search_waits_for_changed_blockage_evidence(self):
        clock=SimpleNamespace(now=0.)
        with (patch('navigation.planning.reference.time',SimpleNamespace(monotonic=lambda:clock.now)),
              patch('navigation.planning.runtime.query_time',lambda job:job['now'])):
            self.route['goal']=[6.,3.,0.]
            self.update()
            original,_=self.solve()
            self.tick()
            for step in range(5):
                self.stamp=10.1+step*.25
                clock.now=self.stamp-10.
                self.update()
                self.note_control(original,velocity=[0.,0.],yielding_to_person=True)
            attempted,job=self.solve()
            self.assertIn('people_detour',job)
            self.replace_worker_result(attempted,status='no_path',reason='returned_path_no_curvature_route',path=[])
            self.tick()
            for _ in range(4):
                self.stamp+=.25
                clock.now+=.25
                self.update()
                self.note_control(original,velocity=[0.,0.],yielding_to_person=True)
                self.tick()
                self.assertIsNone(self.reference.worker.job)
            self.stamp+=.25
            clock.now+=.25
            hit=self.cells.copy()
            hit[40,44]=100
            self.update(cells=hit)
            self.note_control(original,velocity=[0.,0.],yielding_to_person=True)
            self.assertEqual(original,self.tick()['result'])
            self.assertIn('people_detour',self.reference.worker.job)

    def test_ordered_waypoint_is_not_replaced_by_final_goal(self):
        self.route['route_waypoints']=[[3.5,3.],[19.,3.]]
        self.update()
        first,job=self.solve()
        self.assertEqual(0,job['rolling']['route_index'])
        self.assertFalse(first['result']['rolling_final'])
        self.assertLessEqual(np.linalg.norm(np.asarray(first['result']['rolling_endpoint'])-[3.5,3.]),.25)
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

    def test_pending_goal_can_approach_but_not_finish_until_observed(self):
        from navigation.planning.overlay import reference_overlay
        def pending(*args,**kwargs):
            snapshot,report=reference_overlay(*args,**kwargs)
            cells=snapshot.layers['occupancy'].copy()
            cells[30,190]=-1
            return type(snapshot)(snapshot.metadata,dict(occupancy=cells)),report

        with patch('navigation.planning.overlay.reference_overlay',pending):
            self.update()
            near,_=self.solve()
            self.assertEqual(near['result']['status'],'path_found')
            self.assertFalse(near['result']['rolling_final'])
            self.assertEqual(near['result']['deferred_goal_issue'],'goal_footprint_unknown')
            self.reference.invalidate('new_start')
            self.stamp+=.1
            self.update((17.,3.,0.))
            failed,_=self.solve()
            self.assertEqual(failed['result']['reason'],'goal_footprint_unknown')
            status=self.tick()
            self.assertIsNone(status['result'])
            self.assertEqual(status['planning_observation']['kind'],'route_blocked')
            self.assertEqual(status['planning_observation']['blocked_position'],[19.,3.])
            self.assertLess(status['waiting']['retry_remaining_s'],self.reference.settings['max_age_s'])
        self.stamp+=.4
        self.reference.next_retry=-np.inf
        self.update((17.,3.,0.))
        final,_=self.solve()
        self.assertTrue(final['result']['rolling_final'])
        self.assertEqual(self.tick()['planning_observation']['status'],'clear')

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
        self.route['route_checkpoint_indices']=[0]
        self.update()
        first,_=self.solve()
        self.tick()
        combined,job=self.solve()
        self.assertEqual(1,job['rolling']['target_index'])
        result=combined['result']
        self.assertEqual('path_found',result['status'],result['reason'])
        self.assertEqual(first['result']['path'],result['path'][:len(first['result']['path'])])
        self.assertEqual(result['rolling_prefetched_waypoint_index'],len(first['result']['path'])-1)
        self.assertEqual(result['path'][result['rolling_prefetched_waypoint_index']][:2],[3.5,3.])
        self.assertTrue(result['rolling_final_pending'])
        self.assertFalse(result['rolling_final'])
        self.assertEqual(combined,self.tick()['result'])
        self.stamp+=.1
        self.update((3.5,3.,0.),index=1)
        promoted=self.tick()['result']
        self.assertTrue(promoted['result']['rolling_final'])
        self.assertFalse(promoted['result']['rolling_final_pending'])
        self.assertEqual(result['path'],promoted['result']['path'])
        self.assertIsNone(promoted['result']['rolling_prefetched_waypoint_index'])
        self.assertEqual(combined['as_of'],promoted['as_of'])
