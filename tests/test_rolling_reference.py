"""Mapped rolling planning through the actual native reference query."""
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from navigation.planning.continuity import reference_envelope
from navigation.planning.footprint import VehicleGeometry, path_poses
from navigation.planning.reference import ReferenceRuntime
from navigation.planning.rolling import path_distance, released_cells, reselection_anchor
from navigation.planning.runtime import ReferenceQuery
from perception.environment.context import fingerprint
from perception.environment.flat_map import HARD, PENDING, RETAINED, STATIC_FREE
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

    def replace_worker_result(self,envelope,**changes):
        result=dict(envelope['result'],**changes)
        result.pop('result_binding')
        result['result_binding']=fingerprint(result)
        replacement=reference_envelope(result,self.route,self.scene,self.asset)
        self.reference.worker.reply(replacement)
        return replacement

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

    def test_clear_final_reference_is_checked_without_generating_a_new_path(self):
        self.route['goal']=[4.,3.,0.]
        self.update()
        original,_=self.solve()
        self.assertTrue(original['result']['rolling_final'])
        self.tick()
        self.reference.path_cursor=(original['binding'],1)
        for stamp in (13.1,16.2):
            self.stamp=stamp
            self.update()
            checked=self.tick()['result']
            self.assertEqual(original['result'],checked['result'])
            self.assertEqual(original['as_of'],checked['as_of'])
            self.assertEqual(stamp,checked['revalidation']['as_of'])
            self.assertEqual((checked['binding'],1),self.reference.path_cursor)
            self.assertIsNone(self.reference.worker.job)
            self.assertEqual(stamp,self.reference.status(now=stamp,clock_domain='simulation')
                             ['planning_observation']['source_stamp_s'])

    def test_guide_moves_a_rolling_endpoint_when_live_obstacle_blocks_its_heading(self):
        geometry=VehicleGeometry([[-.28,-.33],[.82,-.33],[.82,.33],[-.28,.33]],
                                 np.eye(4),source='synthetic')
        self.query=ReferenceQuery(self.reference.planning,geometry)
        self.route['goal']=[19.,3.]
        blocked=self.cells.copy()
        blocked[31:35,73:77]=100
        self.update(cells=blocked)
        envelope,job=self.solve()
        result=envelope['result']
        self.assertFalse(job['rolling']['detour'])
        self.assertEqual('path_found',result['status'],result['reason'])
        self.assertEqual('free',result['footprint_check']['status'])
        self.assertLess(result['rolling_endpoint'][1],2.8)
        self.assertEqual(self.route['goal'],result['request']['goal'])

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
        minimum=self.reference.settings['rolling_overlap_m']/2
        cursor=next(i for i in range(len(poses)) if reselection_anchor(poses,i,minimum) is not None)
        pose=poses[cursor]
        if cursor:
            self.stamp+=1.2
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
        self.assertEqual(job['rolling']['prefix'],result['path'][:len(job['rolling']['prefix'])])
        anchor=job['rolling']['prefix_start']+len(job['rolling']['prefix'])-1
        self.assertEqual(detour['result']['path'][anchor:],job['rolling']['reselect']['old_suffix'])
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

    def test_sustained_clearance_can_accept_a_longer_suffix_once(self):
        self.route['goal']=[6.3,3.,0.]
        self.update()
        original,_=self.solve()
        original=self.replace_worker_result(original,path_quality=dict(clearance_cost_m=.9))
        result=original['result']
        self.assertEqual(original,self.tick()['result'])
        self.stamp+=.2
        self.update()
        self.reference.last_sent=-np.inf
        self.assertEqual(original,self.tick()['result'])
        self.assertIsNone(self.reference.worker.job)

        self.stamp+=self.reference.settings['rolling_reselect_interval_s']
        close_wall=self.cells.copy()
        close_wall[25:27,25:57]=100
        self.update(cells=close_wall)
        candidate,job=self.solve()
        rolling=job['rolling']
        self.assertEqual('sustained_clearance_cost',rolling['reselect']['trigger'])
        self.assertIsNone(rolling['reselect']['release_as_of'])
        prefix=rolling['prefix']
        start,finish=np.asarray(rolling['reselect']['old_suffix'])[[0,-1]]
        suffix=path_poses([[start[0],start[1]],[start[0]+.3,start[1]],
                           [start[0]+1.,start[1]+.3],[finish[0]-.8,finish[1]],finish[:2]],
                          start[2],finish[2])
        path=prefix+suffix[1:].tolist()
        length=path_distance(path)
        self.assertGreater(length,result['path_length_m'])
        selected=self.replace_worker_result(candidate,path=path,path_length_m=length,
            path_quality=dict(clearance_cost_m=.7),
            rolling_reselection_score=dict(source_result=rolling['source_result'],
                scene_binding=self.scene.record['input_fingerprint'],
                old=dict(path_score_m=5.),new=dict(path_score_m=4.1)))
        self.assertEqual(selected,self.tick()['result'])
        self.assertEqual(prefix,selected['result']['path'][:len(prefix)])
        self.assertEqual(finish.tolist(),selected['result']['path'][-1])

        # Revalidation preserves this accepted route after the cooldown.
        self.stamp+=self.reference.settings['rolling_reselect_interval_s']
        self.update()
        self.reference.last_reselection=self.reference.last_sent=-np.inf
        self.assertEqual(selected['result'],self.tick()['result']['result'])
        self.assertIsNone(self.reference.worker.job)

    def test_release_cannot_improve_a_clear_straight_suffix(self):
        self.route['goal']=[6.3,3.,0.]
        nearby=self.cells.copy()
        nearby[37,40]=100
        self.update(cells=nearby)
        original,_=self.solve()
        self.assertEqual(original,self.tick()['result'])
        self.stamp+=.2
        self.advance_to_reselection(original)
        candidate,job=self.solve()
        self.assertEqual('released_cell',job['rolling']['reselect']['trigger'])
        result=candidate['result']
        self.assertEqual('rolling_reselection_insufficient_gain',result['reason'])
        self.assertAlmostEqual(result['rolling_score_bound']['old_score_m'],result['rolling_score_bound']['lower_bound_m'])
        self.assertNotIn('costmap_build',result['timing_ms'])
        self.assertNotIn('footprint_state_search',result['timing_ms'])
        self.assertEqual(original,self.tick()['result'])

    def test_score_from_another_observation_keeps_the_old_reference(self):
        self.route['goal']=[6.3,3.,0.]
        _,detour=self.prepare_detour()
        self.advance_to_reselection(detour)
        candidate,_=self.solve()
        comparison=dict(candidate['result']['rolling_reselection_score'],
                        scene_binding=detour['result']['input_binding']['scene'])
        self.replace_worker_result(candidate,rolling_reselection_score=comparison)
        self.assertEqual(detour,self.tick()['result'])
        self.assertIn('rolling_reselection_score_source_mismatch',
                      [event.get('reason') for event in self.reference.drain_events()
                       if event['event']=='reselection_discarded'])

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

    def test_insufficient_gain_preserves_the_old_reference_and_clear_feedback(self):
        self.route['goal']=[6.3,3.,0.]
        wall=self.cells.copy()
        wall[:38,31:33]=100
        blocked=wall.copy()
        blocked[29,36]=100
        self.update(cells=blocked)
        detour,_=self.solve()
        self.assertEqual(detour,self.tick()['result'])
        self.stamp+=.2
        self.update(cells=wall)
        self.reference.last_sent=-np.inf
        self.assertEqual(detour,self.tick()['result'])
        self.assertIsNone(self.reference.worker.job)
        self.assertIsNotNone(self.reference.rolling_release)
        released_at=self.stamp
        self.advance_to_reselection(detour,cells=wall)
        candidate,job=self.solve()
        self.assertEqual(released_at,job['rolling']['reselect']['release_as_of'])
        self.assertEqual('path_found',candidate['result']['status'])
        status=self.tick()
        self.assertEqual(detour,status['result'])
        self.assertEqual('clear',status['planning_observation']['status'])
        self.assertIn('rolling_reselection_insufficient_gain',
                      [event.get('reason') for event in self.reference.drain_events()
                       if event['event']=='reselection_discarded'])

    def test_released_cell_far_from_route_never_submits_reselection(self):
        self.route['goal']=[6.3,3.,0.]
        wall=self.cells.copy()
        wall[:38,31:33]=100
        blocked=wall.copy()
        blocked[50,65]=100
        self.update(cells=blocked)
        detour,_=self.solve()
        self.assertEqual(detour,self.tick()['result'])
        self.stamp+=.2
        self.advance_to_reselection(detour,cells=wall)
        self.reference.last_sent=-np.inf
        self.assertEqual(detour,self.tick()['result'])
        self.assertIsNone(self.reference.worker.job)

    def test_later_unrelated_release_keeps_a_still_open_shortcut_through_cooldown(self):
        self.route['goal']=[6.3,3.,0.]
        distant=self.cells.copy()
        distant[50,65]=100
        blocked=distant.copy()
        blocked[:38,43:45]=100
        self.update(cells=blocked)
        detour,_=self.solve()
        self.reference.last_reselection=time.monotonic()
        self.assertEqual(detour,self.tick()['result'])
        self.stamp+=.2
        pose=self.advance_to_reselection(detour,cells=distant)
        first_release=self.stamp
        self.reference.last_sent=-np.inf
        self.assertEqual(detour,self.tick()['result'])
        self.assertIsNone(self.reference.worker.job)
        self.stamp+=.1
        self.update(pose)
        self.reference.last_reselection=-np.inf
        shortcut,job=self.solve()
        self.assertEqual(first_release,job['rolling']['reselect']['release_as_of'])
        self.assertEqual(shortcut,self.tick()['result'])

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

    def test_reselection_of_ordered_leg_cannot_replace_the_next_leg(self):
        self.route['route_waypoints']=[[6.9,3.],[19.,3.]]
        _,detour=self.prepare_detour()
        self.assertFalse(detour['result']['rolling_reaches_waypoint'])
        self.advance_to_reselection(detour)
        candidate,job=self.solve()
        self.assertIn('reselect',job['rolling'])
        self.assertEqual(detour['result']['rolling_endpoint'],candidate['result']['rolling_endpoint'])
        self.stamp+=.1
        self.update((6.9,3.,0.),index=1)
        self.assertIsNone(self.tick()['planning_observation'])
        self.assertIn('superseded_route_progress',
                      [event.get('reason') for event in self.reference.drain_events()
                       if event['event']=='reselection_discarded'])

    def test_clearance_compares_only_aligned_overlapping_temporary_cells(self):
        from perception.environment.obstacle_memory import EXPIRY_LAYER
        old=grid(np.full((1,5),-1,np.int8))
        current=grid(np.full((1,5),-1,np.int8))
        for snapshot in (old,current):
            snapshot.metadata['navigation_fusion']={'method':'flat_static_map'}
        old.layers.update(navigation_occupancy=np.array([[100,100,100,-1,100]],np.int8),
                          navigation_source=np.array([[RETAINED,RETAINED,HARD,PENDING,RETAINED]]),
                          **{EXPIRY_LAYER:np.array([[False,False,False,True,False]])})
        current.metadata['origin_xy']=[.1,0.]
        current.layers.update(navigation_occupancy=np.array([[0,0,0,-1,0]],np.int8),
                              navigation_source=np.full((1,5),STATIC_FREE),
                              **{EXPIRY_LAYER:np.array([[True,False,True,True,False]])})
        np.testing.assert_allclose(released_cells(old,current),[[.15,.05],[.35,.05]])
        self.assertEqual(0,len(released_cells(current,current)))
        current.metadata['origin_xy']=[.11,0.]
        self.assertEqual(0,len(released_cells(old,current)))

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

    def note_control(self,reference,**proposal):
        return self.reference.note_control(dict(request=self.route,scene_binding=self.scene.record['input_fingerprint'],
            clock_domain=self.scene.record['clock_domain'],stamp_s=self.stamp,feedback=dict(status='valid'),
            proposal=dict(reference_binding=reference['binding'],**proposal)))

    def test_checked_side_retains_its_reference_through_temporary_shortening(self):
        self.update()
        original,_=self.solve()
        self.reference.last_sent=float('inf')
        self.tick()
        self.note_control(original,status='candidate',velocity=[.2,0.],verified_path_index=0,
                          pedestrian_detour=dict(status='active',rejoin_pose=[6.,3.,0.]))
        self.reference.last_sent=-np.inf
        self.assertEqual(original,self.tick()['result'])
        self.assertIsNone(self.reference.worker.job)
        hit=self.cells.copy()
        hit[24:36,43]=100
        self.stamp+=.1
        self.update(pose=(2.,2.7,0.),cells=hit)
        prefix=self.reference.reference
        self.assertEqual('stopping_prefix',prefix['result']['rolling_stage'])
        self.stamp+=.1
        self.update(pose=(2.,2.7,0.),cells=hit)
        self.assertEqual(prefix,self.reference.reference)
        self.stamp+=.1
        self.update(pose=(2.,2.7,0.))
        restored=self.reference.reference
        self.assertEqual(original['result']['path'],restored['result']['path'])
        self.assertEqual(original['as_of'],restored['as_of'])
        self.assertEqual(self.stamp,restored['revalidation']['as_of'])
        self.assertEqual(prefix['result']['result_binding'],restored['result']['rolling_splice']['source_result'])
        self.assertEqual((restored['binding'],0),self.reference.path_cursor)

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

    def test_waypoint_heading_follows_the_corridor_around_a_wall(self):
        self.cells[:53,41:44]=100
        self.asset=asset(self.cells)
        self.route.update(goal=[7.,3.],route_waypoints=[[3.5,3.],[7.,3.]])
        self.update()
        first,_=self.solve()
        result=first['result']
        self.assertEqual('path_found',result['status'],result['reason'])
        self.assertEqual([3.5,3.],result['rolling_endpoint'])
        # The next waypoint is due east, but passage around the wall is north.
        self.assertGreater(result['rolling_preferred_yaw_rad'],.5)

    def test_final_position_only_has_no_outgoing_heading(self):
        self.route.update(goal=[1.65,3.])
        self.update()
        first,_=self.solve()
        result=first['result']
        self.assertEqual('path_found',result['status'],result['reason'])
        self.assertTrue(result['rolling_final'])
        self.assertNotIn('rolling_preferred_yaw_rad',result)
        self.assertEqual(0.,result['path_quality']['preferred_yaw_cost_m'])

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
