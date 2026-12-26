"""Pedestrian motion and evidence retained through sensor blind spots."""

import copy
import unittest

import numpy as np

from navigation.planning.footprint import VehicleGeometry
from navigation.planning.inputs import load_config
from navigation.planning.motion import load_motion_config
from navigation.planning.people import PeopleModel, social_groups
from navigation.planning.planner import Planner, compare_person_detour
from navigation.safety.config import load_safety_config
from navigation.safety.guard import LocalSafety
from navigation.safety.shadow import ShadowSafety
from navigation.tasks import TaskPolicy
from perception.environment.context import fingerprint
from perception.environment.flat_map import LOCAL_FREE, STATIC_FREE
from perception.environment.layers import load_config as environment_config
from perception.environment.scene import assemble_scene

from tests.fixtures.follow import reference as follow_reference
from tests.fixtures.navigation import (
    bundle, grid, mapped_scan, request, shadow_packet_fixture, square_vehicle_geometry, surveyed_asset,
)
from tests.fixtures.tracking import object_scene, track, tracked_scene


class PredictionTests(unittest.TestCase):
    def setUp(self):
        self.config=load_config();self.cfg=self.config['people']
        self.geometry=square_vehicle_geometry()

    def test_crossing_between_knots_is_rejected_but_frozen_current_box_is_clear(self):
        moving=PeopleModel(tracked_scene([track(2.5,3.,(0.,-2.,0.))]),self.cfg)
        stopped=PeopleModel(tracked_scene([track(2.5,3.)]),self.cfg)
        path=np.array([[0.,2.,2.,0.],[1.,3.,2.,0.]])
        result=moving.check(path,self.geometry)
        self.assertEqual(result['reason'],'predicted_people_collision')
        self.assertTrue(result['critical_envelope']['velocity_known'])
        self.assertTrue(stopped.check(path,self.geometry)['valid'])

    def test_unknown_velocity_keeps_an_occupancy_proxy_without_claiming_stationarity(self):
        model=PeopleModel(tracked_scene([track(3,4,None)]),self.cfg)
        centre,radius=model.positions([10.,11.])
        np.testing.assert_allclose(centre[0],centre[1]);np.testing.assert_array_equal(radius[0],radius[1])
        self.assertIsNone(model.tracks[0]['velocity'])
        path=np.array([[0.,2.,2.,0.],[1.,3.,2.,0.]])
        self.assertFalse(model.check(path,self.geometry)['critical_envelope']['velocity_known'])
        self.assertEqual(model.summary()['unknown_velocities'],1)
        self.assertEqual(model.summary()['unknown_velocity_policy'],'current_occupancy_hold_not_measured_motion')

    def test_passage_uses_observation_age(self):
        model = PeopleModel(tracked_scene([track(3.,2.,(0.,1.,0.))]), self.cfg)
        poses = np.array([[3., 2., 0.], [3., 2., 0.]])
        gaps = model.clearance(poses, [0., 1.], self.geometry, start_time=10.4)
        self.assertLess(gaps[0],0.)
        self.assertGreater(gaps[1],0.)

    def test_blocking_circle_requires_fresh_and_persistent_overlap_in_the_path_frame(self):
        people=PeopleModel(tracked_scene([track(3.,2.),track(4.,2.,(0.,2.,0.),id='leaving'),
                                          track(5.,2.,id='old',stamp=9.3)]),self.cfg)
        path=np.array([[2.,2.,0.],[6.,2.,0.]])
        transform=np.array([[0.,-1.,5.],[1.,0.,1.],[0.,0.,1.]])
        mapped=np.array([[3.,3.,np.pi/2],[3.,7.,np.pi/2]])
        local=people.blocking_circles(path,self.geometry,.0,10.)
        circles=people.blocking_circles(mapped,self.geometry,.0,10.,map_from_local=transform)
        self.assertEqual(len(local),1)
        self.assertEqual(len(circles),1)
        np.testing.assert_allclose(local[0]['xy'],[3.,2.])
        np.testing.assert_allclose(circles[0]['xy'],[3.,4.])
        self.assertEqual(people.blocking_circles(path,self.geometry,.0,10.6),[])

    def test_detour_compares_predicted_passage_to_the_same_route_station(self):
        model = PeopleModel(tracked_scene([track(3.,2.,(0.,1.,0.))]), self.cfg)
        path = np.array([[2.,2.,0.],[4.,2.,0.]])
        detour = np.array([[2.,2.,0.],[3.,1.,0.],[4.,2.,0.]])
        settings = dict(linear_mps=.5,reverse_mps=.2,angular_rps=.5)
        comparison = compare_person_detour(model,self.geometry,path[0],path,detour,settings)
        self.assertEqual(comparison['wait']['delay_s'],0.)
        self.assertFalse(comparison['prefer_detour'])
        self.assertIsNone(compare_person_detour(model,self.geometry,path[0],path,detour[:2],settings,
                                                rolling_segment=True))

    def test_covariance_order_and_future_track_are_invalid_not_background(self):
        for bad in [track(stamp=10.1),dict(track(),covariance=[-1.]+[0.]*99)]:
            model=PeopleModel(tracked_scene([bad]),self.cfg)
            self.assertEqual(model.status,'invalid');self.assertFalse(model.check([[0,2,2,0],[1,3,2,0]],self.geometry)['valid'])
        scene=tracked_scene([track()]);scene.record['people']['data']['covariance_order']=[]
        self.assertEqual(PeopleModel(scene,self.cfg).reason,'unknown_person_covariance_order')

    def test_comfort_does_not_change_collision_check(self):
        scene=tracked_scene([track(3.,2.,None)])
        checks=[]
        poses=[[2.3,2.,0.],[2.3,2.,0.]]
        points=[[0.,*poses[0]],[1.,*poses[1]]]
        for comfort in (0.,.5,1.):
            model=PeopleModel(scene,dict(self.cfg,comfort=comfort))
            checks.append(model.check(points,self.geometry))
        self.assertTrue(checks[0]['valid'])
        self.assertEqual(checks[0],checks[1])
        self.assertEqual(checks[0],checks[2])

    def test_group_cost_penalizes_cutting_group_without_changing_occupancy(self):
        scene=tracked_scene([track(3,1.,id='a'),track(3,3.,id='b')]);model=PeopleModel(scene,self.cfg)
        path=[[0,2,2,0],[2,4,2,0]];before=scene.geometry.layers['occupancy'].copy()
        self.assertEqual(model.group_cost(path,[]),0.)
        self.assertGreater(model.group_cost(path,[model.ids]),0.)
        np.testing.assert_array_equal(before,scene.geometry.layers['occupancy'])

    def test_independent_safety_rejects_future_crossing_even_for_a_bound_proposal(self):
        scene=tracked_scene([track(2.65,3.,(0.,-1.5,0.))]);motion=load_motion_config();req=request('local')
        guard=LocalSafety(self.geometry,motion,.05,people_settings=self.cfg,simulation=True)
        f=dict(status='valid',source='synthetic',pose=[2,2,0],velocity=[.6,0],stamp_s=10.,clock_domain='synthetic',local_identity=['test',0,'odom'])
        p=dict(status='candidate',control_mode='dwa',velocity=[.7,0],request_binding=fingerprint(req),scene_binding=scene.record['input_fingerprint'],trajectory_as_of=10.,trajectory_binding='synthetic')
        result=guard.gate(p,req,scene,f,now=10.,clock_domain='synthetic',dt=.1)
        self.assertEqual(result['reason'],'predicted_people_collision');self.assertEqual(result['velocity'],[0.,0.])

    def test_safety_people_cutoff_starts_at_now_and_keeps_future_diagnostics(self):
        motion=load_motion_config();req=request('local')
        feedback=dict(status='valid',source='synthetic',pose=[2.,2.,0.],velocity=[.3,0.],stamp_s=10.,
            clock_domain='synthetic',local_identity=['test',0,'odom'])
        def check(person,age,settings=None):
            scene=tracked_scene([person])
            proposal=dict(status='candidate',control_mode='dwa',velocity=[.336,0.],request_binding=fingerprint(req),
                scene_binding=scene.record['input_fingerprint'],trajectory_as_of=10.,trajectory_binding='synthetic')
            guard=LocalSafety(self.geometry,motion,.05,settings=settings,people_settings=self.cfg,shadow=True)
            return guard.gate(proposal,req,scene,feedback,now=10.+age,clock_domain='synthetic',dt=.1)
        for age in (0.,.1):
            person=track(3.,3.5,(0.,-1.,0.))
            current=check(person,age)
            self.assertEqual(current['state'],'allowed',current)
            self.assertAlmostEqual(current['people_check']['hard_horizon_s'],age+0.5)
            far=check(person,age,dict(load_safety_config(),prediction_s=1.5))
            self.assertEqual(far['state'],'allowed',far)
            self.assertAlmostEqual(far['people_check']['hard_horizon_s'],age+1.)
            self.assertFalse(far['people_check']['full_forecast_clear'])
            self.assertGreater(far['people_check']['future_conflict_duration_s'],0.)
            near=check(track(2.5,2.9,(0.,-1.5,0.)),age)
            self.assertEqual(near['reason'],'predicted_people_collision')
            self.assertEqual(near['velocity'],[0.,0.])

    def test_safety_still_checks_static_obstacles_beyond_people_cutoff(self):
        cells=np.zeros((60,60),np.int8);cells[20,33]=100;scene=bundle(cells)
        motion=load_motion_config();req=request('local')
        feedback=dict(status='valid',source='synthetic',pose=[2.,2.,0.],velocity=[.8,0.],stamp_s=10.,
            clock_domain='synthetic',local_identity=['test',0,'odom'])
        proposal=dict(status='candidate',control_mode='dwa',velocity=[.8,0.],request_binding=fingerprint(req),
            scene_binding=scene.record['input_fingerprint'],trajectory_as_of=10.,trajectory_binding='synthetic')
        result=LocalSafety(self.geometry,motion,.05,settings=dict(load_safety_config(),prediction_s=1.5),
            people_settings=self.cfg,shadow=True).gate(
            proposal,req,scene,feedback,now=10.,clock_domain='synthetic',dt=.1)
        self.assertEqual(result['reason'],'motion_sweep_occupied')
        self.assertEqual(result['velocity'],[0.,0.])

    def test_independent_gate_rejects_people_collision_without_changing_the_selected_velocity(self):
        geometry=self.geometry;motion=load_motion_config()
        scene=tracked_scene([track(2.65,3.,(0.,-1.5,0.))]);req=request('local')
        feedback=dict(status='valid',source='synthetic',pose=[2.,2.,0.],velocity=[.6,0.],stamp_s=10.,clock_domain='synthetic',local_identity=['test',0,'odom'])
        proposal=dict(status='candidate',control_mode='dwa',velocity=[.7,0.],request_binding=fingerprint(req),
            scene_binding=scene.record['input_fingerprint'],trajectory_as_of=10.,trajectory_binding='synthetic_checked')
        guard=LocalSafety(geometry,motion,.05,people_settings=self.cfg,shadow=True)
        result=guard.gate(proposal,req,scene,feedback,now=10.,clock_domain='synthetic',dt=.1)
        self.assertEqual(result['state'],'stop_request');self.assertEqual(result['velocity'],[0.,0.])
        self.assertEqual(len(result['velocity_filter']['attempts']),1)
        self.assertEqual(result['velocity_filter']['attempts'][0]['reason'],'predicted_people_collision')
        self.assertEqual(result['check']['status'],'free');self.assertEqual(proposal['velocity'],[.7,0.])
        self.assertEqual(guard.gate(proposal,req,scene,feedback,now=10.,clock_domain='synthetic',dt=.1,emergency_stop=True)['reason'],'emergency_stop')
        # Same path and proposal with an occupied current footprint must stop;
        # a rejected proposal cannot bypass geometry evidence.
        cells=np.zeros((60,60),np.int8);cells[20,20]=100;occupied=bundle(cells)
        blocked_proposal=dict(proposal,scene_binding=occupied.record['input_fingerprint'])
        blocked=guard.gate(blocked_proposal,req,occupied,feedback,now=10.,clock_domain='synthetic',dt=.1)
        self.assertEqual(blocked['state'],'stop_request');self.assertEqual(blocked['reason'],'motion_sweep_occupied')

    def test_distant_conflict_is_soft_for_planning_but_full_check_still_rejects(self):
        model=PeopleModel(tracked_scene([track(6.,2.,(-1.,0.,0.))]),self.cfg)
        path=[[0.,2.,2.,0.],[4.,2.,2.,0.]]
        near=model.check(path,self.geometry,hard_until=1.)
        self.assertTrue(near['valid']);self.assertFalse(near['full_forecast_clear'])
        self.assertGreater(near['future_conflict_duration_s'],0.)
        self.assertFalse(model.check(path,self.geometry)['valid'])

    def test_tracked_circle_does_not_overwrite_background(self):
        from perception.environment.navigation import navigation_geometry
        for background in (-1, 0):
            scene = object_scene([track(3., 2.)], background=background)
            self.assertEqual(navigation_geometry(scene).layers['occupancy'][20, 30], 100)
            grid, _, report = PeopleModel(scene, self.cfg).navigation_grid(scene)
            self.assertEqual(report['delegated_tracks'], 1)
            self.assertEqual(grid.layers['occupancy'][20, 30], background)

    def test_stopping_check_delegates_tracked_circle_and_checks_current_contact(self):
        scene=object_scene([track(3.,2.,(0.,1.,0.))])
        req=request('local');motion=load_motion_config()
        feedback=dict(status='valid',source='synthetic',pose=[2.,2.,0.],velocity=[.3,0.],stamp_s=10.,clock_domain='synthetic',local_identity=['test',0,'odom'])
        proposal=dict(status='candidate',control_mode='dwa',velocity=[.6,0.],request_binding=fingerprint(req),scene_binding=scene.record['input_fingerprint'],
            trajectory_as_of=10.,trajectory_binding='synthetic')
        guard=LocalSafety(self.geometry,motion,.05,people_settings=self.cfg,shadow=True)
        # A measured body circle can extend beyond the default track radius.
        closer=dict(feedback,pose=[2.2,2.,0.])
        denied=guard.gate(proposal,req,scene,closer,now=10.,clock_domain='synthetic',dt=.1)
        self.assertEqual(denied['reason'],'predicted_people_collision')
        result=guard.gate(proposal,req,scene,feedback,now=10.,clock_domain='synthetic',dt=.1)
        self.assertEqual(result['state'],'allowed',result['reason'])
        self.assertEqual(result['dynamic_geometry']['delegated_tracks'],1)
        cached=guard._people_cache[2];derived=guard.sweep.snapshot
        result['dynamic_geometry']['delegated_tracks']=999
        again=guard.gate(proposal,req,scene,feedback,now=10.01,clock_domain='synthetic',dt=.1)
        self.assertIs(guard._people_cache[2],cached);self.assertIs(guard.sweep.snapshot,derived)
        self.assertEqual(again['dynamic_geometry']['delegated_tracks'],1)
        self.assertEqual(again['motion_sweep']['prediction_start_s'],10.)
        guard.people_settings=dict(self.cfg,body_radius_m=.31)
        guard.gate(proposal,req,scene,feedback,now=10.,clock_domain='synthetic',dt=.1)
        self.assertIsNot(guard._people_cache[2],cached)
        other=copy.deepcopy(scene)
        guard.gate(proposal,req,other,feedback,now=10.,clock_domain='synthetic',dt=.1)
        self.assertIs(guard._people_cache[0],other)
        other.geometry.layers['occupancy'][20,22]=100
        corrupt=guard.gate(proposal,req,other,feedback,now=10.,clock_domain='synthetic',dt=.1)
        self.assertEqual(corrupt['reason'],'scene_binding_invalid');self.assertEqual(corrupt['velocity'],[0.,0.])
        occupied_feedback=dict(feedback,pose=[2.7,2.,0.])
        result=guard.gate(proposal,req,scene,occupied_feedback,now=10.,clock_domain='synthetic',dt=.1)
        self.assertEqual(result['reason'],'motion_sweep_occupied')

    def test_cropped_distance_field_matches_full_map_including_exterior_and_conditional_risk(self):
        from scipy.ndimage import distance_transform_edt
        from navigation.planning.costmap import build_costmap
        cells=np.full((400,500),-1,np.int8);cells[:60,:80]=0;cells[12:18,40:45]=100
        snapshot=grid(cells);conditional=np.zeros_like(cells,bool);conditional[45,30]=True
        snapshot.layers['conditional_obstacle']=conditional
        costs,distance=build_costmap(snapshot,.2,self.config,return_clearance=True)
        # A clipped true border, open space with a distant wall and a
        # conditional obstacle just beyond the requested rectangle.
        for window in (np.s_[0:20, 0:20], np.s_[23:30, 24:36], np.s_[38:46, 32:50]):
            local, gaps = build_costmap(snapshot, .2, self.config, return_clearance=True, window=window)
            np.testing.assert_array_equal(local, costs[window])
            np.testing.assert_array_equal(gaps, distance[window])
        field=distance_transform_edt(np.pad(cells==0,1))[1:-1,1:-1]*.1
        np.testing.assert_allclose(distance,field,rtol=1e-7)
        free=(cells==0)&(field-np.sqrt(2)*.1-.2-self.config['safety_margin_m']>1e-8)
        np.testing.assert_array_equal(costs<254,free)
        near=distance_transform_edt(~conditional)*.1<=.2+self.config['safety_margin_m']+.1
        self.assertTrue((costs[near&free]>=self.config['conditional_obstacle_cost']).all())


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.config=load_config();self.geometry=square_vehicle_geometry()
        self.scene=tracked_scene([track(4,2,(.5,0,0))]);self.key=['tracker_session',7,'a']

    def test_social_groups_expire_and_keep_tracker_generation(self):
        scene=tracked_scene([track(id='a'),track(id='b')]);p=TaskPolicy('social','social',self.config,self.geometry)
        t=p.observe(scene,pid_to_track={0:self.key,1:['tracker_session',7,'b']})
        r=p.respond(t,dict(talking=[[0,1]]),scene=scene,now=10.)
        self.assertEqual(r['social']['groups'][0][0],self.key)
        late=tracked_scene([],stamp=13.);_,status=social_groups(dict(social=r['social']),late,PeopleModel(late,self.config['people']))
        self.assertEqual(status['status'],'expired')

    def test_policy_deadline_is_checked_again_by_control_and_safety(self):
        from navigation.control.runtime import DwaNavigationControl
        req=request('local',goal=[4.,2.],valid_until_s=9.9)
        control=DwaNavigationControl(self.config,load_motion_config(),self.geometry,simulation=True)
        feedback=dict(status='valid',source='synthetic',stamp_s=10.,clock_domain='synthetic',local_identity=['test',0,'odom'],pose=[2,2,0],velocity=[0,0])
        result=control.step(req,self.scene,feedback,now=10.,clock_domain='synthetic',dt=.1)
        self.assertEqual(result['command']['reason'],'request_expired');self.assertFalse(result['goal']['task_completed'])

    def test_follow_request_runs_through_planning_tracking_and_independent_gate(self):
        from navigation.planning.reference import planning_config
        from navigation.planning.continuity import reference_envelope
        from navigation.control.runtime import DwaNavigationControl
        from navigation.tasks import FollowTrackHistory
        p=TaskPolicy('follow','follow',self.config,self.geometry)
        scene=tracked_scene([dict(track(4,2,(.5,0,0)),state='observed',lifecycle_generation=7)])
        history=FollowTrackHistory(self.config);history.add(scene)
        req=p.start_continuous_follow(follow_reference(scene,task_id='follow'),scene,history,now=10.)['request']
        config=planning_config(self.config)
        planner=Planner(config,self.geometry,require_actual_start=True)
        reference=planner.query(req,scene=scene,now=10.,clock_domain='synthetic')
        self.assertEqual(reference['status'],'path_found',reference.get('reason'))
        result=reference_envelope(reference,req,scene,None)
        control=DwaNavigationControl(config,load_motion_config(),self.geometry,simulation=True)
        f=dict(status='valid',source='synthetic',stamp_s=10.,clock_domain='synthetic',local_identity=['test',0,'odom'],pose=[2,2,0],velocity=[0,0])
        outcome=control.step(req,scene,f,now=10.,clock_domain='synthetic',dt=.1,result=result)
        self.assertEqual(outcome['command']['state'],'allowed');self.assertGreater(outcome['command']['velocity'][0],0.)
        self.assertFalse(outcome['goal']['task_completed'])

    def test_holding_follow_distance_does_not_complete_a_continuous_task(self):
        from navigation.control.tracking import GoalMonitor
        req=request('local',goal=[2.,2.],goal_behavior='stop',completion_policy='continuous')
        monitor=GoalMonitor(geometry=self.geometry,planning=self.config)
        f=dict(status='valid',source='synthetic',stamp_s=10.,clock_domain='synthetic',local_identity=['test',0,'odom'],pose=[2,2,0],velocity=[0,0])
        monitor.update(req,self.scene,f,now=10.,clock_domain='synthetic',active=True)
        result=monitor.update(req,self.scene,dict(f,stamp_s=10.5),now=10.5,clock_domain='synthetic',active=True)
        self.assertEqual(result['status'],'distance_held');self.assertTrue(result['completion_criteria_sustained'])
        self.assertFalse(result['task_completed'])


_CLOCK = 'synthetic'
_PERSON_XY = (2.74, 2.)


def observation(stamp, xy=_PERSON_XY, *, generation=0, tracker_generation=0, last=None,
                velocity=(0., 0., 0.), track_id='person', sensor_xy=(2., 2.)):
    last = stamp if last is None else last
    tracks = [] if xy is None else [
        dict(track_id=track_id, state='observed' if last == stamp else 'predicted', confirmed=True,
             box=[*xy, 0., .4, .4, 1.7, 0.], velocity_xyz_mps=list(velocity),
             covariance=None, last_observed_stamp_s=last)
    ]
    transform = np.eye(4)
    transform[:2, 3] = sensor_xy
    return dict(stamp_s=stamp, clock_domain=_CLOCK, health='valid', frame_id='odom',
                localization_binding=dict(session_id='test', generation=generation, frame_id='odom'),
                observation_id=f'people:{stamp}', session_id='tracker', generation=tracker_generation,
                sequence_id='test', pose_stamp_s=stamp, world_from_lidar=transform.tolist(),
                input_fingerprint=fingerprint([stamp, tracker_generation, tracks]), detection_frame_id='lidar',
                detections=[], tracks=tracks, velocity_semantics='world_motion', covariance_order=[])


def raw_grid(stamp, *, generation=0, hit=False, sensor_xy=(2., 2.)):
    result = grid(generation=generation)
    result.metadata.update(stamp_s=stamp, snapshot_id=f'local:{generation}:{stamp}')
    result.metadata['world_from_lidar'][0][3], result.metadata['world_from_lidar'][1][3] = sensor_xy
    if hit:
        result.layers['occupancy'][20, 27] = 100
    return result


def scene(snapshot, people=None):
    return assemble_scene(snapshot, clock_domain=_CLOCK, settings=environment_config()['scene'], people=people).verify()


class BlindEvidenceTests(unittest.TestCase):
    def setUp(self):
        from navigation.planning.near_people import NearPeopleMemory

        self.geometry = square_vehicle_geometry()
        self.motion = load_motion_config()
        self.settings = load_config()['people']
        self.memory = NearPeopleMemory(self.geometry, self.motion, self.settings)

    def observe(self, snapshot, people=None):
        current = scene(snapshot, people)
        return self.memory.observe(current, PeopleModel(current, self.settings), now=current.record['as_of'])

    def crosses_last_position(self, view, *, y=2.):
        points = np.array([[0., 2., y, 0.], [1., 3., y, 0.]])
        return not view.check(points, self.geometry, .05)['valid']

    def test_new_full_local_column_evidence_releases_region_before_expiry(self):
        prior = surveyed_asset()
        self.observe(raw_grid(10., hit=True), observation(10.))

        no_rays = np.full((60, 60), -1, np.int8)
        static = mapped_scan(prior, stamp=10.1, cells=no_rays)
        self.assertIn(STATIC_FREE, static.layers['navigation_source'])
        self.assertTrue(self.crosses_last_position(self.observe(static)))
        self.assertTrue(self.crosses_last_position(self.observe(raw_grid(10.2))))

        partial_rays = no_rays.copy()
        partial_rays[20, 27] = 0
        partial = mapped_scan(prior, stamp=10.3, cells=partial_rays)
        self.assertIn(LOCAL_FREE, partial.layers['navigation_source'])
        unresolved = self.observe(partial)
        self.assertTrue(self.crosses_last_position(unresolved))
        self.assertFalse(self.crosses_last_position(unresolved, y=3.5))

        complete = mapped_scan(prior, stamp=10.4, cells=np.zeros_like(no_rays))
        self.assertFalse(self.crosses_last_position(self.observe(complete)))

    def test_duplicate_prediction_and_tracker_generation_do_not_clear_position(self):
        initial = raw_grid(10.)
        measured = observation(10., velocity=(0., 1.5, 0.))
        self.observe(initial, measured)
        self.observe(initial, measured)
        predicted = observation(10.4, (2.74, 2.6), last=10., velocity=(0., 1.5, 0.))
        self.assertTrue(self.crosses_last_position(self.observe(raw_grid(10.4), predicted)))
        tracker_restart = observation(10.5, (3.5, 2.8), tracker_generation=1)
        self.assertTrue(self.crosses_last_position(self.observe(raw_grid(10.5), tracker_restart)))
        self.assertFalse(self.crosses_last_position(self.observe(raw_grid(10.6, generation=1))))

    def test_prediction_and_repeated_scene_do_not_extend_memory(self):
        self.observe(raw_grid(10.), observation(10.))
        predicted = observation(11.1, (2.74, 3.5), last=10., velocity=(0., 1.5, 0.))
        current = scene(raw_grid(11.1), predicted)
        model = PeopleModel(current, self.settings)
        self.assertTrue(self.crosses_last_position(self.memory.observe(current, model, now=11.1)))
        self.assertFalse(self.crosses_last_position(self.memory.observe(current, model, now=11.2)))
        self.assertFalse(self.memory.has_history)

    def test_verified_reobservation_allows_motion_through_previous_location(self):
        self.observe(raw_grid(10.), observation(10.))
        self.assertTrue(self.crosses_last_position(self.observe(raw_grid(10.2))))
        reacquired = self.observe(raw_grid(10.9), observation(10.9, (2.74, 3.3)))
        self.assertFalse(self.crosses_last_position(reacquired))
        self.assertFalse(self.crosses_last_position(self.observe(raw_grid(11.1))))

    def test_different_identity_at_predicted_position_cannot_clear_last_measurement(self):
        old_sensor = (1.5, 2.)
        lateral_velocity = (0., 1.75, 0.)
        # The previous person may have stopped in the blind area. A different
        # person can appear at exactly the old prediction with the same velocity.
        exact = observation(10.6, (2.9, 3.05), velocity=lateral_velocity, track_id='different')
        late = observation(10.55, (2.9, 2.9625), velocity=lateral_velocity, track_id='different')
        static = observation(10.6, (2.9, 2.66), track_id='different')
        left = observation(10.6, (2.9, 2.72), velocity=lateral_velocity, track_id='left')
        right = observation(10.6, (2.9, 3.38), velocity=lateral_velocity, track_id='right')
        alternatives = dict(left, tracks=left['tracks'] + right['tracks'],
                            input_fingerprint=fingerprint([left['input_fingerprint'], right['input_fingerprint']]))
        for name, velocity, people in (('exact', lateral_velocity, exact), ('late', lateral_velocity, late),
                                       ('two_candidates', lateral_velocity, alternatives), ('static', (0., 0., 0.), static)):
            with self.subTest(name=name):
                self.memory.clear()
                first = observation(10., (2.9, 2.), velocity=velocity, sensor_xy=old_sensor)
                self.observe(raw_grid(10., sensor_xy=old_sensor), first)
                self.assertTrue(self.crosses_last_position(self.observe(raw_grid(10.55))))
                self.assertTrue(self.crosses_last_position(self.observe(raw_grid(10.6), people)))
                self.assertTrue(self.crosses_last_position(self.observe(raw_grid(10.7), people)))

    def test_rewind_discards_a_previous_playback_branch(self):
        self.observe(raw_grid(10.), observation(10.))
        self.assertTrue(self.crosses_last_position(self.observe(raw_grid(10.2))))
        self.assertFalse(self.crosses_last_position(self.observe(raw_grid(9.9))))
        self.assertFalse(self.crosses_last_position(self.observe(raw_grid(10.2))))

    def test_local_safety_records_scene_with_no_motion_candidate(self):
        guard = LocalSafety(self.geometry, self.motion, .05, simulation=True)
        req = request('local', goal=[4., 2.])

        def feedback(stamp):
            return dict(status='valid', source='measured', pose=[2.2, 2., 0.], velocity=[0., 0.],
                        stamp_s=stamp, clock_domain=_CLOCK, local_identity=['test', 0, 'odom'])

        first = scene(raw_grid(10.), observation(10.))
        result = guard.gate(None, req, first, feedback(10.), now=10., clock_domain=_CLOCK, dt=.1)
        self.assertEqual(result['reason'], 'planner_unavailable')

        def gate(snapshot):
            current = scene(snapshot)
            now = current.record['as_of']
            proposal = dict(status='candidate', control_mode='dwa', velocity=[.5, 0.],
                            request_binding=fingerprint(req), scene_binding=current.record['input_fingerprint'],
                            trajectory_as_of=now, trajectory_binding='synthetic')
            return guard.gate(proposal, req, current, feedback(now), now=now, clock_domain=_CLOCK, dt=.1)

        blocked = gate(raw_grid(10.2))
        self.assertEqual((blocked['state'], blocked['reason'], blocked['velocity']),
                         ('stop_request', 'retained_people_collision', [0., 0.]), blocked)
        allowed = gate(raw_grid(11.2))
        self.assertEqual((allowed['state'], allowed['velocity']), ('allowed', [.5, 0.]), allowed)

    def test_shadow_safety_sees_person_before_any_goal_or_packet(self):
        fixture = shadow_packet_fixture()
        packet = dict(fixture.packet, proposal=dict(fixture.packet['proposal'], velocity=[.5, 0.]))
        packet['packet_binding'] = fingerprint({key: value for key, value in packet.items() if key != 'packet_binding'})

        def run(with_person, *, tick_before_goal=True):
            safety = ShadowSafety(fixture.config, fixture.motion, fixture.geometry, clock_domain=_CLOCK)
            if with_person:
                stamp = 9.1 if tick_before_goal else 9.8
                people = observation(stamp, (2.54, 2.))
                first = scene(raw_grid(stamp), people)
                safety.push_grid(first.geometry, mono=stamp-8.)
                safety.push_record(first.record)
                safety.push_people(people)
                if tick_before_goal:
                    self.assertEqual(safety.tick(stamp, mono=stamp-8.)['reason'], 'no_active_goal')
            safety.command('goal', fixture.req)
            safety.push_grid(fixture.scene.geometry, mono=2.)
            safety.push_record(fixture.scene.record)
            safety.push_people(observation(10., None))
            for row in fixture.rows:
                safety.push_state(row, mono=2.)
            safety.push_packet(packet, mono=2.)
            return safety.tick(10., mono=2.)

        allowed = run(False)
        self.assertEqual(allowed['state'], 'allowed', allowed)
        for tick_before_goal in (True, False):
            with self.subTest(tick_before_goal=tick_before_goal):
                blocked = run(True, tick_before_goal=tick_before_goal)
                self.assertEqual((blocked['state'], blocked['reason']),
                                 ('stop_request', 'retained_people_collision'), blocked)

    def test_execution_gate_covers_braking_response_after_loss(self):
        motion = load_motion_config(profile='trial')
        motion.update(parameters_assumed=False, collision_backend='cpu', collision_library=None,
                      execution_max_longitudinal_speed_mps=motion['max_forward_mps'],
                      execution_max_angular_rps=motion['max_angular_rps'])
        geometry = VehicleGeometry(self.geometry.footprint, np.eye(4), source='synthetic', assumed=False)
        guard = LocalSafety(geometry, motion, .05, execution=True)
        req = request('local', goal=[4., 2.])

        def feedback(stamp):
            return dict(status='valid', source='measured', pose=[2., 2., 0.], velocity=[.6, 0.],
                        stamp_s=stamp, clock_domain=_CLOCK, local_identity=['test', 0, 'odom'])

        observed = scene(raw_grid(10.), observation(10., (2.96, 2.)))
        guard.gate(None, req, observed, feedback(10.), now=10., clock_domain=_CLOCK, dt=.1)
        lost = scene(raw_grid(10.2))
        proposal = dict(status='candidate', control_mode='dwa', velocity=[.6, 0.],
                        request_binding=fingerprint(req), scene_binding=lost.record['input_fingerprint'],
                        trajectory_as_of=10.2, trajectory_binding='synthetic')
        result = guard.gate(proposal, req, lost, feedback(10.2), now=10.2, clock_domain=_CLOCK, dt=.1)
        self.assertEqual((result['state'], result['reason'], result['motion_sweep']['prediction_model']),
                         ('stop_request', 'retained_people_collision', 'braking_response'), result)
