"""Motion supervision and speed limits on ramps."""

import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from navigation.control.chassis import DriveState
from navigation.control.commissioning import CONTROL_MODE, CommissioningPlan
from navigation.control.dwa import DwaController, load_config
from navigation.control.vehicle import load_vehicle_profile
from navigation.kinematics import advance, ramp_path, velocity_step
from navigation.planning.continuity import reference_envelope
from navigation.planning.footprint import VehicleGeometry
from navigation.planning.motion import load_motion_config
from navigation.safety.config import load_safety_config
from navigation.safety.guard import LocalSafety, predicted_trajectory
from perception.detection_tracking.inference.ramp_rails import RampRailFilter
from perception.environment.context import fingerprint
from perception.environment.layers import load_config as environment_config
from perception.environment.scene import assemble_scene

from tests.fixtures.navigation import asset, bundle, dwa_inputs, grid, mapped_scan, request, surveyed_asset
from tests.fixtures.tracking import track, tracked_scene


class MotionSafetyTests(unittest.TestCase):
    def test_parking_unknown_is_limited_to_supported_terminal_padding(self):
        from navigation.control.vehicle import load_observation_geometry
        from navigation.planning.footprint import parking_geometry, footprint_status
        from navigation.planning.mapped_footprint import parking_margin_grid
        geometry = load_observation_geometry('configs/wheelchair_vehicle.yaml')
        body = parking_geometry(geometry)
        goal = np.array([2.,2.,np.pi/2])
        req = request('mapped',goal=goal.tolist(),goal_behavior='stop',
                      t3_parking=dict(selection='test',contacts=[]))
        raw = grid()
        cells = raw.layers['occupancy']
        for key in ('ground_support','ground_conflict','current_obstacle_hits','obstacle_expiry_unknown'):
            raw.layers[key] = np.full(cells.shape,key=='ground_support',bool)
        def check():
            view = parking_margin_grid(raw,geometry,body,req,goal,raw)
            return footprint_status(view,geometry,goal,0.)
        cells[27,20] = -1
        self.assertEqual(check(),'free')
        self.assertEqual(cells[27,20],-1)
        for key in ('ground_support','ground_conflict','current_obstacle_hits','obstacle_expiry_unknown'):
            raw.layers[key][27,20] ^= True
            self.assertEqual(check(),'unknown')
            raw.layers[key][27,20] ^= True
        cells[27,20] = 100
        self.assertEqual(check(),'occupied')
        cells[27,20] = 0
        cells[26,20] = -1
        self.assertEqual(check(),'unknown')

    def test_parking_keeps_body_and_unapproved_obstacles_protected(self):
        from navigation.control.vehicle import load_observation_geometry
        from navigation.control.tracking import goal_feedback, load_config as tracking_config
        self.geometry = load_observation_geometry('configs/wheelchair_vehicle.yaml')
        self.req = request('mapped',goal=[2.,2.,0.],goal_behavior='stop')
        cells = np.zeros((60,60),np.int8)
        cells[20,27] = 100
        self.assertEqual(self.gate(bundle(cells.copy()),desired=0.,asset=asset())['reason'],'motion_sweep_occupied')
        self.req['t3_parking'] = dict(selection='sample',contacts=[[2.75,2.05]])
        for value,reason in [(0,None),(100,'motion_sweep_occupied'),(-1,'motion_sweep_unknown')]:
            cells[19,27] = value
            scene = bundle(cells.copy())
            result = self.gate(scene,desired=0.,asset=asset())
            self.assertEqual(result.get('reason'),reason,result)
            arrived = goal_feedback(self.req,scene,self.feedback,tracking_config(),now=10.,
                clock_domain='synthetic',active=True,geometry=self.geometry,asset=asset())
            self.assertEqual(arrived['status']=='criteria_met',reason is None,arrived)
        cells[19,27] = 0
        self.feedback['pose'][0] += .1
        self.assertEqual(self.gate(bundle(cells),desired=0.,asset=asset())['reason'],'motion_sweep_occupied')

    def setUp(self):
        self.motion=load_motion_config(profile='trial')
        self.motion.update(parameters_assumed=False,collision_backend='cpu',collision_library=None,
            execution_max_longitudinal_speed_mps=self.motion['max_forward_mps'],
            execution_max_angular_rps=self.motion['max_angular_rps'])
        self.geometry=VehicleGeometry([[-.2,-.2],[.2,-.2],[.2,.2],[-.2,.2]],np.eye(4),
            source='synthetic',assumed=False)
        self.feedback=dict(status='valid',source='synthetic',pose=[2.,2.,0.],velocity=[0.,0.],
            stamp_s=10.,clock_domain='synthetic',local_identity=['test',0,'odom'])
        self.req=request('local')

    def gate(self,scene,*,desired=.2,angular=0.,pending=None,asset=None):
        guard=LocalSafety(self.geometry,self.motion,.05,execution=True,asset=asset)
        proposal=dict(status='candidate',control_mode='dwa',velocity=[desired,angular],
            request_binding=fingerprint(self.req),scene_binding=scene.record['input_fingerprint'],
            trajectory_as_of=10.,trajectory_binding='synthetic')
        return guard.gate(proposal,self.req,scene,self.feedback,now=10.,clock_domain='synthetic',dt=.1,pending=pending)

    def test_environment_map_and_trajectory_use_distinct_age_limits(self):
        from navigation.planning.inputs import load_config
        scene=bundle()
        planning=dict(load_config(),max_geometry_age_s=.6)
        guard=LocalSafety(self.geometry,self.motion,.05,execution=True,planning=planning)
        for now,trajectory_stamp,expected in (
                (10.55,10.55,None),
                (10.55,10.,'proposal_binding_or_age_invalid'),
                (10.61,10.61,'observation_invalid_or_stale')):
            with self.subTest(now=now,trajectory_stamp=trajectory_stamp):
                proposal=dict(status='candidate',control_mode='dwa',velocity=[.1,0.],
                    request_binding=fingerprint(self.req),scene_binding=scene.record['input_fingerprint'],
                    trajectory_as_of=trajectory_stamp,trajectory_binding='synthetic')
                feedback=dict(self.feedback,stamp_s=now)
                result=guard.gate(proposal,self.req,scene,feedback,now=now,clock_domain='synthetic',dt=.1)
                self.assertEqual((result['state'],result['reason']),
                                 ('allowed' if expected is None else 'stop_request',expected),result)

    def test_ramp_rechecks_latest_footprint_and_wire_command(self):
        from perception.environment.layers import load_config

        asset=surveyed_asset()
        asset.ramp_polygons=(np.array([[1.,1.],[1.9,1.],[1.9,3.],[1.,3.]]),)
        grid=mapped_scan(asset,position=(2.,2.,0.))
        scene=assemble_scene(grid,clock_domain='synthetic',settings=load_config()['scene'])
        # The vehicle centre has cleared the zone but the rear still overlaps.
        limit=load_safety_config(navigation_execution=True)['ramp_speed_mps']
        bad=self.gate(scene,desired=limit+.001,asset=asset)
        self.assertEqual((bad['state'],bad['reason'],bad['velocity']),
                         ('stop_request','ramp_command_speed_exceeded',[0.,0.]))
        for speed in (limit,.2,0.):
            allowed=self.gate(scene,desired=speed,asset=asset)
            self.assertEqual(allowed['state'],'allowed',allowed)
            self.assertEqual(allowed['velocity'][0],speed)
        # At a positive clearance a stale flat-ground command can exceed the
        # approach limit before the footprint reaches the constant-speed zone.
        self.feedback['pose'][0]=2.4
        approaching=self.gate(scene,desired=.8,asset=asset)
        self.assertGreater(approaching['ramp_speed']['command_limit_mps'],limit)
        self.assertLess(approaching['ramp_speed']['command_limit_mps'],.8)
        self.assertEqual(approaching['reason'],'ramp_command_speed_exceeded')

    def test_free_prediction_is_allowed_and_obstacle_is_rejected(self):
        self.feedback['pose'][0]=2.03
        result=self.gate(bundle())
        self.assertEqual(result['state'],'allowed',result)
        self.assertGreater(result['motion_sweep']['points'][-1][0],load_safety_config(navigation_execution=True)['prediction_s'])
        cells=np.zeros((60,60),np.int8);cells[20,23]=100
        blocked=self.gate(bundle(cells))
        self.assertEqual(blocked['reason'],'motion_sweep_occupied')
        self.assertEqual(blocked['velocity'],[0.,0.])

    def test_independent_braking_sweep_checks_all_map_keepouts(self):
        mapped = asset()
        far = [[2.5, 4.], [2.5, 5.]]
        across_path = [[2.5, 1.], [2.5, 3.]]
        self.feedback['velocity'] = [.4, 0.]
        scene = bundle()
        self.req = request('mapped', map_keepout_segments=[far])
        self.assertEqual(self.gate(scene, desired=.4, asset=mapped)['state'], 'allowed')
        self.req['map_keepout_segments'].append(across_path)
        result = self.gate(scene, desired=.4, asset=mapped)
        self.assertEqual(result['reason'], 'motion_sweep_map_keepout_segment', result)
        self.assertEqual(result['velocity'], [0., 0.])
        self.assertEqual(self.gate(scene, desired=.4)['reason'], 'map_keepout_segment_map_mismatch')
        self.req = request('local')
        mapped.passage_keepout_segments = (far, across_path)
        result = self.gate(scene, desired=.4, asset=mapped)
        self.assertEqual(result['reason'], 'motion_sweep_map_keepout_segment', result)
        self.assertEqual(self.gate(bundle(associated=False), desired=.4, asset=mapped)['reason'],
                         'association_unavailable')

    def test_execution_requires_feedback_bounds(self):
        for key in ('execution_max_longitudinal_speed_mps','execution_max_angular_rps'):
            motion=dict(self.motion);motion.pop(key)
            with self.subTest(key=key),self.assertRaises(ValueError):
                LocalSafety(self.geometry,motion,.05,execution=True)

    def test_execution_rejects_feedback_over_speed_bound(self):
        for velocity in ([1.01,0.], [0.,.81], [0.,-.81]):
            with self.subTest(velocity=velocity):
                self.feedback['velocity']=velocity
                result=self.gate(bundle())
                self.assertEqual(result['reason'],'feedback_exceeds_execution_speed_bound')
                self.assertEqual(result['velocity'],[0.,0.])

    def test_execution_checks_navigation_braking_at_every_speed(self):
        self.geometry,self.motion,_=load_vehicle_profile(
            'configs/wheelchair_vehicle.yaml',self.motion,require_execution=True)
        cells=np.zeros((80,80),np.int8)
        settings=load_safety_config(navigation_execution=True)
        for linear, angular in ((0.,0.),(.1,0.),(.79,0.),(.80,0.),
                                (-.30,0.),(0.,-.8),(.2,.6),(-.3,-.4)):
            with self.subTest(linear=linear,angular=angular):
                self.feedback['velocity']=[linear,angular]
                result=self.gate(bundle(cells),desired=linear,angular=angular)
                self.assertEqual(result['state'],'allowed',result)
                end=result['motion_sweep']['points'][-1]
                horizon=settings['prediction_s']+(settings['braking_response_s'] if linear or angular else 0.)
                duration=max(abs(linear)/(1. if linear>=0 else .5), abs(angular)/1.)
                self.assertAlmostEqual(end[0],horizon+duration)
                self.assertAlmostEqual(end[3], angular*(horizon+duration/2))
                if angular==0.:
                    self.assertAlmostEqual(end[1],2.+linear*(horizon+duration/2))
                else:
                    radius=linear/angular
                    x,y=self.geometry.motion_center_xy_m
                    c,s=np.cos(end[3]),np.sin(end[3])
                    # The reported trace follows base_link while the drive
                    # center follows the commanded circular arc.
                    np.testing.assert_allclose(end[1:3],[2.+(radius+y)*s+x*(1.-c),
                                                        2.+(radius+y)*(1.-c)-x*s])
        speed=self.motion['max_forward_mps']
        self.feedback['velocity']=[speed,0.]
        cells[20,33]=100  # Beyond the command phase, within the braking sweep.
        result=self.gate(bundle(cells),desired=speed)
        self.assertEqual(result['reason'],'motion_sweep_occupied',result)
        cells[20,33],cells[20,35]=0,100   # Beyond the nominal sweep, within the response sweep.
        result=self.gate(bundle(cells),desired=speed,pending=[speed,0.])
        self.assertEqual(result['reason'],'motion_sweep_occupied',result)
        self.assertEqual(result['motion_sweep']['prediction_model'],'braking_response')
        self.assertGreater(result['motion_sweep']['points'][-1][0],
                           settings['prediction_s']+speed/self.motion['max_forward_deceleration_mps2'])

    def test_vehicle_localization_feedback_bounds(self):
        self.geometry,self.motion,_=load_vehicle_profile(
            'configs/wheelchair_vehicle.yaml',self.motion,require_execution=True)
        for linear,angular,allowed in ((1.,0.,True),(1.001,0.,False),(-.40,0.,True),(-.401,0.,False),
                                      (0.,1.,True),(0.,1.001,False),(0.,-1.,True),(0.,-1.001,False)):
            with self.subTest(linear=linear, angular=angular):
                self.feedback['velocity']=[linear,angular]
                result=self.gate(bundle(),desired=0.)
                self.assertEqual(result['state'],'allowed' if allowed else 'stop_request',result)
                if not allowed:
                    self.assertEqual(result['reason'],'feedback_exceeds_execution_speed_bound')

    def test_people_conflict_during_braking_rejects_the_command(self):
        # The synthetic pedestrian crosses the braking trajectory from 1 m/s.
        self.motion.update(max_forward_mps=1.,execution_max_longitudinal_speed_mps=1.)
        scene=tracked_scene([track(2.8,3.8,(0.,-1.4,0.))])
        self.feedback['velocity']=[1.,0.]
        result=self.gate(scene,desired=1.)
        self.assertEqual(result['reason'],'predicted_people_collision',result)
        self.assertEqual(result['velocity'],[0.,0.])
        check=result['people_check']
        self.assertGreater(check['first_conflict_interval_s'][0],.3)
        self.assertAlmostEqual(check['hard_horizon_s'],1.3)

    def test_prediction_does_not_claim_a_complete_stop(self):
        settings=load_safety_config()
        path=predicted_trajectory(self.feedback,[.2,0.],self.motion,settings)
        self.assertAlmostEqual(path[-1,0],settings['prediction_s'])
        self.assertGreater(path[-1,1],path[0,1])

    def test_directional_prediction_retains_slower_near_term_braking(self):
        self.feedback['velocity']=[.8,0.]
        cells=np.zeros((60,60),np.int8);cells[20,26]=100
        result=self.gate(bundle(cells),desired=0.)
        self.assertEqual(result['reason'],'motion_sweep_occupied',result)
        self.assertAlmostEqual(result['motion_sweep']['points'][-1][1],2.+.8*.3-.36*.3**2/2.+(.8-.36*.3)**2/2.)

    def test_directional_prediction_checks_the_faster_turn_sweep(self):
        self.geometry=VehicleGeometry([[-.1,-.01],[1.,-.01],[1.,.01],[-.1,.01]],np.eye(4),
            source='synthetic',assumed=False)
        self.feedback.update(pose=[2.,1.955,0.],velocity=[0.,.3])
        cells=np.zeros((60,60),np.int8);cells[22,29]=100
        scene=bundle(cells)
        result=self.gate(scene,desired=0.,angular=.8)
        self.assertEqual(result['reason'],'motion_sweep_occupied',result)
        self.assertAlmostEqual(result['motion_sweep']['points'][-1][3],.3*.3+.4*.3**2/2.+(.3+.4*.3)**2/2.)
        self.motion['max_angular_acceleration_rps2']=.30
        result=self.gate(scene,desired=0.,angular=.25)
        self.assertEqual(result['state'],'allowed',result)

    def test_zero_response_starts_at_command_time_and_retains_pending_target(self):
        settings=load_safety_config(navigation_execution=True)
        age=.08
        response=settings['braking_response_s']
        feedback=dict(self.feedback,velocity=[.342,0.])
        path=predicted_trajectory(feedback,[0.,0.],self.motion,settings,pending=[.342,0.],
            observation_age_s=age,braking_motion=self.motion,response_s=response)
        self.assertAlmostEqual(path[-1,0],age+response+.342)
        self.assertAlmostEqual(path[-1,1],2.+.342*(age+response+.342/2))
        earlier_zero=predicted_trajectory(feedback,[0.,0.],self.motion,settings,pending=[0.,0.],
            observation_age_s=age,braking_motion=self.motion,response_s=response)
        np.testing.assert_array_equal(earlier_zero,path)
        active_setting=predicted_trajectory(feedback,[.4,0.],self.motion,settings,pending=[.4,0.],
            observation_age_s=age,braking_motion=self.motion,response_s=response)
        self.assertAlmostEqual(active_setting[-1,0],age+settings['prediction_s']+response+.4)

    def commissioning_motion(self):
        baseline = dict(max_forward_mps=.8, max_reverse_mps=.2, max_angular_rps=.4,
                        execution_max_longitudinal_speed_mps=.8, execution_max_angular_rps=.4,
                        feedback_max_linear_mps=.8, feedback_max_angular_rps=.4)
        return dict(self.motion, max_forward_mps=1.2, max_reverse_mps=.4, max_angular_rps=1.,
                    execution_max_longitudinal_speed_mps=1.2, execution_max_angular_rps=1.,
                    controller=dict(velocity_limit_field=1500, feedback_max_linear_mps=1.2,
                                    feedback_max_angular_rps=1.), commissioning_baseline=baseline)

    def commissioning_gate(self, scene, target, speed, *, settings=None):
        plan = CommissioningPlan(Path('request.json'), 'a'*32, *target, 1., 1., 1., None)
        guard = LocalSafety(self.geometry, self.commissioning_motion(), .05, settings=settings,
                            execution=True, commissioning=plan)
        req = request('local', task_id=plan.goal_id, request_id=plan.goal_id, goal_revision=1,
                      local_identity=['test', 0, 'odom'])
        proposal = dict(status='candidate', control_mode=CONTROL_MODE, velocity=list(target),
                        request_binding=fingerprint(req), scene_binding=scene.record['input_fingerprint'],
                        trajectory_as_of=10., trajectory_binding='synthetic')
        feedback = dict(self.feedback, velocity=list(speed))
        with patch('navigation.control.commissioning.map_status', return_value=None):
            return guard.gate(proposal, req, scene, feedback, now=10., clock_domain='synthetic', dt=.2)

    def test_extended_segment_sweeps_through_braking_to_rest(self):
        target = [1.2, 0.]
        free = np.zeros((80, 80), np.int8)
        result = self.commissioning_gate(bundle(free), target, [1.2 + 8e-16, 0.])
        self.assertEqual(result['state'], 'allowed', result)
        end = result['motion_sweep']['points'][-1]
        horizon = load_safety_config()['prediction_s']
        self.assertAlmostEqual(end[0], horizon + 1.2/.36)
        self.assertAlmostEqual(end[1], 2. + horizon*1.2 + 1.2**2/(2*.36))
        for value, reason in [(100, 'motion_sweep_occupied'), (-1, 'motion_sweep_unknown')]:
            with self.subTest(cell=value):
                cells = free.copy()
                cells[20, 40] = value  # In the braking portion of the sweep.
                result = self.commissioning_gate(bundle(cells), target, target)
                self.assertEqual(result['reason'], reason, result)
        settings = dict(load_safety_config(), max_sweep_samples=30)
        result = self.commissioning_gate(bundle(free), target, target, settings=settings)
        self.assertEqual(result['reason'], 'trajectory_sampling_budget_exceeded', result)
        result = self.commissioning_gate(bundle(free[:, :40]), target, target)
        self.assertEqual(result['reason'], 'motion_sweep_outside', result)

    def test_braking_rate_is_independent_of_ramp_rate(self):
        feedback = dict(self.feedback, velocity=[.8, 0.])
        settings = load_safety_config()
        horizon = settings['prediction_s']
        points = predicted_trajectory(feedback, [1.2, 0.], self.motion, settings,
            pending=[.8, 0.], observation_age_s=.1, acceleration_limits=(1., 1.), braking_limits=(.2, .3))
        self.assertAlmostEqual(points[-1, 0], .1 + horizon + 1.2/.2)
        self.assertAlmostEqual(points[-1, 1], 2. + .8*.1 + 1.2*horizon - .5*.4**2 + 1.2**2/(2*.2))
        feedback = dict(self.feedback, velocity=[0., -1.])
        points = predicted_trajectory(feedback, [0., -1.], self.motion, settings,
                                      acceleration_limits=(1., 1.), braking_limits=(.2, .3))
        self.assertAlmostEqual(points[-1, 0], horizon + 1./.3)
        self.assertAlmostEqual(points[-1, 3], -horizon - 1./(2*.3))
        np.testing.assert_allclose(points[:, 1:3], np.full((len(points), 2), 2.))

    def test_extended_reverse_sweep_uses_slower_vehicle_braking_rate(self):
        target = [-.4,0.]
        cells = np.zeros((60,60),np.int8);cells[20,10]=100
        scene = bundle(cells)
        self.assertEqual(self.commissioning_gate(scene,target,target)['state'],'allowed')
        self.motion['max_reverse_deceleration_mps2'] = .08
        result = self.commissioning_gate(scene,target,target)
        self.assertEqual(result['reason'],'motion_sweep_occupied',result)
        end = result['motion_sweep']['points'][-1]
        horizon = load_safety_config()['prediction_s']
        self.assertAlmostEqual(end[0],horizon+.4/.08)
        self.assertAlmostEqual(end[1],2.-.4*horizon-.4**2/(2*.08))

    def test_commissioning_feedback_bounds_are_per_segment(self):
        cases = [([.2, 0.], [.81, 0.]), ([0., .8], [.81, 0.]), ([1.2, 0.], [0., .41]),
                 ([-.4, 0.], [.81, 0.]), ([-.4, 0.], [-.401, 0.])]
        for target, speed in cases:
            with self.subTest(target=target):
                result = self.commissioning_gate(bundle(), target, speed)
                self.assertEqual(result['reason'], 'feedback_exceeds_execution_speed_bound')
                plan = CommissioningPlan(Path('request.json'), 'a'*32, *target, 1., 1., 1., None)
                drive = DriveState(self.commissioning_motion(), plan)
                row = dict(velocity_mps_rps=speed, candidate_checksum_matches=True,
                           joystick_mps_rps=[0, 0], joystick_axes_raw=[0, 0], mode_raw=1)
                drive.state = 'armed'
                drive.observe(row, now=10.)
                self.assertEqual(drive.reason, 'observed_velocity_over_limit')
        result = self.commissioning_gate(bundle(), [-.4, 0.], [-.41, 0.])
        self.assertEqual(result['reason'], 'feedback_exceeds_execution_speed_bound')
        result = self.commissioning_gate(bundle(), [.2, 0.], [0., 0.])
        self.assertEqual(result['state'], 'allowed', result)
        self.assertAlmostEqual(result['motion_sweep']['points'][-1][0], load_safety_config()['prediction_s'])


CLOCK = 'synthetic'
MAP_OFFSET = np.array([.5, .3])
RAMP = np.array([[2.6, 1.6], [3.5, 1.6], [3.5, 2.4], [2.6, 2.4]])
LIMIT = load_safety_config()['ramp_speed_mps']
DT = .1


class RampSpeedTests(unittest.TestCase):
    def setUp(self):
        self.inputs = dwa_inputs()
        self.motion = dict(self.inputs.motion, max_forward_mps=.8, max_reverse_mps=.8)
        self.settings = dict(load_config(), max_compute_s=1., certification_budget_s=.8,
                             reference_max_age_s=10.)
        self.asset = asset()
        self.asset.ramp_polygons = (RAMP + MAP_OFFSET,)
        self.asset.surveyed_slopes = (dict(polygon_xy=(RAMP + MAP_OFFSET).tolist(), gradient=[.06, 0.]),)
        self.flat = asset()

    def scene(self, pose, stamp, *, associated=True, association_age=.1):
        snapshot = grid()
        snapshot.metadata['stamp_s'] = stamp
        snapshot.metadata['world_from_lidar'][0][3] = pose[0]
        snapshot.metadata['world_from_lidar'][1][3] = pose[1]
        transform = np.eye(4)
        transform[:2, 3] = MAP_OFFSET
        snapshot.metadata['association'] = dict(
            valid=associated, map_id='map-a', map_frame='map', local_frame='odom',
            local_session_id='test', local_generation=0, stamp_s=stamp,
            measurement_stamp_s=stamp-association_age, map_from_local=transform.tolist(),
            association_session='association', association_generation=0)
        return assemble_scene(snapshot, clock_domain=CLOCK, settings=environment_config()['scene'])

    def controller(self, source, motion=None):
        return DwaController(self.inputs.cfg, self.motion if motion is None else motion,
                             self.inputs.geometry, asset=source, settings=self.settings)

    def request_and_reference(self, scene, pose, gear, source, *, mapped=False):
        start = np.array(pose)
        goal = np.array([5.2 if gear > 0 else .8, pose[1], 0.])
        request = dict(self.inputs.req, goal_behavior='pass_through')
        if mapped:
            start[:2] += MAP_OFFSET
            goal[:2] += MAP_OFFSET
            request.update(mode='mapped', frame_id='map')
        request['goal'] = goal.tolist()
        result = dict(status='path_found', request=request, path=[start.tolist(), goal.tolist()],
                      frame_id=request['frame_id'],
                      input_binding=dict(as_of=scene.record['as_of'], clock_domain=CLOCK))
        result['result_binding'] = fingerprint(result)
        return request, reference_envelope(result, request, scene, source)

    def issue(self, controller, scene, pose, signed_speed, request, reference, *, pending=None):
        stamp = scene.record['as_of']
        signed_speed = float(signed_speed)
        feedback = dict(self.inputs.feedback, pose=list(pose), velocity=[signed_speed, 0.],
                        stamp_s=stamp, forward_motion_evidence=signed_speed > 0.,
                        reverse_motion_evidence=signed_speed < 0.)
        return controller.command(request, scene, feedback, reference, now=stamp,
                                  clock_domain=CLOCK, dt=DT, pending=pending)

    def command(self, x, gear, speed, *, source, y=2., associated=True,
                association_age=.1, mapped=False, motion=None):
        pose = [x, y, 0.]
        scene = self.scene(pose, 10., associated=associated, association_age=association_age)
        controller = self.controller(source, motion)
        request, reference = self.request_and_reference(scene, pose, gear, source, mapped=mapped)
        packet = self.issue(controller, scene, pose, gear * speed, request, reference)
        return controller, packet

    def speed(self, packet, gear):
        self.assertEqual(packet['status'], 'candidate', packet)
        return gear * packet['velocity'][0]

    def test_approach_limit_starts_before_footprint_entry_from_either_end(self):
        for gear, far, near in ((1, 1.2, 2.30), (-1, 4.9, 3.80)):
            with self.subTest(gear=gear):
                _, far_flat = self.command(far, gear, .65, source=self.flat)
                _, far_ramp = self.command(far, gear, .65, source=self.asset)
                self.assertFalse(far_ramp['ramp_speed']['active'])
                self.assertEqual(far_ramp['velocity'], far_flat['velocity'])
                _, near_flat = self.command(near, gear, .65, source=self.flat)
                _, near_ramp = self.command(near, gear, .65, source=self.asset)
                self.assertTrue(near_ramp['ramp_speed']['active'])
                self.assertGreater(self.speed(near_flat, gear), LIMIT)
                self.assertLess(self.speed(near_ramp, gear), self.speed(near_flat, gear))

    def test_forward_restart_on_ramp_uses_minimum_command(self):
        _, packet = self.command(3., 1, 0., source=self.asset)
        self.assertGreaterEqual(self.speed(packet, 1), .30)
        self.assertEqual(packet['ramp_speed']['start_minimum_mps'], .30)
        _, flat = self.command(3., 1, 0., source=self.flat)
        self.assertLess(self.speed(flat, 1), .30)
        self.asset.surveyed_slopes[0]['gradient'] = [-.06, 0.]
        _, downhill = self.command(3., 1, 0., source=self.asset)
        self.assertLess(self.speed(downhill, 1), .30)
        self.assertNotIn('start_minimum_mps', downhill['ramp_speed'])

    def test_ramp_restart_respects_lower_vehicle_limit(self):
        _, packet = self.command(3., 1, 0., source=self.asset,
                                 motion=dict(self.motion, max_forward_mps=.2))
        self.assertLessEqual(self.speed(packet, 1), .2)
        self.assertNotIn('start_minimum_mps', packet['ramp_speed'])

    def test_ramp_side_detection_uses_scan_support_even_when_box_overlaps_ramp(self):
        self.asset.ramp_polygons = (np.array([[1., 2.], [5., 2.], [5., 3.], [1., 3.]]),)
        snapshot = self.asset.snapshot
        snapshot.metadata.update(origin_xy=[0., 0.], resolution=.1)
        snapshot.layers['ground_z'] = np.zeros((64, 64), dtype=np.float32)
        filter_ = RampRailFilter(self.asset, .5)
        # Sampling one edge more densely must not move the rail strips.
        polygon = self.asset.ramp_polygons[0]
        self.asset.ramp_polygons = (np.vstack([polygon, [1., 2.98]]),)
        sampled = RampRailFilter(self.asset, .5)
        for original, dense in zip(filter_.flanks, sampled.flanks, strict=True):
            for a, b in zip(original, dense):
                np.testing.assert_allclose(a, b, atol=1e-6)
        self.asset.ramp_polygons = (polygon,)
        association = dict(valid=True, map_id=snapshot.metadata['map_id'],
                           map_frame=snapshot.metadata['frame_id'], local_session_id='test',
                           local_generation=0, local_frame='odom', stamp_s=10., measurement_stamp_s=9.9,
                           map_from_local=np.eye(4).tolist())
        row = dict(session_id='test', generation=0, frame_id='odom')
        boxes = np.array([
            [2., 1.95, .8, .5, .6, 1.6, 0., .8],  # rail and one stray return on the ramp
            [3., 1.95, .8, .5, .6, 1.6, 0., .8],  # rail alongside separate upright returns
            [4., 1.95, .8, .5, .6, 1.6, 0., .8],  # insufficient scan support
            [5.15, 1.95, .8, .5, .6, 1.6, 0., .8],  # rail extends beyond ramp endpoint
        ])
        def rail(x, count):
            return np.column_stack((x+np.linspace(-.07, .07, count), np.full(count, 1.86),
                                    np.linspace(.66, .70, count)))

        points = np.vstack([rail(2., 30), [2., 2.13, .8],
                            rail(3., 30), [3., 2.15, .82], [3., 2.15, 1.26],
                            rail(4., 5), rail(5.15, 30)])
        np.testing.assert_array_equal(filter_.mask(boxes, np.eye(4), association, row, 10., points),
                                      [False, True, True, False])
        stale = dict(association, measurement_stamp_s=9.)
        self.assertTrue(filter_.mask(boxes, np.eye(4), stale, row, 10., points).all())

        # The near box covers both rail echoes and the chair. Returns from
        # outside the body or above the rail must still protect a pedestrian.
        pose = np.eye(4)
        pose[:3,3] = [2.,2.6,.8]
        front = RampRailFilter(self.asset,.5,body_box=(-.28,-.33,.82,.33),
                               base_from_lidar=[[1,0,0,.67],[0,1,0,.33],[0,0,1,-.2],[0,0,0,1]])
        box = np.array([[-.1,-.62,0.,.6,.9,1.6,0.,.8]])
        points = np.array([[0.,-.48,.27],[0.,-.75,-.28],[-.2,-.40,-.15]]*12)
        self.assertFalse(front.mask(box,pose,association,row,10.,points)[0])
        for extra in ([0.,-.72,.55],[.18,-.4,-.15]):
            self.assertTrue(front.mask(box,pose,association,row,10.,np.vstack([points,extra,extra]))[0])

        # A covered scooter beyond the end of a rail can have low returns too.
        from types import SimpleNamespace
        self.asset.flat_prior = SimpleNamespace(origin=np.zeros(2))
        self.asset.parking_mask = np.zeros((64,64), bool)
        self.asset.parking_mask[16,54] = True
        corner = RampRailFilter(self.asset, .5)
        parked_box = np.array([[5.45,1.65,.8,.6,1.,1.6,0.,.7]])
        echoes = np.vstack([rail(5.45, 25), [5.4,1.5,.25], [5.4,1.6,.35]])
        def retained(sample):
            return corner.mask(parked_box, np.eye(4), association, row, 10., sample)[0]
        self.assertFalse(retained(echoes))
        self.assertTrue(retained(np.vstack([echoes, [5.5,2.05,.8]])))
        self.assertTrue(retained(np.vstack([echoes, [5.5,1.65,1.4]])))
        self.asset.parking_mask.fill(False)
        self.assertTrue(retained(echoes))

    def test_contact_limits_both_gears_until_the_entire_footprint_leaves(self):
        for gear, entry, rear_overlap, clear in ((1, 2.45, 3.65, 4.25), (-1, 3.65, 2.45, 1.85)):
            for x in (entry, 3., rear_overlap):
                with self.subTest(gear=gear, x=x):
                    _, packet = self.command(x, gear, LIMIT, source=self.asset)
                    self.assertGreater(self.speed(packet, gear), 0.)
                    self.assertLessEqual(self.speed(packet, gear), LIMIT + 1e-10)
            with self.subTest(gear=gear, x=clear):
                _, packet = self.command(clear, gear, LIMIT, source=self.asset)
                self.assertGreater(self.speed(packet, gear), LIMIT)

    def test_mapped_request_respects_ramp_limit_and_lower_motion_profile(self):
        for gear in (-1, 1):
            with self.subTest(gear=gear):
                _, capped = self.command(3., gear, LIMIT, source=self.asset, mapped=True)
                self.assertGreater(self.speed(capped, gear), 0.)
                self.assertLessEqual(self.speed(capped, gear), LIMIT + 1e-10)

                motion = dict(self.motion, max_forward_mps=.27, max_reverse_mps=.27)
                _, packet = self.command(3., gear, .27, source=self.asset, mapped=True, motion=motion)
                self.assertGreater(self.speed(packet, gear), 0.)
                self.assertLessEqual(self.speed(packet, gear), .27 + 1e-10)

    def test_measured_overspeed_remains_the_initial_prediction_state(self):
        for gear in (-1, 1):
            with self.subTest(gear=gear):
                measured = gear * .62
                controller, packet = self.command(3., gear, abs(measured), source=self.asset)
                self.assertLessEqual(abs(self.speed(packet, gear)), LIMIT + 1e-10)
                actual = np.asarray(controller.result['trajectory']['points'])
                expected, _ = ramp_path(actual[0, 1:], [measured, 0.], packet['velocity'],
                                        self.motion, actual[1, 0], actual[1, 0], timed=True)
                np.testing.assert_allclose(actual[1], expected[-1], atol=1e-10)
                self.assertGreater(gear * (actual[1, 1] - actual[0, 1]), LIMIT * actual[1, 0])

    def test_local_request_without_current_map_association_cannot_move_with_ramps(self):
        for available, age in ((False, .1), (True, 10.)):
            with self.subTest(available=available, age=age):
                options = dict(associated=available, association_age=age)
                _, unconstrained = self.command(3., 1, .65, source=self.flat, **options)
                self.assertGreater(self.speed(unconstrained, 1), LIMIT)
                _, packet = self.command(3., 1, .65, source=self.asset, **options)
                self.assertNotEqual(packet['status'], 'candidate', packet)
                self.assertEqual(packet['velocity'], [0., 0.])

    def test_path_alongside_the_ramp_retains_normal_speed(self):
        _, flat_packet = self.command(3., 1, .65, source=self.flat, y=3.6)
        _, ramp_packet = self.command(3., 1, .65, source=self.asset, y=3.6)
        self.assertGreater(self.speed(ramp_packet, 1), LIMIT)
        self.assertEqual(ramp_packet['velocity'], flat_packet['velocity'])

    def test_feedback_loop_can_cross_the_ramp_with_one_cycle_command_delay(self):
        for gear, start, exit_position in ((1, 1.3, 4.05), (-1, 4.85, 2.05)):
            with self.subTest(gear=gear):
                controller = self.controller(self.asset)
                pose = np.array([start, 2., 0.])
                velocity = pending = np.array([gear * .72, 0.])
                scene = self.scene(pose, 10.)
                request, reference = self.request_and_reference(scene, pose, gear, self.asset)
                crossed = False
                for cycle in range(90):
                    scene = self.scene(pose, 10. + cycle * DT)
                    packet = self.issue(controller, scene, pose, velocity[0], request, reference, pending=pending)
                    self.assertEqual(packet['status'], 'candidate', packet)
                    # Integrate the prior cycle's command, sampling contact during this interval.
                    step = DT / 4.
                    for _ in range(4):
                        after = velocity_step(velocity, pending, self.motion, step)
                        pose = advance(pose, (velocity + after) / 2., step)
                        velocity = after
                        footprint = self.inputs.geometry.polygon(pose)
                        if footprint[:, 0].max() >= RAMP[:, 0].min() and footprint[:, 0].min() <= RAMP[:, 0].max():
                            crossed = True
                            self.assertLessEqual(abs(velocity[0]), LIMIT + 1e-10, (cycle, pose, velocity))
                    pending = np.asarray(packet['velocity'])
                    if gear * (pose[0] - exit_position) >= 0. and abs(velocity[0]) > LIMIT:
                        break
                self.assertTrue(crossed)
                self.assertGreaterEqual(gear * (pose[0] - exit_position), 0.)
                self.assertGreater(abs(velocity[0]), LIMIT)
