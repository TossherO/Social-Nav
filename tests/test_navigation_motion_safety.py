"""Finite-horizon execution checks and their limitations, with synthetic inputs."""
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from navigation.control.chassis import DriveState
from navigation.control.commissioning import CommissioningPlan, CONTROL_MODE
from navigation.control.vehicle import load_vehicle_profile
from navigation.planning.motion import load_motion_config
from navigation.planning.footprint import VehicleGeometry
from navigation.safety.guard import LocalSafety, predicted_trajectory
from navigation.safety.config import load_safety_config
from perception.environment.context import fingerprint
from tests.navigation_fixtures import asset, bundle, request


class MotionSafetyTests(unittest.TestCase):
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
        from perception.environment.scene import assemble_scene
        from perception.environment.layers import load_config
        from tests.navigation_fixtures import mapped_scan, surveyed_asset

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
                    np.testing.assert_allclose(end[1:3],[2.+radius*np.sin(end[3]),2.+radius*(1.-np.cos(end[3]))])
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
        from tests.test_navigation_prediction import track, tracked_scene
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


if __name__=='__main__':unittest.main()
