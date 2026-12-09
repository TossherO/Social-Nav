"""Direct-control causality, bounded actions, real braking and reference lifecycle."""
import copy
import unittest
from unittest.mock import patch
import numpy as np
from perception.environment.context import fingerprint
from navigation.control.dwa import DwaController, _visibility_brake_is_better, load_config as dwa_config
from navigation.control.runtime import DwaNavigationControl
from navigation.kinematics import motion_rates
from navigation.planning.planner import Planner
from navigation.planning.motion import load_motion_config
from navigation.planning.continuity import reference_envelope
from navigation.planning.reference import ReferenceRuntime
from tests.navigation_fixtures import FakeWorker, asset, bundle, dwa_fixture, dwa_inputs, request, scene_at


class TightArcTests(unittest.TestCase):
    velocities=([.025,.4],[.24,.4])

    def setUp(self):
        fixture=dwa_inputs()
        self.cfg,self.motion,self.geometry=fixture.cfg,fixture.motion,fixture.geometry
        self.scene=bundle();self.feedback=fixture.feedback
        self.motion.pop('min_turning_radius_m',None)
        angles=np.linspace(0.,1.4,15)
        path=np.c_[2.+.18*np.sin(angles),2.+.18*(1.-np.cos(angles)),angles]
        self.req=dict(fixture.req,goal=path[-1].tolist(),goal_behavior='pass_through')
        result=dict(status='path_found',request=self.req,path=path.tolist(),frame_id=self.req['frame_id'],
            input_binding=dict(as_of=self.scene.record['as_of'],clock_domain=self.scene.record['clock_domain']))
        result['result_binding']=fingerprint(result)
        self.reference=reference_envelope(result,self.req,self.scene,None)

    def command(self,controller,velocity):
        result=controller.command(self.req,self.scene,dict(self.feedback,velocity=velocity),self.reference,
            now=10.,clock_domain='synthetic')
        self.assertEqual(result['status'],'candidate',result)
        return result

    def test_tight_arc_candidates_and_speed_recovery(self):
        from navigation.planning.motion import twists
        for velocity,recovering in zip(self.velocities,(False,True)):
            with self.subTest(velocity=velocity):
                controller=DwaController(self.cfg,self.motion,self.geometry);controller.diagnostics=True
                result=self.command(controller,velocity)
                sampling=result['sampling']
                self.assertEqual(sampling['empty_window'],recovering)
                self.assertLess(sampling['speed_limits']['pursuit'],self.motion['max_angular_rps']*1.05)
                choices=np.asarray(sampling['choices'])
                moving=choices[(choices[:,0]>0.)&(choices[:,1]>0.)]
                self.assertGreater(len(moving),0)
                self.assertTrue(np.all(moving[:,0]<1.05*moving[:,1]))
                self.assertLessEqual(abs(choices[:,1]).max(),self.motion['max_angular_rps']+1e-9)
                if recovering:
                    np.testing.assert_allclose(moving,[[sampling['speed'],velocity[1]]],atol=1e-12)
                else:
                    forward_accel,forward_brake,_,_,angular_accel,angular_brake=motion_rates(self.motion)
                    np.testing.assert_allclose(sampling['low'],[max(0.,velocity[0]-forward_brake*.1),
                        max(0.,velocity[1]-angular_brake*.1)])
                    np.testing.assert_allclose(sampling['high'],[velocity[0]+forward_accel*.1,
                        velocity[1]+angular_accel*.1])
                points=np.asarray(controller.result['trajectory']['points'])
                times=np.diff(points[:,0]);rates=twists(points[:,1:],times)[:,2]
                change=np.diff(np.r_[velocity[1],rates])
                angular_accel,angular_brake=motion_rates(self.motion)[-2:]
                self.assertTrue(np.all(change<=angular_accel*times+1e-9))
                self.assertTrue(np.all(change>=-angular_brake*times-1e-9))

    def test_arc_only_speed_recovery_obeys_its_explicit_radius(self):
        motion=dict(self.motion,allow_in_place_rotation=False,min_turning_radius_m=1.05)
        controller=DwaController(self.cfg,motion,self.geometry);controller.diagnostics=True
        result=self.command(controller,[.24,.2])
        sampling=result['sampling']
        self.assertTrue(sampling['empty_window'])
        np.testing.assert_allclose(sampling['choices'],[[0.,0.],
            [sampling['speed'],sampling['speed']/motion['min_turning_radius_m']]],atol=1e-12)

    def test_gpu_tight_arc_matches_cpu_decision_and_trajectory(self):
        import torch
        if not torch.cuda.is_available():self.skipTest('CUDA unavailable')
        from perception.environment.device import DeviceGridSnapshot
        from navigation.control.device import DeviceDwaBatch
        batch=DeviceDwaBatch();batch.bind(DeviceGridSnapshot.seal(self.scene.geometry.metadata,
            {k:torch.tensor(v,device='cuda') for k,v in self.scene.geometry.layers.items()}))
        for velocity in self.velocities:
            with self.subTest(velocity=velocity):
                cpu=DwaController(self.cfg,self.motion,self.geometry)
                gpu=DwaController(self.cfg,self.motion,self.geometry,device_batch=batch)
                a=self.command(cpu,velocity);b=self.command(gpu,velocity)
                np.testing.assert_allclose(a['velocity'],b['velocity'],atol=1e-10)
                np.testing.assert_allclose(cpu.result['trajectory']['points'],gpu.result['trajectory']['points'],atol=1e-9)


class DwaTests(unittest.TestCase):
    def setUp(self):
        fixture = dwa_fixture()
        self.cfg = fixture.cfg
        self.motion = fixture.motion
        self.geometry = fixture.geometry
        self.scene = fixture.scene
        self.req = fixture.req
        self.feedback = fixture.feedback
        self.reference = fixture.reference
        self.controller = fixture.controller

    def test_local_command_checks_all_map_passage_keepouts(self):
        mapped = asset()
        controller = DwaController(self.cfg, self.motion, self.geometry, asset=mapped)
        far = [[2.2, 4.], [2.2, 5.]]
        contact = [[2.2, 1.], [2.2, 3.]]
        for segments in ((far,), (far, contact)):
            mapped.passage_keepout_segments = segments
            reference = reference_envelope(self.reference['result'], self.req, self.scene, mapped)
            command = controller.command(self.req, self.scene, self.feedback, reference,
                                         now=10., clock_domain='synthetic')
            self.assertEqual(command['status'], 'candidate', command)
            if len(segments) == 1:
                self.assertGreater(command['velocity'][0], 0.)
            else:
                self.assertEqual(command['velocity'], [0., 0.])
                self.assertGreater(command['rejections']['sweep_occupied'], 0)

    def test_goal_criteria_reject_body_overlap_with_a_passage_keepout(self):
        from navigation.control.tracking import goal_feedback

        mapped = asset()
        goal = dict(self.req, goal=self.feedback['pose'])
        args = dict(now=10., clock_domain='synthetic', active=True, geometry=self.geometry,
                    asset=mapped, planning=self.cfg)
        self.assertTrue(goal_feedback(goal, self.scene, self.feedback, self.controller.goal_settings,
                                      **args)['criteria_met'])
        mapped.passage_keepout_segments = ([[2.15, 1.], [2.15, 3.]],)
        result = goal_feedback(goal, self.scene, self.feedback, self.controller.goal_settings, **args)
        self.assertEqual(result['status'], 'unavailable', result)

    def test_replanning_prices_turn_continuity_against_current_nearby_path(self):
        motion = dict(self.motion, minimum_command_speeds=dict(forward_mps=.1, reverse_mps=.1, angular_rps=.2))
        controller = DwaController(self.cfg, motion, self.geometry)
        controller.diagnostics = True
        feedback = dict(self.feedback, velocity=[.18, .06], forward_motion_evidence=True)

        def command(turn_sign, tail):
            angles = np.linspace(0., 1.2, 12)
            arc = np.c_[2.+np.sin(angles), 2.+turn_sign*(1.-np.cos(angles)), turn_sign*angles]
            path = [*arc.tolist(), [3.5, 2.+tail, 0.], self.req['goal']]
            result = dict(status='path_found', request=self.req, path=path, frame_id=self.req['frame_id'],
                          input_binding=dict(as_of=10., clock_domain='synthetic'))
            result['result_binding'] = fingerprint(result)
            ref = reference_envelope(result, self.req, self.scene, None)
            packet = controller.command(self.req, self.scene, feedback, ref, now=10., clock_domain='synthetic')
            self.assertEqual(packet['status'], 'candidate', packet)
            return packet

        first = command(1., .20)
        self.assertGreater(first['velocity'][1], 0.)
        revised = command(1., .10)
        choices = revised['sampling']['choices']
        costs = {tuple(choices[row['index']]): row['steering_continuity_cost']
                 for row in revised['sampling']['scores']}
        self.assertEqual(costs[(0., 0.)], 0.)
        self.assertTrue(any(cost > 0. for (v, w), cost in costs.items() if v > 0. and w == 0.))
        self.assertGreater(revised['velocity'][1], 0.)
        reversed_turn = command(-1., -.10)
        self.assertTrue(all(row['steering_continuity_cost'] == 0.
                            for row in reversed_turn['sampling']['scores']))
        self.assertLessEqual(reversed_turn['velocity'][1], 0.)

    def test_small_reachable_start_and_bounded_candidate_count_without_optimizers(self):
        r=self.controller.command(self.req,self.scene,self.feedback,self.reference,now=10.,clock_domain='synthetic')
        self.assertEqual(r['status'],'candidate',r);self.assertGreater(r['velocity'][0],0.)
        self.assertLessEqual(r['velocity'][0],self.motion['max_acceleration_mps2']*.1+1e-9)
        self.assertLessEqual(r['candidate_count'],24);self.assertAlmostEqual(r['velocity'][1],0.)
        self.assertEqual(r['valid_candidates'],1)
        self.assertEqual(r['ranked_candidates'],r['certification_attempts']+r['unattempted_candidates'])
        self.assertEqual(r['selection_stopped_early'],r['unattempted_candidates']>0)
        self.assertFalse(r['executable']);self.assertEqual(self.controller.result['trajectory']['initialization'],'dwa')
        self.assertEqual(self.reference['result']['search_backend'],'bounded_curvature_hybrid_astar')
        from navigation.planning.continuity import content_valid
        self.assertTrue(content_valid(self.controller.result))
        again=self.controller.command(self.req,self.scene,self.feedback,self.reference,now=10.,clock_domain='synthetic')
        self.assertLessEqual(again['velocity'][0],self.motion['max_acceleration_mps2']*.1+1e-9)

    def test_short_join_skips_unknown_endpoints_before_sweeping(self):
        start=np.array([2.,2.,0.]);velocity=np.zeros(2)
        path=np.array([[2.35,2.,0.],[2.5,2.,0.]])
        projection=(0,0.,0.,path[0])
        def check_pose(pose):
            return 'free' if np.array_equal(pose,start) else 'unknown'
        with patch('navigation.control.dwa.reconnect_paths') as connectors:
            with self.assertRaisesRegex(ValueError,'^reference_join_unknown$'):
                self.controller._reference_join(start,velocity,velocity,path,1,projection,None,check_pose)
        connectors.assert_not_called()

    def test_short_join_sweeps_distinct_candidates_at_multiple_endpoints(self):
        start=np.array([2.,2.,0.]);velocity=np.zeros(2)
        path=np.array([[2.35,2.,0.],[2.5,2.,0.],[2.6,2.,0.]])
        projection=(0,0.,0.,path[0]);checked=[]
        def connect(_,endpoint,*args,**kwargs):
            for offset in (0.,0.,.001,.002):
                middle=(start+endpoint)/2+[0.,offset,0.]
                yield np.vstack([start,middle,endpoint])
        def blocked(candidate):
            checked.append(candidate)
            return 'occupied'
        with patch('navigation.control.dwa.reconnect_paths',side_effect=connect), \
                patch('navigation.control.dwa.motion_valid',return_value=True):
            with self.assertRaisesRegex(ValueError,'^reference_join_short_connection_candidates_exhausted$'):
                self.controller._reference_join(start,velocity,velocity,path,1,projection,blocked,lambda _: 'free')
        self.assertEqual([pose[-1,0] for pose in checked],[2.35,2.35,2.5,2.5])
        self.assertEqual([round(pose[1,1],3) for pose in checked],[2.,2.001,2.,2.001])

    def test_follow_adjustment_is_used_for_control_without_changing_requested_goal(self):
        cells=np.zeros((60,60),np.int8)
        cells[20,40]=100
        scene=bundle(cells)
        req=dict(self.req,goal=[4.,2.],completion_policy='continuous')
        result=Planner(self.cfg,self.geometry).query(req,scene=scene,now=10.,clock_domain='synthetic')
        self.assertEqual(result['status'],'path_found',result['reason'])
        adjusted=result['follow_goal_adjustment']['selected_goal']
        ref=reference_envelope(result,req,scene,None)
        proposal=self.controller.command(req,scene,self.feedback,ref,now=10.,clock_domain='synthetic')
        self.assertEqual(proposal['status'],'candidate',proposal)
        self.assertEqual(self.controller.result['request'],req)
        self.assertFalse(self.controller.result['local_goal']['actual_goal'])
        np.testing.assert_allclose(self.controller.result['local_goal']['pose'],adjusted)

    def test_vehicle_minimum_command_is_predicted_and_independently_checked(self):
        from navigation.safety.guard import LocalSafety
        motion=dict(self.motion,minimum_command_speeds=dict(forward_mps=.1,reverse_mps=.1,angular_rps=.2))
        controller=DwaController(self.cfg,motion,self.geometry);controller.diagnostics=True
        feedback=dict(self.feedback,stationary_evidence=dict(position_span_m=0.,yaw_span_rad=0.,linear_bound_mps=0.,angular_bound_rps=0.))
        result=controller.command(self.req,self.scene,feedback,self.reference,now=10.,clock_domain='synthetic')
        self.assertEqual(result['status'],'candidate',result)
        self.assertIn([.1,0.],result['sampling']['choices'])
        forward_rate = motion_rates(motion)[0]
        self.assertAlmostEqual(result['velocity'][0],forward_rate*controller.settings['prediction_s'])
        self.assertGreater(result['velocity'][0],forward_rate*.1)
        points=np.asarray(controller.result['trajectory']['points'])
        self.assertAlmostEqual(points[1,1]-points[0,1],.5*forward_rate*points[1,0]**2)
        self.assertEqual(controller.result['trajectory']['candidate_velocity']['linear_x_mps'],result['velocity'][0])
        gate=LocalSafety(self.geometry,motion,.05,simulation=True)
        checked=gate.gate(result,self.req,self.scene,feedback,now=10.,clock_domain='synthetic',dt=.1)
        self.assertEqual(checked['state'],'allowed',checked)
        self.assertEqual(checked['velocity'],result['velocity'])
        pending=controller.command(self.req,self.scene,self.feedback,self.reference,now=10.,
                                   clock_domain='synthetic',pending=[.1,0.])
        self.assertGreater(pending['velocity'][0],.1)
        moving=controller.command(self.req,self.scene,self.feedback,self.reference,now=10.,clock_domain='synthetic')
        self.assertAlmostEqual(moving['velocity'][0],.1)
        for velocity in ([.03,.03],[.15,.1],[.2,-.1]):
            sample=controller.command(self.req,self.scene,dict(self.feedback,velocity=velocity),self.reference,now=10.,clock_domain='synthetic')
            self.assertEqual(sample['status'],'candidate',sample)
            for linear,angular in sample['sampling']['choices']:
                self.assertTrue(abs(linear)<1e-9 or abs(linear)>=.1-1e-9)
                self.assertTrue(abs(angular)<1e-9 or abs(angular)>=.2-1e-9)

    def test_straight_candidate_can_accelerate_with_small_nonzero_yaw_rate(self):
        from navigation.safety.guard import LocalSafety
        motion=dict(self.motion,minimum_command_speeds=dict(forward_mps=.1,reverse_mps=.1,angular_rps=.2))
        controller=DwaController(self.cfg,motion,self.geometry);controller.diagnostics=True
        feedback=dict(self.feedback,velocity=[.084,-.018])
        result=controller.command(self.req,self.scene,feedback,self.reference,now=10.,clock_domain='synthetic')
        self.assertEqual(result['status'],'candidate',result)
        reachable=.084+motion['max_acceleration_mps2']*.1
        self.assertAlmostEqual(result['velocity'][0],reachable);self.assertEqual(result['velocity'][1],0.)
        self.assertIn([round(reachable,12),0.],result['sampling']['choices'])
        points=np.asarray(controller.result['trajectory']['points'])
        self.assertNotEqual(points[1,3],points[0,3])  # Existing yaw rate is predicted, not erased.
        checked=LocalSafety(self.geometry,motion,.05,simulation=True).gate(
            result,self.req,self.scene,feedback,now=10.,clock_domain='synthetic',dt=.1)
        self.assertEqual(checked['state'],'allowed',checked)

    def test_overspeed_can_select_straight_deceleration(self):
        motion=dict(self.motion,max_forward_mps=.26,
                    minimum_command_speeds=dict(forward_mps=.1,reverse_mps=.1,angular_rps=.2))
        tolerance = self.controller.goal_settings['goal_position_tolerance_m']
        req=dict(self.req,goal=[2.29+tolerance/2,2.,0.])
        result=Planner(self.cfg,self.geometry).query(req,scene=self.scene,now=10.,clock_domain='synthetic')
        self.assertEqual(result['status'],'path_found',result)
        ref=reference_envelope(result,req,self.scene,None)
        controller=DwaController(self.cfg,motion,self.geometry);controller.diagnostics=True
        feedback=dict(self.feedback,velocity=[.30,.06])
        output=controller.command(req,self.scene,feedback,ref,now=10.,clock_domain='synthetic')
        self.assertEqual(output['status'],'candidate',output)
        self.assertGreater(output['velocity'][0],.1);self.assertLess(output['velocity'][0],.30)
        self.assertEqual(output['velocity'][1],0.);self.assertFalse(output['minimum_command_blocked'])

    def test_startup_target_cannot_bypass_independent_obstacle_check(self):
        from navigation.safety.guard import LocalSafety
        cells=np.zeros((60,60),np.int8);cells[18:23,23]=100
        scene=bundle(cells)
        motion=dict(self.motion,minimum_command_speeds=dict(forward_mps=.1,reverse_mps=.1,angular_rps=.2))
        proposal=dict(status='candidate',control_mode='dwa',velocity=[.1,0.],
            request_binding=fingerprint(self.req),scene_binding=scene.record['input_fingerprint'],
            trajectory_as_of=10.,trajectory_binding='test_startup')
        checked=LocalSafety(self.geometry,motion,.05,simulation=True).gate(
            proposal,self.req,scene,dict(self.feedback,pose=[2.03,2.,0.]),now=10.,clock_domain='synthetic',dt=.1)
        self.assertEqual(checked['state'],'stop_request')
        self.assertEqual(checked['reason'],'motion_sweep_occupied')

    def test_minimum_can_complete_linear_approach_from_rest(self):
        tolerance = self.controller.goal_settings['goal_position_tolerance_m']
        req=dict(self.req,goal=[2.+tolerance+.08,2.,0.])
        result=Planner(self.cfg,self.geometry).query(req,scene=self.scene,now=10.,clock_domain='synthetic')
        self.assertEqual(result['status'],'path_found',result)
        ref=reference_envelope(result,req,self.scene,None)
        motion=dict(self.motion,minimum_command_speeds=dict(forward_mps=.1,reverse_mps=.1,angular_rps=.2))
        controller=DwaController(self.cfg,motion,self.geometry);controller.diagnostics=True
        result=controller.command(req,self.scene,self.feedback,ref,now=10.,clock_domain='synthetic')
        self.assertEqual(result['status'],'candidate',result)
        cap=result['sampling']['speed_limits']['goal_approach']
        brake_rate=motion_rates(motion)[1]
        response=controller.safety_settings['braking_response_s']+.1
        self.assertAlmostEqual(cap*response+cap**2/(2*brake_rate),.08)
        self.assertEqual(result['velocity'],[.1,0.])
        self.assertFalse(result['minimum_command_blocked'])
        approaching=controller.command(req,self.scene,dict(self.feedback,pose=[2.04,2.,0.],velocity=[.1,0.]),ref,now=10.,clock_domain='synthetic')
        self.assertFalse(approaching['approach_brake'])
        braking=controller.command(req,self.scene,dict(self.feedback,pose=[2.05,2.,0.],velocity=[.1,0.]),ref,now=10.,clock_domain='synthetic')
        self.assertTrue(braking['approach_brake'])
        self.assertEqual(braking['velocity'],[0.,0.])

    def test_continuous_rotation_crosses_projection_boundary_without_stopping(self):
        from navigation.planning.rollout import reference_actions
        from navigation.safety.guard import LocalSafety
        for sign in (-1,1):
            with self.subTest(sign=sign):
                angles=sign*np.linspace(0.,3.,31)
                path=np.c_[np.full(31,2.),np.full(31,2.),angles]
                req=dict(self.req,goal=path[-1].tolist())
                result=dict(status='path_found',request=req,path=path.tolist(),frame_id=req['frame_id'],
                    input_binding=dict(as_of=10.,clock_domain='synthetic'))
                result['result_binding']=fingerprint(result)
                ref=reference_envelope(result,req,self.scene,None)
                controller=DwaController(self.cfg,self.motion,self.geometry)
                guard=LocalSafety(self.geometry,self.motion,.05,simulation=True)
                poses,_,cuts=reference_actions(path)
                boundary=poses[cuts[1],2]
                for index,angle in enumerate((boundary-sign*.14,boundary,boundary+sign*.08)):
                    feedback=dict(self.feedback,pose=[2.,2.,angle],velocity=[0.,sign*.4])
                    proposal=controller.command(req,self.scene,feedback,ref,now=10.,clock_domain='synthetic',
                                                pending=[0.,sign*.4])
                    self.assertEqual(proposal['status'],'candidate',proposal)
                    self.assertEqual(proposal['reference_motion']['section'],0 if index==0 else 1)
                    self.assertGreater(sign*proposal['velocity'][1],0.)
                    checked=guard.gate(proposal,req,self.scene,feedback,now=10.,clock_domain='synthetic',dt=.1)
                    self.assertEqual(checked['state'],'allowed',checked)

    def test_reverse_handoff_prepares_then_rejoins_forward_outside_cusp_tolerance(self):
        from navigation.safety.guard import LocalSafety
        req=dict(self.req,goal=[3.,2.,0.])
        result=dict(status='path_found',request=req,path=[[2.4,2.,0.],[2.2,2.,0.],[2.,2.,0.],[3.,2.,0.]],
            frame_id=req['frame_id'],input_binding=dict(as_of=10.,clock_domain='synthetic'))
        result['result_binding']=fingerprint(result)
        ref=reference_envelope(result,req,self.scene,None)
        motion=dict(self.motion,minimum_command_speeds=dict(forward_mps=.1,reverse_mps=.1,angular_rps=.2))
        controller=DwaController(self.cfg,motion,self.geometry)
        feedback=dict(self.feedback,pose=[2.1,2.,0.],velocity=[-.12,0.],reverse_motion_evidence=True)
        braking=controller.command(req,self.scene,feedback,ref,now=10.,clock_domain='synthetic',pending=[-.1,0.])
        self.assertEqual(braking['section_handoff']['status'],'preparing')
        self.assertEqual(braking['reference_motion']['section'],0)
        self.assertLessEqual(braking['velocity'][0],0.)
        feedback=dict(self.feedback,pose=[2.1,2.,0.],
            stationary_evidence=dict(position_span_m=0.,yaw_span_rad=0.,linear_bound_mps=0.,angular_bound_rps=0.))
        resumed=controller.command(req,self.scene,feedback,ref,now=10.,clock_domain='synthetic',pending=[0.,0.])
        self.assertEqual(resumed['section_handoff']['status'],'joined')
        self.assertEqual(resumed['reference_motion']['section'],1)
        self.assertGreaterEqual(resumed['velocity'][0],.1)
        gate=LocalSafety(self.geometry,motion,.05,simulation=True)
        checked=gate.gate(resumed,req,self.scene,feedback,now=10.,clock_domain='synthetic',dt=.1)
        self.assertEqual(checked['state'],'allowed',checked)

    def test_terminal_curvature_can_sample_minimum_effective_speed(self):
        angle=np.linspace(0.,1.6,17)
        path=np.c_[2.+.1*np.sin(angle),2.+.1*(1.-np.cos(angle)),angle]
        req=dict(self.req,goal=path[-1,:2].tolist())
        result=dict(status='path_found',request=req,path=path.tolist(),frame_id=req['frame_id'],
            input_binding=dict(as_of=10.,clock_domain='synthetic'))
        result['result_binding']=fingerprint(result)
        ref=reference_envelope(result,req,self.scene,None)
        motion=dict(self.motion,minimum_command_speeds=dict(forward_mps=.1,reverse_mps=.1,angular_rps=.2))
        controller=DwaController(self.cfg,motion,self.geometry);controller.diagnostics=True
        sample=controller.command(req,self.scene,self.feedback,ref,now=10.,clock_domain='synthetic')
        self.assertEqual(sample['status'],'candidate',sample)
        self.assertLess(sample['sampling']['speed_limits']['path_curvature'],.1)
        self.assertEqual(sample['sampling']['speed_limits']['terminal_minimum_command'],.1)
        self.assertIn([.1,0.],sample['sampling']['choices'])

    def test_reverse_can_rejoin_intermediate_rotation_from_stopped_pose(self):
        from navigation.safety.guard import LocalSafety
        req=dict(self.req,goal=[2.,5.,np.pi/2])
        result=dict(status='path_found',request=req,
            path=[[2.4,2.,0.],[2.2,2.,0.],[2.,2.,0.],[2.,2.,np.pi/4],
                  [2.,2.,np.pi/2],[2.,5.,np.pi/2]],
            frame_id=req['frame_id'],input_binding=dict(as_of=10.,clock_domain='synthetic'))
        result['result_binding']=fingerprint(result)
        ref=reference_envelope(result,req,self.scene,None)
        motion=dict(self.motion,minimum_command_speeds=dict(forward_mps=.1,reverse_mps=.1,angular_rps=.2))
        controller=DwaController(self.cfg,motion,self.geometry)
        brake=dict(self.feedback,pose=[2.1,2.,-.3],velocity=[-.12,0.],reverse_motion_evidence=True)
        preparing=controller.command(req,self.scene,brake,ref,now=10.,clock_domain='synthetic',pending=[-.1,0.])
        self.assertEqual(preparing['section_handoff']['status'],'preparing')
        self.assertEqual(preparing['reference_motion']['section'],0)
        feedback=dict(self.feedback,pose=[2.1,2.,-.3])
        proposal=controller.command(req,self.scene,feedback,ref,now=10.,clock_domain='synthetic',pending=[0.,0.])
        self.assertEqual(proposal['section_handoff']['status'],'joined')
        self.assertEqual(proposal['reference_join'],'recertified_rotation')
        self.assertEqual(proposal['velocity'][0],0.)
        self.assertGreater(proposal['velocity'][1],0.)
        gate=LocalSafety(self.geometry,motion,.05,simulation=True)
        checked=gate.gate(proposal,req,self.scene,feedback,now=10.,clock_domain='synthetic',dt=.1)
        self.assertEqual(checked['state'],'allowed',checked)
        feedback=dict(self.feedback,pose=[2.1,2.,np.pi/2])
        resumed=controller.command(req,self.scene,feedback,ref,now=10.,clock_domain='synthetic',pending=[0.,0.])
        self.assertEqual(resumed['reference_motion']['section'],2)
        self.assertGreater(resumed['velocity'][0],0.,resumed)

    def test_terminal_braking_holds_through_slowdown_and_resumes_outside_tolerance(self):
        motion = dict(self.motion, allow_reverse=True,
                      minimum_command_speeds=dict(forward_mps=.1, reverse_mps=.1, angular_rps=.2))
        for gear in (1, -1):
            with self.subTest(gear=gear):
                controller = DwaController(self.cfg, motion, self.geometry)
                goal_x = 2. + gear * .4
                req = dict(self.req, goal=[goal_x, 2., 0.])

                def reference(start_x, scene, request=req):
                    result = dict(status='path_found', request=request, path=[[start_x, 2., 0.], request['goal']],
                                  frame_id=request['frame_id'], input_binding=dict(as_of=scene.record['as_of'],
                                                                                 clock_domain='synthetic'))
                    result['result_binding'] = fingerprint(result)
                    return reference_envelope(result, request, scene, None)

                ref = reference(goal_x - gear * .2, self.scene)

                def command(distance, speed, now, reference=ref, request=req, pending=None, **evidence):
                    feedback = dict(self.feedback, pose=[goal_x - gear * distance, 2., 0.],
                                    velocity=[gear * speed, 0.], stamp_s=now, **evidence)
                    packet = controller.command(request, scene_at(now), feedback, reference,
                                                now=now, clock_domain='synthetic', pending=pending)
                    self.assertEqual(packet['status'], 'candidate', packet)
                    self.assertFalse(controller.result['task_completed'])
                    return packet

                braking = command(.090, .1, 10.)
                self.assertTrue(braking['approach_brake'])
                self.assertEqual(braking['velocity'], [0., 0.])

                # The measured speed falls below the stopped threshold, while
                # the pose moves slightly farther outside the arrival circle.
                slowing = command(.092, .025, 10.1)
                self.assertTrue(slowing['approach_brake'])
                self.assertEqual(slowing['velocity'], [0., 0.])

                refreshed = reference(goal_x - gear * .092, scene_at(10.2))
                still_braking = command(.092, .02, 10.2, reference=refreshed)
                self.assertTrue(still_braking['approach_brake'])
                self.assertEqual(still_braking['velocity'], [0., 0.])

                stationary = dict(position_span_m=.001, yaw_span_rad=0., linear_bound_mps=.01,
                                  angular_bound_rps=.01)
                pending_brake = command(.092, 0., 10.3, reference=refreshed, pending=[gear * .1, 0.],
                                        stationary_evidence=stationary)
                self.assertTrue(pending_brake['approach_brake'])
                self.assertEqual(pending_brake['velocity'], [0., 0.])
                resumed = command(.084, 0., 10.4, reference=refreshed,
                                  velocity_raw=[gear * .02, 0.], stationary_evidence=stationary)
                self.assertFalse(resumed['approach_brake'])
                self.assertEqual(resumed['velocity'], [gear * .1, 0.])

                self.assertTrue(command(.090, .1, 10.5, reference=refreshed)['approach_brake'])
                revised_req = dict(req, goal_revision=req['goal_revision'] + 1)
                revised_ref = reference(goal_x - gear * .092, scene_at(10.6), revised_req)
                revised = command(.092, .025, 10.6, reference=revised_ref, request=revised_req)
                self.assertFalse(revised['approach_brake'])
                self.assertEqual(revised['velocity'], [gear * .1, 0.])

    def test_gpu_startup_candidate_matches_cpu(self):
        import torch
        if not torch.cuda.is_available():self.skipTest('CUDA unavailable')
        from perception.environment.device import DeviceGridSnapshot
        from navigation.control.device import DeviceDwaBatch
        motion=dict(self.motion,minimum_command_speeds=dict(forward_mps=.1,reverse_mps=.1,angular_rps=.2))
        batch=DeviceDwaBatch();batch.bind(DeviceGridSnapshot.seal(self.scene.geometry.metadata,
            {k:torch.tensor(v,device='cuda') for k,v in self.scene.geometry.layers.items()}))
        near=dict(self.req,goal=[2.35,2.,0.])
        result=Planner(self.cfg,self.geometry).query(near,scene=self.scene,now=10.,clock_domain='synthetic')
        self.assertEqual(result['status'],'path_found',result)
        near_reference=reference_envelope(result,near,self.scene,None)
        for req,ref,velocity in ((self.req,self.reference,[0.,0.]),
                                 (self.req,self.reference,[.084,-.018]),
                                 (near,near_reference,[.24,.06])):
            feedback=dict(self.feedback,velocity=velocity)
            cpu=DwaController(self.cfg,motion,self.geometry)
            gpu=DwaController(self.cfg,motion,self.geometry,device_batch=batch)
            a=cpu.command(req,self.scene,feedback,ref,now=10.,clock_domain='synthetic')
            b=gpu.command(req,self.scene,feedback,ref,now=10.,clock_domain='synthetic')
            self.assertEqual(a['status'],'candidate',a);self.assertEqual(b['status'],'candidate',b)
            np.testing.assert_allclose(a['velocity'],b['velocity'],atol=1e-10)
            np.testing.assert_allclose(cpu.result['trajectory']['points'],gpu.result['trajectory']['points'],atol=1e-9)

    def test_expired_computation_clears_the_previous_proposal(self):
        first=self.controller.command(self.req,self.scene,self.feedback,self.reference,now=10.,clock_domain='synthetic')
        self.assertEqual(first['status'],'candidate',first)
        self.controller.settings['max_compute_s']=1e-12
        result=self.controller.command(self.req,self.scene,self.feedback,self.reference,now=10.,clock_domain='synthetic')
        self.assertEqual(result['reason'],'certification_time_budget_exceeded')
        self.assertEqual(result['velocity'],[0.,0.]);self.assertIsNone(self.controller.result)
        self.assertIsNone(self.controller.previous);self.assertEqual(result['certification_attempts'],0)

    def test_exact_work_allowance_is_shared_across_candidates(self):
        self.controller.settings['certification_max_checks']=3
        def uncertain(*args,**kwargs):
            status='unknown' if kwargs['budget'].check(2) else 'budget_exceeded'
            return dict(status=status)
        with patch.object(self.controller.sweep,'check',side_effect=uncertain):
            result=self.controller.command(self.req,self.scene,self.feedback,self.reference,now=10.,clock_domain='synthetic')
        self.assertEqual(result['reason'],'certification_work_budget_exceeded')
        self.assertEqual(result['certification']['exact_checks'],2)
        self.assertEqual(result['certification_attempts'],2);self.assertIsNone(self.controller.result)
        self.assertEqual(result['ranked_candidates'],result['certification_attempts']+result['unattempted_candidates'])
        self.assertFalse(result['selection_stopped_early'])

    def test_timed_people_scoring_keeps_speed_slows_and_waits(self):
        from perception.environment.context import fingerprint
        from tests.test_navigation_prediction import track,tracked_scene
        path=np.c_[np.linspace(2.,6.,21),np.full(21,2.),np.zeros(21)]
        request=dict(self.req,goal=path[-1].tolist(),goal_behavior='pass_through')
        settings=dict(self.controller.settings,max_compute_s=1.,certification_budget_s=.5)
        for y,v,action in ((2.7,1.,'keep'),(1.,1.,'slow'),(2.,0.,'wait')):
            with self.subTest(action=action):
                scene=tracked_scene([track(3.35,y,(0.,v,0.))])
                reference_result=dict(status='path_found',request=request,path=path.tolist(),frame_id=request['frame_id'],
                    input_binding=dict(as_of=scene.record['as_of'],clock_domain=scene.record['clock_domain']))
                reference_result['result_binding']=fingerprint(reference_result)
                reference=reference_envelope(reference_result,request,scene,None)
                controller=DwaController(self.cfg,self.motion,self.geometry,settings=settings)
                feedback=dict(self.feedback,pose=[2.,2.,0.],velocity=[.45,0.])
                result=controller.command(request,scene,feedback,reference,now=10.,clock_domain='synthetic')
                self.assertEqual(result['status'],'candidate',result)
                self.assertTrue(controller.result['trajectory']['people_check']['valid'])
                if action=='keep':self.assertGreaterEqual(result['velocity'][0],.45)
                elif action=='slow':self.assertTrue(0.<result['velocity'][0]<.45,result)
                else:
                    self.assertEqual(result['velocity'],[0.,0.])
                    self.assertTrue(result['yielding_to_person'])

    def test_far_person_does_not_change_velocity_or_candidate_ranking(self):
        from navigation.control.shadow import DwaShadowController
        from perception.environment.layers import load_config as environment_config
        from perception.environment.scene import assemble_scene,people_observation
        from tests.navigation_fixtures import asset
        from tests.test_navigation_prediction import tracked_scene,track

        path=np.c_[np.linspace(2.,5.,16),np.full(16,2.),np.zeros(16)]
        req=request('mapped',goal=path[-1].tolist(),goal_behavior='stop')
        prior=asset()
        settings=dict(self.controller.settings,max_compute_s=1.,certification_budget_s=.5)
        feedback=dict(self.feedback,velocity=[.45,0.])
        observed=people_observation(tracked_scene([track(3.3,3.5,None)]))
        outputs=[]
        for people in (None,observed):
            scene=assemble_scene(bundle().geometry,clock_domain='synthetic',
                                 settings=environment_config()['scene'],people=people)
            result=dict(status='path_found',request=req,path=path.tolist(),frame_id=req['frame_id'],
                        input_binding=dict(as_of=scene.record['as_of'],clock_domain=scene.record['clock_domain']))
            result['result_binding']=fingerprint(result)
            reference=reference_envelope(result,req,scene,prior)
            shadow=DwaShadowController(self.cfg,self.motion,self.geometry,asset=prior,dwa_settings=settings)
            shadow.controller.diagnostics=True
            with patch('navigation.control.shadow.observed_feedback',return_value=feedback):
                packet=shadow.step(req,scene,[],reference,now=10.,clock_domain='synthetic')
            self.assertEqual(packet['packet_binding'],fingerprint({k:v for k,v in packet.items() if k!='packet_binding'}))
            control=packet['proposal']
            self.assertEqual(control['status'],'candidate',control)
            outputs.append(control)
        clear,person=outputs
        self.assertEqual(clear['velocity'],person['velocity'])
        self.assertEqual(clear['sampling']['choices'],person['sampling']['choices'])
        def ranked(control):
            return sorted(control['sampling']['scores'],key=lambda row:(round(row['cost'],6),row['index']))

        for left,right in zip(ranked(clear),ranked(person),strict=True):
            self.assertEqual(left['index'],right['index'])
            self.assertAlmostEqual(left['cost'],right['cost'],places=6)

    def test_terminal_approach_moves_toward_clear_goal_and_yields_if_occupied(self):
        from perception.environment.layers import load_config as environment_config
        from perception.environment.scene import assemble_scene,people_observation
        from tests.navigation_fixtures import asset
        from tests.test_navigation_prediction import tracked_scene,track

        req=request('mapped',goal=[4.,2.,0.],goal_behavior='stop')
        path=[[3.5,2.,0.],req['goal']]
        prior=asset()
        motion=dict(self.motion,minimum_command_speeds=dict(forward_mps=.1,reverse_mps=.1,angular_rps=.2))
        settings=dict(self.controller.settings,max_compute_s=1.,certification_budget_s=.5)
        feedback=dict(self.feedback,pose=[3.825,2.,0.],velocity=[0.,0.],stamp_s=10.4,
                      stationary_evidence=dict(position_span_m=0.,yaw_span_rad=0.,linear_bound_mps=0.,angular_bound_rps=0.))
        covariance=np.diag([.02**2]*3+[0.]*4+[.03**2]*3).ravel().tolist()
        for position,should_move in ((5.18,True),(4.41,False)):
            with self.subTest(position=position):
                person=dict(track(position,2.),covariance=covariance)
                scene=assemble_scene(bundle().geometry,clock_domain='synthetic',
                    settings=environment_config()['scene'],people=people_observation(tracked_scene([person])))
                result=dict(status='path_found',request=req,path=path,frame_id=req['frame_id'],
                            input_binding=dict(as_of=scene.record['as_of'],clock_domain=scene.record['clock_domain']))
                result['result_binding']=fingerprint(result)
                reference=reference_envelope(result,req,scene,prior)
                controller=DwaController(self.cfg,motion,self.geometry,asset=prior,settings=settings)
                controller.diagnostics=True
                proposal=controller.command(req,scene,feedback,reference,now=10.4,clock_domain='synthetic')
                self.assertEqual(proposal['status'],'candidate',proposal)
                self.assertEqual(proposal['velocity'][1],0.,proposal)
                self.assertEqual(proposal['velocity'][0]>0.,should_move,proposal)
                self.assertEqual(bool(proposal.get('yielding_to_person')),not should_move)
                if should_move:
                    self.assertLess(proposal['sampling']['people_risk_horizon_s'],settings['people_risk_horizon_s'])

    def test_timed_offset_preserves_certifiable_prefix_and_holds_both_sides(self):
        from navigation.control.people_trajectory import Pace, PeopleTrajectories
        from navigation.kinematics import ramp_path

        start=np.array([2.,2.,0.])
        initial=np.array([.5,0.])
        path=np.array([start,[4.,2.,0.],[7.,2.,0.]])
        settings=self.controller.settings
        horizon=settings['prediction_s']
        profile=PeopleTrajectories(path,0.,start,initial,1,.6,False,self.motion,settings,.08,.18,3.)
        paces=[Pace(-.7,.6),Pace(0.,0.),Pace(.7,.6)]
        targets,courses,rates=profile.roll(paces)
        for target,course,rate in zip(targets,courses,rates):
            prefix,expected_rate=ramp_path(start,initial,target,self.motion,horizon,
                horizon/profile.near_steps,timed=True)
            np.testing.assert_allclose(course[:profile.near_steps+1],prefix[:,1:])
            np.testing.assert_allclose(rate,expected_rate,atol=1e-12)
        self.assertGreater(courses[0,-1,0],3.)
        self.assertLess(courses[0,-1,1],1.5)
        self.assertGreater(courses[2,-1,1],2.5)
        np.testing.assert_allclose(courses[0,:,1]+courses[2,:,1],4.)
        np.testing.assert_allclose(courses[1,-3:,:],np.tile(courses[1,-1,:],(3,1)))

    def test_social_pacing_does_not_offer_a_detour_into_transverse_traffic(self):
        from navigation.control.people_trajectory import PeopleTrajectories
        from navigation.planning.people import PeopleModel
        from tests.test_navigation_prediction import track, tracked_scene

        start=np.array([2.,2.,0.])
        path=np.array([start,[5.,2.,0.],[7.,2.,0.]])
        profile=PeopleTrajectories(path,0.,start,np.array([.45,0.]),1,.8,False,self.motion,
            self.controller.settings,.08,.28,3.)
        for y,velocity,active,offset,limit in (
            (2.9,(0.,-.45,0.),True,False,False),
            (2.,(0.,0.,0.),True,True,False),
            (3.2,(0.,0.,0.),True,False,True),
            (3.4,(0.,0.,0.),False,False,False),
        ):
            with self.subTest(y=y,velocity=velocity):
                model=PeopleModel(tracked_scene([track(3.6,y,velocity)]),self.cfg['people'])
                approaching,detour,pace=profile.interaction(model,[],self.geometry,.05,10.,.1)
                self.assertEqual((approaching,detour),(active,offset))
                self.assertEqual(pace is not None,limit)
                if pace is not None:
                    self.assertGreater(pace,0.)
                    self.assertLess(pace,profile.speed)
                if not detour:
                    self.assertIsNone(profile.detour_bounds)

    def test_detour_lanes_use_signed_person_position_and_body_width(self):
        from navigation.control.people_trajectory import PeopleTrajectories
        from navigation.planning.people import PeopleModel
        from tests.test_navigation_prediction import track, tracked_scene

        for gear, yaw in ((1, 0.), (-1, np.pi), (1, np.pi / 2.)):
            with self.subTest(gear=gear, yaw=yaw):
                start = np.array([2., 2., yaw])
                tangent = gear * np.array([np.cos(yaw), np.sin(yaw)])
                normal = np.array([-tangent[1], tangent[0]])
                path = np.c_[start[:2] + np.array([[0.], [3.], [5.]]) * tangent, np.full(3, yaw)]
                profile = PeopleTrajectories(path, 0., start, np.array([gear * .45, 0.]), gear, .5,
                    False, self.motion, self.controller.settings, .08, .28, 3.)
                person_xy = start[:2] + 1.6 * tangent + .2 * normal
                model = PeopleModel(tracked_scene([track(*person_xy)]), self.cfg['people'])
                active, detour, _ = profile.interaction(model, [], self.geometry, .05, 10., .1)
                self.assertTrue(active and detour)
                padding = float(model.radii[0]) + model.planning_clearance_m + .05
                lateral = gear * .2
                lower, upper = self.geometry.footprint[:, 1].min(), self.geometry.footprint[:, 1].max()
                expected = [lateral - upper - padding, lateral - lower + padding]
                np.testing.assert_allclose(profile.detour_bounds, expected)
                span = padding + max(-lower, upper)
                paces, _ = profile.candidates(.1, span, None, None,
                    np.array([[gear * .5, 0.]]), self.controller.settings['max_candidates'], False, [])
                targets = np.array([pace.offset_m for pace in paces])
                compact = min(expected, key=abs)
                self.assertTrue(np.isclose(targets, compact).any())
                np.testing.assert_allclose([targets.min(), targets.max()], [-1.5 * span, 1.5 * span])

    def test_compact_side_offsets_require_stable_measured_motion(self):
        from navigation.control.people_trajectory import PeopleTrajectories
        from navigation.planning.people import PeopleModel
        from tests.test_navigation_prediction import track, tracked_scene

        start = np.array([2., 2., 0.])
        path = np.array([start, [5., 2., 0.], [7., 2., 0.]])
        profile = PeopleTrajectories(path, 0., start, np.array([.45, 0.]), 1, .5,
            False, self.motion, self.controller.settings, .08, .28, 3.)
        for velocity, compact in (((0., 0., 0.), True), ((-.5, 0., 0.), False), (None, False)):
            with self.subTest(velocity=velocity):
                model = PeopleModel(tracked_scene([track(3.6, 2., velocity)]), self.cfg['people'])
                active, detour, _ = profile.interaction(model, [], self.geometry, .05, 10., .1)
                self.assertTrue(active and detour)
                self.assertEqual(profile.detour_bounds is not None, compact)

    def test_side_neighbour_can_keep_the_complete_detour_search(self):
        from navigation.control.people_trajectory import PeopleTrajectories
        from navigation.planning.people import PeopleModel
        from tests.test_navigation_prediction import track, tracked_scene

        start = np.array([2., 2., 0.])
        path = np.array([start, [5., 2., 0.], [7., 2., 0.]])
        profile = PeopleTrajectories(path, 0., start, np.array([.45, 0.]), 1, .5,
            False, self.motion, self.controller.settings, .08, .28, 3.)
        for y, compact in ((3.9, False), (4.9, True)):
            with self.subTest(y=y):
                model = PeopleModel(tracked_scene([track(3.6, 2.), track(3.6, y, id='side')]), self.cfg['people'])
                active, detour, _ = profile.interaction(model, [], self.geometry, .05, 10., .1)
                self.assertTrue(active and detour)
                self.assertEqual(profile.detour_bounds is not None, compact)

    def test_side_clearance_probes_need_only_occupancy(self):
        from tests.navigation_fixtures import grid

        cells = np.zeros((20, 20), np.int8)
        cells[5, 6] = 100
        cells[5, 8] = -1
        points = np.array([[0., .5, .55, 0.], [.1, .65, .55, 0.], [.2, .85, .55, 0.], [.3, -.1, .55, 0.]])
        np.testing.assert_array_equal(self.controller._coarse_clear(points, grid(cells), np.zeros((1, 2)),
                                                                    per_pose=True),
                                      [True, False, False, False])

    def test_retained_people_overflow_keeps_a_bounded_enclosing_circle(self):
        from navigation.planning.near_people import NearPeopleMemory, PersonSupport

        memory=NearPeopleMemory(self.geometry,self.motion,self.cfg['people'])
        first=PersonSupport(('tracker',0,'first'),np.array([2.,2.]),.3,10.,'measured_track')
        second=PersonSupport(('tracker',0,'second'),np.array([2.4,2.]),.3,10.,'measured_track')
        memory._remember_overflow(first)
        memory._remember_overflow(second)
        expected=memory._overflow
        self.assertAlmostEqual(expected.radius,.5)
        for _ in range(10):
            memory._remember_overflow(first)
            memory._remember_overflow(second)
        np.testing.assert_array_equal(memory._overflow.xy,expected.xy)
        self.assertAlmostEqual(memory._overflow.radius,expected.radius)

    def test_late_people_check_cannot_publish_a_previously_free_candidate(self):
        model=self.controller._model(self.scene);original=model.check;clock=[0.]
        def late(*args,**kwargs):
            result=original(*args,**kwargs);clock[0]+=.1;return result
        with patch('navigation.control.dwa.time.perf_counter',side_effect=lambda:clock[0]), \
                patch.object(model,'check',side_effect=late):
            result=self.controller.command(self.req,self.scene,self.feedback,self.reference,now=10.,clock_domain='synthetic')
        self.assertEqual(result['reason'],'certification_time_budget_exceeded')
        self.assertIsNone(self.controller.result);self.assertEqual(result['velocity'],[0.,0.])
        self.assertGreaterEqual(result['certification']['people_ms'],100.)

    def test_measurement_triggered_shadow_uses_actual_short_control_interval(self):
        from navigation.control.shadow import DwaShadowController
        rows=[dict(stamp_s=t,position=[2.,2.,0.],quaternion_xyzw=[0.,0.,0.,1.],
            health=0,session_id='test',generation=0,frame_id='odom') for t in (9.7,9.8,9.9,10.)]
        shadow=DwaShadowController(self.cfg,self.motion,self.geometry)
        packet=shadow.step(self.req,self.scene,rows,self.reference,now=10.,clock_domain='synthetic',mono=0.,dt=.05)
        self.assertEqual(packet['proposal']['status'],'candidate',packet)
        self.assertGreater(packet['proposal']['velocity'][0],0.)
        self.assertLessEqual(packet['proposal']['velocity'][0],self.motion['max_acceleration_mps2']*.05+1e-9)

    def test_trial_profile_can_start_and_obeys_speed_and_acceleration(self):
        motion=load_motion_config(profile='trial')
        controller=DwaController(self.cfg,motion,self.geometry)
        for speed in (0.,.095):
            result=controller.command(self.req,self.scene,dict(self.feedback,velocity=[speed,0.]),
                                      self.reference,now=10.,clock_domain='synthetic')
            self.assertEqual(result['status'],'candidate',result)
            self.assertGreater(result['velocity'][0],0.)
            self.assertLessEqual(result['velocity'][0],motion['max_forward_mps'])
            self.assertLessEqual(result['velocity'][0],speed+motion['max_acceleration_mps2']*.1+1e-9)
            self.assertLessEqual(abs(result['velocity'][1]),motion['max_angular_rps'])
            self.assertFalse(result['executable'])

    def test_new_thin_wall_forces_deceleration_and_never_uses_reference_as_free_space(self):
        # Faster candidates reach the wall within the prediction horizon.
        cells=np.zeros((60,60),np.int8);cells[:,24]=100;current=bundle(cells)
        f=dict(self.feedback,velocity=[.4,0.])
        r=self.controller.command(self.req,current,f,self.reference,now=10.,clock_domain='synthetic')
        self.assertEqual(r['status'],'candidate',r)
        self.assertLessEqual(r['velocity'][0],.4+1e-9)
        self.assertGreater(sum(r['rejections'].values()),0)
        self.assertEqual(current.geometry.layers['occupancy'][20,24],100)

    def test_speed_recovery_keeps_actual_initial_state_and_can_reduce_without_full_stop(self):
        f=dict(self.feedback,velocity=[.95,0.])
        r=self.controller.command(self.req,self.scene,f,self.reference,now=10.,clock_domain='synthetic')
        self.assertEqual(r['status'],'candidate',r)
        self.assertGreater(r['velocity'][0],0.);self.assertLessEqual(r['velocity'][0],self.motion['max_forward_mps'])
        self.assertEqual(f['velocity'],[.95,0.])

    def test_speed_recovery_certifies_actual_initial_motion(self):
        self.controller.diagnostics=True
        feedback=dict(self.feedback,velocity=[.95,0.])
        r=self.controller.command(self.req,self.scene,feedback,self.reference,now=10.,clock_domain='synthetic')
        choices=np.asarray(r['sampling']['choices'])
        self.assertLessEqual(len(choices),24)
        self.assertLessEqual(choices[:,0].max(),self.motion['max_forward_mps'])
        self.assertEqual(r['sampling']['initial'],[.95,0.])
        cells=np.zeros((60,60),np.int8);cells[:,25]=100
        blocked=self.controller.command(self.req,bundle(cells),feedback,self.reference,now=10.,clock_domain='synthetic')
        self.assertEqual(blocked['status'],'unavailable');self.assertIsNone(self.controller.result)

    def test_expired_goal_cannot_restore_a_pending_or_completed_reference(self):
        for mode in ('expired_update','late_reply','delivered'):
            with self.subTest(mode=mode), ReferenceRuntime(
                    self.cfg,self.motion,self.geometry,worker_factory=FakeWorker) as runtime:
                goal=dict(self.req,valid_until_s=10.05)
                runtime.update(goal,self.scene,None,now=10.)
                runtime.tick(now=10.,clock_domain='synthetic')
                self.assertIsNotNone(runtime.worker.job)
                result=Planner(self.cfg,self.geometry).query(goal,scene=self.scene,now=10.,clock_domain='synthetic')
                runtime.worker.reply(reference_envelope(result,goal,self.scene,None))
                if mode=='delivered':
                    self.assertIsNotNone(runtime.tick(now=10.,clock_domain='synthetic')['result'])
                elif mode=='expired_update':
                    self.assertFalse(runtime.update(goal,self.scene,None,now=10.1))
                status=runtime.tick(now=10.1,clock_domain='synthetic')
                self.assertEqual(status['reason'],'request_expired')
                self.assertIsNone(status['result'])
                self.assertIsNone(runtime.reference)
                self.assertIsNone(runtime.worker.job)
                renewed=dict(goal,goal_revision=goal['goal_revision']+1,valid_until_s=11.)
                self.assertTrue(runtime.update(renewed,self.scene,None,now=10.1))
                runtime.tick(now=10.1,clock_domain='synthetic')
                self.assertEqual(runtime.worker.job['request'],renewed)

    def test_zero_velocity_without_obstacle_evidence_does_not_request_detour(self):
        with ReferenceRuntime(self.cfg,self.motion,self.geometry,worker_factory=FakeWorker) as runtime:
            from tests.navigation_fixtures import scene_at
            for i,velocity in enumerate(([-.2,0.],[0.,.2],[0.,0.],[0.,0.])):
                stamp=10.+i
                scene=scene_at(stamp)
                runtime.update(self.req,scene,None,now=stamp)
                before=runtime.need_replan
                outcome=runtime.note_control(dict(request=self.req,stamp_s=stamp,clock_domain='synthetic',
                    scene_binding=scene.record['input_fingerprint'],feedback={'status':'valid'},
                    proposal=dict(status='candidate',velocity=velocity)))
                self.assertEqual(outcome['status'],'clear' if any(velocity) else 'unknown')
                self.assertEqual(before,runtime.need_replan)

    def test_reference_recovers_after_short_outage_without_refreshing_source_time(self):
        with ReferenceRuntime(self.cfg,self.motion,self.geometry,worker_factory=FakeWorker) as runtime:
            runtime.update(self.req,self.scene,None,now=10.);runtime.tick(now=10.,clock_domain='synthetic')
            runtime.worker.reply(self.reference);runtime.tick(now=10.,clock_domain='synthetic')
            expired=10.+runtime.planning['max_geometry_age_s']+.01
            self.assertFalse(runtime.update(self.req,self.scene,None,now=expired))
            runtime.tick(now=expired,clock_domain='synthetic');self.assertIsNone(runtime.current)
            newer=scene_at(10.7);runtime.update(self.req,newer,None,now=10.7)
            state=runtime.tick(now=10.7,clock_domain='synthetic')
            self.assertEqual(state['status'],'reference_ready');self.assertEqual(runtime.current['as_of'],10.)
            self.assertEqual(runtime.current['binding'],self.reference['binding']);self.assertIsNone(runtime.worker.job)
            runtime.cancel(self.req);self.assertIsNone(runtime.reference)

    def test_direct_reference_rejects_a_free_tail_that_does_not_start_at_actual_pose(self):
        from unittest.mock import patch
        planner=Planner(self.cfg,self.geometry,require_actual_start=True)
        original=planner.query(self.req,scene=self.scene,now=10.,clock_domain='synthetic')
        tail=np.asarray(original['path']).copy();tail[0,0]+=.15
        with patch('navigation.planning.planner.reference_tails',return_value=iter([tail])):
            result=planner.query(self.req,scene=self.scene,now=10.,clock_domain='synthetic')
        self.assertEqual(result['status'],'path_found',result)
        np.testing.assert_allclose(result['path'][0],[2.,2.,0.])
        self.assertNotEqual(result.get('reference_continuity',{}).get('start_is_actual'),False)

    def test_unsupported_intent_and_behavior_cannot_silently_drive_forward(self):
        for changes in (dict(motion_intent='reverse_required'),dict(goal_behavior='rotate')):
            r=self.controller.command(dict(self.req,**changes),self.scene,self.feedback,self.reference,now=10.,clock_domain='synthetic')
            self.assertEqual(r['status'],'unavailable');self.assertEqual(r['velocity'],[0.,0.])

    def test_failed_reference_cools_down_across_scans_but_new_goal_can_run_immediately(self):
        from unittest.mock import patch
        runtime=ReferenceRuntime(self.cfg,self.motion,self.geometry,worker_factory=FakeWorker)
        failed=copy.deepcopy(self.reference['result']);failed.update(status='no_path',path=[])
        failed.pop('result_binding');failed['result_binding']=fingerprint(failed)
        with patch('navigation.planning.reference.time.monotonic',return_value=0.):
            runtime.update(self.req,self.scene,None,now=10.);runtime.tick(now=10.,clock_domain='synthetic')
        runtime.worker.reply(reference_envelope(failed,self.req,self.scene,None))
        with patch('navigation.planning.reference.time.monotonic',return_value=.1):
            runtime.tick(now=10.,clock_domain='synthetic')
        with patch('navigation.planning.reference.time.monotonic',return_value=1.5):
            runtime.update(self.req,scene_at(10.1),None,now=10.1);runtime.tick(now=10.1,clock_domain='synthetic')
            self.assertIsNone(runtime.worker.job)
            runtime.update(dict(self.req,goal_revision=1),scene_at(10.1),None,now=10.1)
            runtime.tick(now=10.1,clock_domain='synthetic')
            self.assertIsNotNone(runtime.worker.job)
        runtime.close()

    def test_expired_query_input_waits_for_new_measurement_without_geometric_backoff(self):
        failed=copy.deepcopy(self.reference['result']);failed.update(status='unavailable',reason='navigation_prior_future_or_stale',path=[])
        failed.pop('result_binding');failed['result_binding']=fingerprint(failed)
        with ReferenceRuntime(self.cfg,self.motion,self.geometry,worker_factory=FakeWorker) as runtime:
            with patch('navigation.planning.reference.time.monotonic',return_value=100.):
                runtime.update(self.req,self.scene,None,now=10.);runtime.tick(now=10.,clock_domain='synthetic')
            runtime.worker.reply(reference_envelope(failed,self.req,self.scene,None))
            with patch('navigation.planning.reference.time.monotonic',return_value=100.1):
                runtime.tick(now=10.,clock_domain='synthetic')
            self.assertIsNone(runtime.failure);self.assertIsNone(runtime.current)
            with patch('navigation.planning.reference.time.monotonic',return_value=101.1):
                runtime.update(self.req,self.scene,None,now=10.);runtime.tick(now=10.,clock_domain='synthetic')
                self.assertIsNone(runtime.worker.job,'same measurement must not be retried')
                newer=scene_at(10.2);runtime.update(self.req,newer,None,now=10.2)
                runtime.tick(now=10.2,clock_domain='synthetic')
            self.assertIsNotNone(runtime.worker.job)
            self.assertEqual(runtime.worker.job['scene'].record['as_of'],10.2)

    def test_untrusted_temporal_failure_cannot_bypass_failure_backoff(self):
        failed=copy.deepcopy(self.reference);failed['result']['reason']='navigation_prior_future_or_stale'
        with ReferenceRuntime(self.cfg,self.motion,self.geometry,worker_factory=FakeWorker) as runtime:
            with patch('navigation.planning.reference.time.monotonic',return_value=100.):
                runtime.update(self.req,self.scene,None,now=10.);runtime.tick(now=10.,clock_domain='synthetic')
            runtime.worker.reply(failed)
            with patch('navigation.planning.reference.time.monotonic',return_value=100.1):
                runtime.tick(now=10.,clock_domain='synthetic')
            self.assertGreater(runtime.next_retry,103.);self.assertIsNone(runtime.retry_after_observation)

    def test_stale_feedback_corruption_and_changed_goal_are_not_reused(self):
        for feedback,ref,req,now in [(self.feedback,self.reference,self.req,10.16),
                (self.feedback,self.reference,dict(self.req,goal_revision=1),10.)]:
            r=self.controller.command(req,self.scene,feedback,ref,now=now,clock_domain='synthetic')
            self.assertEqual(r['status'],'unavailable');self.assertEqual(r['velocity'],[0.,0.]);self.assertIsNone(self.controller.result)
        self.scene.geometry.layers['occupancy'][20,22]=100
        r=self.controller.command(self.req,self.scene,self.feedback,self.reference,now=10.,clock_domain='synthetic')
        self.assertEqual(r['status'],'unavailable')

    def test_reference_diagnostics_do_not_bypass_malformed_reply_rejection(self):
        runtime=ReferenceRuntime(self.cfg,self.motion,self.geometry,worker_factory=FakeWorker)
        try:
            runtime.update(self.req,self.scene,None,now=10.)
            runtime.tick(now=10.,clock_domain='synthetic')
            runtime.worker.reply({})
            runtime.tick(now=10.,clock_domain='synthetic')
            self.assertIsNone(runtime.current)
            self.assertTrue(any(e['event']=='discarded' and e['reason']=='reference_envelope_binding_mismatch'
                for e in runtime.drain_events()))
        finally:runtime.close()

    def test_safety_prediction_keeps_feedback_age_and_fixed_horizon(self):
        from navigation.safety.guard import predicted_trajectory
        settings=self.controller.safety_settings;f=dict(self.feedback,velocity=[.45,0.])
        points=predicted_trajectory(f,[.3,0.],self.motion,settings,pending=[.45,0.],observation_age_s=.07)
        np.testing.assert_allclose(points[0,1:],f['pose'])
        self.assertAlmostEqual(points[-1,0],.07+settings['prediction_s'])
        self.assertTrue(np.all(np.diff(points[:,0])>0))
        self.assertGreater(points[-1,1],points[0,1])

    def test_vector_interpolation_preserves_scalar_samples_and_error(self):
        from navigation.planning.motion import interpolate_se2,twists
        from navigation.planning.footprint import wrap
        random=np.random.default_rng(4)
        poses=np.cumsum(random.normal(size=(25,3))*.2,axis=0)
        poses[:,2]+=np.linspace(2.8,4.,len(poses))
        rates=twists(poses,np.ones(len(poses)-1));expected=[poses[0]];error=0.
        for a,b,rate in zip(poses[:-1],poses[1:],rates):
            turn=wrap(b[2]-a[2]);length=np.linalg.norm(rate[:2]);n=max(1,int(np.ceil(max(length/.05,abs(turn)/.05))))
            u=np.arange(1,n+1)/n;theta=turn*u;A=u*np.sinc(theta/np.pi);B=u*theta/2*np.sinc(theta/(2*np.pi))**2
            xy=np.c_[A*rate[0]-B*rate[1],B*rate[0]+A*rate[1]]
            c,s=np.cos(a[2]),np.sin(a[2]);expected.extend(np.c_[xy@np.array([[c,s],[-s,c]])+a[:2],a[2]+theta])
            error=max(error,length/n*abs(turn/n)/8)
        actual,bound=interpolate_se2(poses,.1,2000)
        np.testing.assert_allclose(actual,expected,atol=2e-14);self.assertAlmostEqual(bound,error,places=15)
        with self.assertRaises(ValueError):interpolate_se2(poses,.1,len(actual)-1)

    def test_independent_safety_preserves_feedback_time_and_models_age_before_braking(self):
        control=DwaNavigationControl(self.cfg,self.motion,self.geometry,simulation=True)
        f=dict(self.feedback,velocity=[.2,0.])
        r=control.step(self.req,self.scene,f,now=10.03,clock_domain='synthetic',dt=.1,result=self.reference)
        self.assertEqual(r['command']['state'],'allowed',r)
        self.assertEqual(r['command']['motion_sweep']['prediction_start_s'],10.)
        self.assertEqual(r['proposal']['trajectory_as_of'],10.)
        self.assertEqual(len(r['command']['velocity_filter']['attempts']),1)
        self.assertFalse(r['goal']['task_completed'])
        for key in ('manual_override','emergency_stop'):
            stop=control.step(self.req,self.scene,f,now=10.,clock_domain='synthetic',dt=.1,result=self.reference,**{key:True})
            self.assertEqual(stop['command']['velocity'],[0.,0.])

    def test_one_reference_worker_retains_route_on_new_observation_and_latches_cancel(self):
        runtime=ReferenceRuntime(self.cfg,self.motion,self.geometry,worker_factory=FakeWorker)
        try:
            runtime.update(self.req,self.scene,None,now=10.);runtime.tick(now=10.,clock_domain='synthetic')
            self.assertEqual(runtime.worker.job['epoch'],0)
            runtime.worker.reply(self.reference);runtime.tick(now=10.,clock_domain='synthetic')
            self.assertIsNotNone(runtime.current)
            newer=scene_at(10.1)
            runtime.update(self.req,newer,None,now=10.1);runtime.tick(now=10.1,clock_domain='synthetic')
            self.assertIsNotNone(runtime.current);self.assertIsNone(runtime.worker.job)
            runtime.cancel(self.req)
            self.assertFalse(runtime.update(self.req,newer,None,now=10.1));self.assertIsNone(runtime.current)
        finally:runtime.close()


class VisibilityBrakeTests(unittest.TestCase):
    def candidate(self, angular, offset, *, yaw=0., speed=.48, dt=.1, max_yaw=.18):
        c, s = np.cos(yaw), np.sin(yaw)
        person = np.array([2., 4.]) + 2.15*np.array([c, s])
        return _visibility_brake_is_better(
            np.array([0., angular]), np.zeros(2), np.array([2., 4., yaw]),
            np.array([speed, 0.]), np.array([speed, 0.]), load_motion_config(), dwa_config(), .18,
            dt, person, np.array(offset), yaw, max_yaw)

    def test_mirrored_offset_selects_the_turn_with_more_lidar_range(self):
        for yaw in (0., .08, -.08):
            for direction in (-1., 1.):
                with self.subTest(yaw=yaw, direction=direction):
                    offset = [.67, direction*.33]
                    self.assertTrue(self.candidate(direction*.2, offset, yaw=yaw))
                    self.assertFalse(self.candidate(-direction*.2, offset, yaw=yaw))

    def test_rejects_no_range_gain_or_excess_over_the_yaw_and_distance_limits(self):
        self.assertFalse(self.candidate(.2, [0., 0.], speed=0.))
        self.assertFalse(self.candidate(.2, [.67, .33], max_yaw=.04))
        self.assertFalse(self.candidate(.2, [.67, .33], dt=.05))


if __name__=='__main__':unittest.main()
