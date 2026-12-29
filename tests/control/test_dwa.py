"""Direct-control causality, bounded actions, real braking and reference lifecycle."""

import copy
import unittest
from unittest.mock import patch

import numpy as np

from navigation.control.dwa import DwaController
from navigation.control.transit import Transit
from navigation.control.runtime import DwaNavigationControl
from navigation.control.shadow import DwaShadowController
from navigation.kinematics import motion_rates
from navigation.planning.continuity import reference_envelope
from navigation.planning.motion import twists
from navigation.planning.people import PeopleModel
from navigation.planning.planner import Planner
from navigation.planning.reference import ReferenceRuntime
from perception.environment.context import fingerprint

from tests.fixtures.navigation import FakeWorker, asset, bundle, dwa_fixture, dwa_inputs, request, scene_at
from tests.fixtures.tracking import track, tracked_scene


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

    def test_tight_arc_keeps_independent_speed_windows(self):
        for velocity in self.velocities:
            with self.subTest(velocity=velocity):
                controller=DwaController(self.cfg,self.motion,self.geometry);controller.diagnostics=True
                result=self.command(controller,velocity)
                sampling=result['sampling']
                self.assertFalse(sampling['empty_window'])
                self.assertEqual(sampling['speed'],self.motion['max_forward_mps'])
                choices=np.asarray(sampling['choices'])
                moving=choices[(choices[:,0]>0.)&(choices[:,1]>0.)]
                self.assertGreater(len(moving),0)
                self.assertLessEqual(abs(choices[:,1]).max(),self.motion['max_angular_rps']+1e-9)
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

    def test_lost_follow_stops_or_pivots_without_precise_xy_correction(self):
        from navigation.control.tracking import goal_feedback

        for yaw in (.21, .6):
            req = dict(self.req, goal=[2.13, 2., yaw], completion_policy='continuous',
                       allow_follow_goal_adjustment=False)
            result = Planner(self.cfg, self.geometry).query(req, scene=self.scene, now=10., clock_domain='synthetic')
            ref = reference_envelope(result, req, self.scene, None)
            controller = DwaController(self.cfg, self.motion, self.geometry)
            command = controller.command(req, self.scene, self.feedback, ref, now=10., clock_domain='synthetic')
            self.assertEqual(command['status'], 'candidate', command)
            self.assertEqual(command['velocity'][0], 0.)
            self.assertEqual(command['velocity'][1] > 0., yaw > .3)
            for target, reached in ((req, True), (dict(self.req, goal=req['goal']), False)):
                feedback = goal_feedback(target, self.scene, self.feedback, controller.goal_settings,
                                         now=10., clock_domain='synthetic', active=True)
                self.assertEqual(feedback['reached_xy'], reached)
                self.assertEqual(feedback['criteria_met'], reached and yaw < .3)

    def test_fixed_follow_crawls_through_last_cycle_before_stop_radius(self):
        motion=dict(self.motion,minimum_command_speeds=dict(forward_mps=.1,reverse_mps=.1,angular_rps=.2))
        req=dict(self.req,goal=[2.264,2.,0.],completion_policy='continuous',allow_follow_goal_adjustment=False)
        result=Planner(self.cfg,self.geometry).query(req,scene=self.scene,now=10.,clock_domain='synthetic')
        ref=reference_envelope(result,req,self.scene,None)
        proposal=DwaController(self.cfg,motion,self.geometry).command(
            req,self.scene,dict(self.feedback,velocity=[.1,0.]),ref,now=10.,clock_domain='synthetic',dt=.1)
        self.assertFalse(proposal['approach_brake'])
        self.assertEqual(proposal['velocity'],[.1,0.])

    def test_mapped_search_uses_local_pose_and_preserves_passage_tolerance(self):
        from navigation.control.tracking import goal_tolerances
        from navigation.planning.inputs import goal_request
        prior=asset()
        req=request('mapped',task_id='follow:person',goal=[2.2,2.,.2],goal_behavior='stop',
                    completion_policy='continuous',allow_follow_goal_adjustment=False)
        settings=self.controller.goal_settings
        self.assertEqual(goal_tolerances(req,settings)[0],.08)
        search=goal_request(dict(req,manual_follow_search=True))
        self.assertEqual(goal_tolerances(search,settings)[0],.25)
        result=Planner(self.cfg,self.geometry).query(search,scene=self.scene,asset=prior,now=10.,clock_domain='synthetic')
        ref=reference_envelope(result,search,self.scene,prior)
        command=DwaController(self.cfg,self.motion,self.geometry,asset=prior).command(
            search,self.scene,self.feedback,ref,now=10.,clock_domain='synthetic')
        self.assertEqual(command['status'],'candidate',command)
        self.assertEqual(command['velocity'],[0.,0.])

    def test_fixed_follow_approach_makes_progress_but_yields_to_person_at_goal(self):
        req = dict(self.req, goal=[3., 2., 0.], completion_policy='continuous',
                   allow_follow_goal_adjustment=False)
        motion = dict(self.motion, minimum_command_speeds=dict(forward_mps=.1, reverse_mps=.1, angular_rps=.2))
        for x in (4.2, 3.):
            scene = tracked_scene([track(x, 2.)])
            result = Planner(self.cfg, self.geometry).query(req, scene=scene, now=10., clock_domain='synthetic')
            ref = reference_envelope(result, req, scene, None)
            controller = DwaController(self.cfg, motion, self.geometry)
            command = controller.command(req, scene, dict(self.feedback, velocity=[.1, 0.]), ref,
                                         now=10., clock_domain='synthetic')
            self.assertEqual(command['status'], 'candidate', command)
            if x > 3.:
                self.assertGreater(command['velocity'][0], .1)
            else:
                self.assertEqual(command['velocity'], [0., 0.])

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

    def test_lost_follow_unknown_endpoint_uses_free_pose_facing_last_person(self):
        cells=np.zeros((60,60),np.int8)
        cells[20,40]=-1
        scene=bundle(cells)
        req=dict(self.req,task_id='follow:test',goal=[4.,2.,.35],goal_behavior='stop',
                 completion_policy='continuous',allow_follow_goal_adjustment=True,follow_face_distance_m=1.)
        result=Planner(self.cfg,self.geometry).query(req,scene=scene,now=10.,clock_domain='synthetic')
        self.assertEqual(result['status'],'path_found',result['reason'])
        adjusted=result['follow_goal_adjustment']['selected_goal']
        relative=np.array([4.+np.cos(.35),2.+np.sin(.35)])-adjusted
        self.assertGreaterEqual(np.linalg.norm(relative),1.-1e-6)
        self.assertAlmostEqual(result['path'][-1][2],np.arctan2(relative[1],relative[0]),places=4)
        ref=reference_envelope(result,req,scene,None)
        proposal=self.controller.command(req,scene,self.feedback,ref,now=10.,clock_domain='synthetic')
        self.assertEqual(proposal['status'],'candidate',proposal.get('reason'))
        np.testing.assert_allclose(self.controller.result['local_goal']['pose'],result['path'][-1])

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

    def test_braking_space_selects_a_rolling_slowdown_before_the_short_arc_is_blocked(self):
        cells = np.zeros((60, 60), np.int8)
        cells[:, 26] = 100
        feedback = dict(self.feedback, velocity=[.55, 0.], forward_motion_evidence=True)
        result = self.controller.command(self.req, bundle(cells), feedback, self.reference,
                                         now=10., clock_domain='synthetic')
        self.assertGreater(result['rejections']['braking_sweep_occupied'], 0)
        self.assertGreater(result['velocity'][0], 0.)
        self.assertLess(result['velocity'][0], .55)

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

                approaching = command(.105, .1, 9.9, reference=reference(goal_x - gear * .2, scene_at(9.9)))
                self.assertFalse(approaching['approach_brake'])
                self.assertEqual(approaching['velocity'], [gear * .1, 0.])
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

    def test_expired_computation_clears_the_previous_proposal(self):
        first=self.controller.command(self.req,self.scene,self.feedback,self.reference,now=10.,clock_domain='synthetic')
        self.assertEqual(first['status'],'candidate',first)
        self.controller.settings['max_compute_s']=1e-12
        result=self.controller.command(self.req,self.scene,self.feedback,self.reference,now=10.,clock_domain='synthetic')
        self.assertEqual(result['reason'],'certification_time_budget_exceeded')
        self.assertEqual(result['velocity'],[0.,0.]);self.assertIsNone(self.controller.result)
        self.assertIsNone(self.controller.previous);self.assertEqual(result['certification_attempts'],0)

    def test_timed_people_scoring_keeps_speed_slows_and_waits(self):
        path=np.c_[np.linspace(2.,6.,21),np.full(21,2.),np.zeros(21)]
        request=dict(self.req,goal=path[-1].tolist(),goal_behavior='pass_through')
        settings=dict(self.controller.settings,max_compute_s=1.,certification_budget_s=.5)
        # Preserve the same crossing at both horizons, then move it farther
        # ahead to check that the short horizon also offers a rolling yield.
        for horizon,x,y,v,action in ((3.,3.35,1.,1.,'slow'),(2.,3.35,1.,1.,'wait'),
                                      (2.,3.65,1.,1.,'slow'),(2.,3.35,2.7,1.,'keep'),
                                      (2.,3.35,2.,0.,'wait')):
            with self.subTest(horizon=horizon,x=x,action=action):
                settings['motion_horizon_s']=horizon
                scene=tracked_scene([track(x,y,(0.,v,0.))])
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

    def test_truncated_reference_keeps_person_ranking_without_lateral_extensions(self):
        path = [[2., 2., 0.], [3.4, 2., 0.]]
        scene = tracked_scene([track(3.35, 1., (0., 1., 0.))])
        request = dict(self.req, goal=[6., 2., 0.], goal_behavior='stop')
        result = dict(status='path_found', request=request, path=path, frame_id=request['frame_id'],
                      rolling_stage='stopping_prefix', rolling_final=False, rolling_reaches_waypoint=False,
                      input_binding=dict(as_of=scene.record['as_of'], clock_domain=scene.record['clock_domain']))
        result['result_binding'] = fingerprint(result)
        reference = reference_envelope(result, request, scene, None)
        feedback = dict(self.feedback, pose=path[0], velocity=[.45, 0.])
        proposal = self.controller.command(request, scene, feedback, reference, now=10., clock_domain='synthetic')
        self.assertEqual(proposal['status'], 'candidate', proposal)
        conflict = proposal['pedestrian_conflict']
        self.assertIn('clearance_risk_cost', conflict)
        self.assertFalse(conflict['allow_detour'])
        self.assertEqual(conflict['offset_m'], 0.)

    def test_far_person_does_not_change_velocity_or_candidate_ranking(self):
        from perception.environment.layers import load_config as environment_config
        from perception.environment.scene import assemble_scene,people_observation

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
        for result in outputs:
            self.assertEqual(result['trajectory_ranking'],'transit')
        self.assertEqual(clear['velocity'],person['velocity'])
        self.assertEqual(clear['sampling']['choices'],person['sampling']['choices'])
        def ranked(control):
            return sorted(control['sampling']['scores'],key=lambda row:(round(row['cost'],6),row['index']))

        for left,right in zip(ranked(clear),ranked(person),strict=True):
            self.assertEqual(left['index'],right['index'])
            self.assertAlmostEqual(left['cost'],right['cost'],places=6)

    def test_position_only_stop_can_restart_on_a_short_reverse_bend(self):
        # The car is just outside the stop radius. Matching the last tangent
        # would keep it stationary even though backing up reaches the goal.
        req = dict(self.req, goal=[2., 2.])
        yaw = np.linspace(-.4, 0., 10)
        path = np.c_[2. - .29 * np.sin(yaw), 2. + .29 * (np.cos(yaw) - 1.), yaw]
        result = dict(status='path_found', request=req, path=path.tolist(), frame_id=req['frame_id'],
                      input_binding=dict(as_of=10., clock_domain='synthetic'))
        result['result_binding'] = fingerprint(result)
        ref = reference_envelope(result, req, self.scene, None)
        motion = dict(self.motion, minimum_command_speeds=dict(forward_mps=.1, reverse_mps=.1, angular_rps=.2))
        controller = DwaController(self.cfg, motion, self.geometry)
        feedback = dict(self.feedback, pose=[2.04, 1.925, -.21], velocity=[0., 0.],
                        stationary_evidence=dict(position_span_m=0., yaw_span_rad=0., linear_bound_mps=0., angular_bound_rps=0.))
        proposal = controller.command(req, self.scene, feedback, ref, now=10., clock_domain='synthetic')
        self.assertEqual(proposal['status'], 'candidate', proposal)
        self.assertLess(proposal['velocity'][0], 0.)
        self.assertFalse(controller.result['task_completed'])

    def test_terminal_approach_moves_toward_clear_goal_and_yields_if_occupied(self):
        from perception.environment.layers import load_config as environment_config
        from perception.environment.scene import assemble_scene,people_observation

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
                    samples = proposal['sampling']
                    self.assertLess(samples['motion_horizon_s'], settings['motion_horizon_s'])
                    self.assertLessEqual(samples['people_risk_horizon_s'], samples['motion_horizon_s'])

    def test_risk_ignores_only_the_tail_of_the_motion_rollout(self):
        path = np.array([[2., 2., 0.], [8., 2., 0.]])
        model = PeopleModel(tracked_scene([track(3.35, 2.)]), self.cfg['people'])
        profile = Transit(path, 0., path[0], np.zeros(2), 1, .8, False, self.motion,
                          dict(self.controller.settings, people_risk_horizon_s=1.5), .08, .2, 2.)
        profile.prepare(model, self.geometry, .05, 10., True, None)
        self.assertAlmostEqual(profile.time[-1], 2.)
        self.assertAlmostEqual(profile.risk_time[-1], 1.5)
        poses = np.tile(path[0], (3, len(profile.time), 1))
        poses[1, len(profile.risk_time):, 0] = 3.35
        poses[2, len(profile.risk_time)-1:, 0] = 3.35
        risk, _, gap = profile._risk(poses)
        self.assertEqual(risk[0], risk[1])
        self.assertEqual(gap[0], gap[1])
        self.assertGreater(risk[2], risk[1])
        self.assertLess(gap[2], gap[1])

    def test_blind_approach_penalty_on_a_clear_bypass(self):
        path = np.array([[2., 2., 0.], [8., 2., 0.]])
        motion = dict(self.motion, person_detection_typical_near_m=2.)
        profile = Transit(path, 0., path[0], np.zeros(2), 1, .8, False, motion,
                          self.controller.settings, .08, .2, 2.)
        # A turn brings the pedestrian into the projected blind strip only in the tail.
        poses = np.tile(path[0], (1, len(profile.time), 1))
        poses[0, :, 0] += .25 * profile.time
        poses[0, :, 2] = np.maximum(0., profile.time - profile.time[profile.near_steps]) * .75
        for velocity, weight in (((0., 0., 0.), 0.), (None, 1.), ((.125, 0., 0.), .5), ((.4, 0., 0.), 1.)):
            model = PeopleModel(tracked_scene([track(3.2, 2.9, velocity)]), self.cfg['people'])
            for interaction in (False, True):
                profile.prepare(model, self.geometry, .05, 10., True, None, interaction=interaction)
                self.assertFalse(profile.conflict['blocking'])
                risk, blind, gap = profile._risk(poses)
                self.assertAlmostEqual(profile.blind_tail[0], weight)
                profile.visibility = 0.
                ordinary, disabled, same_gap = profile._risk(poses)
                self.assertEqual(gap[0], same_gap[0])
                self.assertEqual(risk[0], ordinary[0])
                self.assertEqual(disabled[0], 0.)
                if weight:
                    self.assertGreater(blind[0], 0.)
                else:
                    self.assertEqual(blind[0], 0.)

    def test_interaction_timed_crossing_and_passing_memory(self):
        path = np.array([[2., 2., 0.], [8., 2., 0.]])
        def prepare(person, last=None, now=10.):
            model = PeopleModel(tracked_scene([person], stamp=now), self.cfg['people'])
            p = Transit(path, 0., path[0], np.array([.8, 0.]), 1, .8, False, self.motion,
                        self.controller.settings, .08, .2, 2.)
            p.prepare(model, self.geometry, .05, now, True, None, interaction=True, encounter=last)
            return p

        p = prepare(track(3.7, .3, (0., 1., 0.)))
        self.assertGreater(p.encounter.clear, 0.)
        self.assertLess(p.encounter.pace, p.speed)
        courses, targets = p.candidates(.1, np.array([[.8, 0.], [0., 0.]]), 32)
        self.assertLessEqual(len(targets), 32)
        slow = next(i for i,c in enumerate(courses) if c.hold_s > 0. and c.speed_mps == 0.)
        self.assertEqual(courses[0].hold_s, courses[slow].hold_s)
        _, poses, _ = p.roll(courses, targets)
        self.assertLess(poses[slow, -1, 0], poses[0, -1, 0])
        crossing = prepare(track(3.2, 1.9, (0., 1., 0.))).encounter
        self.assertGreater(crossing.clear, 0.)
        # A slow diagonal in the route frame need not be a new crossing.
        # The same motion can still be a slowing, already observed crosser.
        diagonal = track(3.2, 1.9, (.2, .22, 0.), stamp=10.3)
        self.assertEqual(prepare(diagonal, None, 10.3).encounter.clear, 0.)
        self.assertGreater(prepare(diagonal, crossing, 10.3).encounter.clear, 0.)
        paused = prepare(track(3.2, 2., stamp=10.3), crossing, 10.3).encounter
        self.assertGreater(paused.clear, 0.)
        # Only measurements of the same stopped crosser advance confirmation.
        self.assertEqual(prepare(track(3.2, 2.)).encounter.clear, 0.)
        for stamp in (10.7, 11.):
            paused = prepare(track(3.2, 2., stamp=stamp), paused, stamp).encounter
            self.assertGreater(paused.clear, 0.)
        coasting = prepare(track(3.2, 2., stamp=11.), paused, 11.4).encounter
        self.assertFalse(coasting.stop_confirmed)
        bypass = prepare(track(3.2, 2., stamp=11.4), paused, 11.4)
        self.assertTrue(bypass.encounter.stop_confirmed)
        self.assertEqual(bypass.encounter.clear, 0.)
        self.assertEqual(bypass.encounter.side, -1)
        self.assertTrue(bypass.conflict['allow_detour'])
        self.assertGreater(bypass.encounter.pace, 0.)
        resumed = prepare(track(3.2, 2., (0., -1., 0.), stamp=11.5), bypass.encounter, 11.5).encounter
        self.assertGreater(resumed.clear, 0.)
        self.assertIsNone(resumed.stopped_since)
        self.assertEqual(resumed.side, 1)
        changed = prepare(track(3.2, 2., id='b', stamp=11.4), paused, 11.4).encounter
        self.assertFalse(changed.stop_confirmed)
        self.assertEqual(changed.clear, 0.)
        self.assertIsNone(prepare(track(3.2, 2., stamp=10.), paused, 10.7).encounter)
        self.assertIsNone(prepare(track(3.7, 3., (0., 1., 0.))).encounter)
        self.assertIsNone(prepare(track(3.7, 2., None)).encounter)
        first = prepare(track(5., 1.6, (-1., 0., 0.))).encounter
        self.assertEqual(first.side, 1)
        same = track(5., 2.03, (-1., 0., 0.))
        self.assertEqual(prepare(same, first).encounter.side, 1)
        other = track(5., 2.03, (-1., 0., 0.), id='other')
        self.assertEqual(prepare(other, first).encounter.side, -1)
        # Equal centre offsets can hide opposite front-end clearance.
        profile = prepare(same, first)
        poses = np.tile(path[0], (2, len(profile.time), 1))
        poses[:, 1:, 2] = np.array([.2, -.2])[:, None]
        end = np.full(2, len(profile.time) - 1)
        cost = profile.encounter.score(profile, poses, np.zeros((2, end[0])), end,
                                       np.zeros((2, 2)), np.zeros(2))
        self.assertLess(cost[0], cost[1])
        # Nearby traffic on the preferred side calls for a two-sided
        # comparison. A distant bystander should not change the choice.
        for x, single in ((4., False), (18., True)):
            model = PeopleModel(tracked_scene([same, track(x, 2.6, id='second')]), self.cfg['people'])
            profile.prepare(model, self.geometry, .05, 10., True, None, interaction=True)
            self.assertEqual(profile.encounter.oncoming, single)

    def test_splice_preserves_the_ongoing_forward_pass_when_sections_are_renumbered(self):
        old = [[2.5, 2., 0.], [2., 2., 0.], [3., 2., 0.], [4., 2., 0.]]
        controller = DwaController(self.cfg, dict(self.motion, allow_reverse=True), self.geometry)
        controller._adopt_route(dict(context_binding='task', as_of=10.,
                                     result=dict(result_binding='a', path=old)))
        controller._section = 1
        intent = object()
        controller._encounter = (('task', 1), intent)
        controller._people_plan = (('task', 1), 1., 10.)
        splice = dict(source_result='a', source_path_start_index=1, shared_pose_count=3)
        action = controller._adopt_route(dict(context_binding='task', as_of=10.1,
            result=dict(result_binding='b', path=old[1:]+[[5., 2., 0.]], rolling_splice=splice)))
        self.assertEqual(action, 'retained_route')
        self.assertEqual(controller._encounter, (('task', 0), intent))
        self.assertEqual(controller._people_plan, (('task', 0), 1., 10.))

    def test_missing_velocity_preserves_only_a_fresh_crossing_direction(self):
        request = dict(self.req, goal=[6., 2., 0.], goal_behavior='pass_through')
        self.controller.set_pedestrian_policy('interaction')
        def step(stamp, velocity):
            scene = tracked_scene([track(3.4, 2., velocity, stamp=stamp)], stamp=stamp)
            result = dict(status='path_found', request=request, path=[[2., 2., 0.], request['goal']],
                          frame_id=request['frame_id'], input_binding=dict(as_of=stamp, clock_domain='synthetic'))
            result['result_binding'] = fingerprint(result)
            ref = reference_envelope(result, request, scene, None)
            packet = self.controller.command(request, scene, dict(self.feedback, stamp_s=stamp), ref,
                                             now=stamp, clock_domain='synthetic')
            self.assertEqual(packet['status'], 'candidate', packet)
            return packet.get('pedestrian_conflict') or {}
        self.assertIn('interaction_identity', step(10., (0., 1., 0.)))
        self.assertNotIn('interaction_identity', step(10.1, None))
        self.assertEqual(self.controller._encounter[1].observed, 10.)
        self.assertGreater(step(10.2, (0., 0., 0.))['clear_s'], 0.)
        self.assertNotIn('interaction_identity', step(10.3, None))
        self.assertIsNone(self.controller._encounter[1].stopped_since)
        step(10.8, None)
        self.assertIsNone(self.controller._encounter)

    def test_interaction_can_be_disabled_and_ignores_distant_tracks(self):
        scene = tracked_scene([track(19., 10., None, id='far'), track(3.35, 1., (0., 1., 0.), id='near')])
        req = dict(self.req, goal=[6., 2., 0.], goal_behavior='pass_through')
        result = dict(status='path_found', request=req, path=[[2., 2., 0.], req['goal']],
                      frame_id=req['frame_id'], input_binding=dict(as_of=10., clock_domain='synthetic'))
        result['result_binding'] = fingerprint(result)
        reference = reference_envelope(result, req, scene, None)
        def run(policy, comfort):
            cfg = dict(self.cfg, people=dict(self.cfg['people'], comfort=comfort))
            controller = DwaController(cfg, self.motion, self.geometry)
            controller.set_pedestrian_policy(policy)
            controller.diagnostics = True
            packet = controller.command(req, scene, dict(self.feedback, velocity=[.45, 0.]),
                                        reference, now=10., clock_domain='synthetic')
            self.assertEqual(packet['status'], 'candidate', packet)
            controller.set_pedestrian_policy('transit')
            self.assertIsNone(controller._encounter)
            return packet

        baseline = run('transit', .5)
        zero = run('interaction', 0.)
        for key in ('velocity', 'sampling', 'pedestrian_conflict', 'rejections'):
            self.assertEqual(baseline[key], zero[key])
        active = run('interaction', .5)
        self.assertIn('strategy', active['pedestrian_conflict'])
        self.assertTrue(any(s['interaction_cost'] > 0. for s in active['sampling']['scores']))
        for score in active['sampling']['scores']:
            self.assertAlmostEqual(score['cost'], score['base_cost'] + score['interaction_cost'])
            self.assertEqual(score['interaction_identity'][-1], 'near')

    def test_offsets_require_an_unrestricted_segment_in_both_modes(self):
        start = np.array([2., 2., 0.])
        path = np.array([start, [7., 2., 0.]])
        model = PeopleModel(tracked_scene([track(3.6, 2.)]), self.cfg['people'])
        for interaction, allowed in [(True,True),(True,False),(False,True),(False,False)]:
            profile = Transit(path,0.,start,np.array([.45,0.]),1,.8,False,
                              self.motion,self.controller.settings,.08,.28,3.)
            profile.prepare(model,self.geometry,.05,10.,allowed,None,interaction=interaction)
            self.assertIsNotNone(profile.conflict)
            paces, targets = profile.candidates(.1,np.array([[.45,0.],[0.,0.]]),32)
            sides = {np.sign(p.offset_m) for p in paces}
            self.assertEqual(sides, {-1,0,1} if allowed else {0})
            self.assertTrue((targets==0.).all(axis=1).any())
            self.assertLessEqual(max(targets[:,0]),.45)

    def test_transit_keeps_steering_for_any_velocity_and_certifies_the_actual_prefix(self):
        from navigation.kinematics import ramp_path
        start,initial=np.array([2.,2.,0.]),np.array([0.,0.])
        path=np.array([start,[8.,2.,0.]])
        settings=self.controller.settings
        profile=Transit(path,0.,start,initial,1,.8,False,self.motion,settings,.08,.18,3.)
        window=np.array([[.6,0.],[0.,0.]])
        profile.prepare(PeopleModel(self.scene,self.cfg['people']),self.geometry,.05,10.,True,None)
        self.assertIsNone(profile.conflict)
        base,ordinary=profile.candidates(.1,window,32)
        for velocity in ((0.,-.6,0.),(.2,0.,0.),(-.4,0.,0.)):
            model=PeopleModel(tracked_scene([track(3.6,2.,velocity)]),self.cfg['people'])
            profile.prepare(model,self.geometry,.05,10.,True,None)
            self.assertIsNotNone(profile.conflict)
            courses,targets=profile.candidates(.1,window,32)
            self.assertEqual(courses,base)
            np.testing.assert_array_equal(targets,ordinary)
            self.assertEqual({np.sign(c.offset_m) for c in courses},{-1,0,1})
            self.assertTrue((targets[:,0]==.1).any())
            self.assertLessEqual(len(targets),32)
        _,poses,rates=profile.roll(courses,targets)
        for target,pose,rate in zip(targets,poses,rates):
            prefix,end=ramp_path(start,initial,target,self.motion,settings['prediction_s'],
                                 settings['prediction_s']/profile.near_steps,timed=True)
            np.testing.assert_allclose(pose[:len(prefix)],prefix[:,1:],atol=1e-12)
            np.testing.assert_allclose(rate,end,atol=1e-12)

    def test_transit_keeps_braking_and_turn_targets_when_offset_grid_does_not_fit(self):
        path=np.array([[2.,2.,0.],[8.,2.,0.]])
        settings=self.controller.settings
        profile=Transit(path,0.,path[0],np.array([.72,.2]),1,.8,False,self.motion,settings,.08,.18,3.)
        profile.prepare(PeopleModel(self.scene,self.cfg['people']),self.geometry,.05,10.,True,None)
        window=np.array([[0.,0.]]+[[v,w] for v in (.1,.3,.62,.72,.8) for w in (-.24,0.,.24)])
        courses,targets=profile.candidates(.1,window,settings['max_candidates'])
        self.assertLessEqual(len(targets),settings['max_candidates'])
        self.assertTrue(set(map(tuple,window)) <= set(map(tuple,targets)))
        offsets={(c.offset_m,c.speed_mps) for c in courses if c.offset_m}
        self.assertTrue(offsets)
        self.assertEqual(offsets,{(-offset,speed) for offset,speed in offsets})
        # The outer turn can maintain measured speed without forcing
        # acceleration. The slower left/right samples remain independent.
        outer = max(abs(c.offset_m) for c in courses)
        fast_turns = [v for c, (v, _) in zip(courses, targets)
                      if abs(c.offset_m) == outer and c.speed_mps == .8]
        np.testing.assert_allclose(fast_turns, [.72, .72])
        self.assertTrue(any(v < .72 for c, (v, _) in zip(courses, targets)
                            if 0. < abs(c.offset_m) < outer and c.speed_mps == .8))

    def test_stopping_in_a_closing_corridor_is_not_an_escape(self):
        path = np.array([[2., 2., 0.], [9., 2., 0.]])
        profile = Transit(path, 0., path[0], np.array([.7, 0.]), 1, .8, False, self.motion,
                          self.controller.settings, .08, .28, 2.)
        def score(velocity, *, stamp=10., clear=True):
            person = track(7., 2., velocity, stamp=stamp)
            model = PeopleModel(tracked_scene([person]), self.cfg['people'])
            profile.prepare(model, self.geometry, .05, 10., True, None)
            courses, commands = profile.candidates(.1, np.array([[0., 0.], [.8, 0.]]), 32)
            indices = np.arange(len(commands))
            _, poses, _ = profile.roll(courses, commands)
            costs, _ = profile.scores(poses, indices, commands, np.full(len(commands), clear),
                                      np.zeros(len(commands)), np.zeros(len(commands)))
            return np.array([profile.score_details(j, costs[j]).get('closing_corridor_cost', 0.)
                             for j in indices])
        close = score((-1., 0., 0.))
        self.assertFalse(profile.conflict['blocking'])
        self.assertGreater(close[0], close.min())
        self.assertAlmostEqual(close[0], close[1])
        self.assertGreater(score((-1., 0., 0.), clear=False).min(), close.min())
        for velocity in (None, (1., 0., 0.), (-1., 1., 0.)):
            self.assertFalse(score(velocity).any())
        self.assertFalse(score((-1., 0., 0.), stamp=9.3).any())

    def test_policy_switch_preserves_motion_and_protection(self):
        c = self.controller
        memory = c._near_people
        c.previous = np.array([.45,.23])
        c._people_plan = object()
        self.assertEqual(c.set_pedestrian_policy('interaction'),1)
        self.assertEqual(c.set_pedestrian_policy('interaction'),1)
        self.assertIs(c._near_people,memory)
        np.testing.assert_equal(c.previous,[.45,.23])
        self.assertIsNone(c._people_plan)
        with self.assertRaises(ValueError):
            c.set_pedestrian_policy('invalid')

    def test_retained_people_overflow_keeps_a_bounded_enclosing_circle(self):
        from navigation.planning.near_people import NearPeopleMemory, PersonSupport

        memory=NearPeopleMemory(self.geometry,self.motion,self.cfg['people'])
        first=PersonSupport(('tracker',0,'first'),np.array([2.,2.]),.3,10.,'measured_track')
        second=PersonSupport(('tracker',0,'second'),np.array([2.4,2.]),.3,10.,'measured_track')
        memory._remember_overflow(first)
        memory._remember_overflow(second)
        expected=memory._overflow[10.]
        self.assertAlmostEqual(expected.radius,.5)
        for _ in range(10):
            memory._remember_overflow(first)
            memory._remember_overflow(second)
        np.testing.assert_array_equal(memory._overflow[10.].xy,expected.xy)
        self.assertAlmostEqual(memory._overflow[10.].radius,expected.radius)

    def test_late_people_check_cannot_publish_a_previously_free_candidate(self):
        model=self.controller._model(self.scene);original=model.check;clock=[0.]
        def late(*args,**kwargs):
            result=original(*args,**kwargs);clock[0]+=.1;return result
        with patch('navigation.control.dwa.time.perf_counter',side_effect=lambda:clock[0]), \
                patch.object(model,'check',side_effect=late):
            result=self.controller.command(self.req,self.scene,self.feedback,self.reference,now=10.,clock_domain='synthetic')
        self.assertEqual(result['reason'],'certification_time_budget_exceeded')
        self.assertIsNone(self.controller.result);self.assertEqual(result['velocity'],[0.,0.])
        self.assertGreaterEqual(result['compute_ms'],100.)

    def test_new_thin_wall_forces_deceleration_and_never_uses_reference_as_free_space(self):
        # Faster candidates reach the wall within the prediction horizon.
        cells=np.zeros((60,60),np.int8);cells[:,24]=100;current=bundle(cells)
        f=dict(self.feedback,velocity=[.4,0.])
        r=self.controller.command(self.req,current,f,self.reference,now=10.,clock_domain='synthetic')
        self.assertEqual(r['status'],'candidate',r)
        self.assertLessEqual(r['velocity'][0],.4+1e-9)
        self.assertGreater(sum(r['rejections'].values()),0)
        self.assertEqual(current.geometry.layers['occupancy'][20,24],100)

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
        planner=Planner(self.cfg,self.geometry,require_actual_start=True)
        original=planner.query(self.req,scene=self.scene,now=10.,clock_domain='synthetic')
        tail=np.asarray(original['path']).copy();tail[0,0]+=.15
        with patch('navigation.planning.planner.reference_tails',return_value=iter([tail])):
            result=planner.query(self.req,scene=self.scene,now=10.,clock_domain='synthetic')
        self.assertEqual(result['status'],'path_found',result)
        np.testing.assert_allclose(result['path'][0],[2.,2.,0.])
        self.assertNotEqual(result.get('reference_continuity',{}).get('start_is_actual'),False)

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
            self.assertAlmostEqual(runtime.next_retry, 100.1 + runtime.settings['failure_retry_s'])
            self.assertIsNone(runtime.retry_after_observation)

    def test_stale_feedback_corruption_and_changed_goal_are_not_reused(self):
        for feedback,ref,req,now in [(self.feedback,self.reference,self.req,10.16),
                (self.feedback,self.reference,dict(self.req,goal_revision=1),10.)]:
            r=self.controller.command(req,self.scene,feedback,ref,now=now,clock_domain='synthetic')
            self.assertEqual(r['status'],'unavailable');self.assertEqual(r['velocity'],[0.,0.]);self.assertIsNone(self.controller.result)
        self.scene.geometry.layers['occupancy'][20,22]=100
        r=self.controller.command(self.req,self.scene,self.feedback,self.reference,now=10.,clock_domain='synthetic')
        self.assertEqual(r['status'],'unavailable')

    def test_safety_prediction_keeps_feedback_age_and_fixed_horizon(self):
        from navigation.safety.guard import predicted_trajectory
        settings=self.controller.safety_settings;f=dict(self.feedback,velocity=[.45,0.])
        points=predicted_trajectory(f,[.3,0.],self.motion,settings,pending=[.45,0.],observation_age_s=.07)
        np.testing.assert_allclose(points[0,1:],f['pose'])
        self.assertAlmostEqual(points[-1,0],.07+settings['prediction_s'])
        self.assertTrue(np.all(np.diff(points[:,0])>0))
        self.assertGreater(points[-1,1],points[0,1])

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
