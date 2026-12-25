"""Reverse motion and turns in place."""

import copy
import unittest

import numpy as np

from navigation.control.dwa import DwaController
from navigation.kinematics import turning_residual, velocity_step
from navigation.planning.continuity import reference_envelope
from navigation.planning.curvature import reference_tails
from navigation.planning.footprint import VehicleGeometry, footprint_status, swept_check
from navigation.planning.inputs import load_config
from navigation.planning.motion import load_motion_config
from navigation.planning.planner import Planner
from navigation.safety.guard import LocalSafety
from perception.environment.context import fingerprint

from tests.fixtures.navigation import bundle, dwa_inputs, grid, request


class ReverseTests(unittest.TestCase):
    def setUp(self):
        self.f = dwa_inputs()
        self.f.scene = bundle()
        self.motion=dict(self.f.motion,allow_reverse=True)
        self.cfg=copy.deepcopy(self.f.cfg);self.cfg['motion_constraints']['allow_reverse']=True
        self.request=dict(self.f.req,goal=[1.,2.,0.])
        self.reference=self.reference_for(self.request)

    def reference_for(self,request):
        result=Planner(self.cfg,self.f.geometry,require_actual_start=True).query(
            request,scene=self.f.scene,now=10.,clock_domain='synthetic')
        self.assertEqual(result['status'],'path_found',result)
        return reference_envelope(result,request,self.f.scene,None)

    def test_reverse_reference_drives_backwards_with_bounded_speed(self):
        self.assertLess(self.reference['result']['path_length_m'],1.01)
        controller=DwaController(self.cfg,self.motion,self.f.geometry)
        for v in (0.,-.1,-.25):
            feedback=dict(self.f.feedback,velocity=[v,0.])
            result=controller.command(self.request,self.f.scene,feedback,self.reference,now=10.,clock_domain='synthetic')
            self.assertEqual(result['status'],'candidate',result)
            self.assertLess(result['velocity'][0],0.)
            self.assertGreaterEqual(result['velocity'][0],-self.motion['max_reverse_mps'])
            self.assertGreaterEqual(result['velocity'][0],v-.1*self.motion['max_reverse_acceleration_mps2']-1e-12)
            self.assertEqual(result['reference_motion']['direction'],-1)
            self.assertEqual(feedback['velocity'],[v,0.])

    def test_reconnection_never_skips_a_reverse_to_forward_cusp(self):
        old=np.array([[2.,2.,0.],[1.9,2.,0.],[2.8,2.,0.]])
        start=np.array([1.99,2.,0.])
        candidates=[p for p in reference_tails(old,start,self.motion) if np.allclose(p[0],start)]
        self.assertTrue(candidates)
        for path in candidates:
            self.assertLessEqual(np.min(path[:,0]),1.9+1e-8)

    def test_planner_rechecks_retained_reverse_path_from_current_pose(self):
        from perception.environment.scene import assemble_scene
        from perception.environment.layers import load_config as environment_config
        def moved_scene(cells=None):
            g=grid(cells)
            g.metadata['association']=copy.deepcopy(self.f.scene.geometry.metadata['association'])
            pose=np.eye(4);pose[:2,3]=[1.98,2.];g.metadata['world_from_lidar']=pose.tolist()
            return assemble_scene(g,clock_domain='synthetic',settings=environment_config()['scene'])
        planner=Planner(self.cfg,self.f.geometry,require_actual_start=True)
        first=planner.query(self.request,scene=self.f.scene,now=10.,clock_domain='synthetic')
        self.assertEqual(first['status'],'path_found',first)
        scene=moved_scene()
        second=planner.query(self.request,scene=scene,now=10.,clock_domain='synthetic')
        self.assertEqual(second['status'],'path_found',second)
        self.assertTrue(second.get('reference_continuity',{}).get('start_is_actual'))
        np.testing.assert_allclose(second['path'][0],[1.98,2.,0.])
        cells=np.zeros((60,60),np.int8);cells[18:23,15]=100
        blocked=moved_scene(cells)
        third=planner.query(self.request,scene=blocked,now=10.,clock_domain='synthetic')
        if third['status']=='path_found':
            self.assertEqual(swept_check(blocked.geometry,self.f.geometry,np.asarray(third['path']),
                self.cfg['safety_margin_m'],self.cfg['max_path_samples'],prefix=False)['status'],'free')

    def test_forward_only_policy_rejects_reverse_reference(self):
        controller=DwaController(self.cfg,dict(self.motion,allow_reverse=False),self.f.geometry)
        result=controller.command(self.request,self.f.scene,self.f.feedback,self.reference,now=10.,clock_domain='synthetic')
        self.assertEqual(result['reason'],'reference_requires_reverse')

    def test_opposite_cones_brake_to_zero_before_reversing_scalar_and_batch(self):
        initial=np.array([[.1,.08],[.01,-.005],[-.1,.08],[-.01,-.005]])
        targets=np.array([[-.15,.08],[-.15,.08],[.3,.08],[.3,.08]])
        velocity=initial.copy();stopped=np.zeros(4,bool)
        for _ in range(30):
            after=velocity_step(velocity,targets,self.motion,.1)
            scalar=np.stack([velocity_step(v,t,self.motion,.1) for v,t in zip(velocity,targets)])
            np.testing.assert_allclose(after,scalar,atol=1e-14)
            self.assertTrue(np.all(turning_residual(after,self.motion)>=-1e-10))
            linear_rate=np.where(stopped,
                np.where(targets[:,0]<0.,self.motion['max_reverse_acceleration_mps2'],self.motion['max_acceleration_mps2']),
                np.where(initial[:,0]<0.,self.motion['max_reverse_deceleration_mps2'],self.motion['max_forward_deceleration_mps2']))
            angular_rate=np.where(stopped,self.motion['max_angular_acceleration_rps2'],self.motion['max_angular_deceleration_rps2'])
            self.assertTrue(np.all(abs(after-velocity)<=.1*np.c_[linear_rate,angular_rate]+1e-12))
            self.assertTrue(np.all((after[:,0]*initial[:,0]>=0)|stopped))
            stopped|=(abs(after)<1e-12).all(1);velocity=after
        self.assertTrue(stopped.all());np.testing.assert_allclose(velocity,targets,atol=1e-12)

    def test_cusp_stops_before_tracking_reverse_section(self):
        request=dict(self.f.req,goal=[2.1,2.,0.]);reference=self.reference_for(request)
        result=copy.deepcopy(reference['result']);result['path']=[[2.,2.,0.],[2.5,2.,0.],[2.1,2.,0.]]
        result.pop('result_binding');result['result_binding']=fingerprint(result)
        reference=reference_envelope(result,request,self.f.scene,None)
        controller=DwaController(self.cfg,self.motion,self.f.geometry)
        a=controller.command(request,self.f.scene,self.f.feedback,reference,now=10.,clock_domain='synthetic')
        self.assertEqual(a['reference_motion'],dict(direction=1,section=0,stop_at_cusp=True))
        moving=dict(self.f.feedback,pose=[2.5,2.,0.],velocity=[.1,0.])
        b=controller.command(request,self.f.scene,moving,reference,now=10.,clock_domain='synthetic')
        self.assertEqual(b['status'],'candidate',b);self.assertEqual(b['velocity'],[0.,0.])
        self.assertTrue(b['reference_motion']['stop_at_cusp'])
        c=controller.command(request,self.f.scene,dict(moving,velocity=[0.,0.]),reference,now=10.,clock_domain='synthetic')
        self.assertEqual(c['status'],'candidate',c);self.assertLess(c['velocity'][0],0.)
        self.assertEqual(c['reference_motion'],dict(direction=-1,section=1,stop_at_cusp=False))

    def test_independent_safety_requires_rear_sweep_to_be_free(self):
        feedback=dict(self.f.feedback,velocity=[-.2,0.])
        for value in (0,-1,100):
            cells=np.zeros((60,60),np.int8);cells[18:23,17]=value;scene=bundle(cells)
            guard=LocalSafety(self.f.geometry,self.motion,self.cfg['safety_margin_m'],shadow=True)
            proposal=dict(status='candidate',control_mode='dwa',velocity=[-.2,0.],trajectory_as_of=10.,
                request_binding=fingerprint(self.request),scene_binding=scene.record['input_fingerprint'],trajectory_binding='synthetic')
            result=guard.gate(proposal,self.request,scene,feedback,now=10.,clock_domain='synthetic',dt=.1)
            self.assertEqual(result['state'],'allowed' if value==0 else 'stop_request',result)
            if value:self.assertIn(result['reason'],('motion_sweep_unknown','motion_sweep_occupied'))

    def test_reverse_gpu_matches_cpu_including_opposite_pending_command(self):
        import torch
        if not torch.cuda.is_available():self.skipTest('CUDA unavailable')
        from perception.environment.device import DeviceGridSnapshot
        from navigation.control.device import DeviceDwaBatch
        batch=DeviceDwaBatch();batch.bind(DeviceGridSnapshot.seal(self.f.scene.geometry.metadata,
            {k:torch.tensor(v,device='cuda') for k,v in self.f.scene.geometry.layers.items()}))
        self.motion['minimum_command_speeds']=dict(forward_mps=.1,reverse_mps=.1,angular_rps=.2)
        for velocity,pending in (([0.,0.],None),([-.15,-.08],None),([.01,.005],[-.15,.08])):
            feedback=dict(self.f.feedback,velocity=velocity)
            cpu=DwaController(self.cfg,self.motion,self.f.geometry)
            gpu=DwaController(self.cfg,self.motion,self.f.geometry,device_batch=batch)
            a=cpu.command(self.request,self.f.scene,feedback,self.reference,now=10.,clock_domain='synthetic',pending=pending)
            with torch.cuda.stream(torch.cuda.Stream(priority=-1)):
                b=gpu.command(self.request,self.f.scene,feedback,self.reference,now=10.,clock_domain='synthetic',pending=pending)
            self.assertEqual(a['status'],'candidate',a);self.assertEqual(a['status'],b['status'],b)
            np.testing.assert_allclose(a['velocity'],b['velocity'],atol=1e-10)
            np.testing.assert_allclose(cpu.result['trajectory']['points'],gpu.result['trajectory']['points'],atol=1e-10)


class RotationTests(unittest.TestCase):
    def setUp(self):
        self.cfg=load_config();self.cfg['algorithm']='hybrid_astar'
        self.motion=load_motion_config()
        self.geometry=VehicleGeometry([[-.45,-.2],[.45,-.2],[.45,.2],[-.45,.2]],np.eye(4),source='synthetic')
        self.scene=bundle();self.req=request('local',goal=[2.,2.,np.pi/2],goal_behavior='stop')
        self.feedback=dict(status='valid',source='synthetic_plant',pose=[2.,2.,0.],velocity=[0.,0.],stamp_s=10.,
                           clock_domain='synthetic',local_identity=['test',0,'odom'])

    def reference(self):
        result=Planner(self.cfg,self.geometry,require_actual_start=True).query(self.req,scene=self.scene,now=10.,clock_domain='synthetic')
        self.assertEqual(result['status'],'path_found',result)
        return reference_envelope(result,self.req,self.scene,None)

    def test_native_same_position_goal_rotates_without_translation(self):
        ref=self.reference();path=np.asarray(ref['result']['path'])
        np.testing.assert_allclose(path[:,:2],np.broadcast_to([2.,2.],path[:,:2].shape))
        self.assertAlmostEqual(path[-1,2],np.pi/2)
        self.assertEqual(swept_check(self.scene.geometry,self.geometry,path,.05,10000)['status'],'free')

    def test_dwa_and_safety_allow_bounded_zero_linear_command(self):
        controller=DwaController(self.cfg,self.motion,self.geometry)
        result=controller.command(self.req,self.scene,self.feedback,self.reference(),now=10.,clock_domain='synthetic')
        self.assertEqual(result['status'],'candidate',result)
        self.assertEqual(result['velocity'][0],0.);self.assertGreater(result['velocity'][1],0.)
        self.assertLessEqual(result['velocity'][1],self.motion['max_angular_acceleration_rps2']*.1+1e-9)
        gate=LocalSafety(self.geometry,self.motion,.05,simulation=True)
        allowed=gate.gate(result,self.req,self.scene,self.feedback,now=10.,clock_domain='synthetic',dt=.1)
        self.assertEqual(allowed['state'],'allowed',allowed)
        self.assertFalse(allowed['executable'])

    def test_startup_rotation_is_a_scored_and_checked_candidate(self):
        motion=dict(self.motion,minimum_command_speeds=dict(forward_mps=.1,reverse_mps=.1,angular_rps=.2))
        controller=DwaController(self.cfg,motion,self.geometry);controller.diagnostics=True
        feedback=dict(self.feedback,stationary_evidence=dict(position_span_m=0.,yaw_span_rad=0.,linear_bound_mps=0.,angular_bound_rps=0.))
        result=controller.command(self.req,self.scene,feedback,self.reference(),now=10.,clock_domain='synthetic')
        self.assertEqual(result['status'],'candidate',result)
        self.assertIn([0.,.2],result['sampling']['choices'])
        self.assertGreater(result['velocity'][1],.2)
        self.assertLessEqual(result['velocity'][1],.2 + .5 * motion['max_angular_acceleration_rps2'] + 1e-9)
        checked=LocalSafety(self.geometry,motion,.05,simulation=True).gate(
            result,self.req,self.scene,feedback,now=10.,clock_domain='synthetic',dt=.1)
        self.assertEqual(checked['state'],'allowed',checked)
        self.assertEqual(checked['velocity'],result['velocity'])

    def test_unknown_between_free_endpoint_footprints_blocks_rotation(self):
        cells=np.zeros((60,60),np.int8);cells[23,23]=-1
        scene=bundle(cells);a=[2.,2.,0.];b=[2.,2.,np.pi/2]
        self.assertEqual(footprint_status(scene.geometry,self.geometry,a,0.),'free')
        self.assertEqual(footprint_status(scene.geometry,self.geometry,b,0.),'free')
        check=swept_check(scene.geometry,self.geometry,np.array([a,b]),0.,10000)
        self.assertEqual(check['status'],'unknown',check)

    def test_delayed_feedback_simulation_reaches_yaw_then_stops(self):
        from simulation.engine import run, settings
        from simulation.scenarios import Scenario

        planning, _, _ = settings()
        case = Scenario('rotation', 'rotation', (), goal=(2., 4., np.pi/2), acceleration_scale=.75)
        result = run(case, planning, self.motion, self.geometry, 15., execution_checks=False)
        self.assertEqual(result['outcome'], 'arrived', result['safety_reasons'])
        np.testing.assert_allclose(result['final_pose'][:2], [2., 4.], atol=1e-10)

    def test_gpu_rotation_matches_cpu_decision_and_trajectory(self):
        import torch
        if not torch.cuda.is_available():self.skipTest('CUDA unavailable')
        from perception.environment.device import DeviceGridSnapshot
        from navigation.control.device import DeviceDwaBatch
        ref=self.reference()
        batch=DeviceDwaBatch();batch.bind(DeviceGridSnapshot.seal(self.scene.geometry.metadata,
            {k:torch.tensor(v,device='cuda') for k,v in self.scene.geometry.layers.items()}))
        for enabled in (False,True):
            motion=dict(self.motion);feedback=dict(self.feedback)
            if enabled:
                motion['minimum_command_speeds']=dict(forward_mps=.1,reverse_mps=.1,angular_rps=.2)
                feedback['stationary_evidence']=dict(position_span_m=0.,yaw_span_rad=0.,linear_bound_mps=0.,angular_bound_rps=0.)
            cpu=DwaController(self.cfg,motion,self.geometry)
            gpu=DwaController(self.cfg,motion,self.geometry,device_batch=batch)
            a=cpu.command(self.req,self.scene,feedback,ref,now=10.,clock_domain='synthetic')
            b=gpu.command(self.req,self.scene,feedback,ref,now=10.,clock_domain='synthetic')
            self.assertEqual(a['status'],'candidate',a);self.assertEqual(b['status'],'candidate',b)
            np.testing.assert_allclose(a['velocity'],b['velocity'],atol=1e-10)
            np.testing.assert_allclose(cpu.result['trajectory']['points'],gpu.result['trajectory']['points'],atol=1e-9)
