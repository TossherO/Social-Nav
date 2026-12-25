"""DWA keeps ordered reference actions while replacing their source envelope."""

import unittest
from unittest.mock import Mock, patch

import numpy as np

from navigation.control.dwa import DwaController
from navigation.planning.continuity import reference_envelope
from navigation.planning.planner import Planner
from perception.environment.context import fingerprint

from tests.fixtures.navigation import bundle, dwa_inputs


class ReferenceJoinTests(unittest.TestCase):
    def setUp(self):
        self.inputs=dwa_inputs()
        self.scene=bundle()
        self.req=self.inputs.req
        self.controller=DwaController(self.inputs.cfg,self.inputs.motion,self.inputs.geometry)

    def reference(self,path,*,prior=None,request=None):
        req=self.req if request is None else request
        result=dict(status='path_found',request=req,path=np.asarray(path).tolist(),frame_id=req['frame_id'],
                    input_binding=dict(as_of=10.,clock_domain='synthetic'))
        if prior is not None:
            result['reference_continuity']=dict(source_result=prior['result']['result_binding'])
        result['result_binding']=fingerprint(result)
        return reference_envelope(result,req,self.scene,None)

    def step(self,reference,pose,velocity=(0.,0.),*,request=None,now=10.):
        feedback=dict(self.inputs.feedback,pose=pose,velocity=velocity,stamp_s=now)
        return self.controller.command(self.req if request is None else request,
            self.scene,feedback,reference,now=now,clock_domain='synthetic')

    def test_final_pivot_turns_to_goal_instead_of_realigning_translation(self):
        self.req=dict(self.req,goal=[2.2,2.,1.5],goal_behavior='stop')
        reference=self.reference([[2.,2.,0.],[2.2,2.,0.],self.req['goal']])
        output=self.step(reference,[2.16,2.,.3])
        self.assertEqual(output.get('reference_join'),'recertified_terminal_rotation',output)
        self.assertEqual(output['velocity'][0],0.)
        self.assertGreater(output['velocity'][1],0.)

    def test_moving_projection_rechecks_full_gap(self):
        self.req=dict(self.req,goal=[5.,2.,0.])
        reference=self.reference([[2.,2.,0.],self.req['goal']])
        self.assertEqual(self.step(reference,[2.,2.,0.],[.4,0.])['status'],'candidate')
        result=self.step(reference,[2.1,2.261,.236],[.4,0.])
        self.assertEqual(result.get('reference_join'),'recertified_projection',result)
        self.controller.sweep.check=Mock(return_value=dict(status='occupied'))
        blocked=self.step(reference,[2.14,2.261,.236],[.4,0.])
        self.assertEqual(blocked['velocity'],[0.,0.])
        self.assertTrue(self.controller.sweep.check.called)

    def test_moving_projection_tightens_gradually_near_stop(self):
        for remaining,offset,project in ((1.59,.081,True),(1.2,.16,True),(1.2,.22,False),(.79,.081,False)):
            with self.subTest(remaining=remaining,offset=offset):
                self.controller.clear()
                self.req=dict(self.req,goal=[2.06+remaining,2.,0.])
                reference=self.reference([[2.,2.,0.],self.req['goal']])
                self.step(reference,[2.,2.,0.],[.4,0.])
                result=self.step(reference,[2.06,2.+offset,0.],[.4,0.])
                self.assertEqual(result.get('reference_join')=='recertified_projection',project)
                if project:
                    self.assertGreater(result['velocity'][0],.3)

    def test_blocked_handoff_does_not_consume_route_section(self):
        self.req=dict(self.req,goal=[2.,4.,np.pi/2])
        reference=self.reference([[2.4,2.,0.],[2.,2.,0.],[2.,2.,np.pi/2],self.req['goal']])
        self.step(reference,[2.3,2.,0.],[-.1,0.])
        with patch.object(self.controller,'_reference_join',side_effect=ValueError('reference_join_rotation_occupied')):
            blocked=self.step(reference,[2.1,2.,0.])
        self.assertTrue(blocked['reference_replan_required'])
        self.assertEqual(blocked['velocity'],[0.,0.])
        self.assertEqual(self.controller._section,0)
        recovered=self.step(reference,[2.1,2.,0.])
        self.assertEqual(recovered['section_handoff']['status'],'joined')
        self.assertEqual(recovered['reference_motion']['section'],1)
        self.assertGreater(recovered['velocity'][1],0.)

    def test_source_lineage_cannot_remove_unfinished_action_or_cross_task(self):
        self.req=dict(self.req,goal=[2.1,2.,0.])
        path=[[2.,2.,0.],[2.5,2.,0.],[2.1,2.,0.]]
        first=self.reference(path)
        self.step(first,path[0])
        dropped=self.reference(path[1:],prior=first)
        blocked=self.step(dropped,[2.3,2.,0.],[.1,0.])
        self.assertEqual(blocked['reason'],'reference_join_unfinished_action')
        self.assertTrue(blocked['reference_replan_required'])
        other=dict(self.req,task_id='other')
        fresh=self.reference(path,prior=first,request=other)
        output=self.step(fresh,path[0],request=other)
        self.assertEqual(output['reference_adoption'],'new_route')
        self.assertEqual(output['reference_motion']['direction'],1)

    def test_translation_cursor_tracks_measured_edge_in_original_reference(self):
        path=[[x,2.,0.] for x in (2.,2.1,2.1,2.2,2.3,2.4,2.5,3.,4.)]
        reference=self.reference(path)
        for x,expected in ((2.02,0),(2.14,1),(2.25,3),(2.35,4)):
            output=self.step(reference,[x,2.,0.],[.2,0.])
            self.assertEqual(output['status'],'candidate',output)
            self.assertEqual(output['verified_path_index'],expected)
        # Extrapolating from 2.39 to 2.41 m must not confirm crossing 2.40 m.
        feedback=dict(self.inputs.feedback,pose=[2.39,2.,0.],velocity=[.2,0.],stamp_s=10.)
        next_step=self.controller.command(self.req,self.scene,feedback,reference,now=10.1,clock_domain='synthetic')
        self.assertEqual(next_step['verified_path_index'],4,next_step)

    def test_planner_rejects_stale_or_spatially_inconsistent_translation_cursor(self):
        self.req=dict(self.req,goal=[2.1,2.,0.])
        path=[[2.,2.,0.],[2.3,2.,0.],[2.5,2.,0.],[2.1,2.,0.]]
        previous=self.reference(path);binding=previous['result']['result_binding']
        for source,index,expected in ((binding,2,2),(binding,1,0),('obsolete',2,0)):
            with self.subTest(source=source,index=index):
                planner=Planner(self.inputs.cfg,self.inputs.geometry,require_actual_start=True,retain_reference_prefix=True)
                planner._previous_reference=dict(context=previous['context_binding'],path=path,source_result=binding,
                    origin_result=binding,origin_as_of=10.,verified_as_of=10.)
                updated=planner.query(self.req,scene=self.scene,now=10.,clock_domain='synthetic',
                    verified_reference_cursor=dict(result_binding=source,path_index=index))
                self.assertEqual(updated['status'],'path_found',updated)
                self.assertEqual(updated['path'],path[expected:])
                self.assertEqual(updated['reference_continuity']['source_path_start_index'],expected)
                self.assertEqual(updated['current_path_valid'],expected==0)

    def test_crossing_at_terminal_pose_does_not_skip_untraversed_route(self):
        self.req=dict(self.req,goal=[2.,2.,0.])
        angles=np.linspace(0.,2*np.pi,65)
        path=np.c_[2.+np.sin(angles),3.-np.cos(angles),angles]
        proposed=self.step(self.reference(path),[2.,2.,0.])
        self.assertEqual(proposed['status'],'candidate',proposed)
        self.assertFalse(proposed['approach_brake'])
        self.assertGreater(proposed['velocity'][0],0.)

    def test_terminal_yaw_can_rotate_at_certified_measured_center(self):
        self.req=dict(self.req,goal=[2.2,2.,0.])
        reference=self.reference([[2.,2.,0.],[2.2,2.,0.]])
        output=self.step(reference,[2.15,2.,.3])
        self.assertEqual(output['reference_join'],'recertified_terminal_rotation')
        self.assertEqual(output['velocity'][0],0.)
        self.assertLess(output['velocity'][1],0.)

    def test_terminal_offset_requires_free_projection_or_feasible_connector(self):
        motion=dict(self.inputs.motion,allow_in_place_rotation=False,min_turning_radius_m=1.)
        self.controller=DwaController(self.inputs.cfg,motion,self.inputs.geometry)
        self.req=dict(self.req,goal=[2.25,2.,0.])
        reference=self.reference([[2.,2.,0.],self.req['goal']])
        original=self.controller.sweep.check
        for offset,state,reason in ((.054,'unknown','reference_join_unknown'),
                                    (.054,'occupied','reference_join_occupied'),
                                    (.12,'free','reference_join_no_short_connection')):
            with self.subTest(offset=offset,state=state):
                self.controller.clear()
                self.controller.sweep.check=original
                self.assertEqual(self.step(reference,[2.,2.,0.])['status'],'candidate')
                self.controller.sweep.check=Mock(return_value=dict(status=state))
                output=self.step(reference,[2.02,2.+offset,0.],[.1,0.])
                self.assertEqual(output['reason'],reason,output)
                self.assertEqual(output['velocity'],[0.,0.])
                self.assertTrue(output['reference_replan_required'])
                self.assertEqual(self.controller.sweep.check.call_count,int(state!='free'))

    def test_terminal_offset_can_rejoin_through_a_certified_arc(self):
        from navigation.kinematics import advance

        motion=dict(self.inputs.motion,allow_in_place_rotation=False,min_turning_radius_m=1.)
        self.controller=DwaController(self.inputs.cfg,motion,self.inputs.geometry)
        self.req=dict(self.req,goal=[2.5,2.,0.])
        reference=self.reference([[2.,2.,0.],self.req['goal']])
        start=advance(self.req['goal'],[-.5,.5],1.).tolist()
        tolerance=self.controller.goal_settings['goal_position_tolerance_m']
        original=self.controller.sweep.check
        for state in ('free','unknown','occupied'):
            with self.subTest(state=state):
                self.controller.clear()
                checked=[]

                def check_connector(grid,geometry,poses,*args,**kwargs):
                    if (np.allclose(poses[0],start) and
                            np.linalg.norm(poses[-1,:2]-poses[0,:2])>tolerance):
                        checked.append(poses)
                        if state!='free':return dict(status=state)
                    return original(grid,geometry,poses,*args,**kwargs)

                with patch.object(self.controller.sweep,'check',side_effect=check_connector):
                    output=self.step(reference,start,[.1,-.1])
                self.assertTrue(checked)
                if state=='free':
                    self.assertEqual(output['status'],'candidate',output)
                    self.assertEqual(output['reference_join'],'translation_connection')
                    self.assertGreater(output['reference_join_distance_m'],tolerance)
                else:
                    self.assertNotEqual(output.get('reference_join'),'translation_connection')
                    self.assertEqual(output['velocity'],[0.,0.])
                    self.assertTrue(output['reference_replan_required'])

    def terminal_arc(self, gear, sign, *, angle=.24, angular_acceleration=.4):
        motion = dict(self.inputs.motion, allow_in_place_rotation=True, allow_reverse=True,
                      max_acceleration_mps2=.30, max_forward_deceleration_mps2=1.,
                      max_reverse_acceleration_mps2=.10, max_reverse_deceleration_mps2=.50,
                      max_angular_acceleration_rps2=angular_acceleration, max_angular_deceleration_rps2=1.,
                      minimum_command_speeds=dict(forward_mps=.1, reverse_mps=.1, angular_rps=.2))
        self.controller = DwaController(self.inputs.cfg, motion, self.inputs.geometry)
        angles = np.linspace(0., angle, 7)
        # At 0.24 rad the arc ends just beyond the arrival radius, where
        # translation must brake while the requested heading is still ahead.
        radius = 1.06*self.controller.goal_settings['goal_position_tolerance_m']/.24
        path = np.c_[2.+gear*radius*np.sin(angles), 2.+gear*sign*radius*(1.-np.cos(angles)), sign*angles]
        self.req = dict(self.req, goal=path[-1].tolist())
        return self.reference(path), [2., 2., -sign*.10], [gear*.16, sign*.20]

    def test_oriented_approach_brakes_translation_while_finishing_a_turn(self):
        from navigation.kinematics import velocity_step

        for gear in (1, -1):
            for sign in (1, -1):
                with self.subTest(gear=gear, turn=sign):
                    reference, pose, initial = self.terminal_arc(gear, sign)
                    result = self.step(reference, pose, initial)
                    self.assertEqual(result['status'], 'candidate', result)
                    self.assertTrue(result['approach_brake'])
                    v, w = result['velocity']
                    self.assertEqual(v, 0.)
                    self.assertGreater(sign*w, 0.)
                    # The shared actuator ramp must still shed speed at least as
                    # fast as the full stop, including when backing into a turn.
                    commanded = straight_stop = initial
                    for _ in range(10):
                        commanded = velocity_step(commanded, [v, w], self.controller.motion, .05)
                        straight_stop = velocity_step(straight_stop, [0., 0.], self.controller.motion, .05)
                        self.assertLessEqual(abs(commanded[0]), abs(straight_stop[0])+1e-8)

    def test_terminal_steering_stops_if_full_turn_sweep_hits_unknown(self):
        reference, pose, initial = self.terminal_arc(1, 1)
        original = self.controller.sweep.check
        def limited_space(grid, geometry, poses, *args, **kwargs):
            if np.max(poses[:, 2])-pose[2] > .12:
                return dict(status='unknown')
            return original(grid, geometry, poses, *args, **kwargs)
        self.controller.sweep.check = limited_space
        result = self.step(reference, pose, initial)
        self.assertEqual(result['status'], 'candidate', result)
        self.assertGreater(result['rejections'].get('sweep_unknown', 0), 0)
        self.assertEqual(result['velocity'], [0., 0.])

    def test_terminal_approach_and_braking_match_on_cpu_and_gpu(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest('CUDA unavailable')
        from navigation.control.device import DeviceDwaBatch
        from perception.environment.device import DeviceGridSnapshot

        batch = DeviceDwaBatch()
        batch.bind(DeviceGridSnapshot.seal(self.scene.geometry.metadata,
            {key: torch.tensor(value, device='cuda') for key, value in self.scene.geometry.layers.items()}))
        for angle in (.5, .24):
            ref, pose, initial = self.terminal_arc(1, 1, angle=angle)
            expected = self.step(ref, pose, initial)
            cpu_path = self.controller.result['trajectory']['points']
            self.controller = DwaController(self.inputs.cfg, self.controller.motion, self.inputs.geometry, device_batch=batch)
            observed = self.step(ref, pose, initial)
            self.assertEqual(observed['status'], 'candidate', observed)
            self.assertEqual(observed['approach_brake'], angle == .24)
            np.testing.assert_allclose(observed['velocity'], expected['velocity'], atol=1e-10)
            np.testing.assert_allclose(self.controller.result['trajectory']['points'], cpu_path, atol=1e-9)

    def test_stalled_rotation_anchor_requests_fresh_reference_after_two_zero_targets(self):
        self.req=dict(self.req,goal=[2.,2.,.3])
        reference=self.reference([[2.,2.,0.],[2.,2.,.15],self.req['goal']])
        motion=dict(self.inputs.motion,minimum_command_speeds=dict(forward_mps=.1,reverse_mps=.1,angular_rps=.2))
        self.controller=DwaController(self.inputs.cfg,motion,self.inputs.geometry)
        outside=[1.87,2.,-.1]
        for label,pose,velocity,reason in (
            ('stalled',outside,(0.,0.),'reference_join_stalled_at_rest'),
            ('still rotating',outside,(0.,-.05),None),
            ('within goal tolerance',[1.94,2.,.25],(0.,0.),None),
        ):
            with self.subTest(label=label):
                self.controller.clear()
                first=self.step(reference,pose,velocity)
                self.assertEqual(first['status'],'candidate',first)
                self.assertEqual(first['velocity'],[0.,0.])
                self.assertFalse(first.get('reference_replan_required',False))
                if pose==outside:
                    self.assertEqual(first['reference_join'],'rotation_anchor_connection')
                    self.assertFalse(first['approach_brake'])
                    self.assertGreater(first['candidate_count'],1)
                updated=self.reference(reference['result']['path'],prior=reference)
                second=self.step(updated,pose,velocity,now=10.1)
                self.assertEqual(second['velocity'],[0.,0.])
                self.assertEqual(second['reason'],reason,second)
                self.assertEqual(second['status'],'unavailable' if reason else 'candidate',second)
                self.assertEqual(second.get('reference_replan_required',False),reason is not None)
                self.assertEqual(second['reference_binding'],updated['binding'])
