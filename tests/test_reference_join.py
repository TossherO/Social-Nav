"""DWA keeps ordered reference actions while replacing their source envelope."""
import unittest
from unittest.mock import Mock

import numpy as np

from navigation.control.dwa import DwaController
from navigation.planning.continuity import reference_envelope
from navigation.planning.planner import Planner
from perception.environment.context import fingerprint
from tests.navigation_fixtures import bundle, dwa_inputs


class ReferenceJoinTests(unittest.TestCase):
    def setUp(self):
        self.inputs=dwa_inputs()
        self.scene=bundle()
        self.req=self.inputs.req
        self.controller=DwaController(self.inputs.cfg,self.inputs.motion,self.inputs.geometry)

    def reference(self,path,*,prior=None,scene=None,request=None):
        current=self.scene if scene is None else scene
        req=self.req if request is None else request
        result=dict(status='path_found',request=req,path=np.asarray(path).tolist(),frame_id=req['frame_id'],
                    input_binding=dict(as_of=10.,clock_domain='synthetic'))
        if prior is not None:
            result['reference_continuity']=dict(source_result=prior['result']['result_binding'])
        result['result_binding']=fingerprint(result)
        return reference_envelope(result,req,current,None)

    def step(self,reference,pose,velocity=(0.,0.),*,scene=None,request=None):
        feedback=dict(self.inputs.feedback,pose=pose,velocity=velocity)
        return self.controller.command(self.req if request is None else request,
            self.scene if scene is None else scene,feedback,reference,now=10.,clock_domain='synthetic')

    def test_revalidated_route_keeps_completed_cusp_on_overlapping_reverse(self):
        self.req=dict(self.req,goal=[2.1,2.,0.])
        path=[[2.,2.,0.],[2.5,2.,0.],[2.1,2.,0.]]
        first=self.reference(path)
        self.assertEqual(self.step(first,path[0])['reference_motion']['direction'],1)
        self.assertEqual(self.step(first,path[1])['reference_motion']['direction'],-1)
        updated=self.reference(path,prior=first)
        result=self.step(updated,[2.3,2.,0.],[-.1,0.])
        self.assertEqual(result['reference_adoption'],'retained_route')
        self.assertEqual(result['verified_path_index'],1)
        self.assertLess(result['velocity'][0],0.)
        trimmed=self.reference(path[1:],prior=updated)
        result=self.step(trimmed,[2.25,2.,0.],[-.1,0.])
        self.assertEqual(result['reference_adoption'],'retained_route')
        self.assertEqual(result['verified_path_index'],0)
        self.assertEqual(result['reference_motion']['direction'],-1)
        self.assertLessEqual(result['velocity'][0],0.)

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

    def test_planner_rechecks_only_confirmed_action_boundary_from_matching_source(self):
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

    def test_revalidation_preserves_progress_in_long_rotation(self):
        self.req=dict(self.req,goal=[2.,2.,-np.pi/2])
        path=[[2.,2.,yaw] for yaw in np.linspace(0,3*np.pi/2,61)]
        first=self.reference(path)
        self.assertGreater(self.step(first,path[0])['velocity'][1],0.)
        pivot=self.step(first,[2.,2.,np.pi/2])
        self.assertGreater(pivot['verified_path_index'],0)
        renewed=self.reference(path,prior=first)
        proposed=self.step(renewed,[2.,2.,np.pi/2+.2],[0.,.1])
        self.assertEqual(proposed['reference_adoption'],'retained_route')
        self.assertEqual(proposed['verified_path_index'],pivot['verified_path_index'])
        self.assertGreater(proposed['velocity'][1],0.)

    def test_crossing_at_terminal_pose_does_not_skip_untraversed_route(self):
        self.req=dict(self.req,goal=[2.,2.,0.])
        angles=np.linspace(0.,2*np.pi,65)
        path=np.c_[2.+np.sin(angles),3.-np.cos(angles),angles]
        proposed=self.step(self.reference(path),[2.,2.,0.])
        self.assertEqual(proposed['status'],'candidate',proposed)
        self.assertFalse(proposed['approach_brake'])
        self.assertGreater(proposed['velocity'][0],0.)

    def test_displaced_rotation_connects_only_through_free_space(self):
        self.controller.settings.update(max_compute_s=.5,certification_budget_s=.4)
        self.req=dict(self.req,goal=[2.,2.,np.pi/2])
        path=[[2.,2.,0.],[2.,2.,.7],[2.,2.,np.pi/2]]
        start=[1.6,2.,0.]
        success=self.step(self.reference(path),start)
        self.assertEqual(success['reference_join'],'rotation_anchor_connection')
        self.assertGreater(success['velocity'][0],0.)
        self.assertTrue(success['reference_motion']['stop_at_cusp'])
        for occupied in (-1,100):
            with self.subTest(occupied=occupied):
                self.controller.clear()
                cells=np.zeros((60,60),np.int8);cells[20,19]=occupied
                scene=bundle(cells)
                blocked=self.step(self.reference(path,scene=scene),start,scene=scene)
                self.assertTrue(blocked.get('reference_replan_required'),blocked)
                self.assertIn(blocked['reason'],('reference_join_unknown','reference_join_occupied'))
                self.assertNotIn('candidate_count',blocked)

    def test_terminal_yaw_can_rotate_at_certified_measured_center(self):
        self.req=dict(self.req,goal=[2.2,2.,0.])
        reference=self.reference([[2.,2.,0.],[2.2,2.,0.]])
        output=self.step(reference,[2.15,2.,.3])
        self.assertEqual(output['reference_join'],'recertified_terminal_rotation')
        self.assertEqual(output['velocity'][0],0.)
        self.assertLess(output['velocity'][1],0.)

    def test_shifted_rotation_keeps_position_tolerance_and_rechecks_remaining_turn(self):
        self.req=dict(self.req,goal=[2.,2.,np.pi/2])
        reference=self.reference([[2.,2.,0.],[2.,2.,.4],[2.,2.,np.pi/2]])
        output=self.step(reference,[2.08,2.,.12])
        self.assertEqual(output['reference_join'],'recertified_rotation')
        self.assertEqual(output['velocity'][0],0.)
        self.assertGreater(output['velocity'][1],0.)
        self.assertGreater(output['certification']['reference_join_sweep_ms'],0.)

    def test_diagnostics_serialize_device_candidate_indices(self):
        self.controller.diagnostics=True
        self.controller.device_batch=Mock()
        points=np.array([[0.,2.,2.,0.],[.1,2.,2.,0.]])
        self.controller.device_batch.evaluate.return_value=([(np.float64(1),np.int64(0),points)],0,{})
        output=self.step(self.reference([[2.,2.,0.],[4.,2.,0.]]),[2.,2.,0.])
        self.assertEqual(output['status'],'candidate',output)
        self.assertEqual(output['sampling']['scores'][0]['index'],0)
        self.assertIsInstance(fingerprint(output),str)


if __name__=='__main__':unittest.main()
