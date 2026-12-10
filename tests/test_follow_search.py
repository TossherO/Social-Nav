"""Verify the geometric bounds of recorded search requests."""
import unittest
import numpy as np

from navigation.planning.footprint import VehicleGeometry
from navigation.search import bounds_status
from tests.navigation_fixtures import asset,bundle


class FollowSearchGeometryTests(unittest.TestCase):
    def setUp(self):
        self.geometry=VehicleGeometry([[-.2,-.2],[.2,-.2],[.2,.2],[-.2,.2]],np.eye(4),source='synthetic')

    def test_independent_search_radius_checks_current_mapped_motion(self):
        from navigation.planning.inputs import load_config
        from navigation.planning.continuity import goal_binding
        static=asset();request=dict(task_id='search',goal_revision=1,mode='mapped',frame_id='map',
            target_reference='base_link',goal=[2.5,2.,0.],map_snapshot_id='static-a',
            search_bounds=dict(anchor_xy_m=[2.,2.],radius_m=1.5,map_snapshot_id='static-a',loss_binding='loss'))
        self.assertIsNone(bounds_status(request,bundle(),static,load_config(),[[2.,2.,0.],[3.4,2.,0.]],margin=.05,geometry=self.geometry))
        self.assertEqual(bounds_status(request,bundle(),static,load_config(),[[2.,2.,0.],[3.48,2.,0.]],margin=.05,geometry=self.geometry),
                         'follow_search_radius_exceeded')
        modified=dict(request,search_bounds=dict(request['search_bounds'],radius_m=1.))
        self.assertNotEqual(goal_binding(request),goal_binding(modified))
        self.assertEqual(bounds_status(request,bundle(associated=False),static,load_config(),[[2.,2.,0.]],margin=0.,geometry=self.geometry),
                         'follow_search_map_association_invalid')

    def test_dwa_rejects_motion_outside_search_radius(self):
        from navigation.control.dwa import DwaController
        from navigation.planning.continuity import reference_envelope
        from navigation.planning.inputs import load_config
        from navigation.planning.motion import load_motion_config
        from navigation.planning.planner import Planner
        static=asset();scene=bundle();motion=load_motion_config();motion['collision_backend']='cpu'
        request=dict(task_id='search',request_id='r',goal_revision=1,mode='mapped',frame_id='map',
            target_reference='base_link',goal=[2.5,2.,0.],map_snapshot_id='static-a',
            search_bounds=dict(anchor_xy_m=[2.,2.],radius_m=.001,map_snapshot_id='static-a',loss_binding='loss'))
        feedback=dict(status='valid',source='synthetic',stamp_s=10.,clock_domain='synthetic',
                      local_identity=['test',0,'odom'],pose=[2.,2.,0.],velocity=[.2,0.])
        planning=load_config()
        searched=Planner(planning,self.geometry).query(request,scene=scene,asset=static,
                                                       now=10.,clock_domain='synthetic')
        bound=reference_envelope(searched,request,scene,static)
        controller=DwaController(planning,motion,self.geometry,asset=static)
        result=controller.command(request,scene,feedback,bound,now=10.,clock_domain='synthetic',dt=.1)
        self.assertGreater(result.get('rejections',{}).get('follow_search_radius_exceeded',0),0,result)
        self.assertEqual(result['velocity'],[0.,0.])
