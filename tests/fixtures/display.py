"""Navigation display packets, ground layers and map views."""

import unittest

import numpy as np

from navigation.control.dwa import DwaController
from navigation.planning.continuity import reference_envelope
from navigation.planning.inputs import load_config
from navigation.planning.motion import load_motion_config
from navigation.planning.planner import Planner
from perception.visualization.navigation import display_packet

from tests.fixtures.navigation import bundle, grid, mapped_scan, request, square_vehicle_geometry, surveyed_asset


def ground_grid(z=-1.,stamp=10.):
    snapshot=grid();snapshot.metadata['stamp_s']=stamp
    snapshot.layers.update(ground_z=np.broadcast_to(np.asarray(z,np.float32),snapshot.metadata['shape']).copy(),
        ground_support=np.ones(snapshot.metadata['shape'],bool))
    return snapshot


def navigation_display_fixture():
    from perception.environment.layers import GridSnapshot, load_config as environment_config

    cells=np.zeros((60,60),np.int8);cells[49:,49:]=-1
    heights=np.full(cells.shape,-.7,np.float32);heights[49:,49:]=np.nan
    static=surveyed_asset(cells,ground_z=heights)
    transform=np.eye(4);transform[2,3]=.15
    config=dict(environment_config(),window_m=6.)
    derived=mapped_scan(static,config=config,position=(3.,3.,0.),
                        association=dict(map_from_local=transform.tolist()),
                        points=[[2.05,2.05,-.3],[2.55,2.55,-.3]])
    metadata={key:value for key,value in derived.metadata.items() if key != 'navigation_fusion'}
    raw=GridSnapshot(metadata,dict(occupancy=derived.layers['occupancy']))
    return raw,derived,static


class NavigationDisplayCase(unittest.TestCase):
    def setUp(self):
        self.cfg=load_config();self.cfg['algorithm']='hybrid_astar';self.cfg['local_replanning']['enabled']=False
        self.geometry=square_vehicle_geometry()
        self.scene=bundle();self.req=request('local',goal=[4.,2.,0.],goal_behavior='stop')
        self.row=dict(session_id='test',generation=0,frame_id='odom',health=0,stamp_s=10.,
            position=[2.,2.,-2.],quaternion_xyzw=[0,0,0,1])

    def packet(self,scene=None,req=None,static=None,geometry=None):
        scene=self.scene if scene is None else scene;req=self.req if req is None else req
        geometry=self.geometry if geometry is None else geometry
        result=Planner(self.cfg,geometry).query(req,scene=scene,asset=static,now=10.,clock_domain='synthetic')
        self.assertEqual(result['status'],'path_found',result)
        reference=reference_envelope(result,req,scene,static)
        feedback=dict(status='valid',source='synthetic',pose=geometry.pose(np.asarray(scene.record['localization']['world_from_lidar'])).tolist(),
            velocity=[0.,0.],stamp_s=10.,clock_domain='synthetic',local_identity=['test',0,'odom'])
        controller=DwaController(self.cfg,load_motion_config(),geometry,asset=static)
        proposal=controller.command(req,scene,feedback,reference,now=10.,clock_domain='synthetic')
        self.assertEqual(proposal['status'],'candidate',proposal)
        packet=display_packet(controller.result,reference,req,scene,self.row,dict(proposal=proposal),None,
            now=10.,clock_domain='synthetic',clock_rate=1.,clock_mono=0.)
        return packet
