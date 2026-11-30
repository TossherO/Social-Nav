"""Causal motion estimation and shared SE(2) geometry, without a trajectory solver."""
import unittest
import numpy as np
from navigation.planning.motion import load_motion_config,estimate_motion,twists,interpolate_se2
from navigation.planning.footprint import VehicleGeometry
from tests.navigation_fixtures import bundle


class MotionTests(unittest.TestCase):
    def setUp(self):
        self.motion=load_motion_config()
        self.geometry=VehicleGeometry([[-.2,-.2],[.2,-.2],[.2,.2],[-.2,.2]],np.eye(4),source='synthetic')

    def test_repeated_measured_pose_uses_current_values_and_vehicle_extrinsic(self):
        from perception.mapping_localization.context import pose_matrix

        extrinsic = np.eye(4)
        extrinsic[:3, 3] = [.3, -.1, .5]
        other = VehicleGeometry(self.geometry.footprint, extrinsic, source='synthetic')
        row = dict(position=[1., 2., 3.], quaternion_xyzw=[.5, .5, .5, .5])
        for geometry in (self.geometry, other):
            expected = geometry.pose(pose_matrix(row['position'], row['quaternion_xyzw']))
            pose = geometry.measured_pose(row)
            np.testing.assert_array_equal(pose, expected)
            pose[:] = -100.
            np.testing.assert_array_equal(geometry.measured_pose(row), expected)
        row['position'][0] += 2.
        np.testing.assert_array_equal(other.measured_pose(row), expected + [2., 0., 0.])
        row['quaternion_xyzw'] = [0., 0., 1.0004, 0.]
        with self.assertRaises(ValueError):
            other.measured_pose(row)

    def test_velocity_uses_past_valid_algorithm_poses_and_stops_at_failure(self):
        from navigation.planning.motion import reference_start_motion
        rows=[dict(stamp_s=t,health=0,session_id='test',generation=0,frame_id='odom',
            position=[t/2,0,0],quaternion_xyzw=[0,0,0,1]) for t in [9.7,9.8,9.9,10.,10.1]]
        rows[-1]['position']=[100,0,0]
        s=estimate_motion(rows,bundle(),self.geometry,self.motion)
        np.testing.assert_allclose(s['velocity'],[.5,0,0],atol=1e-9)
        self.assertEqual(s['window_s'][-1],10.)
        measured=reference_start_motion(s,bundle(),self.motion)
        self.assertEqual(measured['source_binding'],s['input_fingerprint'])
        np.testing.assert_allclose(measured['velocity_and_stopping_travel'][:2],[.5,0.])
        self.assertGreater(measured['velocity_and_stopping_travel'][2],0.)
        for invalid in (dict(s,stamp_s=10.01),dict(s,clock_domain='other'),dict(s,source='last_command'),
                        dict(s,local_identity=['other',0,'odom'])):
            self.assertIsNone(reference_start_motion(invalid,bundle(),self.motion))
        rows[2]['health']=2
        self.assertEqual(estimate_motion(rows,bundle(),self.geometry,self.motion)['status'],'unavailable')

    def test_se2_arc_has_zero_lateral_twist_and_endpoint_preserved(self):
        poses=np.array([[0.,0.,0.],[1.,1.,np.pi/2]])
        rates=twists(poses,np.array([2.]));self.assertAlmostEqual(rates[0,1],0.,places=10)
        dense,_=interpolate_se2(poses,.1,500)
        np.testing.assert_allclose(dense[-1],poses[-1],atol=1e-10)
        self.assertGreater(len(dense),20)

    def test_circle_connections_preserve_both_endpoints_and_motion_in_both_directions(self):
        from navigation.planning.curvature import connections,motion_valid
        start=np.array([0.,0.,0.]);count=0
        radius=1.1
        for goal in ([3.,1.,.4],[0.,2.,np.pi/2],[0.,0.,1.]):
            for reverse in (False,True):
                policy=dict(min_turning_radius_m=radius,allow_in_place_rotation=False,allow_reverse=reverse)
                for poses,length in connections(start,goal,radius,reverse=reverse):
                    np.testing.assert_allclose(poses[0],start,atol=1e-10)
                    np.testing.assert_allclose(poses[-1,:2],goal[:2],atol=1e-8)
                    self.assertLess(abs((poses[-1,2]-goal[2]+np.pi)%(2*np.pi)-np.pi),1e-8)
                    self.assertTrue(motion_valid(poses,policy));count+=1
        self.assertGreater(count,20)

    def test_reference_reconnects_to_a_tight_moving_arc_in_either_direction(self):
        from navigation.planning.curvature import motion_valid,reference_tails
        policy=dict(allow_in_place_rotation=True,allow_reverse=True)
        radius=.35
        angles=np.linspace(0.,1.6,17)
        for direction in (-1,1):
            reference=np.c_[direction*radius*np.sin(angles),direction*radius*(1.-np.cos(angles)),angles]
            angle=.05
            on_route=np.array([direction*radius*np.sin(angle),direction*radius*(1.-np.cos(angle)),angle])
            for offset in ([0.,0.,0.],[0.,.01,.02]):
                with self.subTest(direction=direction,offset=offset):
                    start=on_route+offset
                    tails=reference_tails(reference,start,policy)
                    path=next(tail for tail in tails if np.allclose(tail[0],start))
                    np.testing.assert_allclose(path[-1],reference[-1],atol=1e-9)
                    self.assertTrue(motion_valid(path,policy))
                    rates=twists(path,np.ones(len(path)-1))
                    self.assertTrue(np.all(direction*rates[:,0]>0.))
                    turning=abs(rates[:,2])>1e-7
                    radii=abs(rates[turning,0]/rates[turning,2])
                    self.assertGreater(len(radii),0)
                    self.assertTrue(np.all(radii<1.05),radii)
                    if not any(offset):
                        np.testing.assert_allclose(radii,radius,atol=1e-9)
