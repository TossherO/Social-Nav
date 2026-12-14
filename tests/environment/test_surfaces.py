"""Ground estimation and projection onto the map."""

import unittest

import numpy as np

from perception.environment.ground import GroundTracker
from perception.environment.layers import load_config, project_evidence
from perception.environment.occupancy import OccupancyTree
from perception.environment.poses import PoseTimeline


def scalar_ground_plane(points,sensor,config):
    """Frozen scalar oracle for sampling, numeric thresholds and first-max ties."""
    delta=points-sensor
    samples=points[(np.linalg.norm(delta[:,:2],axis=1)<config['ground_fit_radius_m']) &
        (delta[:,2]<-config['ground_min_below_sensor_m']) & (delta[:,2]>-config['ground_max_below_sensor_m'])]
    if len(samples)<config['ground_min_points']:return None
    samples=samples[::max(1,int(np.ceil(len(samples)/3000)))]
    xy=np.c_[samples[:,:2],np.ones(len(samples))];random=np.random.default_rng(0);best=None
    for _ in range(40):
        index=random.choice(len(samples),3,replace=False)
        if abs(np.linalg.det(xy[index]))<1e-6:continue
        plane=np.linalg.solve(xy[index],samples[index,2])
        if np.linalg.norm(plane[:2])>np.tan(config['ground_max_slope_rad']):continue
        mask=np.abs(xy@plane-samples[:,2])<=config['ground_tolerance_m']
        if best is None or mask.sum()>best[0]:best=(int(mask.sum()),mask)
    if best is None or best[0]<max(config['ground_min_points'],len(samples)*config['ground_min_ratio']):return None
    plane=np.linalg.lstsq(xy[best[1]],samples[best[1],2],rcond=None)[0]
    return None if np.linalg.norm(plane[:2])>np.tan(config['ground_max_slope_rad']) else plane


class GroundBatchTests(unittest.TestCase):

    def test_batch_preserves_scalar_hypotheses_inliers_and_refit(self):
        from perception.environment.geometry import ground_plane
        config=load_config();rng=np.random.default_rng(30)
        for count in (29,30,60,301,3000,3001,9001):
            for dtype in (np.float32,np.float64):
                sensor=np.array([17.2,-11.8,.3],dtype=dtype)
                points=np.c_[rng.uniform(-7,7,(count,2)),rng.normal(-.85,.015,count)]
                points[:,2]+=.02*points[:,0];points[::7,2]+=.3
                points=points.astype(dtype)+sensor
                np.testing.assert_equal(ground_plane(points,sensor,config),scalar_ground_plane(points,sensor,config))


class FloorTests(unittest.TestCase):

    def test_dense_wall_returns_do_not_tilt_the_visible_floor(self):
        config=load_config();tracker=GroundTracker(config['ground_tracking'])
        x,y=np.meshgrid(np.linspace(-2,2,40),np.linspace(2.5,5.5,35))
        floor=np.c_[x.ravel(),y.ravel(),-.85+.02*x.ravel()]
        y,z=np.meshgrid(np.linspace(.5,5.5,100),np.linspace(-.75,-.21,30))
        walls=np.r_[np.c_[np.full(y.size,-1.3),y.ravel(),z.ravel()],
                    np.c_[np.full(y.size,1.3),y.ravel(),z.ravel()]]
        for _ in range(5):plane,status=tracker.fit(np.r_[floor,walls],np.zeros(3),config)
        self.assertIsNotNone(plane);self.assertAlmostEqual(tracker.reference,.85,places=2)
        self.assertAlmostEqual(plane[0],.02,places=2)

    def test_wrong_high_floor_reference_recovers_after_lower_ground_confirmation(self):
        config=load_config();tracker=GroundTracker(config['ground_tracking']);tracker.reference=.54
        x,y=np.meshgrid(np.linspace(-3,3,25),np.linspace(-3,3,25))
        floor=np.c_[x.ravel(),y.ravel(),np.full(x.size,-.85)]
        for _ in range(config['ground_tracking']['reacquire_observations']-1):
            plane,status=tracker.fit(floor,np.zeros(3),config)
            self.assertIsNone(plane);self.assertAlmostEqual(tracker.reference,.54)
            self.assertFalse(status['clear_ground_history'])
            self.assertTrue(status['history_suspended'])
        plane,status=tracker.fit(floor,np.zeros(3),config)
        self.assertIsNotNone(plane);self.assertAlmostEqual(tracker.reference,.85,places=2)
        self.assertTrue(status['reference_changed'])
        self.assertTrue(status['clear_ground_history'])
        self.assertFalse(status['history_suspended'])
        table=floor.copy();table[:,2]=-.3
        for _ in range(12):
            plane,status=tracker.fit(table,np.zeros(3),config)
            self.assertIsNone(plane);self.assertAlmostEqual(tracker.reference,.85)

    def test_floor_bootstrap_ignores_larger_table_then_tracks_partial_floor(self):
        config=load_config();tracker=GroundTracker(config['ground_tracking'])
        rng=np.random.default_rng(3)
        floor=np.c_[rng.uniform(-4,4,(900,2)),rng.normal(-.84,.003,900)]
        table=np.c_[rng.uniform(-3,3,(3000,2)),rng.normal(-.30,.003,3000)]
        for i in range(5):plane,status=tracker.fit(np.r_[floor,table],np.zeros(3),config)
        self.assertIsNotNone(plane);self.assertAlmostEqual(tracker.reference,.84,places=2)
        self.assertEqual(status['status'],'tracked')
        plane,status=tracker.fit(table,np.zeros(3),config)
        self.assertIsNone(plane);self.assertTrue(status['no_missing_cells_filled'])
        self.assertAlmostEqual(tracker.reference,.84,places=2)
        plane,status=tracker.fit(floor[:100],np.zeros(3),config)
        self.assertIsNotNone(plane)
        tilted=floor.copy();tilted[:,2]+=.15*tilted[:,0]
        plane,status=tracker.fit(tilted,np.zeros(3),config)
        self.assertIsNotNone(plane);self.assertAlmostEqual(float(plane[0]),.15,places=2)


class RegisteredEvidenceTests(unittest.TestCase):
    def test_registered_pose_requires_same_observation_and_valid_map_pose(self):
        row=dict(stamp_s=1.,stamp_ns=10**9,session_id='local',generation=0,frame_id='odom',
                 child_frame_id='lidar',health=0,position=[1,0,0],quaternion_xyzw=[0,0,0,1])
        target=dict(row,has_map_pose=True,map_position=[10,3,0],map_quaternion_xyzw=[0,0,0,1])
        timeline=PoseTimeline([row],load_config()['poses'],registered_rows=[target])
        result=timeline.at(1.,exact_ns=10**9)
        self.assertEqual(result['world_from_lidar'][0][3],10)
        self.assertEqual(result['local_from_lidar'][0][3],1)
        self.assertEqual(result['pose_source'],'same_observation_registered_map_pose')
        target['has_map_pose']=False;self.assertIsNone(timeline.at(1.,exact_ns=10**9))
        target['has_map_pose']=True;target['child_frame_id']='other'
        with self.assertRaises(ValueError):timeline.at(1.,exact_ns=10**9)
        with self.assertRaises(ValueError):PoseTimeline([row],load_config()['poses'],registered_rows=[target,target])


def height_column(*, dtype=np.float32, ground=-.87, shift=0, missing=(),
                  resolution=.1, keys=range(-8, 9), minimum=.12, maximum=1.8,
                  occupied=False, endpoint=False, supported=True, library=None):
    """Seed separate measured rays at each world voxel layer; inspect their middle."""
    config = load_config()
    config.update(resolution=resolution, min_obstacle_height_m=minimum,
                  max_height_m=maximum, voxel_ttl_s=120.)
    keys = np.asarray(keys)
    z = ((keys + shift + .5)*resolution).astype(np.float32)
    keep = ~np.isin(np.arange(len(z)), missing)
    points = np.c_[np.full(keep.sum(), 20.5*resolution),
                   np.full(keep.sum(), 1.5*resolution), z[keep]].astype(np.float32)
    origins = points.copy()
    origins[:, 0] = .5*resolution
    floor = np.full((3, 24), ground+shift*resolution, dtype)
    support = np.full(floor.shape, supported, bool)
    target = np.array([[10.5*resolution, 1.5*resolution, z[len(z)//2]]])
    tree = OccupancyTree(resolution, library=library)
    try:
        for stamp in np.arange(8)*.2+1:
            tree.update(points, [.5*resolution, 1.5*resolution, 0], [-4, -4, -4, 4, 4, 4],
                        float(stamp), config, ray_origins=origins, read=False)
        stamp = 2.4
        if occupied:
            for stamp in np.arange(6) * .2 + 3.:
                tree.update(target, [0, 0, 0], [-4, -4, -4, 4, 4, 4],
                            stamp, config, rays=False, read=False)
        endpoints = target if endpoint else np.empty((0, 3))
        reference = project_evidence(tree.snapshot(stamp), floor, support, [0, 0], config, stamp,
                                     endpoints=endpoints)
        return reference
    finally:
        tree.close()


class HeightCoverageTests(unittest.TestCase):

    def test_missing_layer_stays_unknown_including_either_end(self):
        for dtype in (np.float32, np.float64):
            for missing in ((0,), (8,), (16,), tuple(range(17))):
                with self.subTest(dtype=dtype, missing=missing):
                    layers = height_column(dtype=dtype, missing=missing)
                    self.assertAlmostEqual(layers['coverage'][1, 10], (17-len(missing))/17, places=7)
                    self.assertEqual(layers['occupancy'][1, 10], -1)

    def test_occupied_evidence_and_ground_requirements_remain_effective(self):
        for dtype in (np.float32, np.float64):
            for mode in ('occupied', 'endpoint'):
                layers = height_column(dtype=dtype, **{mode: True})
                self.assertEqual(layers['occupancy'][1, 10], 100)
            layers = height_column(dtype=dtype, supported=False)
            self.assertEqual(layers['coverage'][1, 10], 1.)
            self.assertEqual(layers['occupancy'][1, 10], -1)
            layers = height_column(dtype=dtype, ground=np.nan)
            self.assertEqual(layers['coverage'][1, 10], 0.)
            self.assertEqual(layers['occupancy'][1, 10], -1)
