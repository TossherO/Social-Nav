"""Dynamic occupancy and tracked pedestrians in navigation maps."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from navigation.planning.inputs import load_config as planning_config
from navigation.planning.people import PeopleModel
from perception.environment.dynamic import people_boxes
from perception.environment.flat_map import FlatMapEnvironment
from perception.environment.fusion import fuse_scans
from perception.environment.layers import load_config
from perception.environment.maps import static_geometry
from perception.environment.occupancy import OccupancyTree
from perception.environment.person_objects import observed_objects
from perception.environment.poses import PoseTimeline
from perception.environment.scans import ScanJournal
from perception.environment.scene import assemble_scene, people_observation

from tests.fixtures.flat_map import flat_asset, person_scan, update
from tests.fixtures.scenes import observation
from tests.fixtures.tracking import object_scene, track


class DynamicTests(unittest.TestCase):

    def setUp(self):
        self.config = load_config()

    def test_masks_require_current_observed_confirmed_people_and_same_clock_lifecycle(self):
        select = lambda row:people_boxes(row, 10., ('local', 0), 'odom', self.config['dynamic'], clock_domain='synthetic')
        first_hit = observation(10.)
        first_hit['tracks'][0]['hits'] = 1
        self.assertEqual(len(select(first_hit)[0]), 1)
        for changes in (dict(stamp_s=10.1), dict(stamp_s=9.), dict(health='degraded'),
                        dict(clock_domain='other'), dict(localization_binding=dict(session_id='other'))):
            row = observation(10.); row.update(changes)
            self.assertEqual(len(select(row)[0]), 0)
        for changes in (dict(state='predicted'), dict(confirmed=False), dict(hits=0),
                        dict(box=[1.5, 0, 0, 1.2, 1.2, 1.8, 0, -.1])):
            row = observation(10.); row['tracks'][0].update(changes)
            self.assertEqual(len(select(row)[0]), 0)

    def test_removed_person_return_keeps_only_the_visible_ray_prefix(self):
        tree = OccupancyTree(.1); self.addCleanup(tree.close)
        cloud = np.array([[1.05, 0, .25]], np.float32)
        voxels = tree.update(cloud, [0, 0, .25], [-3, -3, -3, 3, 3, 3], 1., self.config,
            transient_mask=[True], transient_ttl=.8, omit_transient=True)
        self.assertGreater(len(voxels), 0)
        self.assertFalse((voxels[:, 3] >= self.config['occupied_probability']).any())
        self.assertTrue((voxels[:, 0] < 1.05).all())
        self.assertFalse((voxels[:, 0] > 1.05).any())

    def test_local_people_stay_occupied_then_expire_without_erasing_static_hits(self):
        tree = OccupancyTree(.1); self.addCleanup(tree.close)
        bounds = [-3, -3, -3, 3, 3, 3]
        cloud = np.array([[1.05, 0, .25], [2.05, 0, .25]], np.float32)
        voxels = tree.update(cloud, [0, 0, .25], bounds, 1., self.config, rays=False,
            transient_mask=[True, False], transient_ttl=.8)
        self.assertEqual(int((voxels[:, 3] >= self.config['occupied_probability']).sum()), 2)
        voxels = tree.update(np.empty((0, 3)), [0, 0, .25], bounds, 2., self.config, rays=False,
            transient_mask=np.zeros(0, bool), transient_ttl=.8)
        self.assertEqual(len(voxels), 1)
        self.assertGreater(voxels[0, 0], 2.)

    def test_static_free_votes_require_time_separation_and_stop_before_returns(self):
        tree = OccupancyTree(.1); self.addCleanup(tree.close)
        tree.enable_static_review(.5, .2)
        bounds = [-3, -3, -3, 3, 3, 3]
        cloud = np.repeat([[2.05, .05, .55]], 50, axis=0).astype(np.float32)
        query = np.array([[1.05, .05, .55], [1.95, .05, .55], [2.05, .05, .55], [2.55, .05, .55]])
        for stamp in (1., 1.1, 1.2):
            tree.update(cloud, [0, .05, .55], bounds, stamp, self.config, read=False)
        np.testing.assert_array_equal(tree.static_votes(query), [[0, 1], [0, 0], [1, 0], [0, 0]])
        for stamp in (1.6, 2.2):
            tree.update(cloud, [0, .05, .55], bounds, stamp, self.config, read=False)
        np.testing.assert_array_equal(tree.static_votes(query), [[0, 3], [0, 0], [3, 0], [0, 0]])

    def test_free_ray_contradiction_removes_missed_person_endpoint_without_people(self):
        config = self.config
        axis = np.arange(-2.5, 2.5, .1)
        x, y = np.meshgrid(axis, axis)
        ground = np.c_[x.ravel(), y.ravel(), np.full(x.size, -1.)]
        ghost = np.array([[1.05, .05, -.45]])
        wall = np.array([[2.05, .05, -.45]])
        occluded = np.array([[2.55, .05, -.45]])
        points = np.r_[ground, ghost, wall, occluded].astype(np.float32)
        candidate = static_geometry(points, [[0, .05, -.45]], config, map_id='map', frame='map', stamp=1.)
        times = (1., 1.6, 2.2, 2.8)
        rows = [dict(stamp_s=t, stamp_ns=int(t*1e9), position=[0, .05, -.45],
                     quaternion_xyzw=[0, 0, 0, 1], session_id='local', generation=0, frame_id='odom', health=0) for t in times]
        keys = [[t, 0, .05, -.45, 0, 0, 0, 0, 0] for t in times]
        timeline = PoseTimeline(rows, config['poses'], keys)
        transform = np.eye(4); transform[:3, 3] = rows[0]['position']
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'scans.sqlite'
            writer = ScanJournal(path, config['scan_recording'], {})
            for i, stamp in enumerate(times):
                cloud = np.r_[ground, ghost if i == 0 else wall]-transform[:3, 3]
                origins = np.tile(transform[:3, 3], (len(cloud), 1))
                writer.append(cloud, transform, int(stamp*1e9), dict(session_id='local', generation=0,
                    frame_id='odom', rays_used=True, ray_origin_model='pose_interpolated_origins'), origins)
            writer.close()
            filtered = fuse_scans(candidate, path, timeline, config, {}, filter_mode='geometric', candidate_points=points)
        def value(point):
            col,row = np.floor((point[:2]-candidate.metadata['origin_xy'])/config['resolution']).astype(int)
            return filtered.layers['occupancy'][row, col]
        # Removing a contradicted endpoint does not prove the full column free.
        self.assertEqual(value(ghost[0]), -1)
        self.assertEqual(value(wall[0]), 100)
        self.assertEqual(value(occluded[0]), 100)
        self.assertEqual(filtered.metadata['dynamic_filter']['geometric_rejected_endpoints'], 1)

    def test_static_fusion_cannot_reintroduce_person_endpoints_and_preserves_repeated_wall(self):
        config = self.config
        axis = np.arange(-2.5, 2.5, .1)
        x, y = np.meshgrid(axis, axis)
        ground = np.c_[x.ravel(), y.ravel(), np.full(x.size, -1.)]
        human = np.array([[1.45, -.05, -.5], [1.5, 0, 0], [1.55, .05, .3]])
        wall = np.c_[np.full(30, 2.), np.linspace(-1, 1, 30), np.linspace(-.8, .7, 30)]
        points = np.r_[ground, human, wall].astype(np.float32)
        candidate = static_geometry(points, [[0, 0, 0]], config, map_id='map', frame='map', stamp=1.)
        times = (1., 1.6, 2.2, 2.8)
        rows = [dict(stamp_s=t, stamp_ns=int(t*1e9), position=[0, 0, 0], quaternion_xyzw=[0, 0, 0, 1],
                     session_id='local', generation=0, frame_id='odom', health=0) for t in times]
        timeline = PoseTimeline(rows, config['poses'], [[1., 0, 0, 0, 0, 0, 0, 0, 0]])
        class People:
            reference = dict(people_sha256='synthetic')
            manifest = dict(clock_domain='synthetic')
            def at(self, stamp):return observation(stamp)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'scans.sqlite'
            writer = ScanJournal(path, config['scan_recording'], {})
            meta = dict(session_id='local', generation=0, frame_id='odom', rays_used=True,
                        ray_origin_model='pose_interpolated_origins')
            for stamp in times:
                writer.append(points, np.eye(4), int(stamp*1e9), meta, np.zeros_like(points))
            writer.close()
            baseline = fuse_scans(candidate, path, timeline, config, {})
            filtered = fuse_scans(candidate, path, timeline, config, {}, people=People(),
                                  filter_mode='geometric', candidate_points=points)
        cells = lambda pts:np.floor((pts[:, :2]-candidate.metadata['origin_xy'])/config['resolution']).astype(int)
        hx, hy = cells(human).T
        wx, wy = cells(wall).T
        self.assertTrue((baseline.layers['occupancy'][hy, hx] == 100).all())
        self.assertFalse((filtered.layers['occupancy'][hy, hx] == 100).any())
        self.assertTrue((filtered.layers['occupancy'][wy, wx] == 100).all())
        self.assertGreater(filtered.metadata['dynamic_filter']['counts']['masked_points'], 0)
        self.assertNotEqual(baseline.metadata['snapshot_id'], filtered.metadata['snapshot_id'])


def voxel_sequence(backend,ttl,mixed=False):
    config=load_config();config['dynamic']['transient_ttl_s']=ttl
    tree=OccupancyTree(.1,backend=backend)
    query=np.array([[.55,.05,.5],[1.05,.05,.5]])
    bounds=[-4,-4,-2,4,4,3];points=query.copy();mask=[1,0]
    if mixed:points=np.r_[points,[[.56,.05,.5]]];mask=[1,0,0]
    states=[]
    try:
        for stamp,cloud,moving in ((1.,points,mask),(1.1,[],[]),(1.3,[],[]),(1.5,[],[]),(1.7,[],[]),
                                    (1.8,points,mask),(1.9,points,mask)):
            tree.update(np.asarray(cloud).reshape(-1,3),[0,0,.84],bounds,stamp,config,rays=False,
                transient_mask=moving,transient_ttl=ttl,read=False)
            values=tree.snapshot(stamp)
            keys=np.floor(query/.1).astype(int)
            occupied=np.floor(values[values[:,3]>=config['occupied_probability'],:3]/.1).astype(int)
            states.append([bool((occupied==key).all(axis=1).any()) for key in keys])
        return states
    finally:tree.close()


class PersonLifetimeTests(unittest.TestCase):

    def test_positive_lifetimes_retain_short_gaps_and_current_mixed_structure_is_ordinary(self):
        for ttl,expected in ((.2,[True,True,False,False,False,True,True]),
                             (.4,[True,True,True,False,False,True,True]),
                             (.6,[True,True,True,True,False,True,True])):
            with self.subTest(ttl=ttl):self.assertEqual([s[0] for s in voxel_sequence('cpu',ttl)],expected)
        self.assertTrue(all(s[0] for s in voxel_sequence('cpu',0.,mixed=True)))


class PersonObjectTests(unittest.TestCase):

    def test_mapper_expands_only_on_time_valid_surveyed_free_ground_away_from_walls(self):
        config = dict(load_config(),window_m=4.)
        body = [[x,.05,-.35] for x in (-.13,-.06,-.01,.07)]
        for predicted, condition, expected in ((False, 'free', 4), (False, 'future', 3), (True, 'free', 3),
                                               (False, 'wall', 3), (False, 'unknown', 3), (False, 'no_ground', 3)):
            with self.subTest(predicted=predicted, condition=condition):
                def edit(layers):
                    if condition == 'future':
                        layers['last_observed'][20, 20] = 11.
                    elif condition == 'wall':
                        layers['occupancy'][20, 21] = 100
                    elif condition == 'unknown':
                        layers['occupancy'][20, 20] = -1
                    elif condition == 'no_ground':
                        layers['ground_support'][20, 20] = False
                engine = FlatMapEnvironment(flat_asset(edit=edit),config)
                data = person_scan(10.,-.5)
                data['detections'][0] = [-.5,.05,-.5,1.2,1.2,1.8,0.,.99]
                data['tracks'][0]['box'] = [-.5,.05,.5,1.2,1.2,1.8,0.,.99]
                if predicted:
                    data['tracks'][0].update(state='predicted',last_observed_stamp_s=9.9)
                raw = update(engine,10.,body,people=data)
                self.assertEqual(raw.metadata['dynamic_filter']['masked_points'],expected)
                self.assertEqual(observed_objects(raw)[0]['points'],expected)
                self.assertEqual(observed_objects(raw)[0].get('current_only',False),predicted)

    def test_recent_predictions_remain_in_current_collision_grid(self):
        current = object_scene([track(3, 2, (1, 0))])
        current.geometry.metadata['person_objects']['objects'][0]['current_only'] = True
        model = PeopleModel(current, planning_config()['people'])
        grid, _, report = model.navigation_grid(current)
        self.assertEqual(report['delegated_tracks'], 0)
        self.assertEqual(grid.layers['occupancy'][20, 30], 100)

    def test_ownership_never_changes_preexisting_unknown_or_ordinary_background(self):
        current=object_scene([track(3,2)])
        current.geometry.layers['occupancy'][20,30]=-1
        current.geometry.layers['occupancy'][20,31]=100
        data=people_observation(object_scene([track(3,2)]))
        current=assemble_scene(current.geometry,clock_domain='synthetic',settings=load_config()['scene'],people=data)
        grid,_,report=PeopleModel(current,planning_config()['people']).navigation_grid(current)
        self.assertEqual(grid.layers['occupancy'][20,30],-1)
        self.assertEqual(grid.layers['occupancy'][20,31],100)
        self.assertEqual(report['delegated_tracks'],1)

    def test_missing_or_mismatched_people_retains_current_circles(self):
        current=object_scene([track(3,2)])
        missing=assemble_scene(current.geometry,clock_domain='synthetic',settings=load_config()['scene'])
        model=PeopleModel(missing,planning_config()['people']);grid,_,report=model.navigation_grid(missing)
        self.assertEqual(report['delegated_tracks'],0)
        self.assertEqual(grid.layers['occupancy'][20,30],100)
        data=people_observation(current);data['input_fingerprint']='different'
        changed=assemble_scene(current.geometry,clock_domain='synthetic',settings=load_config()['scene'],people=data)
        self.assertEqual(PeopleModel(changed,planning_config()['people']).navigation_grid(changed)[0].layers['occupancy'][20,30],100)

    def test_wrong_frame_or_future_object_geometry_is_rejected(self):
        for changes in (dict(stamp_s=11.),dict(local_identity=['other',0,'odom'])):
            current=object_scene([track()]);current.geometry.metadata['person_objects'].update(changes)
            with self.assertRaises(ValueError):observed_objects(current.geometry)
