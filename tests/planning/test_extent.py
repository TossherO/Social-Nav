"""Map crops, search surfaces and the limits of the planning area."""

import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import yaml

from decision.agent.tools.spatial import display_extent
from navigation.planning.continuity import local_goal
from navigation.planning.footprint import VehicleGeometry
from navigation.planning.inputs import cell_of, load_config
from navigation.planning.motion import load_motion_config
from navigation.planning.planner import Planner, PlanningSession
from navigation.planning.reference import ReferenceRuntime
from navigation.planning.runtime import ReferenceQuery, Worker, decode_display_map, encode_display_map
from perception.environment.layers import GridSnapshot
from perception.environment.storage import StaticEnvironmentMap, content_hash
from perception.sensors.pointcloud import pointcloud_fields
from perception.visualization.surface import FREE_COLOR, SearchMapSurface, UNKNOWN_COLOR

from tests.fixtures.navigation import FakeWorker, bundle, request


class FixedNavigationExtentTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.path = Path(workspace.name)

    def save_map(self, *, origin=(-4.3, 7.3), resolution=.3, invalid=False):
        cells = np.full((28, 36), -1, np.int8)
        cells[8, 10] = 0
        cells[9, 14] = 100
        if invalid:
            cells[0, 0] = 50
        metadata = dict(snapshot_id='fixed:source', frame_id='map', stamp_s=5., origin_xy=list(origin),
                        resolution=resolution, shape=list(cells.shape), map_type='static_environment_map')
        grid = GridSnapshot(metadata, dict(occupancy=cells, ground_z=np.arange(cells.size).reshape(cells.shape)))
        grid.save(self.path/'layers.npz')
        manifest = dict(kind='static_environment', time_scope='offline_final_prior', snapshot_id=metadata['snapshot_id'],
                        frame_id='map', layers_sha256=content_hash(self.path/'layers.npz'))
        (self.path/'manifest.yaml').write_text(yaml.safe_dump(manifest))
        return grid, manifest

    def test_only_known_occupancy_sets_default_extent_and_view_preserves_source(self):
        grid, manifest = self.save_map()
        manifest_hash = content_hash(self.path/'manifest.yaml')
        asset = StaticEnvironmentMap(self.path)
        view = asset.navigation_snapshot
        self.assertIs(view, asset.navigation_snapshot)
        self.assertEqual(asset.navigation_window, (6, 4, 19, 14))
        self.assertIs(asset.get_snapshot(manifest['snapshot_id']), asset.snapshot)
        self.assertEqual(asset.snapshot.metadata, grid.metadata)
        self.assertEqual(asset.manifest, manifest)
        self.assertEqual(content_hash(self.path/'layers.npz'), manifest['layers_sha256'])
        self.assertEqual(content_hash(self.path/'manifest.yaml'), manifest_hash)
        self.assertNotEqual(view.metadata['snapshot_id'], manifest['snapshot_id'])
        self.assertEqual(view.metadata['source_snapshot_id'], manifest['snapshot_id'])
        self.assertEqual(view.metadata['source_layers_sha256'], manifest['layers_sha256'])
        self.assertEqual(view.metadata['source_window_xyxy'], [6, 4, 19, 14])
        self.assertEqual(view.metadata['shape'], [10, 13])
        np.testing.assert_allclose(view.metadata['origin_xy'], [-2.5, 8.5])
        for name, layer in view.layers.items():
            np.testing.assert_array_equal(layer, grid.layers[name][4:14, 6:19])
            self.assertTrue(np.shares_memory(layer, asset.snapshot.layers[name]))
            self.assertFalse(layer.flags.writeable)

    def test_marks_expand_source_window_but_live_and_off_map_positions_keep_agent_behavior(self):
        grid, _ = self.save_map()
        annotations = dict(points=[dict(place_id='mission_start', pose=[50., 50., 0.]),
                                   dict(place_id='desk', pose=[2.4, 9.7, 0.])],
                           regions=[dict(polygon=[[-3.6, 10.3], [-3.4, 10.3], [-3.6, 10.7]])])
        asset = StaticEnvironmentMap(self.path, navigation_annotations=annotations)
        self.assertEqual(asset.navigation_window, (0, 4, 26, 15))
        annotations['points'].append(dict(place_id='off_map', pose=[20., 10.]))
        self.assertEqual(asset.navigation_window, (0, 4, 26, 15))
        clipped = StaticEnvironmentMap(self.path, navigation_annotations=annotations)
        self.assertEqual(clipped.navigation_window, (0, 4, 36, 15))
        display = display_extent(grid, annotations, extras=[(10., 25.)])
        self.assertTrue(display['annotation_expanded'])
        self.assertTrue(display['live_positions_expanded'])
        np.testing.assert_allclose(display['bounds'], [-4.6, 8.7, 21., 26.])

    def test_registered_ramp_requires_matching_catalog_even_for_direct_runtime(self):
        from runtime.static_map import load_static_map

        scene = self.path/'scene.yaml'
        catalog = self.path/'semantics.json'
        self.path = self.path/'raster'
        self.path.mkdir()
        self.save_map()
        polygon = [[-4., 7.6], [-2., 7.6], [-3., 9.]]
        annotation = dict(frame_id='map', floor_id='test', map_snapshot_id='fixed:source',
                          places=[], regions=[dict(region_id='r', name='斜坡', polygon=polygon)])
        catalog.write_text(json.dumps(annotation))
        preset = dict(static_map=str(self.path), catalog=str(catalog), ramp_regions=['r'],
                      ground_adjustment_regions=['r'])
        scene.write_text(yaml.safe_dump(preset))
        for selected in (None, catalog):
            asset = load_static_map(self.path, selected)
            np.testing.assert_array_equal(asset.ramp_polygons[0], polygon)
            np.testing.assert_array_equal(asset.ground_adjustment_polygons[0], polygon)
            self.assertFalse(asset.ramp_polygons[0].flags.writeable)
        with self.assertRaisesRegex(ValueError, 'differ from the deployed'):
            load_static_map(self.path, catalog, ramp_regions=[])
        with self.assertRaisesRegex(ValueError, 'differ from the deployed'):
            load_static_map(self.path, catalog, ground_adjustment_regions=['other'])
        with self.assertRaisesRegex(ValueError, 'catalog differs'):
            load_static_map(self.path, self.path/'other.json')
        scene.write_text(yaml.safe_dump(dict(preset, ramp_regions=['missing'])))
        with self.assertRaisesRegex(ValueError, 'Missing registered ramp'):
            load_static_map(self.path)
        scene.write_text(yaml.safe_dump(preset))
        catalog.write_text(json.dumps(dict(annotation, map_snapshot_id='different')))
        with self.assertRaisesRegex(ValueError, 'map asset do not match'):
            load_static_map(self.path)

    def test_stitched_map_binds_both_passages_before_accepting_rviz_and_agent_goals(self):
        from runtime.static_map import load_static_map
        from runtime.command import CommandInbox
        from decision.agent.passage_site import NORTH_DOOR_ID, RIDGE_ID

        self.save_map(origin=(0., 0.), resolution=2.)
        door = dict(place_id=NORTH_DOOR_ID, name='北门', reference='base_link', pose=[8., 16.4])
        strip = dict(region_id=RIDGE_ID, name='地面凸起', polygon=[[6., 50.], [8., 50.], [8., 50.3], [6., 50.3]])
        catalog = self.path/'labels.json'
        data = dict(scope='development_prior', floor_id='floor1', frame_id='map', map_snapshot_id='fixed:source',
                    places=[door], regions=[strip])
        with patch('decision.agent.passage_site.NORTH_DOOR_MAP_SNAPSHOT_ID', 'fixed:source'), \
                patch('decision.agent.passage_site.NORTH_DOOR_LOCALIZATION_MAP_ID', None):
            with self.assertRaisesRegex(ValueError, 'semantic catalog'):
                load_static_map(self.path)
            catalog.write_text(json.dumps(dict(data, regions=[])))
            with self.assertRaisesRegex(ValueError, 'assisted passage annotations'):
                load_static_map(self.path, catalog)
            catalog.write_text(json.dumps(data))
            asset = load_static_map(self.path, catalog)
        self.assertEqual(len(asset.passage_keepout_segments), 2)
        self.assertEqual(asset.passage_keepout_segments[1], ((6., 50.15), (8., 50.15)))
        inbox = CommandInbox.__new__(CommandInbox)
        inbox.asset = asset
        inbox.lock = threading.Lock()
        inbox.pending = []
        inbox.session = inbox.agent_owner = inbox.direct_goal_owner = inbox.follow_observer = None
        inbox.safety = SimpleNamespace(command=lambda *_: None)
        for direct in (True, False):
            incoming = dict(request_id='test', task_id='test', goal_revision=1, frame_id='map', mode='mapped',
                            target_reference='base_link', goal=[8., 15.], map_snapshot_id='fixed:source',
                            map_keepout_segment=[[0., 0.], [1., 0.]])
            result = inbox.offer('goal', incoming, direct_rviz=direct)
            self.assertEqual(len(result['map_keepout_segments']), 3)
            self.assertNotIn('map_keepout_segments', incoming)
            self.assertEqual(inbox._bind_passage_keepouts(result), result)
        with self.assertRaisesRegex(ValueError, 'map_mismatch'):
            inbox.offer('goal', dict(incoming, map_snapshot_id='other'))

    def test_invalid_occupancy_cannot_be_hidden_by_cropping(self):
        self.save_map(invalid=True)
        asset = StaticEnvironmentMap(self.path)
        with self.assertRaisesRegex(ValueError, 'Invalid static map occupancy'):
            asset.navigation_snapshot


class NavigationWorkExtentTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config()
        self.config['algorithm'] = 'hybrid_astar'
        self.geometry = VehicleGeometry([[-.2,-.2],[.2,-.2],[.2,.2],[-.2,.2]],np.eye(4),source='test')
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        cells = np.full((100,110), -1, np.int8)
        cells[30:61,30:61] = 0
        metadata = dict(shape=list(cells.shape), resolution=.1, origin_xy=[-2.,-2.],
                        frame_id='map', map_id='map-a', snapshot_id='static-a')
        layer = self.directory/'layers.npz'
        GridSnapshot(metadata,dict(occupancy=cells)).save(layer)
        manifest = dict(kind='static_environment', time_scope='offline_final_prior',
                        snapshot_id='static-a', frame_id='map', layers_sha256=content_hash(layer))
        (self.directory/'manifest.yaml').write_text(yaml.safe_dump(manifest))
        self.asset = StaticEnvironmentMap(self.directory)
        self.scene = bundle()

    def test_outside_goals_and_starts_cannot_be_replaced_by_local_or_follow_plans(self):
        planner = Planner(self.config,self.geometry)
        valid = request('mapped',goal=[3.5,2.,0.])
        first = planner.query(valid,scene=self.scene,asset=self.asset,now=10.,clock_domain='synthetic')
        self.assertEqual(first['status'],'path_found',first['reason'])
        self.assertEqual(first['path'][-1],[3.5,2.,0.])
        cases = (
            (request('static',goal=[5.3,2.]), 'goal_outside'),
            (request('static',start=[-.3,2.,0.],goal=[3.5,2.]), 'start_outside'),
            (request('mapped',goal=[5.3,2.,0.]), 'goal_outside'),
            (request('mapped',goal=[5.1,2.]), 'goal_outside'),
            (request('mapped',goal=[5.,2.]), 'goal_footprint_outside'),
            (request('mapped',goal=[5.3,2.,0.],goal_behavior='stop',use_local_approach=True), 'goal_outside'),
            (request('local',goal=[5.3,2.],completion_policy='continuous'), 'goal_outside'),
        )
        for goal, reason in cases:
            with self.subTest(goal=goal):
                scene = None if goal['mode']=='static' else self.scene
                result = planner.query(goal,asset=self.asset,scene=scene,now=10.,clock_domain='synthetic')
                self.assertEqual((result['status'],result['reason'],result['path']),('no_path',reason,[]))
                self.assertNotIn('follow_goal_adjustment',result)
                self.assertNotIn('reference_continuity',result)
        local = planner.query(request('local',goal=[5.3,2.]),asset=self.asset,
                              scene=self.scene,now=10.,clock_domain='synthetic')
        self.assertEqual(local['status'],'path_found',local['reason'])
        with self.assertRaisesRegex(ValueError,'goal_outside'):
            local_goal(cases[-1][0],self.scene,self.geometry,self.asset,self.config)

    def test_work_and_cost_caches_are_scoped_to_the_floor_window(self):
        cells = np.zeros((60,60),np.int8)
        cells[30,31] = cells[20,55] = 100
        scene = bundle(cells)
        larger = StaticEnvironmentMap(self.directory,navigation_window=(10,10,80,80))
        planner = Planner(self.config,self.geometry)
        goal = request('mapped',goal=[3.5,2.,0.])

        def plan(asset):
            return planner.query(goal,asset=asset,scene=scene,now=10.,clock_domain='synthetic')

        a = plan(self.asset)
        b = plan(self.asset)
        self.assertFalse(a['reference_work_reused'])
        self.assertTrue(b['reference_work_reused'])
        self.assertTrue(b['costmap_reused'])
        c = plan(larger)
        self.assertFalse(c['reference_work_reused'])
        self.assertFalse(c['costmap_reused'])
        self.assertNotIn('reference_continuity',c)
        self.assertNotEqual(a['input_binding']['navigation_grid'],c['input_binding']['navigation_grid'])
        session = PlanningSession()
        self.assertFalse(session.accept(session.begin(goal,scene,larger),a))

    def test_new_outside_follow_goal_clears_a_compatible_active_reference(self):
        goal = request('local',goal=[4.7,2.],completion_policy='continuous',valid_until_s=11.)
        with ReferenceRuntime(self.config,load_motion_config(),self.geometry,worker_factory=FakeWorker) as runtime:
            self.assertTrue(runtime.update(goal,self.scene,None,self.asset,now=10.,follow_key='track',clock_rate=.001))
            runtime.tick(now=10.,clock_domain='synthetic')
            query = ReferenceQuery(runtime.planning,self.geometry)
            active = query.query(runtime.worker.job,self.scene,self.asset)
            runtime.worker.reply(active)
            self.assertEqual(runtime.tick(now=10.,clock_domain='synthetic')['status'],'reference_ready')
            outside = dict(goal,goal_revision=1,goal=[5.15,2.])
            self.assertFalse(runtime.update(outside,self.scene,None,self.asset,now=10.,follow_key='track'))
            status = runtime.tick(now=10.,clock_domain='synthetic')
            self.assertEqual(status['reason'],'goal_outside')
            self.assertIsNone(status['result'])

    def test_worker_reloads_same_source_with_new_window_and_keeps_cell_indices_aligned(self):
        worker = Worker(self.config,self.geometry)
        self.addCleanup(worker.stop)
        deadline = time.monotonic()+10.
        while not worker.ready:
            worker.poll()
            if time.monotonic()>deadline:self.fail('Reference worker did not start')
            time.sleep(.01)
        cells = np.zeros((60,60),np.int8)
        cells[30,31] = 100
        scene = bundle(cells)
        seen = []
        for job_id, asset in enumerate((self.asset,StaticEnvironmentMap(self.directory,navigation_window=(10,10,80,80)))):
            point = [3.15,3.05]
            grid = asset.navigation_snapshot
            x,y = cell_of(grid,point)
            job = dict(job_id=job_id,epoch=0,request=request('mapped',goal=[3.5,2.,0.]),scene=scene,
                       asset=asset,sent_mono=time.monotonic(),now=10.,clock_rate=.001,display_enabled=True)
            worker.send(job)
            deadline = time.monotonic()+5.
            reply = None
            while reply is None:
                reply = worker.poll()
                if time.monotonic()>deadline:self.fail('Reference worker did not reply')
                time.sleep(.01)
            reply = reply[1]
            self.assertIsNone(reply['error'])
            result = reply['result']['result']
            self.assertEqual(result['status'],'path_found',result['reason'])
            self.assertFalse(result['reference_work_reused'])
            display = reply['display_map']
            self.assertEqual(display['origin_xy'],tuple(grid.metadata['origin_xy']))
            occupancy = decode_display_map(display)[0]
            self.assertEqual(occupancy.shape,tuple(grid.metadata['shape']))
            self.assertEqual(occupancy[y,x],100)
            seen.append((int(x),int(y)))
        self.assertNotEqual(*seen)


def display_snapshot(grid, stamp=7.25):
    return encode_display_map(grid, np.eye(3), 1, dict(as_of=stamp, binding='reference',
        result=dict(status='unavailable', reason='test', result_binding=None, request={})))


class SearchMapSurfaceTests(unittest.TestCase):
    def setUp(self):
        ros = SimpleNamespace(Time=SimpleNamespace(from_sec=float))
        field = type('PointField', (SimpleNamespace,), dict(FLOAT32=7, UINT32=6))
        sensor = SimpleNamespace(PointField=field, PointCloud2=lambda: SimpleNamespace(
            header=SimpleNamespace(), is_bigendian=False))
        modules = patch.dict('sys.modules', {'rospy': ros, 'sensor_msgs.msg': sensor})
        modules.start()
        self.addCleanup(modules.stop)
        self.meta = dict(shape=[2, 5], resolution=.6, origin_xy=[3., -1.], frame_id='static_map',
                         snapshot_id='source', stamp_s=1.)
        self.prior = GridSnapshot(self.meta, dict(occupancy=np.array(
            [[100, 100, -1, -1, -1], [-1, -1, -1, 0, -1]], dtype=np.int8),
            ground_z=np.array([[2., np.nan, np.nan, np.nan, np.nan],
                               [np.nan, np.nan, np.nan, np.nan, 4.]], dtype=np.float32),
            ground_support=np.array([[1, 0, 0, 0, 0], [0, 0, 0, 0, 0]], dtype=bool),
            ground_estimated=np.array([[0, 0, 0, 0, 0], [0, 0, 0, 0, 1]], dtype=bool)))

    def test_search_and_path_use_cropped_origin_and_terrain(self):
        fixed = GridSnapshot(dict(self.meta, origin_xy=[3.6, -.4], shape=[1, 4]),
            {name: values[1:, 1:] for name, values in self.prior.layers.items()})
        surface = SearchMapSurface(SimpleNamespace(snapshot=self.prior, navigation_snapshot=fixed))
        fields = pointcloud_fields(surface.cloud(display_snapshot(fixed)), ('x', 'y', 'z', 'rgb'))
        np.testing.assert_array_equal(fields['rgb'], [FREE_COLOR, UNKNOWN_COLOR])
        np.testing.assert_allclose(fields['x'], [5.1, 5.7])
        np.testing.assert_allclose(fields['y'], [-.1, -.1])
        np.testing.assert_allclose(fields['z'], [4.005, 4.005])
        points = surface.path_points(np.array([[5.1, -.1], [3.3, -.7]]), .03)
        np.testing.assert_allclose(points[0], [5.1, -.1, 4.03])
        self.assertTrue(np.isnan(points[1, 2]))
        with self.assertRaisesRegex(ValueError, 'grid geometry'):
            surface.cloud(display_snapshot(self.prior))
