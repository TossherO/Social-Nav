"""Navigation views and reference path alignment with the display map."""

import copy
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from navigation.planning.reference import ReferenceRuntime
from navigation.planning.runtime import ReferenceQuery
from perception.visualization.navigation import NavigationView
from perception.visualization.surface import navigation_grid

from tests.fixtures.display import NavigationDisplayCase, ground_grid, navigation_display_fixture
from tests.fixtures.maps import scene
from tests.fixtures.navigation import FakeWorker, asset, bundle, request
from tests.fixtures.reference import reference_fixture


class NavigationDisplayTests(NavigationDisplayCase):

    def test_reference_and_dwa_keep_source_stamps_and_input_data(self):
        packet=self.packet();before=copy.deepcopy(packet)
        renderer=NavigationView(self.geometry,self.cfg)
        view=renderer.update(dict(self.row,stamp_s=10.1),packet,mono=.1)
        self.assertEqual(view['reference']['stamp_s'],10.)
        self.assertEqual(view['trajectory']['stamp_s'],10.)
        self.assertEqual(view['stamp_s'],10.1)
        self.assertEqual(packet,before)
        np.testing.assert_allclose(view['reference']['points'][0],[2,2,0],atol=1e-7)
        self.assertIn('candidate',view['text'])

    def test_mapped_path_and_line_do_not_shift_after_localization_correction(self):
        try:
            import rospy
            from nav_msgs.msg import Path
        except ImportError:
            self.skipTest('ROS messages unavailable')
        from perception.visualization.people import marker_array
        from perception.visualization.runtime import RuntimeDisplay

        static=asset();req=request('mapped',goal=[4.,2.,0.],goal_behavior='stop')
        packet=self.packet(self.scene,req,static)
        original=copy.deepcopy(packet['reference'])
        renderer=NavigationView(self.geometry,self.cfg,asset=static)
        display=object.__new__(RuntimeDisplay)
        display.rospy=rospy;display.Path=Path;display._navigation_marker_view=None
        display._publish_map_transform=lambda row:None
        messages=[];markers=[]
        display.publishers={name:SimpleNamespace(get_num_connections=lambda:0) for name in
                            ('path','lidar_path','trajectory')}
        display.publishers['reference']=SimpleNamespace(get_num_connections=lambda:1,publish=messages.append)
        display.publishers['navigation']=SimpleNamespace(get_num_connections=lambda:1)
        display._publish_marker_update=lambda name,specs,**kwargs:markers.append(marker_array(specs))
        expected=np.asarray(original['result']['path'])[:, :2]
        for stamp,shift in ((10.,0.),(10.1,.4)):
            row=dict(self.row,stamp_s=stamp,has_map_pose=True,map_frame='map',
                     map_position=[2.+shift,2.,-2.],map_quaternion_xyzw=[0,0,0,1])
            current=copy.deepcopy(packet)
            current['scene']['prior']['map_from_local'][0][3]=shift
            view=renderer.update(row,current,grid=ground_grid(stamp=stamp),mono=stamp-10.)
            display._publish_navigation(view)
            path=messages[-1]
            line=next(marker for marker in markers[-1].markers if marker.ns=='reference')
            sample_time=rospy.Time.from_sec(stamp)
            self.assertEqual(view['reference']['stamp_s'],10.)
            self.assertEqual(current['reference'],original)
            self.assertTrue(all(message.header.frame_id=='map' and message.header.stamp==sample_time
                                for message in (path,line,*path.poses)))
            xy=np.array([[pose.pose.position.x,pose.pose.position.y] for pose in path.poses])
            np.testing.assert_allclose(xy[[0,-1]],expected[[0,-1]],atol=1e-7)
            np.testing.assert_allclose([[p.x,p.y] for p in line.points],
                                       np.stack((xy[:-1],xy[1:]),axis=1).reshape(-1,2),atol=1e-7)
            if shift:
                np.testing.assert_allclose(xy,previous_xy,atol=1e-7)
            previous_xy=xy

    def test_stale_cancel_changed_goal_and_reset_clear_predictions(self):
        packet=self.packet();renderer=NavigationView(self.geometry,self.cfg)
        self.assertIsNotNone(renderer.update(self.row,packet,mono=0.)['trajectory'])
        stale=renderer.update(self.row,packet,mono=1.)
        self.assertIsNone(stale['reference']);self.assertIsNone(stale['trajectory']);self.assertTrue(stale['history'])
        self.assertIn('geometry_future_or_stale',stale['text'])
        cancelled=dict(packet,request=None)
        out=renderer.update(self.row,cancelled,mono=0.)
        self.assertIsNone(out['reference']);self.assertIsNone(out['trajectory']);self.assertIsNone(out['goal'])
        changed=copy.deepcopy(packet);changed['request']['goal_revision']+=1
        out=renderer.update(self.row,changed,mono=0.)
        self.assertIsNone(out['reference']);self.assertIsNone(out['trajectory'])
        out=renderer.update(dict(self.row,generation=1),packet,mono=0.)
        self.assertEqual(len(out['history']),1);self.assertIsNone(out['reference'])
        invalid=renderer.update(dict(self.row,health=1),packet,mono=0.)
        self.assertFalse(invalid['history']);self.assertIsNone(invalid['reference'])
        stopped=renderer.update(self.row,packet,mono=0.,stopped=True)
        self.assertIsNone(stopped['trajectory']);self.assertIn('stopped',stopped['text'])

    def test_ground_unknown_stale_future_or_reset_never_becomes_zero_height(self):
        renderer=NavigationView(self.geometry,self.cfg)
        for snapshot in (None,ground_grid(stamp=9.),ground_grid(stamp=10.1),ground_grid()):
            if snapshot is not None and snapshot.metadata['stamp_s']==10.:snapshot.metadata['generation']=1
            view=renderer.update(self.row,None,grid=snapshot,mono=0.)
            self.assertTrue(np.isnan(view['z']));self.assertIn('GROUND: unknown',view['text'])
            self.assertTrue(np.isnan(view['footprint'][:,2]).all())


class FrozenDisplayTests(unittest.TestCase):
    def test_accepted_goal_marker_keeps_xy_yaw_and_rejects_unknown_height(self):
        from perception.visualization.interactive import goal_geometry
        grid=ground_grid(-2.)
        request=dict(frame_id='odom',goal=[2.,2.,.7])
        view=goal_geometry(request,grid)
        np.testing.assert_allclose(view['position'],[2.,2.,-1.9]);self.assertEqual(view['yaw'],.7)
        self.assertEqual(request['goal'],[2.,2.,.7])
        self.assertIsNone(goal_geometry(None,grid))
        self.assertIsNone(goal_geometry(dict(request,frame_id='map'),grid))
        request['goal']=[2.,2.]
        self.assertIsNone(goal_geometry(request,grid)['yaw'])
        grid.layers['ground_support'][:]=False
        self.assertIsNone(goal_geometry(request,grid))


class NavigationMapDisplayTests(unittest.TestCase):

    def setUp(self):
        self.raw,self.derived,self.asset=navigation_display_fixture()

    def test_display_cells_equal_independent_navigation_and_preserve_raw_inputs(self):
        from perception.environment.context import layer_binding
        from perception.environment.navigation import navigation_geometry
        before=layer_binding(self.derived);view=navigation_grid(self.derived,self.asset)
        expected=navigation_geometry(scene(self.derived),asset=self.asset,check_asset=True)
        np.testing.assert_array_equal(view.layers['occupancy'],expected.layers['occupancy'])
        self.assertEqual(view.layers['occupancy'][20,21],0)
        self.assertEqual(view.layers['occupancy'][20,20],100)
        self.assertEqual(view.layers['occupancy'][25,25],100)
        self.assertEqual(view.layers['occupancy'][55,55],-1)
        self.assertEqual(layer_binding(self.derived),before)
        self.assertEqual(self.raw.layers['occupancy'][20,21],-1)
        self.assertIs(self.raw.layers['occupancy'],self.derived.layers['occupancy'])
        self.assertEqual(view.metadata['stamp_s'],self.derived.metadata['stamp_s'])
        self.assertTrue(view.metadata['display_only'])

    def test_missing_mismatched_or_invalid_prior_does_not_invent_height(self):
        invalid=copy.deepcopy(self.derived);invalid.metadata['association']['valid']=False
        wrong=copy.deepcopy(self.asset);wrong.manifest['snapshot_id']='another-map'
        for raw,asset in [(self.derived,None),(invalid,self.asset),(self.derived,wrong)]:
            with self.subTest(asset=asset is not None,valid=raw.metadata['association']['valid']):
                view=navigation_grid(raw,asset)
                np.testing.assert_array_equal(view.layers['occupancy'],raw.layers['navigation_occupancy'])
                np.testing.assert_array_equal(view.layers['ground_z'],raw.layers['ground_z'])
                self.assertFalse(view.layers['ground_support'][55,55])
                self.assertTrue(np.isnan(view.layers['ground_z'][55,55]))


class ReferenceDisplayMapTests(unittest.TestCase):
    def setUp(self):
        self.fixture = reference_fixture()
        cells = np.zeros((60, 60), np.int8)
        cells[45, 44:46] = 100
        cells[46, 45] = -1
        cells[20, 43] = 100
        self.asset = asset(cells)
        conditional = np.zeros(cells.shape, bool)
        conditional[45, 44:46] = True
        self.asset.snapshot.layers['conditional_obstacle'] = conditional
        local = np.zeros_like(cells)
        local[45, 44] = local[40, 40] = 100
        self.scene = bundle(local)
        self.req = request('mapped', goal=[3.65, 2., 0.], goal_behavior='stop', valid_until_s=12.)

    def test_runtime_uses_the_map_for_the_reference_it_keeps_displaying(self):
        runtime = ReferenceRuntime(self.fixture.cfg, self.fixture.motion, self.fixture.geometry, worker_factory=FakeWorker)
        self.assertFalse(runtime.display_enabled)
        runtime.display_enabled = True
        runtime.diagnostics = True
        query = ReferenceQuery(runtime.planning, self.fixture.geometry)

        def update(goal, *, locked=False):
            self.assertTrue(runtime.update(goal, self.scene, None, self.asset, now=10., clock_rate=.001,
                                           follow_key='target', locked_follow_goal=locked))
            runtime.last_sent = -np.inf
            return runtime.tick(now=10., clock_domain='synthetic')

        def reply():
            job = runtime.worker.job
            self.assertTrue(job['display_enabled'])
            runtime.worker.reply(query.query(job, self.scene, self.asset))
            runtime.worker.response['display_map'] = query.display_map
            status = runtime.tick(now=10., clock_domain='synthetic')
            self.assertNotIn('display_map', runtime.last_reply[1])
            self.assertNotIn('display_map', status)
            return status

        update(self.req)
        active = reply()['result']
        self.assertEqual(1, runtime.display_map['job_id'])
        self.assertEqual(active['result']['result_binding'], runtime.display_map['result_binding'])
        blocked = dict(self.req, goal_revision=1, goal=[4.35, 2., 0.])
        update(blocked)
        self.assertEqual(active, reply()['result'])
        self.assertEqual(1, runtime.display_map['job_id'])

        self.assertIsNone(update(blocked, locked=True)['result'])
        self.assertEqual(2, runtime.display_map['job_id'])
        self.assertEqual('goal_footprint_occupied', runtime.display_map['reason'])

        update(dict(self.req, goal_revision=2, goal=[3.8, 2., 0.]))
        self.assertIsNone(runtime.display_map)
        runtime.cancel()
        self.assertIsNone(runtime.display_map)
