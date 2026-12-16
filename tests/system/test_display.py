"""Display sampling is independent, bounded and never refreshes observation time."""

import json
import threading
import unittest
from collections import deque
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from perception.visualization.runtime import DisplayBuffer, RuntimeDisplay
from runtime.config import ROOT, runtime_settings

from tests.fixtures.display import navigation_display_fixture
from tests.fixtures.maps import observation


class RuntimeDisplayTests(unittest.TestCase):
    def setUp(self):self.settings=runtime_settings(ROOT/'configs/runtime.yaml')['display']

    def test_environment_clear_supersedes_a_queued_map_without_waiting_for_display_rate(self):
        buffer=DisplayBuffer(self.settings)
        self.assertTrue(buffer.offer('map','old',lambda:'old',now=1.))
        buffer.clear_environment('odom',10.)
        self.assertEqual(buffer.take(),('map_clear',('odom',10.)))
        self.assertFalse(buffer.offer('map','new',lambda:'new',now=1.01))
        self.assertTrue(buffer.offer('map','new',lambda:'new',now=2.))
        self.assertEqual(buffer.take(),('map','new'))

    def test_pending_points_and_images_are_owned_before_source_release(self):
        display=object.__new__(RuntimeDisplay);display.buffer=DisplayBuffer(self.settings)
        display.navigation_lock=threading.Lock();display.navigation_result=None;display.submit_ms=deque()
        display.publishers={name:SimpleNamespace(get_num_connections=lambda:1) for name in ('scan','people','rgb')}
        points=np.ones((20,4),np.float32);rgb=np.ones((2,3,3),np.uint8)
        row=dict(session_id='s',generation=0,frame_id='odom',stamp_s=10.,health=0)
        people=dict(rgb_stamp_s=9.99,stamp_s=10.,tracks=[])
        grid=SimpleNamespace(metadata=dict(snapshot_id='g',stamp_s=9.95))
        display.submit(points,row,people,rgb=rgb,rgb_frame='camera')
        display.environment(grid)
        points[:]=0;rgb[:]=0;people['tracks'].append('changed')
        np.testing.assert_array_equal(display.buffer.pending['scan'][0],np.ones((20,3)))
        self.assertTrue(display.buffer.pending['rgb'][0].all())
        self.assertEqual(display.buffer.pending['rgb'][1],9.99)
        self.assertFalse(display.buffer.pending['people'][0]['tracks'])
        self.assertIs(display.buffer.pending['map'],grid)

    def test_rgb_keeps_original_timestamp(self):
        class Message:
            def __init__(self):self.header=SimpleNamespace();self.poses=[]
        packets={name:[] for name in ('rgb','path','reference','trajectory')}
        display=object.__new__(RuntimeDisplay)
        display.rospy=SimpleNamespace(Time=SimpleNamespace(from_sec=lambda value:value))
        display.Image=Message
        display.publishers={name:SimpleNamespace(publish=rows.append,get_num_connections=lambda:1) for name,rows in packets.items()}
        display._publish('rgb',(np.zeros((2,3,3),np.uint8),11.5,'camera'))
        self.assertEqual(packets['rgb'][0].header.stamp,11.5)

    def test_map_topics_use_navigation_cells_and_keep_raw_diagnostic(self):
        from perception.visualization.surface import DisplayGrids
        _,grid,asset=navigation_display_fixture()
        def message():
            return SimpleNamespace(header=SimpleNamespace(),info=SimpleNamespace(origin=SimpleNamespace(
                position=SimpleNamespace(),orientation=SimpleNamespace())))
        received={name:[] for name in ('occupancy','raw_occupancy','ground_map')}
        display=object.__new__(RuntimeDisplay);display.grids=DisplayGrids(asset=asset)
        display.frozen_grid=None
        display._show_basemap=lambda:display._publish_environment_layers(display.last_environment_grid)
        display.layer_state={}
        display.rospy=SimpleNamespace(Time=SimpleNamespace(from_sec=lambda value:value))
        display.OccupancyGrid=message
        display.publishers={name:SimpleNamespace(publish=rows.append,get_num_connections=lambda:1) for name,rows in received.items()}
        with patch('perception.visualization.surface.ground_cloud',side_effect=lambda view:view):
            display._publish('map',grid)
        for topic,field in [('occupancy','navigation_occupancy'),('raw_occupancy','occupancy')]:
            output=received[topic][0]
            np.testing.assert_array_equal(np.asarray(output.data).reshape(grid.metadata['shape']),grid.layers[field])
            self.assertEqual(output.header.stamp,grid.metadata['stamp_s'])
            self.assertEqual(output.header.frame_id,grid.metadata['frame_id'])
        np.testing.assert_array_equal(received['ground_map'][0].layers['occupancy'],grid.layers['navigation_occupancy'])

    def basemap_display(self, asset):
        try:
            import rospy
        except ImportError:
            self.skipTest('source perception/scripts/ros1_env.sh to check ROS display messages')
        display=object.__new__(RuntimeDisplay)
        display.rospy=rospy
        display.buffer=DisplayBuffer(self.settings)
        display.navigation_basemap_samples=deque(maxlen=512)
        display.replay=False
        display.clock_rate=2.;display.max_grid_age=.5;display.max_association_age=.55
        display.layer_state={};display.local_frame=display.environment_meta=None
        display.local_surface=display.search_surface=None
        display.navigation_view=SimpleNamespace(reference_max_age_s=5.,observe=lambda row:None,history=[],raw_history=[],
            geometry=SimpleNamespace(pose=lambda t:[*t[:2,3],np.arctan2(t[1,0],t[0,0])]))
        display.frozen=False;display.frozen_snapshot=display.frozen_row=None
        display.frozen_association=None
        display.frozen_grid=display.frozen_review_epoch=display.on_review_displayed=None
        display.last_navigation=display.last_view=display.navigation_epochs=None
        display.last_navigation_source=display.last_navigation_grid=None
        display.last_environment_grid=None
        display.error=None
        from perception.visualization.surface import DisplayGrids
        display.grids=DisplayGrids(asset=asset)
        display.String=SimpleNamespace
        received={name:[] for name in ('navigation_basemap','navigation_window','static_basemap','basemap_source','reference_search_map',
                                      'local_basemap')}
        display.publishers={name:SimpleNamespace(publish=messages.append,get_num_connections=lambda:1)
            for name,messages in received.items()}
        display._refresh_marker_snapshots=lambda **kwargs:None
        display._publish_marker_update=lambda *args,**kwargs:None
        return display,received

    def test_mapless_overlay_uses_local_frame_and_clears_on_lifecycle_change(self):
        display,received=self.basemap_display(None)
        row=dict(session_id='test',generation=0,frame_id='odom',stamp_s=10.,health=0)
        grid=observation(np.zeros((2,2),np.int8))
        grid.metadata.pop('association')
        display.last_environment_grid=grid
        display.buffer.observe(row,(10.,0.))
        display._show_basemap(mono=.1)
        self.assertEqual(received['navigation_basemap'][-1].header.frame_id,'odom')
        self.assertEqual(json.loads(received['basemap_source'][-1].data),
            dict(static_available=False,static_frame=None,local_available=True,raw_local_available=True,
                 frozen=False,replay_static_baseline=False,search_query_id=None))
        display.buffer.observe(dict(row,generation=1),(10.,0.))
        display._show_basemap(mono=.1)
        self.assertEqual(received['navigation_basemap'][-1].width,0)
        display.buffer.observe(row,(10.,0.))
        display._show_basemap(mono=.1)
        display._show_basemap(stopped=True,mono=.1)
        self.assertEqual([message.width for message in received['navigation_basemap']],[4,0,4,0])

    def test_path_latch_clears_when_localization_is_invalid_or_restarted(self):
        try:
            from nav_msgs.msg import Path as PathMessage
            import rospy
        except ImportError:
            self.skipTest('source perception/scripts/ros1_env.sh to check ROS display messages')
        display,_=self.basemap_display(None)
        display.Path=PathMessage
        messages=[]
        display.publishers={'path':SimpleNamespace(publish=messages.append,get_num_connections=lambda:0)}
        row=dict(session_id='s',generation=0,frame_id='odom',stamp_s=10.,health=0)
        for updated in (dict(row,health=1,stamp_s=10.1),dict(row,generation=1,stamp_s=10.2)):
            display._path_latch=(row,True)
            with self.subTest(row=updated):
                before=len(messages)
                display._clear_latched_path(updated)
                self.assertEqual(len(messages),before+1)
                self.assertFalse(messages[-1].poses)
                self.assertEqual(messages[-1].header.stamp,rospy.Time.from_sec(updated['stamp_s']))
        display._path_latch=(row,True)
        display.buffer.observe(row,(10.,0.))
        display._publish_marker_update=lambda *args,**kwargs:None
        display._publish('map_clear',('odom',10.3))
        self.assertEqual(len(messages),3)
        self.assertFalse(messages[-1].poses)
        self.assertEqual(messages[-1].header.stamp,rospy.Time.from_sec(10.3))
