"""Physical invariants for causal VLM ego/person trajectory rendering."""

import io
import unittest

import numpy as np
from PIL import Image

from decision.vlm.scene_inputs import RGB_RECT, bev_xy, build_window, place_bev_labels, render_observation
from decision.vlm.trajectory_inputs import build_trajectories

from tests.fixtures.vlm import entry


class TrajectoryTests(unittest.TestCase):
    def trace(self, rows, reference='2'):
        return build_trajectories(rows,[reference],{'person/g0':0})[reference]

    def test_static_world_person_stays_static_after_ego_translation_and_rotation(self):
        rows=[entry(0,0),entry(1,1),entry(2,2,np.pi/2)]
        trace=self.trace(rows)
        self.assertEqual(trace['status'],'available')
        np.testing.assert_allclose(np.asarray(trace['ego'][0])[:,1:],[ [0,2],[0,1],[0,0]],atol=1e-4)
        points=trace['people']['person/g0'][0]['points']
        np.testing.assert_allclose(np.asarray(points)[:,1:3],[[2,-6]]*3,atol=1e-4)

    def test_future_observation_cannot_change_earlier_image(self):
        rows=[entry(0),entry(1),entry(2),entry(3,100)]
        expected=self.trace(rows)
        rows[-1]['result']['tracks'][0]['box'][0]=999
        self.assertEqual(self.trace(rows),expected)
        first=self.trace(rows,'0')
        self.assertEqual(sum(len(s) for s in first['ego']),1)

    def test_reset_and_invalid_pose_break_history(self):
        rows=[entry(0),entry(1),entry(2)]
        rows[1]['result']['health']='invalid'
        rows[2]['result']['localization_binding']['generation']=1
        trace=self.trace(rows)
        self.assertEqual(sum(len(s) for s in trace['ego']),1)
        self.assertEqual(sum(len(s['points']) for s in trace['people']['person/g0']),1)

    def test_missing_future_stale_or_raw_odometry_pose_is_not_fabricated(self):
        for field,value in [('pose_stamp_s',None),('pose_stamp_s',1001),('pose_stamp_s',999),('pose_source','raw_odometry')]:
            rows=[entry(2)];rows[0]['result'][field]=value
            trace=self.trace(rows)
            self.assertEqual(trace['status'],'unavailable')
            self.assertEqual(trace['ego'],[])

    def test_unobserved_gaps_and_history_budget_are_not_bridged(self):
        rows=[entry(0),entry(1),entry(8),entry(40)]
        trace=self.trace(rows,'8')
        self.assertEqual([len(segment) for segment in trace['ego']],[2,1])
        last=self.trace(rows,'40')
        self.assertEqual(sum(len(segment) for segment in last['ego']),1)


class BevLabelTests(unittest.TestCase):
    def test_dense_ids_keep_every_identity_without_covering_labels_or_markers(self):
        markers=[(i,1040+(i%2)*4,280+(i%3)*3) for i in range(20)]
        sizes={i:(34,23) for i in range(20)}
        labels=place_bev_labels(markers,sizes,(802,58,1278,534))
        self.assertEqual(labels,place_bev_labels(markers,sizes,(802,58,1278,534)))
        self.assertEqual([key for key,_ in labels],list(range(20)))
        def overlap(a,b):
            return min(a[2],b[2])>max(a[0],b[0]) and min(a[3],b[3])>max(a[1],b[1])
        for i,(_,rect) in enumerate(labels):
            self.assertTrue(802<=rect[0]<rect[2]<=1278 and 58<=rect[1]<rect[3]<=534)
            self.assertFalse(any(overlap(rect,other) for _,other in labels[i+1:]))
            self.assertFalse(any(overlap(rect,(x-7,y-7,x+7,y+7)) for _,x,y in markers))


class CompactInputTests(unittest.TestCase):
    extent=(-4.8,14.4,-9.6,9.6)

    def frame(self):
        return dict(id='f',stamp_ns=1_000_000_000,fingerprint='frame',has_rgb=True,image_size=[640,480],
            people=[dict(key='p',eligible=True,box=[8,2,0,.7,.7,1.7,0,.9],rgb_box=[100,80,180,360])])

    def test_equal_metric_scale_and_fixed_roi_keep_outside_id_without_expanding_view(self):
        current=self.frame();current['people'][0]['box'][0]=100
        window=build_window([current],current,'asset',extent=self.extent)
        self.assertEqual(window['fields']['e'],list(self.extent))
        self.assertEqual(window['fields']['v'],[0])
        self.assertEqual(window['fields']['o'][0][1][-1],[100,2])
        origin=np.array(bev_xy(0,0,self.extent))
        self.assertAlmostEqual(np.linalg.norm(np.array(bev_xy(1,0,self.extent))-origin),
                               np.linalg.norm(np.array(bev_xy(0,1,self.extent))-origin))

    def test_boundary_markers_and_thick_trajectories_do_not_spill_into_rgb_or_header(self):
        frame=self.frame();frame['people'][0]['box'][:2]=[14.4,9.6];frame['people'][0]['rgb_box']=None
        data=io.BytesIO();Image.new('RGB',(640,480),'#809cad').save(data,format='PNG')
        base=render_observation(frame,data.getvalue(),{},0,self.extent)
        image=render_observation(frame,data.getvalue(),{'p':0},0,self.extent)
        np.testing.assert_array_equal(np.asarray(base)[:,:RGB_RECT[2]],np.asarray(image)[:,:RGB_RECT[2]])
        np.testing.assert_array_equal(np.asarray(base)[:32],np.asarray(image)[:32])
