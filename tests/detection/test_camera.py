"""Image/3D association boundaries and annotation binding; no detector or GPU required."""

import copy
import json
import unittest

import numpy as np

from perception.detection_tracking.inference.config import load_config
from perception.detection_tracking.inference.rgb_association import ImageAssociator, causal_geometry

from tests.fixtures.detection import CAMERA, TRANSFORM


def person(key='A/g0',y=1.,observed=True,confirmed=True):
    return dict(key=key,kind='track',box=[5.,y,0.,.7,.7,1.7,0.,.9],observed=observed,confirmed=confirmed)


class AssociationTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config(local_path='/tmp/nonexistent-social-nav-config')['image_association']
        self.matcher = ImageAssociator(self.config)
        self.detections = [dict(box=[210.,120.,300.,360.],score=.9,class_id=0),
                           dict(box=[340.,120.,430.,360.],score=.8,class_id=0)]

    def step(self,people,detections=None,delta=.01,**kwargs):
        return self.matcher.step(people,self.detections if detections is None else detections,
                                 TRANSFORM,CAMERA,delta,kwargs.pop('stamp',1.),kwargs.pop('scope','test'),**kwargs)

    def test_one_to_one_and_unmatched_image_people_never_create_tracks(self):
        rows=[person(),person('B/g0',y=-1.),person('tentative',confirmed=False)]
        before=copy.deepcopy(rows)
        detections=self.detections+[dict(box=[500.,10.,600.,100.],score=.99,class_id=0)]
        output=self.step(rows,detections)
        self.assertEqual(output['matches'],2)
        self.assertEqual(output['unmatched_detection_count'],1)
        self.assertEqual(set(output['tracks']),{'A/g0','B/g0','tentative'})
        self.assertEqual(output['tracks']['A/g0']['rgb_box'],detections[0]['box'])
        self.assertEqual(output['tracks']['B/g0']['rgb_box'],detections[1]['box'])
        self.assertEqual(output['tracks']['tentative']['status'],'unconfirmed')
        self.assertEqual(rows,before)

    def test_ambiguity_rejects_two_tracks_competing_for_the_same_body(self):
        output=self.step([person(),person('other/g0')],self.detections[:1])
        self.assertEqual(output['matches'],0)
        self.assertTrue(all(r['status']=='ambiguous' and r['rgb_box'] is None for r in output['tracks'].values()))

    def test_observed_track_precedes_prediction_and_history_resets(self):
        output=self.step([person('predicted',observed=False),person()],self.detections[:1])
        self.assertEqual(output['tracks']['A/g0']['status'],'matched')
        self.assertIsNone(output['tracks']['predicted']['rgb_box'])
        self.assertTrue(self.matcher.previous)
        self.step([],[],stamp=2.,scope='new lifecycle')
        self.assertFalse(self.matcher.previous)

    def test_global_assignment_must_not_force_a_second_choice(self):
        config=dict(self.config,overlap_weight=0.,history_weight=0.,center_gate=2.)
        self.matcher=ImageAssociator(config)
        # A strongly prefers the left body; B also prefers it. Hungarian could
        # place B on the distant right body to produce two otherwise finite matches.
        a,b=person(),person('B/g0',y=.72)
        detections=[dict(box=[210.,120.,300.,360.],score=.9,class_id=0),
                    dict(box=[280.,120.,370.,360.],score=.9,class_id=0)]
        output=self.step([a,b],detections)
        self.assertLess(output['matches'],2)
        self.assertTrue(all(r.get('margin') is None or r['margin']>=config['ambiguity_margin']
                            for r in output['tracks'].values() if r['status']=='matched'))

    def test_skew_and_missing_pose_do_not_fall_back_to_projection(self):
        for output in (self.step([person()],delta=.08),self.step([person()],health='degraded')):
            self.assertEqual(output['matches'],0)
            self.assertIsNone(output['tracks']['A/g0']['rgb_box'])
        compensated=dict(person(),compensation='causal_track_prediction')
        self.assertEqual(self.step([compensated],delta=.08)['matches'],1)

    def test_projection_separates_exit_from_partial_view_and_invalid_depth(self):
        near = person('near/g0', y=0.)
        near['box'][0] = .2
        at_camera = person('at-camera/g0', y=0.)
        at_camera['box'][0] = -.32  # Front corners are 3 cm in front of the camera.
        behind = person('behind/g0', y=0.)
        behind['box'][0] = -1.
        tracks = self.step([person(), person('edge/g0', y=-5.1),
                            person('outside/g0', y=-10.), near, at_camera, behind], [])['tracks']
        self.assertEqual(tracks['A/g0']['visibility'], 'in_view')
        self.assertEqual(tracks['edge/g0']['visibility'], 'in_view')
        self.assertGreater(tracks['edge/g0']['proposal_center'][0], CAMERA['width'])
        self.assertEqual(tracks['edge/g0']['proposal_box'][2], CAMERA['width'])
        self.assertEqual(tracks['outside/g0']['visibility'], 'outside')
        self.assertIsNone(tracks['outside/g0']['proposal_box'])
        self.assertEqual(tracks['near/g0']['visibility'], 'unknown')
        self.assertEqual(tracks['at-camera/g0']['visibility'], 'unknown')
        self.assertEqual(tracks['behind/g0']['visibility'], 'outside')

    def test_temporal_geometry_uses_only_earlier_tracks_and_preserves_source(self):
        current=dict(stamp_s=1.,health='valid',pose_health='valid',pose_source='localization',
                     pose_stamp_s=1.,world_from_lidar=np.eye(4).tolist(),sequence_id='bag',session_id='run',
                     generation=0,clock_domain='bag',frame_id='odom')
        past=dict(current,stamp_s=.97,pose_stamp_s=.97,tracks=[dict(track_id='A',lifecycle_generation=0,
                  confirmed=True,box=person()['box'],velocity_xyz_mps=[1.,0.,0.])])
        future=dict(past,stamp_s=1.02,pose_stamp_s=1.02)
        original=[person()]
        result=causal_geometry(original,current,[past,future],.98,.05)
        self.assertAlmostEqual(result[0]['box'][0],5.01)
        self.assertEqual(result[0]['geometry_stamp_s'],.97)
        self.assertNotIn('compensation',original[0])
        self.assertNotIn('compensation',causal_geometry(original,current,[future],.98,.05)[0])


class LiveInputTests(unittest.TestCase):
    def test_bounded_slot_rejects_late_observations_and_retired_generations(self):
        from collections import deque
        import threading
        from types import SimpleNamespace
        from perception.detection_tracking.ros.rgb_node import RGBAssociationNode
        from perception.detection_tracking.inference.ros_inputs import LatestSlot
        node=RGBAssociationNode.__new__(RGBAssociationNode)
        node.condition,node.pending=threading.Condition(),LatestSlot()
        node.latest,node.retired_scopes=None,deque(maxlen=16)
        node.rospy=SimpleNamespace(logwarn_throttle=lambda *args:None)
        def send(stamp,generation,ident):
            node.people(SimpleNamespace(data=json.dumps(dict(stamp_s=stamp,generation=generation,
                observation_id=ident,session_id='run',sequence_id='bag',clock_domain='sim'))))
        send(1.,0,'one');send(2.,0,'two')
        self.assertEqual(node.pending.dropped,1)
        send(1.5,0,'late')
        self.assertEqual(node.pending.take()['observation_id'],'two')
        send(3.,2,'new')
        send(4.,1,'retired-but-never-seen')
        self.assertEqual(node.pending.take()['observation_id'],'new')
