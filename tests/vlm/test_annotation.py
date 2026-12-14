"""Behavioral checks for the independent social-decision annotation tool."""

import copy
import hashlib
import io
import json
import unittest
import uuid
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from decision.vlm.annotation.export import export_project
from decision.vlm.annotation.rules import dumps, t1_empty, t2_empty
from decision.vlm.annotation.store import Conflict, Store, new_event

from tests.fixtures.vlm import AnnotationCase


class CameraViewTests(unittest.TestCase):
    def test_current_confirmed_tracks_are_valid_outside_the_camera_view(self):
        from decision.vlm.annotation.ros_reader import people_for
        info = SimpleNamespace(K=[320.,0.,320.,0.,320.,240.,0.,0.,1.],D=[0.]*5,
                               width=640,height=480,distortion_model='plumb_bob')
        transform = np.eye(4)
        transform[:3,:3] = [[0.,-1.,0.],[0.,0.,-1.],[1.,0.,0.]]
        tracks = [dict(track_id=key,lifecycle_generation=0,confirmed=confirmed,state=state,
                       box=[x,0.,0.,.7,.7,1.7,0.,.9]) for key,x,confirmed,state in
                  [('front',5.,True,'observed'),('rear',-5.,True,'observed'),
                   ('predicted',-6.,True,'predicted'),('tentative',-7.,False,'observed')]]
        row = dict(health='valid',pose_health='valid',world_from_lidar=np.eye(4).tolist(),tracks=tracks)
        people = {p['key']:p for p in people_for(row,transform,info,[640,480])}
        self.assertTrue(people['front/g0']['rgb_box'])
        self.assertIsNone(people['rear/g0']['rgb_box'])
        self.assertEqual({k for k,p in people.items() if p['eligible']},{'front/g0','rear/g0'})
        self.assertEqual({p['key'] for p in people_for(row,transform,None,None) if p['eligible']},
                         {'front/g0','rear/g0'})

    def test_fov_uses_optical_extrinsics_and_distortion_in_lidar_xy(self):
        from decision.vlm.annotation.ros_reader import camera_fov
        info = SimpleNamespace(K=[320., 0., 320., 0., 320., 240., 0., 0., 1.], D=[0.]*5,
                               width=640, height=480, distortion_model='plumb_bob')
        transform = np.eye(4)
        transform[:3, :3] = [[0., -1., 0.], [0., 0., -1.], [1., 0., 0.]]
        origin = np.array([.4, .2, 1.])
        transform[:3, 3] = -transform[:3, :3] @ origin
        fov = camera_fov(transform, info, [640, 480])
        np.testing.assert_allclose(fov['origin_xy_m'], origin[:2])
        np.testing.assert_allclose(fov['forward_xy'], [1., 0.])
        np.testing.assert_allclose(fov['boundary_directions_xy'][0], np.array([1., 1.])/np.sqrt(2))
        info.D = [.1, -.02, 0., 0., 0.]
        corrected = camera_fov(transform, info, [640, 480])
        self.assertLess(corrected['boundary_directions_xy'][0][1], fov['boundary_directions_xy'][0][1])
        # Turn the camera left by 90 degrees; the indication must turn with it.
        transform[:3, :3] = transform[:3, :3] @ np.array([[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]])
        transform[:3, 3] = -transform[:3, :3] @ origin
        turned = camera_fov(transform, info, [640, 480])
        np.testing.assert_allclose(turned['forward_xy'], [0., 1.], atol=1e-7)
        self.assertIsNone(camera_fov(transform, None, [640, 480]))
        self.assertIsNone(camera_fov(transform, info, [320, 240]))
        info.distortion_model = 'unsupported'
        self.assertIsNone(camera_fov(transform, info, [640, 480]))


class AnnotationTests(AnnotationCase):
    def test_model_review_uses_full_scan_binding_and_rejects_browse_substitute(self):
        import sqlite3
        from decision.vlm.annotation.backend import render_review
        from decision.vlm.scene_inputs import bev_xy
        buffer = io.BytesIO()
        np.save(buffer,np.array([[5.,3.,100.,1.],[6.,-3.,-100.,1.]],dtype='<f4'),allow_pickle=False)
        full = buffer.getvalue()
        with sqlite3.connect(self.project/'observations.sqlite') as db:
            metadata=json.loads(db.execute('SELECT metadata FROM frames WHERE id=?',('source/20',)).fetchone()[0])
            metadata['model_scan_binding']['sha256']=hashlib.sha256(full).hexdigest()
            db.execute('UPDATE frames SET metadata=? WHERE id=?',(dumps(metadata),'source/20'))
        window=self.store.window('source/20')
        original=self.store.asset
        def asset(ident,kind,display=False):
            return full if ident=='source/20' and kind=='model_scan' else original(ident,kind,display)
        with patch.object(self.store,'asset',side_effect=asset):
            image=self.store.model_image(window,2)
            png=Image.open(io.BytesIO(render_review(self.store,'source/20')[2]))
            np.testing.assert_array_equal(image,png)
        for x,y in ((5.,3.),(6.,-3.)):
            pixel=tuple(map(int,bev_xy(x,y,window['fields']['e'])))
            self.assertNotEqual(image.getpixel(pixel),(245,247,250))
        browse=original('source/20','cloud')
        with patch.object(self.store,'asset',side_effect=lambda ident,kind: browse if kind=='model_scan' else original(ident,kind)):
            with self.assertRaisesRegex(ValueError,'扫描与绑定不符'):
                self.store.model_image(window,2)

    def test_window_isolated_by_local_lifecycle_and_invalid_pose(self):
        import sqlite3
        with sqlite3.connect(self.project/'observations.sqlite') as db:
            for ident, ordinal, raw in db.execute('SELECT id,ordinal,metadata FROM frames').fetchall():
                metadata = json.loads(raw)
                metadata['continuity'] = 'before-reset' if ordinal < 18 else 'after-reset'
                if ordinal == 25:
                    metadata['continuity'] = None
                db.execute('UPDATE frames SET metadata=? WHERE id=?',(dumps(metadata),ident))
        early = self.store.window('source/20')
        self.assertEqual(early['frames'],[None,None,'source/20'])
        self.assertFalse(early['ready'])
        invalid = self.store.window('source/25')
        self.assertEqual(invalid['frames'],[None,None,'source/25'])
        after = self.store.window('source/30')
        self.assertEqual(after['frames'],['source/20',None,'source/30'])
        self.assertFalse(after['ready'])

    def setUp(self):
        super().setUp()
        self.store = Store(self.project)
        self.addCleanup(self.store.close)
        self.owner = 'writer'
        self.store.writer(self.owner, acquire=True)
        self.event = new_event(self.store.sources()[0], 0, 3, '同行与交叉')
        self.event['split'] = 'development'

    def request(self, event=None, revision=0):
        return dict(project_id=self.store.identity, writer_id=self.owner, operation_id=uuid.uuid4().hex,
                    expected_revision=revision, event=copy.deepcopy(event or self.event))

    def complete_t1(self, ident='source/20'):
        label = t1_empty(self.store.window(ident)['fingerprint'])
        label.update(status='complete', groups=[dict(members=['track:A', 'track:B'], relation='w', roles=[])],
                     reviewer='人工测试', reviewed_at='2026-10-19T00:00:00+00:00')
        self.event['t1'][ident] = label
        return label

    def test_causal_window_and_missing_history(self):
        window = self.store.window('source/20')
        self.assertEqual(window['frames'], ['source/10', 'source/15', 'source/20'])
        self.assertEqual(window['fields']['dt'], [-1., -.5, 0.])
        self.assertEqual(window['mapping'], {'track:A': 0, 'track:B': 1})
        self.assertFalse(self.store.window('source/0')['ready'])

    def test_delete_requires_current_revision_writer_and_matching_receipt(self):
        self.store.commit(self.request())
        request = dict(project_id=self.store.identity,writer_id=self.owner,operation_id=uuid.uuid4().hex,
                       expected_revision=0,action='delete',event_id=self.event['id'])
        with self.assertRaises(Conflict):
            self.store.commit(request)
        request.update(expected_revision=1,writer_id='another-writer')
        with self.assertRaises(Conflict):
            self.store.commit(request)
        request['writer_id'] = self.owner
        self.store.commit(request)
        request['event_id'] = 'different-event'
        with self.assertRaisesRegex(Conflict,'同一操作ID'):
            self.store.commit(request)

    def test_single_writer_and_cas_reject_stale_edits(self):
        with self.assertRaises(Conflict):
            self.store.writer('another', acquire=True)
        result = self.store.commit(self.request())
        with self.assertRaises(Conflict):
            self.store.commit(self.request(revision=0))
        self.assertEqual(result['revision'], 1)

    def test_input_binding_and_incomplete_history_cannot_be_gold(self):
        label = self.complete_t1()
        label['binding'] = 'old-input'
        with self.assertRaisesRegex(ValueError, '输入已改变'):
            self.store.commit(self.request())
        self.event['t1'].clear()
        self.complete_t1('source/0')
        with self.assertRaisesRegex(ValueError, '不足'):
            self.store.commit(self.request())

    def test_identity_edits_invalidate_reviewed_answers(self):
        self.complete_t1()
        result = self.store.commit(self.request())
        updated = result['document']
        updated['persons']['person-A'] = dict(name='A')
        updated['links'].append(dict(key='track:A', person_id='person-A', start_ns=1700000000000000000,
                                     end_ns=1700000003000000000))
        result = self.store.commit(self.request(updated, 1))
        self.assertEqual(result['document']['t1']['source/20']['status'], 'draft')

    def test_same_source_cannot_escape_split_by_renaming_root(self):
        self.store.commit(self.request())
        another = new_event(self.store.sources()[0], 0, 1, '相同bag另一事件')
        another.update(split='holdout', root_group='renamed')
        with self.assertRaisesRegex(ValueError, '跨数据划分'):
            self.store.commit(self.request(another))

    def test_t2_facts_export_does_not_invent_history_or_repair_missing_pid(self):
        self.event['persons']['person-A'] = dict(name='目标A')
        self.event['links'].append(dict(key='track:A', person_id='person-A', start_ns=1700000000000000000,
                                       end_ns=1700000003000000000))
        label = t2_empty(self.store.window('source/20')['fingerprint'])
        label.update(status='complete', visibility='clear', true_key='track:A', plausible=['track:A'], match='unique',
                     coverage='represented', reviewer='人工测试', reviewed_at='2026-10-19T00:00:00+00:00')
        self.event['targets']['target'] = dict(id='target', description='穿灰衣的人', person_id='person-A',
                                             absent=False, reference_frame='source/10', samples={'source/20': label})
        self.store.commit(self.request())
        out = self.root / 'export'
        summary = export_project(self.project, out)
        result = json.loads((out / 't2.jsonl').read_text())
        self.assertEqual(summary['counts'], dict(t1=0, t2=1))
        self.assertNotIn('s', result)
        self.assertEqual(result['label_kind'], 'fixed_facts_not_history_state_gold')
        self.assertEqual(result['facts']['true_key'], 'track:A')

    def test_auxiliary_missing_person_stays_out_of_model_input(self):
        self.event['persons']['hidden'] = dict(name='漏检人物')
        self.event['auxiliary']['source/20'] = [dict(key='aux:missing', rect=[100, 100, 160, 350])]
        self.event['links'].append(dict(key='aux:missing', person_id='hidden', start_ns=1700000002000000000,
                                       end_ns=1700000002000000000))
        label = t2_empty(self.store.window('source/20')['fingerprint'])
        label.update(status='complete', visibility='clear', true_key='aux:missing', plausible=[], match='insufficient',
                     coverage='missed', reviewer='人工测试', reviewed_at='2026-10-19T00:00:00+00:00')
        self.event['targets']['target'] = dict(id='target', description='背包的人', person_id='hidden', absent=False,
                                             reference_frame='source/10', samples={'source/20': label})
        self.store.commit(self.request())
        self.assertNotIn('aux:missing', self.store.window('source/20')['mapping'])
