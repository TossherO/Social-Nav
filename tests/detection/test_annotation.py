"""Pedestrian annotation, dataset splits and training export."""

import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from perception.detection_tracking.annotation.backend import LocalBackend
from perception.detection_tracking.annotation.data import (
    Store, blank_review, dumps, edit_review, empty_review, input_fingerprint, validate_review,
)
from perception.detection_tracking.annotation.export import (
    center_info, check_splits, export_project, plan_export,
)
from perception.detection_tracking.annotation.poses import RecordedPoses
from perception.detection_tracking.training.simpledet3d.simple_det3d.datasets.rosbag_centers import (
    load_rosbag_centers,
)


BOUNDS = [-4.8, -9.6, -1.5, 14.4, 9.6, 4.5]
BOXES = [[3., 1., .6, .6, .6, 1.7, 0., .85], [6., -2., .5, .6, .6, 1.7, 0., .4]]


class PeopleAnnotationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.store = Store(Path(self.temporary.name) / 'review', create=True,
                           settings={}, effective={'DATA_CONFIG': {'POINT_CLOUD_RANGE': BOUNDS}})
        self.addCleanup(self.store.close)
        with self.store.connection:
            self.store.connection.execute('INSERT INTO sources VALUES (?,?,?,?,?,?,?,?,?)',
                ('source', 'unused.bag', '{}', '/points', '', 'capture', 'place', 'train', 1))
            self.store.connection.execute('INSERT INTO frames '
                '(id,source_id,ordinal,stamp_ns,record_ns,record_rank,sensor_frame,fingerprint,review) '
                'VALUES (?,?,?,?,?,?,?,?,?)', ('source/0', 'source', 0, 1000000001, 2000000000, 0, 'rslidar', 'bound', dumps(blank_review())))

    def reviewed(self):
        self.store.save_candidates('source/0', BOXES, {'checkpoint_sha256': 'test'}, 'bound')
        review = self.store.frame('source/0')['review']
        review = edit_review(review, 'decision', BOUNDS, BOXES, candidate='0', decision='rejected')
        review = edit_review(review, 'decision', BOUNDS, BOXES, candidate='1', decision='accepted')
        review = edit_review(review, 'add', BOUNDS, xy=[4., 3.])
        review['status'] = 'complete'
        self.store.save_review('source/0', review)
        return review

    def test_local_backend_uses_thread_local_connections_and_preserves_cas(self):
        backend = LocalBackend(self.store.path)
        self.addCleanup(backend.close)
        original = self.store.frame('source/0')['review']
        review = edit_review(original, 'add', BOUNDS, xy=[0., 0.])
        with ThreadPoolExecutor(max_workers=1) as worker:
            snapshot = worker.submit(backend.prepare, lambda _: None).result()
            self.assertEqual(snapshot['bounds'], BOUNDS)
            self.assertEqual(snapshot['rows'][0]['id'], 'source/0')
            frame = worker.submit(backend.save_review, 'source/0', review, original).result()
            self.assertEqual(frame['review'], review)
            with self.assertRaisesRegex(ValueError, '其他窗口'):
                worker.submit(backend.save_review, 'source/0', original, original).result()
            worker.submit(backend.set_meta, 'point_scale', 2.).result()
            worker.submit(backend.save_position, frame).result()
        self.assertEqual(self.store.meta('point_scale'), 2.)
        self.assertEqual(self.store.meta('last_frames'), {'source': 'source/0'})
        self.assertEqual(self.store.frame('source/0')['review'], review)

    def test_rejection_and_missing_person_export_only_final_centers(self):
        self.reviewed()
        info = center_info(self.store.frame('source/0'), BOUNDS)
        np.testing.assert_allclose(info['gt_boxes'][:, :2], [[6., -2.], [4., 3.]])
        np.testing.assert_array_equal(info['gt_box_reg_mask'], [[1, 1, 0, 0, 0, 0, 0, 0]] * 2)
        self.assertFalse(info['roi_supervision_enabled'])
        self.assertTrue(info['is_target_domain'])
        self.assertNotIn('lidar2global', info)

    def test_complete_empty_is_distinct_from_unreviewed_empty(self):
        frame = self.store.frame('source/0')
        with self.assertRaises(ValueError):
            center_info(frame, BOUNDS)
        frame['review']['status'] = 'complete'
        info = center_info(frame, BOUNDS)
        self.assertEqual(info['gt_boxes'].shape, (0, 7))
        self.assertEqual(info['gt_box_reg_mask'].shape, (0, 8))
        frame['fingerprint'] = None
        with self.assertRaises(ValueError):
            center_info(frame, BOUNDS)

    def test_pending_and_uncertain_cannot_be_background(self):
        review = blank_review()
        for state in ('pending', 'uncertain'):
            review['decisions'] = {'0': state}
            review['status'] = 'complete'
            with self.assertRaises(ValueError):
                validate_review(review, BOUNDS)

    def test_explicit_empty_rejects_hidden_candidates_and_exports_bound_background(self):
        original = self.reviewed()
        original['note'] = 'checked full point-cloud range'
        original['decisions']['0'] = 'uncertain'
        empty = empty_review(original, BOUNDS, BOXES)
        self.assertEqual(empty['status'], 'complete')
        self.assertEqual(empty['centers'], [])
        self.assertEqual(empty['decisions'], {'0': 'rejected', '1': 'rejected'})
        self.assertEqual(empty['note'], original['note'])
        self.assertEqual(len(original['centers']), 2)
        self.store.save_review('source/0', empty)
        frame = self.store.frame('source/0')
        self.assertEqual(frame['candidates'], BOXES)
        info = center_info(frame, BOUNDS)
        self.assertTrue(info['center_label_is_exhaustive'])
        self.assertEqual(info['gt_boxes'].shape, (0, 7))
        self.assertEqual(empty_review(blank_review(), BOUNDS, [])['status'], 'complete')
        with self.store.connection:
            self.store.connection.execute('UPDATE frames SET fingerprint=NULL WHERE id=?', ('source/0',))
        with self.assertRaisesRegex(ValueError, '有效扫描'):
            self.store.save_review('source/0', empty)

    def test_clear_sequence_only_resets_its_human_work_and_preserves_detection_cache(self):
        self.reviewed()
        other = edit_review(blank_review(), 'add', BOUNDS, xy=[4., 2.])
        other['note'] = 'keep other bag'
        with self.store.connection:
            self.store.connection.execute('INSERT INTO sources VALUES (?,?,?,?,?,?,?,?,?)',
                ('other', 'other.bag', '{}', '/points', '', 'capture', 'place', 'train', 1))
            for ident, source, ordinal, fingerprint, review in [
                ('source/1', 'source', 1, None, dict(blank_review(), status='draft', note='outside visible time range')),
                ('other/0', 'other', 0, 'other-bound', other),
            ]:
                self.store.connection.execute('INSERT INTO frames '
                    '(id,source_id,ordinal,stamp_ns,record_ns,record_rank,sensor_frame,fingerprint,review) '
                    'VALUES (?,?,?,?,?,?,?,?,?)', (ident, source, ordinal, 3000000000, 3000000000, 0, 'rslidar', fingerprint, dumps(review)))
        self.store.save_position(self.store.frame('source/0'))
        self.store.set_meta('sample_intervals', {'source': .5, 'other': 1.})
        positions = self.store.meta('last_frames')
        immutable = list(self.store.connection.execute('SELECT id,candidates,model,fingerprint FROM frames ORDER BY id'))
        result = self.store.reset_source_reviews('source')
        self.assertEqual(result, {'frames': 2, 'cleared': 2})
        first = self.store.frame('source/0')['review']
        self.assertEqual(first, dict(blank_review(), decisions={'0':'pending','1':'pending'}))
        self.assertEqual(self.store.frame('source/1')['review'], blank_review())
        self.assertEqual(self.store.frame('other/0')['review'], other)
        self.assertEqual(immutable, list(self.store.connection.execute('SELECT id,candidates,model,fingerprint FROM frames ORDER BY id')))
        self.assertEqual(self.store.meta('last_frames'), positions)
        self.assertEqual(self.store.meta('sample_intervals'), {'source': .5, 'other': 1.})
        with self.assertRaises(KeyError):
            self.store.reset_source_reviews('unknown')

    def test_late_candidate_does_not_overwrite_completed_manual_review(self):
        review = edit_review(blank_review(), 'add', BOUNDS, xy=[4., 3.])
        review['status'] = 'complete'
        self.store.save_review('source/0', review)
        self.store.save_candidates('source/0', BOXES, {'checkpoint_sha256': 'test'}, 'bound')
        self.assertEqual(self.store.frame('source/0')['review'], review)
        self.assertEqual(len(center_info(self.store.frame('source/0'), BOUNDS)['gt_boxes']), 1)

    def test_wrong_input_and_model_cannot_replace_review_basis(self):
        with self.assertRaises(ValueError):
            self.store.save_candidates('source/0', [[1, 2], [3, 4], [5, 6], [7, 8]], {}, 'bound')
        with self.assertRaises(ValueError):
            self.store.save_candidates('source/0', BOXES, {}, 'different')
        original = self.reviewed()
        with self.assertRaises(ValueError):
            self.store.save_candidates('source/0', BOXES, {'checkpoint_sha256': 'other'}, 'bound')
        self.assertEqual(self.store.frame('source/0')['review'], original)

    def test_concurrent_edit_is_not_silently_overwritten(self):
        original = blank_review()
        one = edit_review(original, 'add', BOUNDS, xy=[4., 2.])
        self.store.save_review('source/0', one, expected=original)
        two = edit_review(original, 'add', BOUNDS, xy=[5., 2.])
        with self.assertRaisesRegex(ValueError, '其他窗口'):
            self.store.save_review('source/0', two, expected=original)

    def test_source_and_location_splits_do_not_leak(self):
        train = dict(root_group='capture_a', location_group='room', split='train')
        val = dict(root_group='capture_b', location_group='room', split='val')
        with self.assertRaises(ValueError):
            check_splits([train, val])
        val['location_group'] = 'other_room'
        check_splits([train, val])
        val['root_group'] = 'capture_a'
        with self.assertRaises(ValueError):
            check_splits([train, val])

    def test_offline_processes_each_scan_and_resume_preserves_human_edits(self):
        from perception.detection_tracking.annotation.offline import predict_project
        with self.store.connection:
            self.store.connection.execute('UPDATE frames SET fingerprint=NULL')
            self.store.connection.execute('INSERT INTO frames '
                '(id,source_id,ordinal,stamp_ns,record_ns,record_rank,sensor_frame,review) '
                'VALUES (?,?,?,?,?,?,?,?)', ('source/1', 'source', 1, 1100000001, 2100000000, 0, 'rslidar', dumps(blank_review())))
        manual = edit_review(blank_review(), 'add', BOUNDS, xy=[4., 3.])
        self.store.save_review('source/0', manual)
        def stamp(ns):
            return SimpleNamespace(to_nsec=lambda: ns)
        messages = [('/points', SimpleNamespace(header=SimpleNamespace(stamp=stamp(s), frame_id='rslidar')), stamp(r))
                    for s, r in [(1000000001, 2000000000), (1100000001, 2100000000)]]
        with patch('perception.detection_tracking.annotation.offline.index_source'), \
             patch('perception.detection_tracking.annotation.offline.BagReader') as reader, \
             patch('perception.detection_tracking.annotation.offline.decode_cloud', return_value=np.array([[3., 1., .5, 128]], dtype=np.float32)), \
             patch('perception.detection_tracking.annotation.offline.DetectorClient') as client:
            reader.return_value.bag.read_messages.side_effect = lambda **_: iter(messages)
            client.return_value.metadata = dict(point_cloud_range=BOUNDS, checkpoint_sha256='test')
            client.return_value.predict.return_value = BOXES
            result = predict_project(self.store.path, 'unused', '0', lambda _: None)
            self.assertTrue(result['complete'])
            self.assertEqual(result['processed'], 2)
            self.assertAlmostEqual(result['sources'][0]['observation_hz'], 10.)
            self.assertEqual(self.store.frame('source/0')['review'], manual)
            self.assertEqual(result['sources'][0]['missing_predictions'], 0)
            client.return_value.predict.reset_mock()
            result = predict_project(self.store.path, 'unused', '0', lambda _: None)
            self.assertEqual(result['reused'], 2)
            client.return_value.predict.assert_not_called()

    def test_multiframe_precompute_requires_recorded_poses_before_loading_gpu(self):
        from perception.detection_tracking.annotation.offline import predict_project
        self.store.set_meta('effective', {'DATA_CONFIG': {'POINT_CLOUD_RANGE': BOUNDS, 'MAX_SWEEPS': 3}})
        with patch('perception.detection_tracking.annotation.offline.index_source'), \
             patch('perception.detection_tracking.annotation.offline.DetectorClient') as client:
            with self.assertRaisesRegex(ValueError, '--pose-results'):
                predict_project(self.store.path, 'unused', '0', lambda _: None)
            client.assert_not_called()


def points_for(frame):
    return np.array([[frame['ordinal'] + 1., 0., .5, 128.]], dtype='<f4')


class FakeBagReader:
    calls = []
    missing_rgb = False

    def __init__(self, source):
        self.source = source

    def read(self, frame, rgb=True, max_rgb_age_s=.1):
        self.calls.append((frame['id'], rgb))
        image = np.full((2, 3, 3), frame['ordinal'], dtype=np.uint8) if rgb and not self.missing_rgb else None
        return points_for(frame), image, frame['stamp_ns'] - 1000000 if image is not None else None

    def close(self):
        pass


class PeopleDatasetExportTests(unittest.TestCase):
    def pose_run(self, source, mode='localization', invalid=(), generations=None):
        directory = self.root / 'poses' / mode / source
        directory.mkdir(parents=True, exist_ok=True)
        run = dict(bag=source + '.bag', mode=mode, success=True, backend='roll_fast_lio',
                   assume_stationary=False, geometry_accuracy_verified=False,
                   playback={'bag_fingerprint': {}})
        (directory/'run.json').write_text(json.dumps(run))
        rows = []
        for i in range(6 if source == 'a' else 1):
            # One quarter-turn orientation makes world X motion become local Y.
            row = dict(stamp_ns=1000000000+i*100000000, position=[float(i),0.,0.],
                       quaternion_xyzw=[0.,0.,2**-.5,2**-.5], frame_id='odom', child_frame_id='rslidar',
                       session_id='session-'+source, generation=(generations or {}).get(i,0),
                       health=2 if i in invalid else 0, status='INITIALIZING' if i in invalid else 'TRACKING',
                       reason='imu_initialization' if i in invalid else '', source='fast_lio',
                       has_map_pose=mode=='localization', map_frame='map', map_revision=i,
                       map_position=[float(i*100),0.,0.], map_quaternion_xyzw=[0.,0.,0.,1.])
            rows.append(row)
        (directory/'localization.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
        return directory

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.project = self.root / 'project'
        store = Store(self.project, create=True, settings={}, effective={'DATA_CONFIG': {'POINT_CLOUD_RANGE': BOUNDS}})
        try:
            for source, count, split in [('a', 6, 'train'), ('b', 1, 'val')]:
                with store.connection:
                    store.connection.execute('INSERT INTO sources VALUES (?,?,?,?,?,?,?,?,?)',
                        (source, source + '.bag', '{}', '/points', '/rgb', 'capture-' + source, 'place-' + source, split, 1))
                    for ordinal in range(count):
                        ident = '%s/%08d' % (source, ordinal)
                        stamp = 1000000000 + ordinal * 100000000
                        record = 2000000000 + ordinal * 100000000
                        frame = dict(id=ident, source_id=source, ordinal=ordinal, stamp_ns=stamp, sensor_frame='rslidar')
                        binding = input_fingerprint(points_for(frame), source, ident, stamp / 1e9, 'rslidar')
                        store.connection.execute('INSERT INTO frames '
                            '(id,source_id,ordinal,stamp_ns,record_ns,record_rank,sensor_frame,fingerprint,review) VALUES (?,?,?,?,?,?,?,?,?)',
                            (ident, source, ordinal, stamp, record, 0, 'rslidar', binding, dumps(blank_review())))
                for ordinal in range(count):
                    ident = '%s/%08d' % (source, ordinal)
                    store.save_candidates(ident, BOXES, {'checkpoint_sha256': 'fixture'}, store.frame(ident)['fingerprint'])
                if source == 'a':
                    review = store.frame('a/00000001')['review']
                    review = edit_review(review, 'decision', BOUNDS, BOXES, candidate='0', decision='accepted')
                    review = edit_review(review, 'add', BOUNDS, xy=[.2, .3])
                    store.save_review('a/00000001', review)
                    review = store.frame('a/00000002')['review']
                    review = edit_review(review, 'decision', BOUNDS, BOXES, candidate='0', decision='rejected')
                    review = edit_review(review, 'decision', BOUNDS, BOXES, candidate='1', decision='accepted')
                    store.save_review('a/00000002', dict(review, status='complete'))
                    store.save_review('a/00000003', edit_review(store.frame('a/00000003')['review'], 'skip', BOUNDS))
                    # Existing legacy auto-enrolled draft: preserve source state, but no fake negative label.
                    store.save_review('a/00000005', dict(store.frame('a/00000005')['review'], status='draft'))
                else:
                    review = store.frame('b/00000000')['review']
                    for candidate in ('0', '1'):
                        review = edit_review(review, 'decision', BOUNDS, BOXES, candidate=candidate, decision='rejected')
                    store.save_review('b/00000000', dict(review, status='complete'))
        finally:
            store.close()
        FakeBagReader.calls = []
        FakeBagReader.missing_rgb = False
        self.reader_patch = patch('perception.detection_tracking.annotation.export.BagReader', FakeBagReader)
        self.reader_patch.start()
        self.addCleanup(self.reader_patch.stop)

    def test_raw_history_uses_unmarked_scans_deduplicates_and_stays_within_bag(self):
        plan = plan_export(self.project, history_frames=2)
        self.assertEqual(plan['counts']['samples'], 4)
        self.assertEqual(plan['counts']['pointclouds'], 7)
        self.assertEqual(plan['counts']['history_only_pointclouds'], 3)
        self.assertEqual(plan['counts']['samples_with_short_history'], 2)
        sample = next(s for s in plan['samples'] if s['id'] == 'a/00000005')
        self.assertEqual([h['pointcloud_id'] for h in sample['history']], ['a/00000004', 'a/00000003'])
        self.assertTrue(all(h['time_lag_s'] > 0 for s in plan['samples'] for h in s['history']))
        self.assertEqual(plan['samples'][-1]['history'], [])
        stride = plan_export(self.project, history_frames=2, history_stride=2, sequences=['a'])
        sample = next(s for s in stride['samples'] if s['ordinal'] == 5)
        self.assertEqual([h['pointcloud_id'] for h in sample['history']], ['a/00000003', 'a/00000001'])
        self.assertFalse(FakeBagReader.calls)

    def test_export_has_only_clouds_current_images_and_verified_xy_labels(self):
        out = self.root / 'dataset'
        counts = export_project(self.project, out, history_frames=2)
        self.assertEqual(set(p.name for p in out.iterdir()), {'points', 'images', 'annotations.json'})
        document = json.loads((out / 'annotations.json').read_text())
        self.assertEqual(counts['images'], 4)
        self.assertEqual(len(list(out.glob('points/**/*.bin'))), 7)
        self.assertEqual(len(list(out.glob('images/**/*.png'))), 4)
        self.assertEqual(len(FakeBagReader.calls), 7)
        self.assertEqual(sum(rgb for _, rgb in FakeBagReader.calls), 4)
        first = document['samples'][0]
        self.assertEqual([c['xy'] for c in first['annotation']['centers']], [[3., 1.], [.2, .3]])
        self.assertFalse(first['annotation']['center_label_is_exhaustive'])
        self.assertEqual(first['annotation']['ignored_candidate_count'], 1)
        self.assertNotIn('gt_boxes', first['annotation'])
        for sample in document['samples']:
            pixels = np.asarray(Image.open(out / sample['image']['path']))
            self.assertTrue(np.all(pixels == sample['ordinal']))
        clouds = {p['id']: p for p in document['pointclouds']}
        for cloud in clouds.values():
            raw = np.fromfile(out / cloud['path'], dtype='<f4').reshape(-1,4)
            self.assertEqual(input_fingerprint(raw, cloud['source_id'], cloud['id'], cloud['stamp_ns']/1e9, cloud['sensor_frame']), cloud['input_fingerprint'])
        infos = load_rosbag_centers(out / 'annotations.json', 'train', point_cloud_range=BOUNDS)
        self.assertEqual(len(infos), 3)
        self.assertFalse(infos[0]['center_label_is_exhaustive'])
        self.assertTrue(infos[1]['center_label_is_exhaustive'])
        self.assertFalse(infos[2]['center_label_is_exhaustive'])
        self.assertEqual(infos[2]['gt_boxes'].shape, (0,7))
        np.testing.assert_array_equal(infos[0]['gt_box_reg_mask'], [[1,1,0,0,0,0,0,0]]*2)
        with self.assertRaisesRegex(ValueError, '补偿'):
            load_rosbag_centers(out / 'annotations.json', 'train', max_sweeps=3)

    def test_unsplit_export_is_allowed_but_training_is_blocked(self):
        store = Store(self.project)
        try:
            store.set_group('a', 'capture-a', '', 'unassigned')
        finally:
            store.close()
        out = self.root / 'unsplit'
        export_project(self.project, out)
        with self.assertRaisesRegex(ValueError, '划分'):
            load_rosbag_centers(out / 'annotations.json', 'train')

    def test_wrong_history_binding_and_noncausal_time_fail(self):
        store = Store(self.project)
        try:
            with store.connection:
                store.connection.execute("UPDATE frames SET fingerprint='wrong' WHERE id='a/00000000'")
        finally:
            store.close()
        with self.assertRaisesRegex(ValueError, '绑定'):
            export_project(self.project, self.root/'wrong', history_frames=1)
        store = Store(self.project)
        try:
            with store.connection:
                store.connection.execute("UPDATE frames SET stamp_ns=9000000000 WHERE id='a/00000000'")
        finally:
            store.close()
        with self.assertRaisesRegex(ValueError, '因果'):
            plan_export(self.project, history_frames=1)

    def test_pose_lifecycle_boundary_is_not_used_as_motion(self):
        self.pose_run('a',generations={2:1}); self.pose_run('b','odometry')
        plan=plan_export(self.project,history_frames=2,pose_results=self.root/'poses')
        sample=next(s for s in plan['samples'] if s['id']=='a/00000002')
        self.assertTrue(sample['motion']['current_pose_valid'])
        self.assertEqual(sample['motion']['usable_history_frames'],0)
        self.assertTrue(all(h['current_from_history'] is None and h['pose_reason']=='pose_lifecycle_mismatch'
                            for h in sample['history']))

    def test_pose_matching_never_uses_future_or_hides_a_new_invalid_state(self):
        self.pose_run('a',invalid=(1,)); self.pose_run('b','odometry')
        store=Store(self.project,read_only=True)
        try:
            source=dict(store.connection.execute("SELECT * FROM sources WHERE id='a'").fetchone())
        finally:
            store.close()
        provider=RecordedPoses(self.root/'poses',source,.02)
        frame=dict(stamp_ns=999999999,sensor_frame='rslidar')
        self.assertEqual(provider.resolve(frame)['reason'],'before_first_pose')
        frame['stamp_ns']=1099000000  # A valid future estimate exists but is ineligible.
        self.assertEqual(provider.resolve(frame)['reason'],'pose_too_old')
        frame['stamp_ns']=1100000000
        self.assertTrue(provider.resolve(frame)['reason'].startswith('pose_invalid:'))
        frame.update(stamp_ns=1200000000,sensor_frame='other_lidar')
        self.assertEqual(provider.resolve(frame)['reason'],'sensor_frame_mismatch')
