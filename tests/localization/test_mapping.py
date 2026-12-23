"""Building floor maps and updating selected areas with new scans."""

import contextlib
import io
import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import yaml

from perception.environment.layers import load_config
from perception.environment.poses import PoseTimeline
from perception.environment.scans import sealed_scan_summary
from perception.mapping_localization import build_map, update_map_workflow as workflow
from perception.mapping_localization.manual_edit import read_xyzi
from perception.mapping_localization.results import file_fingerprint, map_fingerprint
from perception.mapping_localization.update_map import update

from tests.fixtures.mapping import registered_map_inputs


class FakeSession:
    """Synthetic estimator for lifecycle tests, never a SLAM accuracy result."""
    def __init__(self, config_path, **kwargs):
        self.config = yaml.safe_load(Path(config_path).read_text())
        self.jobs = SimpleNamespace(qsize=lambda: 0)
        self.error = None
        self.calls = []
        self.valid = True
        self.failure_at = None

    def step(self, batch):
        self.calls.append('step')
        if self.failure_at == self.calls.count('step'):
            raise RuntimeError('synthetic estimator failure')
        stamp = batch['end']
        state = dict(stamp_s=stamp, stamp_ns=round(stamp*1e9), frame_id='odom', child_frame_id='rslidar',
                     session_id='synthetic', generation=0, position=[0., 0., 0.],
                     quaternion_xyzw=[0., 0., 0., 1.], health=0 if self.valid else 2)
        cloud = np.array([[1., 0., 0., 1., -50.], [2., 0., 0., 1., 0.]], np.float32)
        front = dict(valid=self.valid, reason=0 if self.valid else 1, residual=.01, gyro_bias=np.zeros(3),
                     acc_bias=np.zeros(3), processing_ms=2., matching_ms=1., map_update_ms=.5, effective_points=2)
        return state, {}, cloud, front, None

    def save(self, path):
        self.calls.append('save')
        root = Path(path)
        (root/'keyframes').mkdir(parents=True)
        (root/'manifest.yaml').write_text('format: roll_keyframes_v1\nframe: map\nkeyframes: 1\n')
        (root/'keyframes/poses.txt').write_text('10 0 0 0 0 0 0 0 1\n')
        (root/'GlobalMap.pcd').write_text('SYNTHETIC TEST CLOUD, NOT A REAL SLAM MAP\n')
        (root/'COMPLETE').write_text('synthetic\n')

    def close(self):
        self.calls.append('close')


class BuildMapTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.bag = self.root/'input.bag'
        self.bag.write_bytes(b'SYNTHETIC INPUT; SENSOR READER IS MOCKED')
        self.original = self.bag.read_bytes()
        self.out = self.root/'run'
        self.session = None
        self.bag_count = 3
        self.raw_count = 3
        self.drop_last = False

    def args(self, *extra):
        return build_map.parser().parse_args(['--bag', str(self.bag), '--out', str(self.out), '--pipeline', 'raw',
                                              '--people-filter', 'off', *extra])

    def make_session(self, *args, **kwargs):
        self.session = FakeSession(*args, **kwargs)
        return self.session

    def raw(self, *args, **kwargs):
        return iter([('/rslidar_points', index, None) for index in range(self.raw_count)])

    def observations(self, path, config, *, messages):
        for topic, index, unused in messages:
            if self.drop_last and index == self.raw_count-1:
                continue
            yield dict(end=10.+index*.1, sensor_frame='rslidar')

    def run_fake(self, *extra, stop=None, session_factory=None):
        with patch.object(build_map, 'bag_metadata', side_effect=lambda *args:
                dict(lidar_scans=self.bag_count, start_s=10., end_s=11.)), \
                patch('perception.sensors.observations.selected_messages', side_effect=self.raw), \
                patch('perception.sensors.observations.bag_observations', side_effect=self.observations), \
                patch('perception.mapping_localization.runtime.LocalizationSession', side_effect=session_factory or self.make_session), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return build_map.build(self.args(*extra), stop=stop)

    def test_success_seals_source_bound_scans_and_final_pose_consumer_can_read_them(self):
        summary = self.run_fake()
        self.assertTrue(summary['success'])
        self.assertEqual(summary['counts']['selected_lidar_scans'], 3)
        self.assertEqual(summary['counts']['scans'], 3)
        self.assertEqual(summary['counts']['journal_scans'], 3)
        self.assertEqual(self.session.calls, ['step', 'step', 'step', 'save', 'close'])
        run = json.loads((self.out/'run.json').read_text())
        self.assertIn('environment_scans_fingerprint', run)
        self.assertIn('map_fingerprint', run['playback'])
        self.assertEqual(sealed_scan_summary(self.out/'environment/scans.sqlite')['records'], 3)
        rows = [json.loads(line) for line in (self.out/'localization.jsonl').read_text().splitlines()]
        timeline = PoseTimeline(rows, load_config()['poses'], np.loadtxt(self.out/'map/keyframes/poses.txt', ndmin=2))
        self.assertEqual(timeline.bound_keyframes, 1)
        self.assertIsNotNone(timeline.at(10.1, exact_ns=10100000000))
        self.assertEqual(self.bag.read_bytes(), self.original)

    def test_estimator_failure_never_seals_or_exports_partial_input(self):
        def session_factory(*args, **kwargs):
            session = self.make_session(*args, **kwargs)
            session.failure_at = 2
            return session
        with self.assertRaisesRegex(RuntimeError, 'synthetic estimator failure'):
            self.run_fake(session_factory=session_factory)
        run = json.loads((self.out/'run.json').read_text())
        self.assertFalse(run['success'])
        self.assertNotIn('environment_scans_fingerprint', run)
        self.assertNotIn('save', self.session.calls)
        self.assertEqual(self.session.calls[-1], 'close')
        with self.assertRaises(ValueError):
            sealed_scan_summary(self.out/'environment/scans.sqlite')

    def test_requested_detector_failure_cannot_export_an_unfiltered_map(self):
        with patch('perception.mapping_localization.mapping_detector.MappingPeopleFilter',
                   side_effect=RuntimeError('detector initialization failed')):
            with self.assertRaisesRegex(RuntimeError, 'detector initialization failed'):
                self.run_fake('--people-filter', 'conservative', '--detector-python', '/usr/bin/python3')
        self.assertIsNone(self.session)
        run = json.loads((self.out/'run.json').read_text())
        self.assertFalse(run['success'])
        self.assertEqual(run['people_filter']['mode'], 'conservative')
        self.assertFalse((self.out/'map').exists())

    def test_full_bag_count_mismatch_is_not_reported_as_complete(self):
        self.bag_count = 4
        with self.assertRaisesRegex(RuntimeError, 'Not all bag scans'):
            self.run_fake()

    def test_interruption_during_export_does_not_mark_run_successful(self):
        stop = threading.Event()
        def session_factory(*args, **kwargs):
            session = self.make_session(*args, **kwargs)
            original = session.save
            def save(path):
                original(path)
                stop.set()
            session.save = save
            return session
        with self.assertRaisesRegex(InterruptedError, 'during map export'):
            self.run_fake(stop=stop, session_factory=session_factory)
        run = json.loads((self.out/'run.json').read_text())
        self.assertFalse(run['success'])
        self.assertEqual(run['termination'], 'cancelled')
        self.assertNotIn('environment_scans_fingerprint', run)

    def test_bad_paths_and_intervals_are_rejected_before_output_creation(self):
        for arguments in (('--start', '-1'), ('--duration', 'nan'), ('--backend-timeout', '0'),
                          ('--loop-min-gap', '-1'), ('--loop-min-gap', 'nan'),
                          ('--loop-min-gap', '8'), ('--loop-adaptive-noise',)):
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                build_map.validate(self.args(*arguments))
        self.out.mkdir()
        with self.assertRaises(FileExistsError):
            build_map.validate(self.args())
        self.out.rmdir()
        self.out.symlink_to(self.root/'does-not-exist')
        with self.assertRaises(FileExistsError):
            build_map.validate(self.args())

    def test_explicit_clock_mismatch_is_rejected_before_native_constructor(self):
        from perception.mapping_localization.configuration import DEFAULT_CALIBRATION
        config = yaml.safe_load(DEFAULT_CALIBRATION.read_text())
        config['common']['imu_time_offset'] = -.04
        config['calibration']['deployment_clock_group'] = 'synthetic_A'
        calibration = self.root/'calibration.yaml'
        calibration.write_text(yaml.safe_dump(config))
        with self.assertRaisesRegex(ValueError, 'clock group mismatch'):
            self.run_fake('--lidar-imu-calibration', str(calibration), '--sensor-clock-group', 'synthetic_B')
        self.assertIsNone(self.session)
        self.assertFalse(self.out.exists())

    def test_localization_can_wait_with_one_pending_scan(self):
        queue = SimpleNamespace(pending=1)
        queue.qsize = lambda: queue.pending
        class Stop:
            def is_set(self): return False
            def wait(self, _): queue.pending = 0
        build_map.wait_for_backend(SimpleNamespace(error=None,jobs=queue),Stop(),1.,max_pending=1)
        self.assertEqual(queue.pending,0)


class FloorMappingWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.bag = self.root/'source.bag'; self.bag.write_bytes(b'synthetic bag')
        self.library = self.root/'roll.so'; self.library.write_bytes(b'synthetic library')
        self.output = self.root/'mapping'

    def args(self, *extra):
        return build_map.parser().parse_args(['--bag', str(self.bag), '--out', str(self.output),
                                              '--roll-library', str(self.library), *extra])

    def test_failure_preserves_raw_and_marks_whole_pipeline_incomplete(self):
        def raw(args, stop):
            path = Path(args.out); path.mkdir(); (path/'saved').write_text('raw evidence')
            return {'counts': {'valid': 1, 'scans': 1}}
        def fail_after_partial_publication(source, output, summary, stop):
            (output/'map').symlink_to('raw/map', target_is_directory=True)
            raise ValueError('floor unavailable')
        with patch.object(build_map, '_build_raw', side_effect=raw), \
             patch.object(build_map, 'finish_floor_pipeline', side_effect=fail_after_partial_publication):
            with self.assertRaisesRegex(ValueError, 'floor unavailable'):
                build_map.build(self.args())
        self.assertTrue((self.output/'raw/saved').is_file())
        self.assertFalse(json.loads((self.output/'run.json').read_text())['success'])
        self.assertFalse((self.output/'map').is_symlink())

    def test_publish_exposes_the_optimized_map_and_bound_raw_scans(self):
        self.output.mkdir(); raw = self.output/'raw'; raw.mkdir()
        (raw/'environment').mkdir(); (raw/'environment/scans.sqlite').write_bytes(b'scans')
        (raw/'frontend.jsonl').write_text('')
        (raw/'algorithm.yaml').write_text('roll: {}\n')
        def level(source, static, destination):
            Path(destination).mkdir(); return {'rotation_angle_deg': 2.}
        def refine(source, destination):
            destination = Path(destination); (destination/'map/keyframes').mkdir(parents=True)
            (destination/'map/COMPLETE').write_text('complete')
            (destination/'map/manifest.yaml').write_text('frame: map\n')
            (destination/'map/keyframes/poses.txt').write_text('0 0 0 0 0 0 0 0 0\n')
            (destination/'map/GlobalMap.pcd').write_bytes(b'synthetic')
            (destination/'localization.jsonl').write_text('')
            (destination/'run.json').write_text(json.dumps(dict(success=True, source='bag', mode='mapping',
                bag=str(self.bag), playback=dict(map_fingerprint=map_fingerprint(destination/'map'),
                                                 bag_fingerprint=file_fingerprint(self.bag)))))
            return {'solver': {'correction_range_m': [0., 0.]}}
        with patch('perception.mapping_localization.level_map.create', side_effect=level), \
             patch('perception.mapping_localization.ground_refine.create', side_effect=refine):
            summary = build_map.finish_floor_pipeline(raw, self.output, {'success': True, 'counts': {}})
        run = json.loads((self.output/'run.json').read_text())
        self.assertEqual(run['playback']['map_fingerprint'], map_fingerprint(self.output/'map'))
        self.assertEqual((self.output/'environment/scans.sqlite').read_bytes(), b'scans')
        self.assertEqual(summary['pipeline'], 'single_floor_robust_ground')
        self.assertFalse(run['pipeline']['verified_for_navigation'])


class LocalMapUpdateTests(unittest.TestCase):

    def test_nearby_stable_hit_vetoes_free_vote_deletion(self):
        from scipy.spatial import cKDTree
        from perception.mapping_localization.update_map import _masks
        class Votes:
            def static_votes(self,points):return np.tile([0,5],(len(points),1))
        mask=_masks(Votes(),np.array([[0.,0.,0.],[2.,0.,0.]]),load_config(),
                    hit_tree=cKDTree([[.1,0.,0.]]))
        np.testing.assert_array_equal(mask,[False,True])

    def test_update_retains_unobserved_old_points_and_produces_a_new_map(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);old,mapping,reference=registered_map_inputs(root)
            before=map_fingerprint(old);report=update(old,mapping,reference,root/'candidate')
            self.assertEqual(map_fingerprint(old),before)
            self.assertEqual(report['status'],'candidate_not_accepted')
            self.assertEqual(report['evidence_policy']['max_voxels'],load_config()['static']['max_voxels'])
            self.assertGreater(report['counts']['old_removed'],0)
            self.assertGreater(report['counts']['new_kept'],0)
            cloud=read_xyzi(root/'candidate/map/keyframes/surf0.pcd')
            self.assertFalse(np.any(np.all(np.isclose(cloud[:,:3],[1,0,0]),axis=1)))
            self.assertTrue(np.any(np.all(np.isclose(cloud[:,:3],[1,1,0]),axis=1)))
            self.assertTrue((root/'candidate/map/COMPLETE').is_file())
            self.assertTrue((root/'candidate/comparison.png').is_file())
            with np.load(root/'candidate/changes.npz',allow_pickle=False) as changes:
                self.assertEqual(len(changes['removed_map_xyz']),report['counts']['old_removed'])
                self.assertEqual(len(changes['added_map_xyz']),report['counts']['new_kept'])
            self.assertTrue((root/'candidate/map/update_source.json').is_file())

    def test_different_bag_and_overwrite_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);old,mapping,reference=registered_map_inputs(root)
            target=reference/'run.json';value=json.loads(target.read_text())
            value['playback']['bag_fingerprint']={'wrong':True};target.write_text(json.dumps(value))
            with self.assertRaises(ValueError):update(old,mapping,reference,root/'candidate')
            self.assertFalse((root/'candidate').exists())
            with self.assertRaises(FileExistsError):update(old,mapping,reference,old)

    def test_registration_jump_and_overlapping_session_time_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);old,mapping,reference=registered_map_inputs(root)
            path=reference/'localization.jsonl'
            rows=[json.loads(line) for line in path.read_text().splitlines()]
            rows[3]['map_position'][0]+=2.
            path.write_text(''.join(json.dumps(row)+'\n' for row in rows))
            with self.assertRaisesRegex(ValueError,'correction jump'):
                update(old,mapping,reference,root/'jump')
            self.assertFalse((root/'jump').exists())
            pose_path=old/'keyframes/poses.txt';poses=np.loadtxt(pose_path,ndmin=2)
            poses[:,0]=[200.,201.];np.savetxt(pose_path,poses,fmt='%.17g')
            run=reference/'run.json';data=json.loads(run.read_text())
            data['playback']['map_fingerprint']=map_fingerprint(old);run.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError,'no timestamps are rewritten'):
                update(old,mapping,reference,root/'overlap')
            self.assertFalse((root/'overlap').exists())

    def test_mismatched_sensor_timing_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);old,mapping,reference=registered_map_inputs(root)
            path=reference/'run.json';run=json.loads(path.read_text())
            run['algorithm_parameters']['common']['imu_time_offset']=.1
            path.write_text(json.dumps(run))
            with self.assertRaisesRegex(ValueError,'different sensor extrinsics or IMU timing'):
                update(old,mapping,reference,root/'candidate')
            self.assertFalse((root/'candidate').exists())


class MapUpdateWorkflowTests(unittest.TestCase):

    def test_near_start_uses_same_trimmed_run_for_registration_and_fusion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root/'update'
            args = workflow.arguments(['--bag', 'survey.bag', '--near', '1', '2', '90', '--trim-end-s', '10'])
            estimate = dict(pose_rpy_xyz=[0., 0., 1.57, 1., 2., 0.])
            with patch.object(workflow, 'prepare', return_value=(root/'survey.bag', root/'map', None, None, out)), \
                    patch.object(workflow, 'refine_start', return_value=estimate), \
                    patch.object(workflow.subprocess, 'run') as run, contextlib.redirect_stdout(io.StringIO()):
                workflow.run(args)
            mapping, registration, fusion = [call.args[0] for call in run.call_args_list]
            self.assertEqual(mapping[mapping.index('--trim-end-s')+1], '10.0')
            self.assertEqual(registration[registration.index('--mapping-run')+1], mapping[mapping.index('--out')+1])
            self.assertEqual(fusion[fusion.index('--localization-run')+1], registration[registration.index('--out')+1])
            self.assertNotIn('--bag', registration)
            self.assertIn('--pose', registration)

    def test_existing_or_symlink_output_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bag = root/'data.bag'
            bag.write_bytes(b'bag')
            old = root/'map'
            old.mkdir()
            (old/'COMPLETE').touch()
            (old/'GlobalMap.pcd').touch()
            out = root/'out'
            os.symlink(root/'missing', out)
            args = workflow.arguments(['--bag', str(bag), '--map', str(old), '--coverage',
                                       str(root/'coverage'), '--out', str(out)])
            with patch.object(workflow, 'asset_digest', return_value='digest'), \
                    patch.object(workflow.PriorCoverage, 'load'):
                with self.assertRaises(FileExistsError):
                    workflow.prepare(args)

    def test_configured_static_matches_selected_map_before_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bag = root/'data.bag'; bag.write_bytes(b'bag')
            old = root/'map'; old.mkdir()
            (old/'COMPLETE').touch(); (old/'GlobalMap.pcd').touch()
            static = root/'static'
            config = root/'interactive.yaml'
            config.write_text(f'map: {old}\nstatic_map: {static}\n')
            common = ['--bag', str(bag), '--config', str(config), '--out', str(root/'out')]
            with patch.object(workflow, 'full_map_coverage'), \
                    patch('perception.environment.incremental.validate_static_parent') as validate:
                self.assertEqual(workflow.prepare(workflow.arguments(common))[3], static)
                validate.assert_called_once_with(static, old)
                validate.reset_mock()
                self.assertIsNone(workflow.prepare(workflow.arguments([*common, '--3d-only']))[3])
                validate.assert_not_called()
