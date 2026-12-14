"""PIN-SLAM behavior and availability of ROLL capabilities."""

import importlib.util
import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import torch

from perception.mapping_localization.__main__ import wait_for_scan_ack
from perception.mapping_localization.backends.pin_slam.inputs import decode_scan
from perception.mapping_localization.backends.pin_slam.map_io import digest, load_map, save_map
from perception.mapping_localization.native import NativeRoll


class ScanAcknowledgementTests(unittest.TestCase):
    def test_stale_or_wrong_scan_cannot_complete_the_next_input(self):
        condition = threading.Condition()
        for receipt in ({'count':1,'stamp_ns':10}, {'count':2,'stamp_ns':9}):
            with self.assertRaisesRegex(RuntimeError, 'per-frame budget'):
                wait_for_scan_ack(condition, receipt, 10, 1, lambda:True, timeout=.002)
        wait_for_scan_ack(condition, {'count':2,'stamp_ns':10}, 10, 1, lambda:True, timeout=.002)


def cloud(big_endian=False):
    endian = '>' if big_endian else '<'
    dtype = np.dtype({'names': ['x', 'y', 'z', 'intensity', 'timestamp'],
                      'formats': [endian+'f4']*4 + [endian+'f8'],
                      'offsets': [0, 4, 8, 12, 18], 'itemsize': 26})
    data = bytearray(3*(16*26+8))
    rows = np.ndarray((3, 16), dtype=dtype, buffer=data, strides=(16*26+8, 26))
    ids = np.arange(48).reshape(3, 16)
    rows['x'], rows['y'], rows['z'], rows['intensity'] = ids+1, 1, 2, ids
    rows['timestamp'] = 1791630335.7 + ids/470
    rows['x'][0, 0] = np.nan  # Earliest acquisition still defines the scan start.
    rows['intensity'][1, 0] = np.inf
    rows['timestamp'][2, 0] = np.nan
    fields = [SimpleNamespace(name=name, offset=dtype.fields[name][1], count=1,
                              datatype=8 if name == 'timestamp' else 7) for name in dtype.names]
    return SimpleNamespace(width=16, height=3, point_step=26, row_step=16*26+8,
                           is_bigendian=big_endian, data=bytes(data), fields=fields,
                           header=SimpleNamespace(stamp=SimpleNamespace(to_sec=lambda:1791630335.8)))


class PinInputTests(unittest.TestCase):

    def test_missing_or_wrong_clock_is_rejected_instead_of_inventing_times(self):
        msg = cloud()
        msg.fields = msg.fields[:-1]
        with self.assertRaisesRegex(ValueError, 'Missing'):
            decode_scan(msg)
        self.assertIsNone(decode_scan(msg, deskew=False).times)
        msg = cloud()
        msg.header.stamp.to_sec = lambda: 10
        with self.assertRaisesRegex(ValueError, 'absolute scan'):
            decode_scan(msg)


class PinMapTests(unittest.TestCase):
    def fixture(self):
        neural = SimpleNamespace(neural_points=torch.randn(5, 3),
            point_orientations=torch.tensor([[1., 0, 0, 0]]*5), geo_features=torch.randn(6, 8),
            point_ts_create=torch.arange(5, dtype=torch.int32), point_ts_update=torch.arange(5, dtype=torch.int32),
            point_certainties=torch.ones(5), travel_dist=torch.arange(5, dtype=torch.float32),
            cur_ts=4, max_ts=4, reboot_ts=0, count=lambda:5, assign_local_to_global=lambda:None,
            after_pgo=False,
            position_encoder_geo=torch.nn.Identity(), position_encoder_color=torch.nn.Identity())
        decoder = torch.nn.Linear(11, 1)
        cfg = SimpleNamespace(feature_dim=8, color_on=False, semantic_on=False, device='cuda')
        return neural, decoder, cfg

    def test_restricted_load_rejects_object_pickle_even_with_matching_binding(self):
        neural, decoder, cfg = self.fixture()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'map'
            save_map(path, neural, decoder, cfg, {})
            payload, _ = load_map(path)
            payload['neural_points'] = SimpleNamespace(unknown='object format is unsupported')
            torch.save(payload, path/'map.pt')
            checksum = digest(path/'map.pt')
            metadata = json.loads((path/'manifest.json').read_text())
            metadata['tensor_sha256'] = checksum
            (path/'manifest.json').write_text(json.dumps(metadata))
            (path/'COMPLETE').write_text(checksum+'\n')
            with self.assertRaises(Exception) as rejected:
                load_map(path)
            self.assertIn('Weights only load failed', str(rejected.exception))


@unittest.skipUnless(importlib.util.find_spec('open3d'), 'PIN independent environment required')
class PinLifecycleTests(unittest.TestCase):
    def fixture(self, accepted=True):
        from perception.mapping_localization.backends.pin_slam.core import PinSlam
        from perception.mapping_localization.backends.pin_slam.inputs import Scan
        core = PinSlam.__new__(PinSlam)
        core.config = SimpleNamespace(device='cpu', dtype=torch.float32, deskew=False,
            min_range=.8, max_range=35, min_z=-3, max_z=5, vox_down_m=.15,
            source_vox_down_m=.5, surface_sample_range_m=.25, stop_frame_thre=20, pgo_on=False,
            motion_prediction_max_gap_s=.5)
        core.mode, core.frames, core.valid_frames, core.lost_frames, core.map_revision = 'localization', 0, 0, 0, 0
        core.map_pose, core.local_pose, core.delta = np.eye(4), np.eye(4), np.eye(4)
        core.last_valid_stamp = core.last_input_stamp = core.delta_dt = None
        core.clock_fault = False
        core.dataset = SimpleNamespace(travel_dist=np.zeros(20), odom_poses=np.tile(np.eye(4),(20,1,1)),
                                       lose_track=False, last_odom_tran=np.eye(4), stop_count=0)
        refined = torch.eye(4, dtype=torch.float64)
        refined[0, 3] = .03
        core.tracker = SimpleNamespace(tracking=Mock(return_value=(refined, None, None, accepted)))
        core.neural = SimpleNamespace(geo_features=torch.randn(6,8))
        core.mapper = None
        points = np.column_stack([np.arange(40)*.6+1, np.ones(40), np.ones(40), np.ones(40)]).astype(np.float32)
        return core, Scan(points, None, 10., 0.)

    def test_failed_match_and_clock_rollback_never_publish_previous_valid_pose(self):
        core, scan = self.fixture(accepted=False)
        result = core.process(scan)
        self.assertFalse(result.valid)
        self.assertIsNone(result.local_pose)
        self.assertEqual(result.reason, 'PIN_REGISTRATION_REJECTED')
        scan.stamp_s = 9.
        rollback = core.process(scan)
        scan.stamp_s = 11.
        later = core.process(scan)
        self.assertEqual(rollback.reason, 'NONMONOTONIC_SCAN_TIME_RESTART_REQUIRED')
        self.assertFalse(later.valid)
        self.assertIsNone(later.map_pose)
        self.assertEqual(core.tracker.tracking.call_count, 1)

    def test_map_correction_is_separate_from_continuous_local_motion(self):
        core, scan = self.fixture()
        first = core.process(scan)
        # Simulate a backend PGO correction, then the next actual registration.
        core.map_pose[0, 3] += 5
        refined = torch.as_tensor(core.map_pose.copy())
        refined[0, 3] += .1
        core.tracker.tracking.return_value = (refined, None, None, True)
        scan.stamp_s += .1
        result = core.process(scan)
        self.assertAlmostEqual(result.local_pose[0,3]-first.local_pose[0,3], .1)
        self.assertAlmostEqual(result.map_pose[0,3]-result.local_pose[0,3], 5)


class RollCapabilitiesTests(unittest.TestCase):
    def test_localization_prior_requires_native_support(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory)/'config.yaml'
            config.write_text('roll:\n  localizationMode: true\n  localizationVerticalPriorTimeConstant: 1.2\n')
            names = ('sn_roll_error', 'sn_roll_create', 'sn_roll_destroy', 'sn_roll_step', 'sn_roll_save')
            lib = SimpleNamespace(**{name: MagicMock() for name in names})
            lib.sn_roll_capabilities = MagicMock(return_value=7)
            lib.sn_roll_create.return_value = 1
            with patch('perception.mapping_localization.native.C.CDLL', return_value=lib):
                with self.assertRaisesRegex(RuntimeError, 'does not support'):
                    NativeRoll(config, library='old.so')
                lib.sn_roll_create.assert_not_called()
                lib.sn_roll_capabilities.return_value = 15
                instance = NativeRoll(config, library='new.so')
                lib.sn_roll_create.assert_called_once()
                instance.close()

                config.write_text(config.read_text() + '  localizationSlopePatches: [{}]\n')
                lib.sn_roll_create.reset_mock()
                with self.assertRaisesRegex(RuntimeError, 'does not support'):
                    NativeRoll(config, library='fixed-prior.so')
                lib.sn_roll_create.assert_not_called()
                lib.sn_roll_capabilities.return_value = 31
                NativeRoll(config, library='surveyed-slope.so').close()
                lib.sn_roll_create.assert_called_once()

                config.write_text(config.read_text() + '  coverageGate:\n    maxSurveyedSlopeGravity: 0.157\n')
                lib.sn_roll_create.reset_mock()
                with self.assertRaisesRegex(RuntimeError, 'does not support'):
                    NativeRoll(config, library='surveyed-slope.so')
                lib.sn_roll_create.assert_not_called()
                lib.sn_roll_capabilities.return_value = 63
                NativeRoll(config, library='slope-gravity.so').close()
