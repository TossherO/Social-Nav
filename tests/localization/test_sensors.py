"""Sensor timestamps, IMU sampling and LiDAR calibration."""

import contextlib
import copy
import io
import json
import signal
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import yaml

from perception.mapping_localization.__main__ import replay_topics
from perception.mapping_localization.configuration import algorithm_config
from perception.mapping_localization.stationary_imu import StationaryImuClock, localization_source
from perception.sensors import imu_sampling as sampling
from perception.sensors.clock_session import (
    check_time_calibration, record_bag_session, session_path, time_calibration_report,
)


class ClockSessionTests(unittest.TestCase):
    def test_partial_new_calibration_cannot_inherit_old_session_offset(self):
        source=self.root/'source';source.mkdir()
        (source/'run.json').write_text(json.dumps(dict(algorithm_parameters=self.config)))
        partial=copy.deepcopy(self.config);partial['common'].pop('imu_time_offset')
        partial['calibration']['deployment_clock_group']='driver_B'
        self.calibration.write_text(yaml.safe_dump(partial))
        config,_=algorithm_config(mode='odometry',source_run=source,calibration=self.calibration)
        self.assertNotIn('imu_time_offset',config['common'])
        report=time_calibration_report(config,group='driver_B')
        self.assertFalse(report['offset_configured'])

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.bag = self.root/'capture.bag'
        self.bag.write_bytes(b'SYNTHETIC_FINGERPRINT_INPUT')
        self.config = dict(common=dict(imu_time_offset=-.04480758383899385, time_sync_en=False),
            mapping=dict(extrinsic_R=[1.,0.,0.,0.,1.,0.,0.,0.,1.], extrinsic_T=[0.,0.,0.]),
            calibration=dict(deployment_clock_group='driver_A', status='candidate_pending_replay'))
        self.calibration = self.root/'calibration.yaml'
        self.calibration.write_text(yaml.safe_dump(self.config))

    def test_known_mismatch_is_rejected_without_changing_values(self):
        before = copy.deepcopy(self.config)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaisesRegex(ValueError, 'clock group mismatch'):
            check_time_calibration(self.config, bag=self.bag, group='driver_B')
        self.assertEqual(self.config, before)

    def test_session_file_is_bound_to_content_and_can_follow_a_bag_copy(self):
        record_bag_session(self.bag, 'driver_A')
        relocated = self.root/'relocated.bag'
        relocated.write_bytes(self.bag.read_bytes())
        result = time_calibration_report(self.config, bag=relocated, session_file=session_path(self.bag))
        self.assertIs(result['clock_group_match'], True)
        relocated.write_bytes(b'DIFFERENT_INPUT')
        with self.assertRaisesRegex(ValueError, 'does not identify this bag'):
            time_calibration_report(self.config, bag=relocated, session_file=session_path(self.bag))

    def test_session_writer_never_overwrites_existing_files_or_links(self):
        record_bag_session(self.bag, 'driver_A')
        saved = session_path(self.bag).read_bytes()
        with self.assertRaises(FileExistsError):
            record_bag_session(self.bag, 'driver_B')
        self.assertEqual(session_path(self.bag).read_bytes(), saved)
        link = self.root/'dangling.json'
        link.symlink_to(self.root/'absent')
        with self.assertRaises(FileExistsError):
            record_bag_session(self.bag, 'driver_B', link)

    def test_bag_record_cannot_be_applied_to_live_input(self):
        record_bag_session(self.bag, 'driver_A')
        with self.assertRaisesRegex(ValueError, 'live input'):
            time_calibration_report(self.config, session_file=session_path(self.bag))

    def test_explicit_calibration_override_drops_old_scope_and_validation(self):
        source = self.root/'previous'
        source.mkdir()
        manifest = source/'run.json'
        manifest.write_text(json.dumps(dict(algorithm_parameters=self.config)))
        original = manifest.read_bytes()
        override = self.root/'offset.yaml'
        override.write_text('common:\n  imu_time_offset: 0.02\n')
        config, _ = algorithm_config(mode='mapping', source_run=source, calibration=override)
        self.assertEqual(config['common']['imu_time_offset'], .02)
        self.assertEqual(config['mapping'], self.config['mapping'])
        self.assertEqual(config['calibration'], {})
        self.assertEqual(manifest.read_bytes(), original)

    def test_direct_cli_rejects_mismatch_before_cuda_or_output_creation(self):
        from runtime.__main__ import main
        output = self.root/'must_not_exist'
        argv = ['runtime', '--bag', str(self.bag), '--mode', 'odometry', '--output', str(output),
                '--lidar-imu-calibration', str(self.calibration), '--sensor-clock-group', 'driver_B']
        with patch.object(sys, 'argv', argv), patch.dict(sys.modules, {'torch': None}), \
                contextlib.redirect_stderr(io.StringIO()), self.assertRaisesRegex(ValueError, 'clock group mismatch'):
            main()
        self.assertFalse(output.exists())


def policy():
    return dict(enabled=True, sdk_serial='12345', usb_serial='67890', firmware='synthetic',
                topic='/camera/imu', normal_value='2', temporary_value='500', expected_hz=200,
                source='synthetic tests only')


def samples(rate=200):
    return [(int(i*1e9/rate), 10000000000+int(i*1e9/rate), '/one_camera') for i in range(2*rate+1)]


class SamplingTests(unittest.TestCase):

    def test_incomplete_or_unbound_policy_is_rejected_before_device_access(self):
        for key,value in [('usb_serial','../other'),('firmware',''),('source',''),
                          ('temporary_value','nan'),('temporary_value','2'),('expected_hz',True),('enabled','true')]:
            p=dict(policy(),**{key:value})
            with self.subTest(key=key,value=value),self.assertRaises(ValueError):
                sampling.select_policy({'imu_sampling_reload':p},'12345')

    def make_device(self,root,index,serial,*,active=True):
        usb=root/('usb'+str(index));usb.mkdir()
        for key,value in dict(idVendor='8086',idProduct='0b3a',serial=serial).items():
            (usb/key).write_text(value)
        device=usb/'gyro';(device/'buffer').mkdir(parents=True)
        (device/'name').write_text('gyro_3d')
        (device/'buffer/enable').write_text('1' if active else '0')
        (device/'in_anglvel_sampling_frequency').write_text('2.000000\n')
        (root/'iio'/('iio:device'+str(index))).symlink_to(device,target_is_directory=True)
        return device/'in_anglvel_sampling_frequency'

    def test_missing_ambiguous_or_inactive_gyro_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'iio').mkdir()
            with self.assertRaises(RuntimeError):sampling.find_gyro('67890',root/'iio')
            self.make_device(root,0,'67890',active=False)
            with self.assertRaises(RuntimeError):sampling.find_gyro('67890',root/'iio')
            self.make_device(root,1,'67890')
            with self.assertRaises(RuntimeError):sampling.find_gyro('67890',root/'iio')

    def test_cancellation_during_temporary_phase_restores_original_setting(self):
        with tempfile.TemporaryDirectory() as folder:
            target=Path(folder)/'sampling';target.write_text('2.000000\n')
            def cancel(_):raise sampling.StartupCancelled('cancelled')
            with self.assertRaises(sampling.StartupCancelled):sampling.reload_attribute(target,policy(),cancel)
            self.assertEqual(target.read_text(),'2.000000\n')

    def test_actual_two_khz_stream_is_rejected_despite_declared_two_hundred_hz(self):
        with self.assertRaises(RuntimeError):sampling.verify_samples(samples(2000),200)
        self.assertAlmostEqual(sampling.verify_samples(samples(),200)['rate_hz'],200)

    def test_frequency_alone_does_not_accept_a_backwards_timestamp_or_mixed_publishers(self):
        rows=samples();bad=copy.deepcopy(rows);bad[200]=(bad[200][0],bad[199][1]-1,bad[200][2])
        with self.assertRaises(RuntimeError):sampling.verify_samples(bad,200)
        bad=copy.deepcopy(rows);bad[200]=(*bad[200][:2],'/another_camera')
        with self.assertRaises(RuntimeError):sampling.verify_samples(bad,200)

    def test_second_startup_cannot_take_the_same_camera_lock(self):
        with tempfile.TemporaryDirectory() as folder:
            with sampling.device_lock(Path(folder),'67890'):
                with self.assertRaises(RuntimeError):
                    with sampling.device_lock(Path(folder),'67890'):pass

    def test_startup_error_stops_only_owned_driver_before_releasing_lock(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);driver=Mock(pid=123456);driver.poll.return_value=None
            def stop_owned(p):
                self.assertIs(p,driver)
                with self.assertRaises(RuntimeError):
                    with sampling.device_lock(root,'67890'):pass
            old=signal.getsignal(signal.SIGINT)
            with patch.object(sampling,'check_no_publisher'),patch.object(sampling.subprocess,'Popen',return_value=driver),\
                    patch.object(sampling,'prepare',side_effect=RuntimeError('bad stream')),\
                    patch.object(sampling,'stop_driver',side_effect=stop_owned) as cleanup:
                self.assertEqual(sampling.supervise(['synthetic'],policy(),root),1)
            cleanup.assert_called_once_with(driver)
            self.assertEqual(signal.getsignal(signal.SIGINT),old)


def cloud(end_ns, duration=.1):
    end=end_ns/1e9
    values=[end-duration, float('nan'), end]
    return SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace(to_nsec=lambda:end_ns)),
              fields=[SimpleNamespace(name='timestamp',offset=0,datatype=8,count=1)],
              width=3,height=1,point_step=8,row_step=24,is_bigendian=False,
              data=struct.pack('<3d',*values))


class StationaryInputTests(unittest.TestCase):

    def test_bad_time_is_rejected_without_filling_unobserved_gap(self):
        end=1700000000*10**9
        for next_end in (end,end-100000000,end+1000000000):
            generator=StationaryImuClock()
            generator.sample_times(cloud(end))
            with self.assertRaises(ValueError):generator.sample_times(cloud(next_end))
            self.assertEqual(generator.last_end_ns,end)
        with self.assertRaises(ValueError):StationaryImuClock().sample_times(cloud(end,duration=2))
        message=cloud(end)
        message.data=struct.pack('<3d',0,.05,.1)
        with self.assertRaises(ValueError):StationaryImuClock().sample_times(message)

    def test_real_and_synthetic_topics_and_sources_do_not_mix(self):
        args=SimpleNamespace(backend='fast_lio',assume_stationary=False)
        parameters={'common':{'lid_topic':'/raw','imu_topic':'/real_imu'}}
        self.assertEqual(replay_topics(args,parameters),['/raw','/tf_static','/real_imu'])
        args.assume_stationary=True
        parameters['stationary_imu']={'raw_topic':'/raw'}
        topics=replay_topics(args,parameters,{'rgb_topic':'/rgb'})
        self.assertEqual(topics,['/raw','/tf_static','/rgb'])
        self.assertNotIn('/real_imu',topics)
        self.assertEqual(localization_source('fast_lio'),'fast_lio')
        self.assertEqual(localization_source('fast_lio',True),'fast_lio_stationary_assumption')
        self.assertNotEqual(localization_source('roll_fast_lio',True),'roll_fast_lio')
