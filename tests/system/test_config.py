"""Configuration loading and startup checks."""

import contextlib
import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import yaml

from navigation.control.vehicle import load_vehicle_profile
from navigation.planning.motion import (
    DEFAULT_MOTION_CONFIG, MOTION_LIMIT_FIELDS, load_motion_config, motion_profile_name,
)
from perception.mapping_localization.configuration import algorithm_config
from perception.sensors.image import rgb_array
from runtime import preflight


class RuntimeConfigTests(unittest.TestCase):
    def test_pedestrian_config_rejects_unknown_fields(self):
        from navigation.control.config import DEFAULT_CONTROL_CONFIG
        from navigation.control.dwa import load_config as dwa_config
        from navigation.planning.inputs import PLANNING_CONFIG_PATH, load_config as planning_config
        from navigation.planning.reference import load_config as reference_config
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'settings.yaml'
            for source, section, key, loader in (
                (DEFAULT_CONTROL_CONFIG, 'dwa', 'people_unused_s', dwa_config),
                (PLANNING_CONFIG_PATH, 'people', 'unused_s', planning_config),
                (PLANNING_CONFIG_PATH, 'reference', 'person_unused_s', reference_config),
            ):
                with self.subTest(section=section):
                    document = yaml.safe_load(source.read_text())
                    document[section][key] = 1.
                    path.write_text(yaml.safe_dump(document))
                    with self.assertRaisesRegex(ValueError, key):
                        loader(path)

    def test_both_launchers_preserve_task_options_and_require_execution_consent(self):
        from runtime import __main__ as direct, interactive
        from runtime.config import resolve_agent_options
        for launcher in (direct, interactive):
            parser = launcher.parser()
            command = ['--live', '--output', 'unused', '--agent-observations', '--agent-seating',
                       '--agent-follow-candidates', '--t2-backend', 'dspark']
            args = parser.parse_args(command)
            resolve_agent_options(args)
            self.assertEqual(args.pedestrian_policy, 'transit')
            self.assertEqual(args.t2_backend, 'dspark')
            self.assertTrue(args.agent_seating and args.agent_follow_candidates)
            self.assertFalse(args.agent_execution or args.execute)
            with self.assertRaisesRegex(ValueError, 'requires --execute'):
                resolve_agent_options(parser.parse_args(command + ['--agent-execution']))

    def test_failed_startup_closes_workers_before_their_handles(self):
        from unittest.mock import Mock, patch
        from runtime import __main__ as entry
        closed = []
        def fail_after_start(args, resources, handles):
            handles.callback(closed.append, 'socket')
            for name in ('environment', 'control'):
                resources[name] = Mock(close=lambda name=name: closed.append(name))
            raise RuntimeError('simulated startup failure')
        with patch('sys.argv', ['runtime', '--output', 'unused']), patch.object(entry, '_run', fail_after_start):
            with self.assertRaisesRegex(RuntimeError, 'simulated startup failure'):
                entry.main()
        self.assertEqual(closed, ['control', 'environment', 'socket'])

    def test_fresh_localization_needs_a_complete_map_and_explicit_start(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)
            with self.assertRaises(ValueError):algorithm_config(mode='localization',map_directory=path,pose=[0.]*6)
            (path/'COMPLETE').touch()
            with self.assertRaises(ValueError):algorithm_config(mode='localization',map_directory=path)
            (path/'keyframes').mkdir()
            (path/'keyframes/poses.txt').write_text('0 0 0 0 0 0 0 0 1\n')
            (path/'manifest.yaml').write_text('frame: map\n')
            (path/'GlobalMap.pcd').write_text('FIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\nPOINTS 2\nDATA ascii\n0 0 0\n4 5 0\n')
            config,_=algorithm_config(mode='localization',map_directory=path,pose=[0.]*6)
            self.assertTrue(config['roll']['localizationMode'])
            self.assertGreater(config['roll']['localizationVerticalPriorTimeConstant'], 0.)
            self.assertEqual(config['roll']['initialGuess'],[0.]*6)
            self.assertEqual(config['roll']['saveKeyframeMapDirectory'],str(path/'keyframes'))
            coverage=config['roll']['localization_coverage']
            self.assertEqual(coverage['source'],'automatic_map_point_xy_envelope_1m_margin')
            self.assertEqual(coverage['regions_xy'],[[[-1.,-1.],[5.,-1.],[5.,6.],[-1.,6.]]])


class RawImageTests(unittest.TestCase):
    def test_shared_decoder_handles_color_order_and_padded_rows(self):
        for encoding,values in [('rgb8',[3,2,1]),('bgr8',[1,2,3]),('rgba8',[3,2,1,90]),('bgra8',[1,2,3,90])]:
            with self.subTest(encoding=encoding):
                row=bytes(values+[0,0]);image=SimpleNamespace(encoding=encoding,width=1,height=2,step=len(row),data=row*2)
                pixels=rgb_array(image)
                np.testing.assert_array_equal(pixels,np.array([[[3,2,1]],[[3,2,1]]],np.uint8))
                self.assertTrue(pixels.flags.c_contiguous)
                image.data=image.data[:-1]
                with self.assertRaises(ValueError):rgb_array(image)


class TrialConfigTests(unittest.TestCase):

    def test_vehicle_motion_inherits_limits_and_applies_daily_overrides(self):
        config = yaml.safe_load(DEFAULT_MOTION_CONFIG.read_text())
        config['measured_limits']['max_forward_mps'] = .7
        config['navigation_motion']['max_forward_acceleration_mps2'] = .25
        config['navigation_motion']['max_reverse_mps'] = .2
        self.assertEqual(motion_profile_name(config), 'navigation_motion')
        self.assertEqual(motion_profile_name(config, 'trial'), 'navigation_motion')
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'vehicle.yaml'
            path.write_text(yaml.safe_dump(config))
            motion = load_motion_config(path)
            self.assertEqual(tuple(motion[key] for key in MOTION_LIMIT_FIELDS), (.7, .2, .8, .25, .40))
            config['navigation_motion']['max_forward_acceleration_mps2'] = 1.1
            path.write_text(yaml.safe_dump(config))
            with self.assertRaisesRegex(ValueError, 'max_forward_acceleration_mps2 exceeds measured limit: max_acceleration_mps2'):
                load_motion_config(path)

    def test_profile_requires_all_limits_and_cannot_override_shared_fields(self):
        common = load_motion_config()
        trial = {key: common.pop(key) for key in MOTION_LIMIT_FIELDS}
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'motion.yaml'
            config = dict(default_profile='trial', common=common, profiles={'trial': trial})
            path.write_text(yaml.safe_dump(config))
            self.assertEqual(motion_profile_name(config), 'trial')
            self.assertEqual(load_motion_config(path), load_motion_config())
            self.assertEqual(load_motion_config(path, profile='trial'), load_motion_config())
            for change in ('missing_limit','common_override'):
                config=dict(default_profile='trial', common=common, profiles={'trial': dict(trial)})
                if change=='missing_limit':del config['profiles']['trial']['max_forward_mps']
                else:config['profiles']['trial']['state_window_s']=.1
                path.write_text(yaml.safe_dump(config))
                with self.assertRaisesRegex(ValueError,'must declare all limits'):load_motion_config(path,profile='trial')

    def test_trial_is_explicit_assumed_and_cannot_confirm_a_vehicle(self):
        normal=load_motion_config()
        trial=load_motion_config(profile='trial')
        self.assertTrue(trial['parameters_assumed'])
        self.assertEqual(trial['max_forward_mps'],.8)
        self.assertEqual(trial['max_reverse_mps'],.3)
        self.assertEqual(trial['max_angular_rps'],.8)
        self.assertEqual(trial['max_acceleration_mps2'],.30)
        self.assertEqual(trial['max_angular_acceleration_rps2'],.40)
        self.assertNotIn('brake_deceleration_scale',trial)
        self.assertEqual(trial['max_forward_mps'],normal['max_forward_mps'])
        self.assertEqual(trial['max_reverse_mps'],normal['max_reverse_mps'])
        self.assertEqual(trial['max_angular_rps'],normal['max_angular_rps'])
        self.assertEqual(trial['state_max_age_s'],normal['state_max_age_s'])
        with self.assertRaises(ValueError):
            load_vehicle_profile('navigation/control/vehicle.example.yaml',trial,require_execution=True)
        self.assertEqual(load_motion_config(),normal)


class PreflightTests(unittest.TestCase):
    def test_preflight_requires_current_trajectory_prediction_kernel(self):
        from navigation.control.device import DWA_PREDICTION_SYMBOL

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            library = root/'libdwa.so'
            config = root/'runtime.yaml'
            config.write_text(yaml.safe_dump({'dwa_library': str(library)}))
            real_probe = preflight.probe

            def probe(python, code, payload=None, **kwargs):
                if isinstance(payload, list) and payload[0] == str(library):
                    return real_probe(python, code, payload)
                return 'outside this test'

            with patch.object(preflight, 'probe', side_effect=probe), patch.object(preflight.shutil, 'which', return_value=None):
                report = preflight.inspect(root/'absent.yaml', runtime_path=config)
                self.assertFalse(any(c['name'] == 'library_abi:'+library.name for c in report['checks']))
                config.write_text(yaml.safe_dump({'dwa_library': str(library), 'dwa_ranking_backend': 'cuda'}))
                for symbol, status in (('sn_dwa_predict_people_risk', 'error'), (DWA_PREDICTION_SYMBOL, 'ok')):
                    with self.subTest(symbol=symbol):
                        subprocess.run(['gcc', '-x', 'c', '-', '-shared', '-fPIC', '-o', str(library)],
                                       input=f'int {symbol}(void) {{ return 0; }}', text=True, check=True)
                        report = preflight.inspect(root/'absent.yaml', runtime_path=config)
                        check = next(c for c in report['checks'] if c['name'] == 'library_abi:'+library.name)
                        self.assertEqual(check['status'], status)
                        if status == 'error':
                            self.assertIn(DWA_PREDICTION_SYMBOL, check['detail'])

    def test_preflight_rejects_missing_collision_kernel_before_use(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            library = root/'libcollision.so'
            config = root/'runtime.yaml'
            config.write_text(yaml.safe_dump({'collision_library': str(library)}))
            real_probe = preflight.probe

            def probe(python, code, payload=None, **kwargs):
                if isinstance(payload, list) and payload[0] == str(library):
                    return real_probe(python, code, payload)
                return 'outside this test'

            with patch.object(preflight, 'probe', side_effect=probe), patch.object(preflight.shutil, 'which', return_value=None):
                required = ('sn_collision_batch_stream', 'sn_collision_device_grid')
                for missing in (*required, None):
                    with self.subTest(missing=missing):
                        source = '\n'.join('void '+symbol+'(void) {}' for symbol in required if symbol != missing)
                        subprocess.run(['gcc', '-x', 'c', '-', '-shared', '-fPIC', '-o', str(library)],
                                       input=source, text=True, check=True)
                        report = preflight.inspect(root/'absent.yaml', runtime_path=config)
                        check = next(c for c in report['checks'] if c['name'] == 'library_abi:'+library.name)
                        self.assertEqual(check['status'], 'error' if missing else 'ok')
                        if missing:
                            self.assertIn(missing, check['detail'])

    def test_execution_preflight_rejects_commissioning_snapshots(self):
        profile = yaml.safe_load(Path('configs/wheelchair_vehicle.yaml').read_text())
        profile['commissioning_only'] = True
        with tempfile.TemporaryDirectory() as folder, \
                patch('runtime.preflight.probe',return_value='synthetic import result'), \
                patch('runtime.preflight.shutil.which',return_value=None):
            root = Path(folder)
            vehicle = root/'vehicle.yaml'
            vehicle.write_text(yaml.safe_dump(profile))
            report = preflight.inspect(root/'absent.yaml', execution=True, vehicle_profile=vehicle,
                                      motion_path='configs/wheelchair_vehicle.yaml')
        check = next(row for row in report['checks'] if row['name']=='measured_vehicle_profile')
        self.assertEqual(check['status'],'error')
        self.assertIn('dedicated commissioning session',check['detail'])

    def test_cli_returns_failure_and_never_translates_check_into_execute(self):
        report=dict(software_checks_passed=False,execution_enabled=False)
        with patch('runtime.preflight.inspect',return_value=report) as inspect, \
                contextlib.redirect_stdout(io.StringIO()) as output:
            code=preflight.main(['--execution-check','--vehicle-profile','unconfirmed.yaml','--chassis-port','/dev/not-real'])
        self.assertEqual(code,1)
        self.assertFalse(json.loads(output.getvalue())['execution_enabled'])
        self.assertTrue(inspect.call_args.kwargs['execution'])
