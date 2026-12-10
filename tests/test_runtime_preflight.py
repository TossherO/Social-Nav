"""Deployment failures must stay explicit and never acquire a real chassis."""
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import yaml
from runtime import preflight
from navigation.planning.motion import (
    DEFAULT_MOTION_CONFIG, MOTION_LIMIT_FIELDS, load_motion_config, motion_profile_name,
)
from navigation.control.vehicle import load_vehicle_profile
from navigation.kinematics import DIRECTIONAL_RATE_AXES


class RvizPluginTests(unittest.TestCase):
    def test_panel_check_rejects_old_and_wrong_abi_and_accepts_current_library(self):
        from runtime.rviz_tools import verify_rviz_tools
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);manifest=root/'plugins.xml';library=root/'libsocial_nav_rviz_tools.so'
            manifest.write_text('<library><class name="social_nav_rviz/SessionPanel" '
                'type="social_nav_rviz::SessionPanel" base_class_type="rviz::Panel"/></library>')
            original_run=subprocess.run
            def run(args,**kwargs):
                if args[0]=='rospack':
                    return SimpleNamespace(stdout='social_nav_rviz '+str(manifest)+'\n',returncode=0)
                return original_run(args,**kwargs)
            def build(source):
                original_run(['/usr/bin/gcc','-shared','-fPIC','-x','c','-','-o',str(library)],
                             input=source,text=True,check=True,capture_output=True)
            with patch.dict(os.environ,{'LD_LIBRARY_PATH':folder}),patch('runtime.rviz_tools.subprocess.run',side_effect=run):
                build('int old_plugin(void) { return 1; }')
                with self.assertRaisesRegex(RuntimeError,'outdated or unloadable'):
                    verify_rviz_tools(sys.executable)
                build('int social_nav_rviz_session_panel_abi(void) { return 7; }')
                with self.assertRaisesRegex(RuntimeError,'outdated or unloadable'):
                    verify_rviz_tools(sys.executable)
                build('int social_nav_rviz_session_panel_abi(void) { return 8; }')
                self.assertEqual(verify_rviz_tools(sys.executable),library)
                manifest.write_text('<library/>')
                with self.assertRaisesRegex(RuntimeError,'missing from the plugin manifest'):
                    verify_rviz_tools(sys.executable)


class TrialConfigTests(unittest.TestCase):
    def test_vehicle_uses_daily_motion_for_all_supported_names(self):
        daily = load_motion_config()
        self.assertEqual(tuple(daily[k] for k in MOTION_LIMIT_FIELDS), (.8, .3, .8, .30, .40))
        self.assertEqual({k: daily[k] for k in DIRECTIONAL_RATE_AXES}, {
            'max_forward_deceleration_mps2': 1., 'max_reverse_acceleration_mps2': .15,
            'max_reverse_deceleration_mps2': .50, 'max_angular_deceleration_rps2': 1.,
        })
        for name in ('navigation_motion', 'normal', 'trial'):
            self.assertEqual(load_motion_config(profile=name), daily)
        self.assertEqual(daily['stationary_min_window_s'], .2)
        self.assertEqual(daily['stationary_position_span_m'], .02)
        self.assertEqual(daily['stationary_yaw_span_rad'], .01)
        self.assertTrue({'collision_backend','collision_library'}.isdisjoint(daily))
        self.assertTrue({'performance_reference','performance_profile','parameter_provenance'}.isdisjoint(daily))
        with self.assertRaisesRegex(ValueError,'live session'):
            load_motion_config(profile='aggressive',live=True)
        with self.assertRaisesRegex(ValueError,'Unknown motion profile'):
            load_motion_config(profile='aggressive')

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

    def test_old_forward_rate_spelling_still_reads_but_duplicate_names_are_rejected(self):
        vehicle = yaml.safe_load(DEFAULT_MOTION_CONFIG.read_text())
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'vehicle.yaml'
            rates = vehicle['navigation_motion']
            rates['max_acceleration_mps2'] = rates.pop('max_forward_acceleration_mps2')
            path.write_text(yaml.safe_dump(vehicle))
            self.assertEqual(load_motion_config(path), load_motion_config())
            rates['max_forward_acceleration_mps2'] = .8
            path.write_text(yaml.safe_dump(vehicle))
            with self.assertRaisesRegex(ValueError, 'declares both'):
                load_motion_config(path)

    def test_legacy_vehicle_uses_the_former_daily_motion_and_checks_its_own_limits(self):
        config = yaml.safe_load(DEFAULT_MOTION_CONFIG.read_text())
        del config['navigation_motion']
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'vehicle.yaml'
            path.write_text(yaml.safe_dump(config))
            self.assertEqual(load_motion_config(path), {k:v for k,v in load_motion_config().items()
                                                       if k not in DIRECTIONAL_RATE_AXES})
            config['measured_limits']['max_forward_mps'] = .7
            path.write_text(yaml.safe_dump(config))
            with self.assertRaisesRegex(ValueError, 'Selected motion exceeds measured limit: max_forward_mps'):
                load_motion_config(path)

    def test_flat_custom_config_is_supported_without_implicit_profile(self):
        trial=load_motion_config(profile='trial')
        for key in ('stationary_min_window_s','stationary_position_span_m','stationary_yaw_span_rad',
                    'stationary_max_linear_mps','stationary_max_angular_rps'):
            trial.pop(key)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'custom.yaml';path.write_text(yaml.safe_dump(trial))
            self.assertEqual(load_motion_config(path),load_motion_config(profile='trial'))
            with self.assertRaisesRegex(ValueError,'does not define profiles'):load_motion_config(path,profile='trial')

    def test_fixed_radius_only_applies_to_arc_only_motion(self):
        from navigation.planning.motion import planning_motion_constraints
        motion = load_motion_config()
        speeds = {key: motion[key] for key in ('max_forward_mps', 'max_reverse_mps', 'max_angular_rps')}
        self.assertEqual(planning_motion_constraints(motion),
                         dict(allow_reverse=True, allow_in_place_rotation=True, **speeds))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'motion.yaml'
            path.write_text(yaml.safe_dump(dict(motion, min_turning_radius_m=1.05)))
            self.assertNotIn('min_turning_radius_m', load_motion_config(path))
            motion['allow_in_place_rotation'] = False
            path.write_text(yaml.safe_dump(motion))
            with self.assertRaisesRegex(ValueError, 'min_turning_radius_m'):
                load_motion_config(path)
            path.write_text(yaml.safe_dump(dict(motion, min_turning_radius_m=.9)))
            self.assertEqual(planning_motion_constraints(load_motion_config(path)),
                             dict(allow_reverse=True, allow_in_place_rotation=False, min_turning_radius_m=.9, **speeds))

    def test_collision_defaults_and_explicit_custom_settings(self):
        from navigation.planning.collision import DEFAULT_LIBRARY, SweepChecker
        motion=load_motion_config()
        checker=SweepChecker(motion.get('collision_backend','cpu'),motion.get('collision_library'))
        self.assertEqual(checker.backend,'cpu')
        self.assertEqual(checker.library,str(DEFAULT_LIBRARY))
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'motion.yaml'
            path.write_text(yaml.safe_dump(dict(motion,collision_backend='cuda',collision_library='custom/sweep.so')))
            custom=load_motion_config(path)
        self.assertEqual(custom['collision_backend'],'cuda')
        self.assertEqual(custom['collision_library'],str(Path(__file__).resolve().parents[1]/'custom/sweep.so'))

    def test_legacy_flat_config_can_still_restore_historical_limits(self):
        legacy=load_motion_config(profile='normal')
        names=('max_forward_mps','max_reverse_mps','max_angular_rps','max_acceleration_mps2','max_angular_acceleration_rps2')
        for key in names:legacy.pop(key)
        legacy.update(performance_reference='docs/archive/wheelchair_motion_reference.json',performance_profile='teb')
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'legacy.yaml';path.write_text(yaml.safe_dump(legacy))
            loaded=load_motion_config(path)
        self.assertEqual(tuple(loaded[k] for k in names),(.8,.2,.32,.24,.24))
        self.assertEqual(loaded['parameter_provenance']['profile'],'teb')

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
    def test_preflight_requires_current_people_risk_kernel(self):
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
                for symbol, status in (('sn_collision_batch','error'),('sn_collision_batch_stream','ok')):
                    with self.subTest(symbol=symbol):
                        source = 'void '+symbol+'(void) {}'
                        subprocess.run(['gcc', '-x', 'c', '-', '-shared', '-fPIC', '-o', str(library)],
                                       input=source, text=True, check=True)
                        report = preflight.inspect(root/'absent.yaml', runtime_path=config)
                        check = next(c for c in report['checks'] if c['name'] == 'library_abi:'+library.name)
                        self.assertEqual(check['status'], status)
                        if status == 'error':
                            self.assertIn('sn_collision_batch_stream', check['detail'])

    def test_ros_schema_check_identifies_missing_generated_fields(self):
        try:
            from genmsg import MsgContext, msg_loader
        except ImportError:
            self.skipTest('ROS genmsg unavailable')
        spec = msg_loader.load_msg_from_file(MsgContext.create_default(),
            str(preflight.ROOT/'perception/environment/ros/msg/EnvironmentGrid.msg'), 'social_nav_environment/EnvironmentGrid')
        for missing in ('obstacle_expiry_unknown', 'current_obstacle_hits'):
            with self.subTest(missing=missing):
                old_fields = [(name, kind) for name, kind in zip(spec.names, spec.types) if name != missing]
                names, types = zip(*old_fields)
                with self.assertRaisesRegex(RuntimeError, missing):
                    preflight.verify_grid_message(SimpleNamespace(__slots__=names, _slot_types=types))

    def test_interactive_profile_precedence_does_not_apply_to_custom_flat_files(self):
        from runtime.interactive import motion_selection
        config=dict(motion_config='custom-preset.yaml',motion_profile='trial')
        self.assertEqual(motion_selection(config)[1],'trial')
        self.assertEqual(motion_selection(config,profile='comparison')[1],'comparison')
        self.assertIsNone(motion_selection(config,path='custom.yaml')[1])
        self.assertEqual(motion_selection(config,path='custom.yaml',profile='normal')[1],'normal')
        vehicle=Path('/tmp/alternate-vehicle.yaml')
        self.assertEqual(motion_selection({},vehicle_profile=vehicle),(vehicle,None))
        self.assertEqual(motion_selection({})[0],Path('configs/wheelchair_vehicle.yaml').resolve())
        self.assertEqual(motion_selection(config,vehicle_profile=vehicle)[0],Path('custom-preset.yaml').resolve())
        archived_floor=dict(motion_config='navigation/planning/configs/motion.yaml',motion_profile='trial')
        self.assertEqual(motion_selection(archived_floor),(DEFAULT_MOTION_CONFIG,'trial'))
        self.assertEqual(motion_selection(archived_floor,path='/tmp/frozen-motion.yaml'),
                         (Path('/tmp/frozen-motion.yaml'),None))

    def test_interactive_forwards_the_same_selected_trial_and_runtime_configs(self):
        from runtime.interactive import parser, runtime_command
        args=parser().parse_args(['--live','--output','unused','--motion-profile','trial',
                                 '--runtime-config','configs/runtime.yaml','--environment-update-hz','7.5'])
        command=runtime_command(args,dict(map='map',static_map='static',coverage='coverage',motion_config='normal'),[0.]*6)
        self.assertEqual(command[command.index('--motion-profile')+1],'trial')
        self.assertEqual(Path(command[command.index('--runtime-config')+1]).name,'runtime.yaml')
        self.assertEqual(command[command.index('--environment-update-hz')+1], '7.5')
        self.assertNotIn('--execute',command)

    def test_serial_query_does_not_open_device_and_rejects_busy_or_unknown(self):
        with patch('runtime.preflight.shutil.which',return_value='/usr/bin/fuser'), \
                patch('runtime.preflight.os.open',side_effect=AssertionError('must not open device')), \
                patch('runtime.preflight.subprocess.run') as run:
            run.return_value=SimpleNamespace(returncode=1,stdout='',stderr='')
            self.assertFalse(preflight.serial_access('/dev/null')['opened'])
            for result in (SimpleNamespace(returncode=0,stdout='123',stderr=''),
                           SimpleNamespace(returncode=1,stdout='',stderr='Permission denied')):
                run.return_value=result
                with self.assertRaises(RuntimeError):preflight.serial_access('/dev/null')

    def test_missing_inputs_report_multiple_errors_without_execution(self):
        with patch('runtime.preflight.probe',return_value='synthetic import result'), \
                patch('runtime.preflight.shutil.which',return_value=None), \
                patch('runtime.preflight.os.open',side_effect=AssertionError('no device access')):
            report=preflight.inspect('/does-not-exist/interactive.yaml',execution=True)
        errors={row['name'] for row in report['checks'] if row['status']=='error'}
        self.assertTrue({'interactive_config','measured_vehicle_profile','serial_access'}<=errors)
        self.assertNotIn('motion_config_valid',errors)
        self.assertFalse(report['software_checks_passed'])
        self.assertFalse(report['hardware_opened'])
        self.assertFalse(report['execution_enabled'])
        self.assertFalse(report['physical_acceptance_verified'])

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

    def test_complete_marker_does_not_hide_missing_keyframe_clouds(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);maps=root/'map';maps.mkdir();(maps/'keyframes').mkdir()
            (maps/'manifest.yaml').write_text(yaml.safe_dump(dict(format='roll_keyframes_v1',keyframes=1)))
            config=root/'interactive.yaml'
            config.write_text(yaml.safe_dump(dict(map=str(maps),static_map=str(maps),coverage='missing.yaml',
                initial_pose_hint='missing.json')))
            with patch('runtime.interactive.session_inputs',return_value=({},SimpleNamespace(manifest={'frame_id':'map'}),{})), \
                    patch('runtime.preflight.probe',return_value='synthetic import result'), \
                    patch('runtime.preflight.shutil.which',return_value=None):
                report=preflight.inspect(config)
            check=next(row for row in report['checks'] if row['name']=='map_pair_and_coverage')
            self.assertEqual(check['status'],'error')
            self.assertIn('corner0.pcd',check['detail'])
            motion=next(row for row in report['checks'] if row['name']=='motion_config_valid')
            self.assertEqual(motion['status'],'ok')
            self.assertEqual(motion['detail']['max_forward_mps'],.8)

    def test_probe_is_bounded_and_inherits_explicit_gpu_without_loading_weights(self):
        with patch('runtime.preflight.subprocess.run') as run:
            run.return_value=SimpleNamespace(returncode=0,stdout='ok',stderr='')
            self.assertEqual(preflight.probe('/usr/bin/python3','print("ok")',gpu='2'),'ok')
            self.assertEqual(run.call_args.kwargs['env']['CUDA_VISIBLE_DEVICES'],'2')
            self.assertEqual(run.call_args.kwargs['timeout'],30)
            self.assertIn('-B',run.call_args.args[0])
            run.return_value=SimpleNamespace(returncode=1,stdout='',stderr='incompatible library')
            with self.assertRaisesRegex(RuntimeError,'incompatible library'):
                preflight.probe('/usr/bin/python3','pass')

    def test_cli_returns_failure_and_never_translates_check_into_execute(self):
        report=dict(software_checks_passed=False,execution_enabled=False)
        with patch('runtime.preflight.inspect',return_value=report) as inspect, \
                contextlib.redirect_stdout(io.StringIO()) as output:
            code=preflight.main(['--execution-check','--vehicle-profile','unconfirmed.yaml','--chassis-port','/dev/not-real'])
        self.assertEqual(code,1)
        self.assertFalse(json.loads(output.getvalue())['execution_enabled'])
        self.assertTrue(inspect.call_args.kwargs['execution'])
