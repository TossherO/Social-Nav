"""Vehicle-specific motion and serial fields; synthetic profiles only."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import yaml

from navigation.control.chassis import DriveState
from navigation.control.chassis_protocol import decode_feedback,encode_command_units
from navigation.control.commissioning import CommissioningPlan
from navigation.control.vehicle import (
    commissioning_speed_caps, controller_settings, load_commissioning_vehicle_profile,
    load_observation_geometry, load_vehicle_profile,
)
from navigation.planning.motion import load_motion_config
from navigation.kinematics import DIRECTIONAL_RATE_AXES
from navigation.planning.inputs import load_config as planning_config
from navigation.safety.config import load_safety_config
from tests.chassis_fixtures import frame


class VehicleExecutionConfigTests(unittest.TestCase):
    def setUp(self):
        self.motion=load_motion_config(profile='trial')
        # Keep the synthetic low-speed and braking boundary independent of
        # changes to the actual wheelchair trial profile.
        self.motion.update(max_forward_mps=.1,max_reverse_mps=.05,max_angular_rps=.2)
        self.motion['max_acceleration_mps2']=.1
        self.motion['max_angular_acceleration_rps2']=.15
        for field in DIRECTIONAL_RATE_AXES:
            self.motion.pop(field)

    def profile(self):
        p=yaml.safe_load(Path('navigation/control/vehicle.example.yaml').read_text())
        p.update(vehicle_id='synthetic_only',protocol='af01_12_bf01_32_payload_sum_mode1_3')
        p['verification']=dict(source='synthetic unit test; no physical acceptance',
            geometry_confirmed=True,motion_confirmed=True,protocol_confirmed=True)
        p['geometry']=dict(footprint=[[-.2,-.2],[.2,-.2],[.2,.2],[-.2,.2]],base_from_lidar=np.eye(4).tolist())
        p['measured_limits']={k:self.motion[k] for k in ('max_forward_mps','max_reverse_mps','max_angular_rps',
            'max_acceleration_mps2','max_angular_acceleration_rps2')}
        p['controller']=dict(velocity_limit_field=1500,feedback_max_linear_mps=.15,feedback_max_angular_rps=.3)
        p['execution_max_longitudinal_speed_mps']=.10
        return p

    def load(self,p, *, motion=None, commissioning=False):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'vehicle.yaml';path.write_text(yaml.safe_dump(p))
            return load_vehicle_profile(path,self.motion if motion is None else motion,
                                        require_execution=True,commissioning=commissioning)

    def commissioning_profile(self):
        profile = self.profile()
        profile['commissioning_limits'] = dict(
            max_forward_mps=.4, max_reverse_mps=.16, max_angular_rps=.87,
            execution_max_longitudinal_speed_mps=.46, execution_max_angular_rps=.95,
            feedback_max_linear_mps=.58, feedback_max_angular_rps=1.02)
        return profile

    def test_explicit_motion_file_cannot_exceed_a_vehicle_axis_rate_cap(self):
        profile = self.profile()
        for field, axis in DIRECTIONAL_RATE_AXES.items():
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                self.load(profile, motion=dict(self.motion, **{field: profile['measured_limits'][axis] + .01}))

    def test_commissioning_profile_is_scoped_to_a_dedicated_session(self):
        profile = self.commissioning_profile()
        base = profile['measured_limits']
        motion = dict(self.motion, **commissioning_speed_caps(profile))
        _, normal, _ = self.load(profile)
        self.assertEqual(normal['execution_max_longitudinal_speed_mps'], .1)
        self.assertEqual(normal['controller'], profile['controller'])
        self.assertNotIn('commissioning_baseline', normal)
        with self.assertRaisesRegex(ValueError, 'exceeds measured limit'):
            self.load(profile, motion=motion)

        profile['commissioning_only'] = True
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'vehicle.yaml'
            path.write_text(yaml.safe_dump(profile))
            for load in (lambda: load_observation_geometry(path), lambda: load_vehicle_profile(path, self.motion),
                         lambda: load_vehicle_profile(path, self.motion, require_execution=True)):
                with self.assertRaisesRegex(ValueError, 'dedicated commissioning session'):
                    load()
        _, selected, returned = self.load(profile, motion=motion, commissioning=True)
        self.assertEqual(returned['measured_limits'], base)
        self.assertEqual(selected['commissioning_baseline']['max_reverse_mps'], .05)
        self.assertEqual(selected['commissioning_baseline']['feedback_max_linear_mps'], .15)
        self.assertEqual(selected['commissioning_baseline']['execution_max_angular_rps'], .2)
        self.assertEqual(selected['controller'], dict(velocity_limit_field=1500,
                             feedback_max_linear_mps=.58, feedback_max_angular_rps=1.02))
        self.assertEqual(selected['execution_max_longitudinal_speed_mps'], .46)
        self.assertEqual(selected['execution_max_angular_rps'], .95)
        self.assertEqual(selected['max_acceleration_mps2'], self.motion['max_acceleration_mps2'])
        self.assertEqual(selected['max_angular_acceleration_rps2'], self.motion['max_angular_acceleration_rps2'])

    def test_invalid_commissioning_declarations_cannot_override_measured_limits(self):
        for name, value, error in (
                ('max_reverse_mps', True, 'Positive commissioning speed limit'),
                ('max_angular_rps', 32.768, 'controller wire'),
                ('max_forward_mps', 1.51, 'controller wire'),
                ('execution_max_angular_rps', .86, 'does not cover commands'),
                ('execution_max_longitudinal_speed_mps', .39, 'does not cover commands'),
                ('feedback_max_angular_rps', 40, 'serial feedback bound'),
                ('feedback_max_linear_mps', .3, 'serial feedback bound'),
                ('feedback_max_linear_mps', float('inf'), 'Positive commissioning speed limit')):
            profile = self.commissioning_profile()
            profile['commissioning_limits'][name] = value
            with self.subTest(name=name, value=value), self.assertRaisesRegex(ValueError, error):
                self.load(profile, commissioning=True)
        profile = self.commissioning_profile()
        del profile['commissioning_limits']['max_reverse_mps']
        with self.assertRaisesRegex(ValueError, 'needs all command'):
            self.load(profile, commissioning=True)
        profile = self.commissioning_profile()
        profile['controller']['feedback_max_angular_rps'] = .15
        with self.assertRaisesRegex(ValueError, 'controller feedback bound'):
            self.load(profile, commissioning=True)
        profile = self.profile()
        _, normal, _ = self.load(profile)
        _, fallback, _ = self.load(profile, commissioning=True)
        self.assertEqual({k: v for k, v in normal.items() if k != 'vehicle_source'},
                         {k: v for k, v in fallback.items() if k != 'vehicle_source'})
        with self.assertRaisesRegex(ValueError, 'exceeds measured limit'):
            self.load(profile, motion=dict(self.motion, max_forward_mps=.4), commissioning=True)

    def test_referenced_commissioning_profile_is_checked_and_can_be_frozen(self):
        vehicle = self.commissioning_profile()
        limits = vehicle.pop('commissioning_limits')
        stop_response = dict(forward=[[.3, .5]], reverse=[[.2, .6]], spin=[[.9, 1.9]])
        extension = dict(format='wheelchair_commissioning_profile', vehicle_id='other_vehicle',
                         commissioning_limits=limits, commissioning_stop_response=stop_response)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            formal = root/'configs'/'vehicle.yaml'
            formal.parent.mkdir()
            path = root/'commissioning.yaml'
            vehicle['commissioning_profile'] = '../commissioning.yaml'
            formal.write_text(yaml.safe_dump(vehicle))

            # Ordinary loading succeeds while the optional panel file is absent.
            self.assertEqual(load_observation_geometry(formal).source['vehicle_id'], vehicle['vehicle_id'])
            _, normal, _ = load_vehicle_profile(formal, self.motion, require_execution=True)
            self.assertNotIn('commissioning_source', normal)
            self.assertNotIn('commissioning_stop_response', normal)
            with self.assertRaises(FileNotFoundError):
                load_commissioning_vehicle_profile(formal, self.motion)
            path.write_text(yaml.safe_dump(extension))
            with self.assertRaisesRegex(ValueError, 'vehicle_id does not match'):
                load_commissioning_vehicle_profile(formal, self.motion)

            extension['vehicle_id'] = vehicle['vehicle_id']
            path.write_text(yaml.safe_dump(extension))
            motion, _, selected_profile, selected = load_commissioning_vehicle_profile(formal, self.motion)
            self.assertEqual(motion['max_angular_rps'], limits['max_angular_rps'])
            self.assertEqual(selected['commissioning_stop_response'], stop_response)
            self.assertNotIn('commissioning_profile', selected_profile)
            snapshot = root/'snapshot.yaml'
            snapshot.write_text(yaml.safe_dump(dict(selected_profile, commissioning_only=True)))
            path.unlink()
            formal.unlink()

            _, revived, _ = load_vehicle_profile(snapshot, motion, require_execution=True, commissioning=True)
            self.assertEqual(revived['commissioning_source'], selected['commissioning_source'])
            self.assertEqual(revived['commissioning_stop_response'], stop_response)
            self.assertEqual(revived['controller'], selected['controller'])
            self.assertEqual(revived['execution_max_angular_rps'], selected['execution_max_angular_rps'])

    def test_commissioning_plan_limits_pure_and_combined_targets(self):
        profile = self.commissioning_profile()
        motion = dict(self.motion, **commissioning_speed_caps(profile))
        _, selected, _ = self.load(profile, motion=motion, commissioning=True)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'request.json'

            def load(v, w, **changes):
                path.write_text(json.dumps(dict(token='a'*32, linear_mps=v, angular_rps=w, hold_s=2.)))
                return CommissioningPlan.load(path, dict(selected, **changes), vehicle_limits=profile['measured_limits'])

            for target in ((.4, 0.), (-.16, 0.), (0., .87), (0., -.87), (.1, .2)):
                with self.subTest(target=target):
                    self.assertEqual(load(*target).target, target)
            for target in ((.4, .0001), (-.16, .2), (.1, -.87)):
                with self.subTest(target=target), self.assertRaisesRegex(ValueError, 'Combined commissioning'):
                    load(*target)
            with self.assertRaisesRegex(ValueError, 'selected vehicle motion profile'):
                load(.401, 0.)
            with self.assertRaisesRegex(ValueError, 'wire resolution'):
                load(.0009, 0.)
            with self.assertRaisesRegex(ValueError, 'velocity limit field'):
                load(.4, 0., controller=dict(selected['controller'], velocity_limit_field=390))

    def test_execution_horizon_is_separate_from_dwa(self):
        from navigation.control.dwa import DwaController
        from navigation.safety.guard import LocalSafety
        geometry,motion,_=self.load(self.profile())
        planning=planning_config()
        dwa=DwaController(planning,motion,geometry,execution=True)
        guard=LocalSafety(geometry,motion,planning['safety_margin_m'],execution=True)
        self.assertEqual(guard.settings['prediction_s'],0.3)
        self.assertEqual(dwa.settings['prediction_s'],0.5)
        self.assertEqual(dwa.settings['sample_s'],guard.settings['sample_s'])
        self.assertEqual(guard.settings,load_safety_config(navigation_execution=True))

    def test_wheelchair_trial_profile_loads_for_execution(self):
        trial=load_motion_config(profile='trial')
        geometry,selected,profile=load_vehicle_profile('configs/wheelchair_vehicle.yaml',trial,require_execution=True)
        self.assertFalse(geometry.assumed)
        self.assertFalse(selected['parameters_assumed'])
        self.assertEqual(selected['execution_max_longitudinal_speed_mps'],profile['execution_max_longitudinal_speed_mps'])
        self.assertEqual(selected['execution_max_angular_rps'],profile['execution_max_angular_rps'])
        self.assertEqual(selected['minimum_command_speeds'], dict(forward_mps=.1, reverse_mps=.1, angular_rps=.2))

    def test_invalid_minimum_command_speeds_are_rejected(self):
        for value in (None,True,-.1,.11):
            p=self.profile();p['minimum_command_speeds']=dict(forward_mps=value,reverse_mps=.05,angular_rps=.2)
            with self.subTest(value=value),self.assertRaises(ValueError):self.load(p)

    def test_wheelchair_formal_commands_and_directional_serial_feedback(self):
        path='configs/wheelchair_vehicle.yaml'
        for profile in ('normal','trial'):
            motion=load_motion_config(profile=profile)
            with self.subTest(profile=profile):
                _,selected,_=load_vehicle_profile(path,motion,require_execution=True)
                self.assertEqual((selected['max_forward_mps'],selected['max_reverse_mps'],
                                  selected['max_angular_rps']),(.8,.3,.8))
                with self.assertRaisesRegex(ValueError,'Selected motion exceeds measured limit'):
                    load_vehicle_profile(path,dict(motion,max_forward_mps=.801),require_execution=True)
                for units,accepted in (([800,0],True),([801,0],False),([-300,0],True),([-301,0],False),
                                       ([0,800],True),([0,801],False),([0,-800],True),([0,-801],False)):
                    drive=DriveState(selected)
                    drive.state,drive.phase,drive.heartbeat='armed',10.,10.
                    drive.decision=dict(allowed=True,units=units,expires_mono=10.1)
                    drive.observe(decode_feedback(frame()),10.)
                    expected=(*units,1) if accepted else (0,0,3)
                    self.assertEqual(drive.command(10.),expected)
                for written,linear,angular,accepted in (
                        (800,1.,0.,True),(800,1.001,0.,False),
                        (-300,-.4,0.,True),(-300,-.401,0.,False),
                        (-300,.4,0.,True),(-300,.401,0.,False),(0,.401,0.,False),
                        (800,0.,1.,True),(800,0.,1.001,False),(800,0.,-1.,True),(800,0.,-1.001,False)):
                    drive=DriveState(selected)
                    drive.state='armed'
                    drive.written((written,0,1),10.)
                    drive.observe(decode_feedback(frame(velocity=linear,angular=angular)),10.01)
                    self.assertEqual(drive.state,'armed' if accepted else 'disarmed',(written,linear,angular))

    def test_legacy_speed_field_migrates_without_changing_its_value(self):
        p=self.profile();p['execution_max_planar_speed_mps']=p.pop('execution_max_longitudinal_speed_mps')
        _,motion,_=self.load(p)
        self.assertEqual(motion['execution_max_longitudinal_speed_mps'],.1)
        p['execution_max_longitudinal_speed_mps']=.2
        with self.assertRaisesRegex(ValueError,'Conflicting'):self.load(p)

    def test_unconfirmed_profile_and_invalid_limits_are_rejected(self):
        for field in ('motion_confirmed','protocol_confirmed'):
            p=self.profile();p['verification'][field]=False
            with self.subTest(field=field),self.assertRaises(ValueError):self.load(p)
        for value in (None,0.,float('nan'),True,.09):
            p=self.profile();p['execution_max_longitudinal_speed_mps']=value
            with self.subTest(value=value),self.assertRaises(ValueError):self.load(p)
        for value in (None, 0., float('inf'), True, .199):
            p=self.profile();p['execution_max_angular_rps']=value
            with self.subTest(angular=value),self.assertRaisesRegex(ValueError,'angular-speed bound'):self.load(p)
        p=self.profile();p['measured_limits']['max_forward_mps']=.15
        with self.assertRaisesRegex(ValueError,'Invalid execution longitudinal-speed bound'):self.load(p)
        for key in ('max_forward_mps', 'max_angular_rps'):
            p = self.profile()
            p['measured_limits'][key] = self.motion[key] / 2
            with self.subTest(limit=key), self.assertRaisesRegex(ValueError, f'Selected motion exceeds measured limit: {key}'):
                self.load(p)

    def test_real_execution_needs_explicit_valid_controller_fields(self):
        for value in (None,{},dict(velocity_limit_field=0,feedback_max_linear_mps=.15,feedback_max_angular_rps=.3),
                dict(velocity_limit_field=1500,feedback_max_linear_mps=.01,feedback_max_angular_rps=.3)):
            p=self.profile();p['controller']=value
            with self.subTest(value=value),self.assertRaises(ValueError):self.load(p)

    def test_wire_limit_is_distinct_from_host_cap_and_watchdog_is_unchanged(self):
        _,motion,_=self.load(self.profile())
        state=DriveState(motion);state.state='armed';state.phase=0.;state.heartbeat=10.
        state.decision=dict(allowed=True,units=[101,0],expires_mono=10.1)
        state.observe(decode_feedback(frame(mode=1,velocity=.12,angular=.2)),10.)
        self.assertEqual(state.state,'armed')
        self.assertEqual(state.command(10.),(0,0,3));self.assertEqual(state.reason,'wire_target_over_limit')
        state=DriveState(motion);state.state='armed';state.phase=0.;state.heartbeat=10.
        state.observe(decode_feedback(frame(mode=1)),10.)
        self.assertEqual(state.command(10.201),(0,0,3));self.assertEqual(state.reason,'safety_watchdog')
        packet=encode_command_units(100,0,mode=1,velocity_limit_mm_s=controller_settings(motion)['velocity_limit_field'])
        self.assertEqual(int.from_bytes(packet[7:9],byteorder='big',signed=True),1500)

    def test_feedback_bounds_and_legacy_reverse_limit_are_still_enforced(self):
        _,motion,_=self.load(self.profile())
        for row in (frame(velocity=.151),frame(angular=.301)):
            state=DriveState(motion);state.state='armed';state.observe(decode_feedback(row),10.)
            self.assertEqual(state.reason,'observed_velocity_over_limit')
        state=DriveState(self.motion);state.state='armed'
        state.observe(decode_feedback(frame(velocity=-.06)),10.)
        self.assertEqual(state.reason,'observed_velocity_over_limit')


if __name__=='__main__':unittest.main()
