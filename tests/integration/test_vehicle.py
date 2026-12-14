"""Vehicle motion limits and controller configuration."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

from navigation.control.chassis import DriveState
from navigation.control.chassis_protocol import decode_feedback, encode_command_units
from navigation.control.vehicle import controller_settings, load_vehicle_profile
from navigation.kinematics import DIRECTIONAL_RATE_AXES
from navigation.planning.motion import load_motion_config

from tests.fixtures.chassis import frame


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
