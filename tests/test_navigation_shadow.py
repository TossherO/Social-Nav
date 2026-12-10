"""Shadow transport, independent observations and wall-clock stop semantics."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock,patch
import numpy as np
import yaml
from perception.environment.context import fingerprint
from navigation.control.config import DEFAULT_CONTROL_CONFIG
from navigation.control.dwa import load_config as dwa_config
from navigation.control.shadow import DwaShadowController,ClockWatch,load_config as shadow_config,observed_feedback,publisher
from navigation.control.tracking import load_config as tracking_config
from navigation.safety.shadow import ShadowSafety
from navigation.planning.planner import Planner
from navigation.planning.continuity import reference_envelope
from tests.navigation_fixtures import asset, grid, request, shadow_inputs, shadow_packet_fixture


class ControlConfigTests(unittest.TestCase):
    def test_loaders_accept_consolidated_and_flat_configs(self):
        sections = yaml.safe_load(DEFAULT_CONTROL_CONFIG.read_text())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'control.yaml'
            for section, load in [('dwa', dwa_config), ('tracking', tracking_config), ('shadow', shadow_config)]:
                with self.subTest(section=section):
                    self.assertEqual(load(DEFAULT_CONTROL_CONFIG), load())
                    path.write_text(yaml.safe_dump(sections[section]))
                    self.assertEqual(load(path), load())

    def test_shadow_uses_runtime_period_and_explicit_offline_period(self):
        runtime_path = DEFAULT_CONTROL_CONFIG.resolve().parents[2] / 'configs/runtime.yaml'
        self.assertEqual(shadow_config()['period_s'], yaml.safe_load(runtime_path.read_text())['control_period_s'])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'shadow.yaml'
            path.write_text(yaml.safe_dump(dict(shadow_config(), period_s=.15)))
            self.assertEqual(shadow_config(path)['period_s'], .15)
            self.assertEqual(shadow_config(path, period_s=.17)['period_s'], .17)
        with self.assertRaisesRegex(ValueError, 'Invalid shadow timing'):
            shadow_config(period_s=.21)


class ChassisAuthorizationTests(unittest.TestCase):
    def test_authorization_requires_fresh_exact_goal_and_respects_expiry(self):
        from navigation.safety.shadow import chassis_authorization
        goal={'task_id':'t','goal_revision':1}
        result=dict(state='allowed',completion_freshness_checked=True,wire_velocity_units=[100,20],
            velocity=[.1,.02],request=goal,decision_complete_mono=10.,remaining_validity_s=.12)
        args=dict(arm={'enabled':True,'revision':2},emergency=False,manual=False,
            active_goal=goal,clock_domain='runtime_live')
        with patch('navigation.safety.shadow.time.monotonic',return_value=10.01):
            packet=chassis_authorization(result,**args)
            self.assertTrue(packet['allowed']);self.assertAlmostEqual(packet['expires_mono'],10.12)
            self.assertEqual(packet['units'],[100,20]);self.assertEqual(packet['arm_revision'],2)
            for change in (dict(emergency=True),dict(manual=True),dict(active_goal={'task_id':'other'}),dict(active_goal=None)):
                self.assertFalse(chassis_authorization(result,**dict(args,**change))['allowed'])
            for change in (dict(completion_freshness_checked=False),dict(wire_velocity_units=[99,20]),dict(state='stop')):
                self.assertFalse(chassis_authorization(dict(result,**change),**args)['allowed'])
            missing=chassis_authorization(None,**args)
            self.assertFalse(missing['allowed']);self.assertEqual(missing['expires_mono'],missing['mono'])
        with patch('navigation.safety.shadow.time.monotonic',return_value=10.14):
            delayed=dict(result,freshness_checked_mono=10.,decision_complete_mono=10.1)
            expired=chassis_authorization(delayed,**args)
            self.assertFalse(expired['allowed']);self.assertAlmostEqual(expired['expires_mono'],10.12)
            self.assertEqual(expired['diagnostics']['reason'],'authorization_expired_before_send')
            for change in (dict(emergency=True),dict(manual=True),dict(active_goal=None)):
                blocked=chassis_authorization(delayed,**dict(args,**change))
                self.assertFalse(blocked['allowed']);self.assertIsNone(blocked['diagnostics']['reason'])
            stopped=chassis_authorization(dict(delayed,state='stop_request',reason='controller_direct_goal_holding'),**args)
            self.assertEqual(stopped['diagnostics']['reason'],'controller_direct_goal_holding')


class ObservedDirectionTests(unittest.TestCase):
    def setUp(self):
        self.fixture = shadow_inputs()

    def rows(self, offsets):
        return [dict(row, position=[2. + offset, 2., 0.])
                for row, offset in zip(self.fixture.rows, offsets)]

    def observe(self, rows, now=10., *, continuation_evidence=False, follow_restart_reverse_span_m=0.):
        return observed_feedback(rows, self.fixture.scene, self.fixture.geometry, self.fixture.motion, now=now,
                                 continuation_evidence=continuation_evidence,
                                 follow_restart_reverse_span_m=follow_restart_reverse_span_m)

    def extended_rows(self, position):
        return [dict(self.fixture.rows[-1], stamp_s=10. - index / 10.,
                     position=[2. + position(index / 10.), 2., 0.])
                for index in range(21, -1, -1)]

    def test_mixed_history_keeps_negative_measurement_and_supports_forward_start(self):
        feedback = self.observe(self.rows([0., .004, .003, .002]))
        self.assertAlmostEqual(feedback['velocity'][0], -.01)
        self.assertIs(feedback['forward_start_evidence'], True)
        self.assertNotIn('forward_motion_evidence', feedback)
        self.assertNotIn('stationary_evidence', feedback)

    def test_continuous_slow_reverse_stays_distinct_from_stationary_estimate(self):
        rows = self.extended_rows(lambda age: .01 * age)
        feedback = self.observe(rows)
        self.assertEqual(feedback['velocity'], [0., 0.])
        self.assertAlmostEqual(feedback['velocity_raw'][0], -.01)
        self.assertIn('stationary_evidence', feedback)
        self.assertIs(feedback['reverse_motion_evidence'], True)
        self.assertLessEqual(feedback['direction_window_s'][0], 8.)
        self.assertNotEqual(feedback['direction_source_binding'], feedback['source_binding'])
        short = self.observe(rows[-4:])
        self.assertEqual(feedback['source_binding'], short['source_binding'])
        self.assertNotIn('forward_start_evidence', short)
        self.assertNotIn('forward_start_evidence', feedback)

    def test_submillimetre_same_sign_noise_within_stationary_envelope(self):
        feedback = self.observe(self.rows([0., -.0001, -.0002, -.0003]))
        self.assertEqual(feedback['velocity'], [0., 0.])
        self.assertLess(feedback['velocity_raw'][0], 0.)
        self.assertIs(feedback['forward_start_evidence'], True)
        self.assertNotIn('reverse_motion_evidence', feedback)

    def test_stationary_position_tolerance_accepts_more_than_one_centimeter_at_low_speed(self):
        stamps = (9.651, 9.751, 9.851, 9.951, 10.)
        for speed in (.0295, .031):
            with self.subTest(speed=speed):
                rows = [dict(self.fixture.rows[-1], stamp_s=stamp,
                             position=[2. + speed * (stamp - stamps[0]), 2., 0.])
                        for stamp in stamps]
                feedback = self.observe(rows)
                self.assertEqual('stationary_evidence' in feedback, speed < .03)
                if speed < .03:
                    self.assertGreater(feedback['stationary_evidence']['position_span_m'], .01)

    def test_longer_history_can_resolve_stationary_noise_and_exclude_finished_reverse(self):
        for earlier in [0., .08]:
            with self.subTest(earlier=earlier):
                rows = self.extended_rows(lambda age: .01 * min(age, .3) + earlier * max(age - 1., 0.))
                feedback = self.observe(rows)
                self.assertEqual(feedback['velocity'], [0., 0.])
                self.assertIs(feedback['forward_start_evidence'], True)
                self.assertNotIn('reverse_motion_evidence', feedback)
                self.assertNotEqual(feedback['direction_source_binding'], feedback['source_binding'])

    def test_mixed_window_keeps_provenance_when_older_drift_was_checked(self):
        rows = self.extended_rows(lambda age: 0.)
        for row, offset in zip(rows[-4:], [0., -.002, .001, -.0015]):
            row['position'][0] += offset
        feedback = self.observe(rows)
        self.assertIs(feedback['forward_start_evidence'], True)
        self.assertLess(feedback['direction_window_s'][0], rows[-4]['stamp_s'])
        self.assertNotEqual(feedback['source_binding'], feedback['direction_source_binding'])

    def test_bounded_reverse_travel_excludes_continuous_retreat(self):
        bounced = self.extended_rows(lambda age: 0.)
        for row, offset in zip(bounced[-4:], (0., -.008, -.015, -.013)):
            row['position'][0] += offset
        feedback = self.observe(bounced, follow_restart_reverse_span_m=.02)
        self.assertLess(feedback['velocity'][0], 0.)
        self.assertAlmostEqual(feedback['bounded_reverse_travel_m'], .015)
        self.assertTrue(feedback['reverse_motion_evidence'])
        for rows in (self.extended_rows(lambda age: .015 * age), bounced[-4:]):
            self.assertNotIn('bounded_reverse_travel_m', self.observe(rows, follow_restart_reverse_span_m=.02))
        self.assertNotIn('bounded_reverse_travel_m', self.observe(bounced, follow_restart_reverse_span_m=.01))

    def test_extended_evidence_cannot_cross_a_pose_gap_or_identity_change(self):
        rows = self.extended_rows(lambda age: .01 * min(age, .3))
        reset = [dict(row, generation=1) for row in rows[:-5]] + rows[-5:]
        gap = rows[:-6] + rows[-5:]
        for history in [reset, gap]:
            with self.subTest(history=history):
                feedback = self.observe(history)
                self.assertIn('stationary_evidence', feedback)
                self.assertNotIn('forward_start_evidence', feedback)
                self.assertNotIn('reverse_motion_evidence', feedback)

    def test_small_forward_blip_does_not_hide_reverse_displacement(self):
        feedback = self.observe(self.rows([0., -.002, -.0019, -.004]))
        self.assertNotIn('forward_start_evidence', feedback)
        self.assertNotIn('forward_motion_evidence', feedback)

    def test_reverse_drawdown_over_position_noise_rules_out_forward_start(self):
        feedback = self.observe(self.rows([0., .012, .006, .001]))
        self.assertIs(feedback['reverse_motion_evidence'], True)
        self.assertNotIn('forward_start_evidence', feedback)

    def test_forward_motion_requires_continuous_progress_beyond_position_noise(self):
        for offsets, sustained in [([0., 0., 0., 0.], False),
                                   ([0., .001, .002, .003], False),
                                   ([0., .006, .012, .018], True)]:
            with self.subTest(offsets=offsets):
                feedback = self.observe(self.rows(offsets))
                self.assertIs(feedback['forward_start_evidence'], True)
                self.assertEqual(feedback.get('forward_motion_evidence', False), sustained)

    def test_recent_longitudinal_direction_uses_net_travel_in_both_directions(self):
        for direction in (1, -1):
            with self.subTest(direction=direction):
                offsets = [direction * offset for offset in (0., .00685, .00660, .00570)]
                feedback = self.observe(self.rows(offsets))
                self.assertEqual(feedback['recent_longitudinal_direction'], direction)
                self.assertLess(direction * feedback['velocity'][0], 0.)
                self.assertNotIn('stationary_evidence', feedback)
                self.assertNotIn('forward_motion_evidence', feedback)
                self.assertNotIn('reverse_motion_evidence', feedback)

    def test_recent_longitudinal_direction_requires_coherence_through_latest_pose(self):
        for offsets in [(0., .004, .002, 0.), (0., .005, .010, .007), (0., .0001, .0002, .0003)]:
            with self.subTest(offsets=offsets):
                self.assertNotIn('recent_longitudinal_direction', self.observe(self.rows(offsets)))

    def test_bounded_opposing_drift_requires_preceding_observed_travel(self):
        for direction in (1, -1):
            with self.subTest(direction=direction):
                rows = self.extended_rows(lambda age: 0.)[-7:]
                offsets = (0., .012, .023, .033, .039, .0374, .0356)
                for row, offset in zip(rows, offsets):
                    row['position'][0] += direction * offset
                self.assertNotIn('progress_before_bounded_drift', self.observe(rows))
                feedback = self.observe(rows, continuation_evidence=True)
                self.assertLess(direction * feedback['velocity'][0], 0.)
                evidence = feedback['progress_before_bounded_drift']
                self.assertEqual(evidence['direction'], direction)
                self.assertAlmostEqual(evidence['travel_m'], .039)
                self.assertAlmostEqual(evidence['opposing_travel_m'], .0034)
                self.assertNotEqual(evidence['source_binding'], feedback['source_binding'])
                for invalid in (rows[-4:], rows[:3] + [dict(rows[3], health=1)] + rows[4:],
                                rows[:-1] + [dict(rows[-1], position=[2. + direction * .027, 2., 0.])]):
                    self.assertNotIn('progress_before_bounded_drift', self.observe(invalid, continuation_evidence=True))

    def test_weak_forward_travel_remains_distinct_from_confirmed_motion(self):
        mixed = self.observe(self.rows([0., -.00071, .00413, .00350]))
        self.assertEqual(mixed['recent_longitudinal_direction'], 1)
        self.assertLess(mixed['velocity'][0], 0.)
        self.assertNotIn('forward_motion_evidence', mixed)

        stationary = self.observe(self.rows([0., .00210, .00279, .00393]))
        self.assertEqual(stationary['recent_longitudinal_direction'], 1)
        self.assertIn('stationary_evidence', stationary)
        self.assertNotIn('forward_motion_evidence', stationary)

    def test_short_braking_tail_keeps_bounded_drift_evidence(self):
        for direction in (1, -1):
            with self.subTest(direction=direction):
                rows = self.extended_rows(lambda age: 0.)[-7:]
                for row, offset in zip(rows, (0., .015, .030, .045, .0454, .0416, .0373)):
                    row['position'][0] += direction * offset
                feedback = self.observe(rows, continuation_evidence=True)
                self.assertAlmostEqual(feedback['velocity'][0], -.038 * direction)
                evidence = feedback['progress_before_bounded_drift']
                self.assertEqual(evidence['direction'], direction)
                self.assertAlmostEqual(evidence['opposing_travel_m'], .0081)
                rows[-1]['position'][0] = 2. + .033 * direction
                self.assertNotIn('progress_before_bounded_drift', self.observe(rows, continuation_evidence=True))

    def test_coherent_forward_recovery_releases_earlier_reverse_evidence(self):
        recovery = self.observe(self.rows([0., -.013, .009, .024]))
        self.assertEqual(recovery['recent_longitudinal_direction'], 1)
        self.assertTrue(recovery['forward_start_evidence'])
        self.assertNotIn('reverse_motion_evidence', recovery)
        self.assertNotIn('forward_motion_evidence', recovery)
        still_reversing = self.observe(self.rows([0., -.013, -.021, -.027]))
        self.assertTrue(still_reversing['reverse_motion_evidence'])

    def test_future_stale_and_discontinuous_history_cannot_supply_direction(self):
        rows = self.rows([0., .006, .012, .018])
        reset = [dict(row, generation=1) if index < 2 else row for index, row in enumerate(rows)]
        fault = [dict(row, health=1) if index == 1 else row for index, row in enumerate(rows)]
        for history, now in [(rows[2:] + [dict(rows[-1], stamp_s=10.1)], 10.),
                             (rows, 10.2), (reset, 10.), (fault, 10.), (rows[:1] + rows[2:], 10.)]:
            with self.subTest(history=history, now=now):
                feedback = self.observe(history, now)
                self.assertFalse(any(field in feedback for field in
                                     ('forward_start_evidence', 'forward_motion_evidence', 'reverse_motion_evidence',
                                      'recent_longitudinal_direction')))


class ShadowTests(unittest.TestCase):
    def setUp(self):
        fixture = shadow_packet_fixture()
        self.config = fixture.config
        self.motion = fixture.motion
        self.scene = fixture.scene
        self.req = fixture.req
        self.geometry = fixture.geometry
        self.rows = fixture.rows
        self.reference = fixture.reference
        self.controller = fixture.controller
        self.packet = fixture.packet
        self.result = fixture.controller.controller.result
        self.safety=ShadowSafety(self.config,self.motion,self.geometry,clock_domain='synthetic')
        self.safety.command('goal',self.req);self.safety.push_grid(self.scene.geometry,mono=0.);self.safety.push_record(self.scene.record)
        for row in self.rows:self.safety.push_state(row)
        self.safety.push_packet(self.packet,mono=0.)

    def test_full_shadow_chain_never_reports_execution_or_task_success(self):
        r=self.safety.tick(10.,mono=0.)
        self.assertEqual(r['state'],'allowed',r);self.assertGreater(r['velocity'][0],0.)
        self.assertEqual(r['trajectory_source_scene_binding'],self.result['input_binding']['scene'])
        self.assertFalse(r['executable']);self.assertFalse(r['task_completed']);self.assertFalse(r['execution_feedback'])
        self.assertFalse(self.packet['feedback']['execution_feedback'])

    def test_goal_and_packet_switch_together_without_retiring_the_old_pair_early(self):
        req=dict(self.req,goal_revision=self.req['goal_revision']+1)
        packet=copy.deepcopy(self.packet)
        packet.update(sequence_id=packet['sequence_id']+1,request=req)
        packet['proposal']['request_binding']=fingerprint(req)
        packet['packet_binding']=fingerprint({k:v for k,v in packet.items() if k!='packet_binding'})
        self.assertEqual(self.safety.tick(10.,mono=0.)['request'],self.req)
        with self.assertRaisesRegex(ValueError,'goal_packet_mismatch'):
            self.safety.push_packet(packet,goal=self.req,mono=.01)
        self.assertEqual(self.safety.active_goal,self.req)
        self.assertEqual(self.safety.packet,self.packet)
        self.safety.push_packet(packet,goal=req,mono=.01)
        result=self.safety.tick(10.01,mono=.01)
        self.assertEqual(result['state'],'allowed',result)
        self.assertEqual(result['request'],req)
        self.safety.command('cancel',dict(task_id=req['task_id'],goal_revision=req['goal_revision']))
        later=copy.deepcopy(packet)
        later['sequence_id']+=1
        later['packet_binding']=fingerprint({k:v for k,v in later.items() if k!='packet_binding'})
        with self.assertRaisesRegex(ValueError,'cancelled_goal_revision'):
            self.safety.push_packet(later,goal=req,mono=.02)
        self.assertIsNone(self.safety.active_goal)


    def test_independent_gate_derives_its_own_motion_not_packet_feedback(self):
        packet=copy.deepcopy(self.packet);packet['sequence_id']+=1;packet['feedback']['velocity']=[100.,10.]
        packet['packet_binding']=fingerprint({k:v for k,v in packet.items() if k!='packet_binding'})
        self.safety.push_packet(packet,mono=0.);r=self.safety.tick(10.,mono=0.)
        self.assertEqual(r['feedback']['velocity'],[0.,0.]);self.assertEqual(r['state'],'allowed')

    def test_map_fault_rejects_current_and_delayed_proposals_using_old_geometry(self):
        self.assertEqual(self.safety.tick(10.,mono=0.)['state'],'allowed')
        fault='localization_invalid'
        self.safety.invalidate_scene(fault)
        stopped=self.safety.tick(10.01,mono=.01)
        self.assertEqual((stopped['reason'],stopped['velocity']),(fault,[0.,0.]))
        self.assertEqual(stopped['scene_epoch'],1)
        self.assertEqual(self.safety.active_goal,self.req)
        newer=grid();newer.metadata.update(snapshot_id='after-reset',stamp_s=10.01)
        self.safety.push_grid(newer,mono=.01)
        late=copy.deepcopy(self.packet);late['sequence_id']+=1
        late['packet_binding']=fingerprint({k:v for k,v in late.items() if k!='packet_binding'})
        self.safety.push_packet(late,mono=.01)
        stopped=self.safety.tick(10.02,mono=.02)
        self.assertEqual(stopped['reason'],'waiting_for_bound_observation')
        self.assertEqual(stopped['velocity'],[0.,0.])

    def test_pause_uses_wall_clock_and_no_packet_watchdog_is_independent(self):
        self.safety.tick(10.,mono=0.)
        self.assertEqual(self.safety.tick(10.,mono=.31)['reason'],'clock_stalled')
        r=self.safety.tick(10.01,mono=.32)
        self.assertEqual(r['reason'],'proposal_timeout');self.assertEqual(r['velocity'],[0.,0.])

    def test_cancel_override_and_stale_revisions_cannot_be_overridden_by_old_proposal(self):
        for field,reason in [('manual_override','manual_override'),('emergency_stop','emergency_stop')]:
            value=dict(manual_override=False,emergency_stop=False);value[field]=True
            self.safety.command('override',value);self.assertEqual(self.safety.tick(10.,mono=0.)['reason'],reason)
        self.safety.command('override',dict(manual_override=False,emergency_stop=False))
        self.safety.command('cancel',dict(task_id=self.req['task_id'],goal_revision=self.req['goal_revision']))
        self.assertEqual(self.safety.tick(10.,mono=0.)['reason'],'no_active_goal')
        with self.assertRaises(ValueError):self.safety.command('goal',self.req)
        self.safety.command('goal',dict(self.req,goal_revision=1))
        self.assertEqual(self.safety.tick(10.,mono=0.)['reason'],'active_goal_mismatch')

    def test_cancel_newer_revision_covers_an_older_active_goal_after_lost_ack(self):
        revision=self.req['goal_revision']+1
        self.safety.command('cancel',dict(task_id='different-task',goal_revision=revision))
        self.assertEqual(self.safety.tick(10.,mono=0.)['state'],'allowed')
        self.safety.command('cancel',dict(task_id=self.req['task_id'],goal_revision=revision))
        self.assertEqual(self.safety.tick(10.,mono=.01)['reason'],'no_active_goal')
        for old in (self.req['goal_revision'],revision):
            with self.assertRaises(ValueError):self.safety.command('goal',dict(self.req,goal_revision=old))

    def test_new_grid_is_independently_joined_and_checked_without_waiting_for_planner(self):
        self.safety.tick(10.,mono=0.)
        repeated=copy.deepcopy(self.scene.geometry);repeated.layers['occupancy'][20,22]=100
        self.safety.push_grid(repeated,mono=.001)
        self.assertEqual(self.safety.tick(10.,mono=.001)['reason'],'motion_sweep_occupied')
        newer=grid();newer.metadata.update(snapshot_id='new',stamp_s=10.01)
        self.safety.push_grid(newer,mono=.01)
        r=self.safety.tick(10.01,mono=.01)
        self.assertEqual(r['state'],'allowed',r);self.assertTrue(r['current_observation_revalidated'])
        self.assertNotEqual(r['scene_binding'],r['proposal_scene_binding'])
        blocked=grid();blocked.metadata.update(snapshot_id='blocked',stamp_s=10.02);blocked.layers['occupancy'][20,22]=100
        self.safety.push_grid(blocked,mono=.02);r=self.safety.tick(10.02,mono=.02)
        self.assertEqual(r['reason'],'motion_sweep_occupied');self.assertEqual(r['velocity'],[0.,0.])

    def test_corruption_late_packets_and_future_source_are_rejected(self):
        packet=copy.deepcopy(self.packet);packet['proposal']['velocity']=[1.,1.]
        with self.assertRaises(ValueError):self.safety.push_packet(packet,mono=.01)
        with self.assertRaises(ValueError):self.safety.push_packet(self.packet,mono=.01)
        packet=copy.deepcopy(self.packet);packet.update(sequence_id=2,stamp_s=10.1)
        packet['packet_binding']=fingerprint({k:v for k,v in packet.items() if k!='packet_binding'})
        self.safety.push_packet(packet,mono=0.)
        self.assertEqual(self.safety.tick(10.,mono=0.)['reason'],'proposal_clock_or_age_invalid')

    def test_feedback_has_causal_pose_provenance_and_does_not_fill_missing_velocity(self):
        future=dict(self.rows[-1],stamp_s=10.1,position=[100.,0.,0.])
        f=observed_feedback(self.rows+[future],self.scene,self.geometry,self.motion,now=10.)
        self.assertEqual(f['velocity'],[0.,0.]);self.assertEqual(f['stamp_s'],10.);self.assertIn('source_binding',f)
        self.assertEqual(observed_feedback(self.rows[-1:],self.scene,self.geometry,self.motion,now=10.)['status'],'unavailable')

    def test_output_cannot_be_remapped_to_a_chassis_topic(self):
        ros=Mock();ros.resolve_name.return_value='/cmd_vel'
        with self.assertRaises(ValueError):publisher(ros,'/navigation/shadow/velocity',object)
        ros.Publisher.assert_not_called()

    def test_map_reassociation_invalidates_a_proposal_even_with_fresh_local_geometry(self):
        from tests.navigation_fixtures import asset
        current=asset();req=request('mapped',goal=[4.,2.])
        planner=Planner(self.config,self.geometry,require_actual_start=True)
        result=reference_envelope(planner.query(req,scene=self.scene,asset=current,now=10.,clock_domain='synthetic'),req,self.scene,current)
        controller=DwaShadowController(self.config,self.motion,self.geometry,asset=current)
        packet=controller.step(req,self.scene,self.rows,result,now=10.,clock_domain='synthetic',mono=0.)
        gate=ShadowSafety(self.config,self.motion,self.geometry,clock_domain='synthetic',asset=current)
        gate.command('goal',req);gate.push_grid(self.scene.geometry,mono=0.);gate.push_record(self.scene.record)
        for row in self.rows:gate.push_state(row)
        gate.push_packet(packet,mono=0.)
        newer=copy.deepcopy(self.scene.geometry);newer.metadata.update(snapshot_id='reassociated',stamp_s=10.01)
        newer.metadata['association'].update(stamp_s=10.01,measurement_stamp_s=10.01,association_generation=1)
        gate.push_grid(newer,mono=.01)
        self.assertEqual(gate.tick(10.01,mono=.01)['reason'],'shadow_context_changed')

    def test_near_stationary_noise_keeps_raw_estimate_and_inflates_stopping_envelope(self):
        rows=[dict(r,position=[2.-.003*(r['stamp_s']-9.7),2.,0.]) for r in self.rows]
        feedback=observed_feedback(rows,self.scene,self.geometry,self.motion,now=10.)
        self.assertEqual(feedback['velocity'],[0.,0.]);self.assertLess(feedback['velocity_raw'][0],0.)
        self.assertGreater(feedback['stationary_evidence']['window_s'],.2)
        self.safety.rows.clear()
        for row in rows:self.safety.push_state(row)
        result=self.safety.tick(10.,mono=0.)
        self.assertEqual(result['state'],'allowed');self.assertGreater(result['motion_uncertainty_margin_m'],0.)
        from navigation.planning.motion import motion_uncertainty_margin
        self.assertGreater(motion_uncertainty_margin(feedback,self.geometry,1.),.01)
        reverse=[dict(r,position=[2.-.3*(r['stamp_s']-9.7),2.,0.]) for r in self.rows]
        estimate=observed_feedback(reverse,self.scene,self.geometry,self.motion,now=10.)
        self.assertNotIn('stationary_evidence',estimate);self.assertLess(estimate['velocity'][0],-.2)
        slow=[dict(r,position=[2.+.025*(r['stamp_s']-9.7),2.,0.]) for r in self.rows]
        slow_feedback=observed_feedback(slow,self.scene,self.geometry,self.motion,now=10.)
        self.assertEqual(slow_feedback['velocity'],[0.,0.])
        self.assertGreater(slow_feedback['stationary_evidence']['linear_bound_mps'],.024)
        self.assertGreater(motion_uncertainty_margin(slow_feedback,self.geometry,1.),.025)
        moving=[dict(r,position=[2.+.035*(r['stamp_s']-9.7),2.,0.]) for r in self.rows]
        self.assertNotIn('stationary_evidence',observed_feedback(moving,self.scene,self.geometry,self.motion,now=10.))
        rotating=[]
        for r in self.rows:
            angle=.03*(r['stamp_s']-9.7)
            rotating.append(dict(r,quaternion_xyzw=[0.,0.,float(np.sin(angle/2)),float(np.cos(angle/2))]))
        feedback=observed_feedback(rotating,self.scene,self.geometry,self.motion,now=10.)
        self.assertEqual(feedback['velocity'],[0.,0.])
        self.assertGreater(feedback['stationary_evidence']['yaw_span_rad'],.006)
        self.assertGreater(feedback['stationary_evidence']['angular_bound_rps'],.029)

    def test_grid_change_during_allowed_gate_is_rechecked_before_publication(self):
        original=self.safety.guard.gate;calls=[]
        def updating(*args,**kwargs):
            result=original(*args,**kwargs);calls.append(result)
            if len(calls)==1:
                blocked=grid();blocked.metadata.update(snapshot_id='arrived_during_check',stamp_s=10.)
                blocked.layers['occupancy'][20,22]=100;self.safety.push_grid(blocked,mono=0.)
            return result
        self.safety.guard.gate=updating
        result=self.safety.tick(10.,mono=0.)
        self.assertEqual(len(calls),2);self.assertEqual(result['revalidation_attempts'],2)
        self.assertEqual(result['velocity'],[0.,0.]);self.assertEqual(result['reason'],'motion_sweep_occupied')

    def test_unavailable_proposal_does_not_assemble_or_verify_full_maps(self):
        packet=copy.deepcopy(self.packet);packet['sequence_id']+=1
        packet['proposal'].update(status='unavailable',reason='trajectory_unavailable')
        packet['packet_binding']=fingerprint({k:v for k,v in packet.items() if k!='packet_binding'})
        self.safety.push_packet(packet,mono=0.);self.safety._current_scene=Mock(side_effect=AssertionError('Should not assemble'))
        self.assertEqual(self.safety.tick(10.,mono=0.)['reason'],'planner_unavailable')

    def test_lease_expiry_during_gate_cannot_publish_an_old_positive_suggestion(self):
        clock=iter([10.,10.51]);result=self.safety.tick(10.,mono=0.,clock_now=lambda:next(clock))
        self.assertEqual(result['reason'],'proposal_expired_during_gate');self.assertEqual(result['velocity'],[0.,0.])

    def test_follow_request_deadline_limits_authorization_and_is_rechecked(self):
        req=dict(self.req,valid_until_s=10.05)
        packet=self.controller.step(req,self.scene,self.rows,self.reference,now=10.,clock_domain='synthetic',mono=0.)
        self.safety.command('goal',req);self.safety.push_packet(packet,mono=0.)
        result=self.safety.tick(10.,mono=0.,clock_now=lambda:10.02)
        self.assertEqual(result['state'],'allowed',result)
        self.assertAlmostEqual(result['remaining_request_validity_s'],.03)
        self.assertLessEqual(result['remaining_validity_s'],.03+1e-9)
        clock=iter([10.,10.06]);result=self.safety.tick(10.,mono=.01,clock_now=lambda:next(clock))
        self.assertEqual(result['reason'],'request_expired_during_gate')
        self.assertEqual(result['velocity'],[0.,0.])

    def test_new_valid_grid_during_check_can_be_recertified_without_unconditional_stop(self):
        original=self.safety.guard.gate;calls=[]
        def updating(*args,**kwargs):
            result=original(*args,**kwargs);calls.append(result)
            if len(calls)==1:
                newer=grid();newer.metadata.update(snapshot_id='new_free',stamp_s=10.)
                self.safety.push_grid(newer,mono=0.)
            return result
        self.safety.guard.gate=updating
        result=self.safety.tick(10.,mono=0.)
        self.assertEqual(result['state'],'allowed');self.assertEqual(result['revalidation_attempts'],2)

    def test_localization_failure_during_check_overrides_an_allowed_proposal(self):
        original=self.safety.guard.gate
        def invalidating(*args,**kwargs):
            result=original(*args,**kwargs);self.safety.push_state(dict(self.rows[-1],health=2));return result
        self.safety.guard.gate=invalidating
        result=self.safety.tick(10.,mono=0.)
        self.assertEqual(result['reason'],'localization_changed_during_gate');self.assertEqual(result['velocity'],[0.,0.])

    def test_identical_heartbeat_refreshes_watchdog_without_duplicate_event_tick(self):
        self.safety.wake.clear();packet=copy.deepcopy(self.packet);packet['sequence_id']+=1
        packet['packet_binding']=fingerprint({k:v for k,v in packet.items() if k!='packet_binding'})
        self.safety.push_packet(packet,mono=.1)
        self.assertFalse(self.safety.wake.is_set());self.assertEqual(self.safety.packet_received,.1)

    def test_live_pose_change_wakes_recheck_without_refreshing_source_time(self):
        self.safety.execution=True  # Exercise live wake scheduling without hardware.
        self.safety.wake.clear()
        self.safety.push_state(copy.deepcopy(self.rows[-1]))
        self.assertFalse(self.safety.wake.is_set())
        fresh=dict(self.rows[-1],stamp_s=10.1)
        self.safety.push_state(fresh)
        self.assertTrue(self.safety.wake.is_set())
        self.assertEqual(self.safety.rows[-1]['stamp_s'],10.1)
        self.safety.wake.clear()
        self.safety.push_state(dict(fresh,health=2))
        self.assertTrue(self.safety.wake.is_set())
        self.safety.wake.clear()
        self.safety.push_state(dict(fresh,health=2,has_map_pose=True))
        self.assertTrue(self.safety.wake.is_set())
        self.safety.wake.clear()
        self.safety.push_state(dict(fresh,stamp_s=9.))
        self.assertTrue(self.safety.wake.is_set())
        self.assertEqual(self.safety.barrier,'localization_reset')

    def test_live_pose_rechecks_cover_nominal_cadence_but_not_stale_feedback(self):
        from perception.environment.scene import assemble_scene
        self.geometry.assumed=False
        motion=dict(self.motion,parameters_assumed=False,
            execution_max_longitudinal_speed_mps=self.motion['max_forward_mps'],
            execution_max_angular_rps=self.motion['max_angular_rps'])
        scene=assemble_scene(self.scene.geometry,clock_domain='runtime_live',settings=self.safety.scene_settings)
        planner=Planner(self.config,self.geometry,require_actual_start=True)
        reference=reference_envelope(planner.query(self.req,scene=scene,now=10.,clock_domain='runtime_live'),self.req,scene,None)
        controller=DwaShadowController(self.config,motion,self.geometry)
        packet=controller.step(self.req,scene,self.rows,reference,now=10.,clock_domain='runtime_live',mono=0.)
        safety=ShadowSafety(self.config,motion,self.geometry,clock_domain='runtime_live',execution=True)
        safety.command('goal',self.req);safety.push_grid(scene.geometry,mono=0.);safety.push_record(scene.record)
        for row in self.rows:safety.push_state(row)
        for i in range(4):
            stamp=10.+i*.1;mono=i*.1
            if i:
                safety.wake.clear()
                safety.push_state(dict(self.rows[-1],stamp_s=stamp))
                self.assertTrue(safety.wake.is_set())
            current=copy.deepcopy(packet);current.update(sequence_id=packet['sequence_id']+i,stamp_s=stamp)
            current['packet_binding']=fingerprint({k:v for k,v in current.items() if k!='packet_binding'})
            safety.push_packet(current,mono=mono)
            now=stamp+.02
            result=safety.tick(now,mono=mono+.02,clock_now=lambda:now)
            self.assertEqual(result['state'],'allowed',result)
            self.assertGreater(result['remaining_validity_s'],.1)
            self.assertAlmostEqual(result['feedback']['stamp_s'],stamp)
        # No new source observation: its age, rather than the wake or packet,
        # must prevent further authorization.
        expired_age = safety.guard.settings['feedback_max_age_s'] + .02
        result=safety.tick(10.3 + expired_age,mono=.3 + expired_age,clock_now=lambda:10.3 + expired_age)
        self.assertEqual(result['state'],'stop_request',result)
        self.assertEqual(result['velocity'],[0.,0.])

    def test_feedback_cannot_age_past_its_limit_while_the_proposal_is_still_valid(self):
        expired_at = 10. + self.safety.guard.settings['feedback_max_age_s'] + .01
        clock=iter([10.,expired_at]);result=self.safety.tick(10.,mono=0.,clock_now=lambda:next(clock))
        self.assertEqual(result['reason'],'feedback_expired_during_gate');self.assertEqual(result['velocity'],[0.,0.])

    def test_association_lifetime_limits_authorization_and_expiry_stops(self):
        with patch('navigation.safety.shadow._association_remaining',return_value=.02):
            result=self.safety.tick(10.,mono=0.,clock_now=lambda:10.)
        self.assertEqual(result['state'],'allowed',result)
        self.assertAlmostEqual(result['remaining_association_validity_s'],.02)
        self.assertAlmostEqual(result['remaining_validity_s'],.02)
        with patch('navigation.safety.shadow._association_remaining',side_effect=ValueError('association_expired_during_gate')):
            result=self.safety.tick(10.,mono=.01,clock_now=lambda:10.)
        self.assertEqual(result['reason'],'association_expired_during_gate')
        self.assertEqual(result['velocity'],[0.,0.])

    def test_fixed_passage_keepout_limits_authorization_on_a_local_scene(self):
        mapped = asset()
        mapped.passage_keepout_segments = ([[2.5, 4.], [2.5, 5.]],)
        planning = dict(self.config, max_association_age_s=.12)
        safety = ShadowSafety(planning, self.motion, self.geometry, clock_domain='synthetic', asset=mapped)
        safety.command('goal', self.req)
        safety.push_grid(self.scene.geometry, mono=0.)
        safety.push_record(self.scene.record)
        for row in self.rows:
            safety.push_state(row)
        safety.push_packet(self.packet, mono=0.)
        result = safety.tick(10., mono=0., clock_now=lambda: 10.)
        self.assertEqual(result['state'], 'allowed', result)
        self.assertAlmostEqual(result['remaining_validity_s'], .02)
        clock = iter([10., 10.03])
        result = safety.tick(10., mono=.01, clock_now=lambda: next(clock))
        self.assertEqual(result['reason'], 'association_expired_during_gate', result)
        self.assertEqual(result['velocity'], [0., 0.])

    def test_scene_join_does_not_block_pose_callbacks_or_hide_new_observations(self):
        import threading
        from navigation.safety import shadow
        original=shadow.planning_scene;threads=[]
        def joining(*args,**kwargs):
            received=threading.Event()
            def receive():
                self.safety.push_state(dict(self.rows[-1],stamp_s=10.01))
                blocked=grid();blocked.metadata.update(snapshot_id='during_join',stamp_s=10.01)
                blocked.layers['occupancy'][20,22]=100
                self.safety.push_grid(blocked,mono=.01);received.set()
            if not threads:
                thread=threading.Thread(target=receive);threads.append(thread);thread.start()
                self.assertTrue(received.wait(1.),'Scene assembly held the pose/grid receive lock')
            return original(*args,**kwargs)
        try:
            with patch.object(shadow,'planning_scene',side_effect=joining):
                result=self.safety.tick(10.01,mono=.01)
            self.assertEqual(result['reason'],'motion_sweep_occupied')
            self.assertEqual(result['velocity'],[0.,0.]);self.assertEqual(result['revalidation_attempts'],2)
        finally:
            for thread in threads:thread.join(1.)

    def test_bound_source_verification_does_not_hold_pose_receive_lock(self):
        import threading
        from perception.environment.scene import SceneInputs
        original=SceneInputs.verify;received=threading.Event();threads=[]
        def verify(scene):
            if not threads:
                def receive():self.safety.push_state(dict(self.rows[-1],stamp_s=10.01));received.set()
                thread=threading.Thread(target=receive);threads.append(thread);thread.start()
                self.assertTrue(received.wait(1.),'Source verification held the pose receive lock')
            return original(scene)
        try:
            with patch.object(SceneInputs,'verify',verify):
                result=self.safety.tick(10.01,mono=.01)
            self.assertEqual(result['state'],'allowed',result)
        finally:
            for thread in threads:thread.join(1.)


if __name__=='__main__':unittest.main()
