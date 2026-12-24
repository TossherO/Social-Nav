"""Shadow transport, independent observations and wall-clock stop semantics."""

import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from navigation.control.config import DEFAULT_CONTROL_CONFIG
from navigation.control.shadow import DwaShadowController, load_config as shadow_config, observed_feedback
from navigation.planning.continuity import reference_envelope
from navigation.planning.planner import Planner
from navigation.safety.shadow import ShadowSafety
from perception.environment.context import fingerprint

from tests.fixtures.navigation import asset, grid, request, shadow_inputs, shadow_packet_fixture


class ControlConfigTests(unittest.TestCase):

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

    def test_forward_motion_requires_continuous_progress_beyond_position_noise(self):
        for offsets, sustained in [([0., 0., 0., 0.], False),
                                   ([0., .001, .002, .003], False),
                                   ([0., .006, .012, .018], True)]:
            with self.subTest(offsets=offsets):
                feedback = self.observe(self.rows(offsets))
                self.assertIs(feedback['forward_start_evidence'], True)
                self.assertEqual(feedback.get('forward_motion_evidence', False), sustained)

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

    def test_policy_switch_invalidates_inflight_command_without_cancelling_goal(self):
        engine=self.safety
        self.assertEqual(engine.tick(10.,mono=0.)['state'],'allowed')
        engine.command('pedestrian_policy',1)
        self.assertIsNone(engine.packet)
        self.assertEqual(engine.active_goal,self.req)
        with self.assertRaisesRegex(ValueError,'superseded_pedestrian_policy'):
            engine.push_packet(self.packet,mono=.01)
        self.assertEqual(engine.tick(10.,mono=.01)['velocity'],[0.,0.])
        with self.assertRaisesRegex(ValueError,'invalid_pedestrian_policy_epoch'):
            engine.command('pedestrian_policy',0)
        self.controller.controller.set_pedestrian_policy('interaction')
        packet=self.controller.step(self.req,self.scene,self.rows,self.reference,
                                    now=10.,clock_domain='synthetic',mono=.02)
        self.assertEqual(packet['policy_epoch'],1)
        self.assertEqual(packet['pedestrian_policy'],'interaction')
        engine.push_packet(packet,mono=.02)
        self.assertEqual(engine.tick(10.,mono=.02)['state'],'allowed')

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

    def test_follow_update_during_gate_uses_fresh_pair_or_stops(self):
        def issue(revision, expiry):
            req=dict(self.req,task_id='follow:sample',request_id='sample',
                     completion_policy='continuous',goal_revision=revision,valid_until_s=expiry,
                     decision_source=fingerprint(dict(observation=revision)))
            req['goal']=list(req['goal'])
            req['goal'][0]+=.1*(revision-1)
            packet=copy.deepcopy(self.packet)
            packet.update(sequence_id=packet['sequence_id']+revision,request=req)
            packet['proposal']['request_binding']=fingerprint(req)
            packet['packet_binding']=fingerprint({k:v for k,v in packet.items() if k!='packet_binding'})
            self.safety.push_packet(packet,goal=req,mono=0.)
            return req

        first=issue(1,10.08)
        renewed=dict(first,valid_until_s=10.3)
        gate=self.safety.guard.gate
        def refresh(*args,**kwargs):
            result=gate(*args,**kwargs)
            self.safety.command('goal',renewed,now=10.)
            return result
        with patch.object(self.safety.guard,'gate',side_effect=refresh) as calls:
            result=self.safety.tick(10.,mono=0.,clock_now=lambda:10.)
        self.assertEqual(result['state'],'allowed',result)
        self.assertEqual(calls.call_count,1)
        self.assertEqual(result['request'],renewed)
        self.assertEqual(self.safety.packet['request'],first)
        self.assertAlmostEqual(result['remaining_request_validity_s'],.3)
        self.assertEqual(result['source_request_binding'],fingerprint(first))
        self.assertEqual(result['request_binding'],fingerprint(renewed))
        self.assertEqual(self.safety.packet_received,0.)
        def replace(*args,**kwargs):
            result=gate(*args,**kwargs)
            if args[1]['goal_revision']==1:
                fresh=issue(2,10.4)
                self.safety.command('goal',dict(fresh,valid_until_s=10.5),now=10.)
            return result
        with patch.object(self.safety.guard,'gate',side_effect=replace) as calls:
            result=self.safety.tick(10.,mono=0.,clock_now=lambda:10.)
        self.assertEqual(calls.call_count,2)
        self.assertEqual(result['state'],'allowed',result)
        self.assertEqual(result['request']['goal_revision'],2)
        self.assertEqual(result['request']['valid_until_s'],10.5)
        self.assertEqual(result['source_request_binding'],fingerprint(self.safety.packet['request']))
        self.safety.command('goal',dict(result['request'],valid_until_s=10.6),now=10.)
        def cancel(*args,**kwargs):
            result=gate(*args,**kwargs)
            self.safety.command('cancel',dict(task_id=first['task_id'],goal_revision=2))
            return result
        with patch.object(self.safety.guard,'gate',side_effect=cancel):
            result=self.safety.tick(10.,mono=0.)
        self.assertEqual(result['reason'],'goal_changed_during_gate')
        self.assertEqual(result['velocity'],[0.,0.])

    def _follow_packet(self,*,wrong_binding=False):
        req=dict(self.req,task_id='follow:sample',request_id='sample',
                 completion_policy='continuous',valid_until_s=10.05)
        packet=copy.deepcopy(self.packet)
        packet.update(sequence_id=packet['sequence_id']+1,request=req)
        packet['proposal']['request_binding']=fingerprint(self.req if wrong_binding else req)
        packet['packet_binding']=fingerprint({k:v for k,v in packet.items() if k!='packet_binding'})
        self.safety.push_packet(packet,goal=req,mono=0.)
        return req

    def test_timely_follow_renewal_survives_original_deadline(self):
        req=self._follow_packet()
        renewed=dict(req,valid_until_s=10.3)
        self.safety.command('goal',renewed,now=10.02)
        first=self.safety.tick(10.03,mono=.03,clock_now=lambda:10.03)
        self.assertEqual(first['state'],'allowed',first['reason'])
        result=self.safety.tick(10.09,mono=.09,clock_now=lambda:10.09)
        self.assertEqual(result['state'],'allowed',result['reason'])
        self.assertEqual(result['request'],renewed)
        self.assertEqual(result['source_request_binding'],fingerprint(req))
        self.assertEqual(self.safety.packet['request'],req)
        self.assertEqual(self.safety.packet_received,0.)

    def test_follow_renewal_checks_original_proposal_binding(self):
        req=self._follow_packet(wrong_binding=True)
        self.safety.command('goal',dict(req,valid_until_s=10.3),now=10.02)
        result=self.safety.tick(10.09,mono=.09,clock_now=lambda:10.09)
        self.assertEqual(result['reason'],'proposal_binding_or_age_invalid')
        self.assertEqual(result['velocity'],[0.,0.])

    def test_follow_renewal_does_not_revive_expired_proposal(self):
        req=self._follow_packet()
        self.safety.command('goal',dict(req,valid_until_s=10.3),now=10.06)
        expired=self.safety.tick(10.09,mono=.09,clock_now=lambda:10.09)
        self.assertEqual(expired['reason'],'request_expired')
        self.assertEqual(expired['velocity'],[0.,0.])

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

    def test_map_reassociation_invalidates_a_proposal_even_with_fresh_local_geometry(self):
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
