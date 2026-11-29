"""Summarize synthetic commissioning logs without accessing robot hardware."""

import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from navigation.commissioning.control_test_metrics import _wire, archive_segment, segment_log_offsets, summarize_run


class ControlTestMetricsTests(unittest.TestCase):
    start = 100.
    wall = 1_700_000_000

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / 'chassis').mkdir()

    def write_rows(self, path, rows):
        (self.root / path).write_text(''.join(json.dumps(row) + '\n' for row in rows))

    def write_wire(self, target, *, end=4., drop=()):
        rows = []
        for sample in range(round(end * 20)):
            if sample in drop:
                continue
            t = sample / 20
            command = math.copysign(min(1., max(0., t - .05)), target)
            if t >= 1.05:
                command = target
            rows.append(dict(kind='wire_target', mono=self.start + t + .002,
                             write_started_mono=self.start + t + .001,
                             units=[0, round(command * 1000), 1]))
        self.write_rows('chassis/events.jsonl', rows)
        (self.root / 'chassis/telemetry_summary.json').write_text(json.dumps(dict(
            finalized=True, written=len(rows), seen={'wire_target': len(rows)}, dropped={})))

    def write_pose(self, velocity, *, begin=-.25, end=4., bad_sample=None, linear=False):
        rows = []
        x = yaw = 0.
        for sample in range(round(begin * 20), round(end * 20) + 1):
            t = sample / 20
            if rows:
                advance = velocity(t - .025) * .05
                if linear:
                    x += advance
                else:
                    yaw += advance
            stamp_ns = self.wall * 1_000_000_000 + sample * 50_000_000
            rows.append(dict(clock_domain='runtime_live', stamp_ns=stamp_ns, stamp_s=stamp_ns / 1e9,
                             source_mono=self.start + t + .012, source_clock_s=self.wall + t + .012,
                             producer_complete_mono=self.start + t + .025, health=0,
                             session_id='pose-session', generation=int(bad_sample is not None and sample >= bad_sample),
                             frame_id='odom', child_frame_id='rslidar', source='fast_lio', position=[x, 0., 0.],
                             quaternion_xyzw=[0., 0., math.sin(yaw / 2), math.cos(yaw / 2)]))
        self.write_rows('localization.jsonl', rows)

    def summarize(self, target, *, stop=4., wall_skew=0.):
        pulse = dict(start_mono=self.start, end_mono=self.start + stop, deadline_mono=self.start + 4.,
                     start_wall=self.wall, end_wall=self.wall + stop + wall_skew)
        return summarize_run(self.root, requested=dict(linear_mps=0., angular_rps=target, hold_s=4.,
                             target_hold_s=2.5, linear_accel_mps2=.3, angular_accel_rps2=1.),
                             pulse=pulse, base_from_lidar=np.eye(4))

    def test_signed_ramp_and_hold_compare_measured_speed_to_full_request(self):
        for target, actual in ((1., 1.), (-1., -.95), (-1., -1.)):
            with self.subTest(target=target, actual=actual):
                self.write_wire(target)
                self.write_pose(lambda t: actual * min(1., max(0., t - .30)))
                report = self.summarize(target)
                wire, pose = report['wire'], report['pose']
                self.assertAlmostEqual(wire['startup_delay_s'], .102)
                self.assertGreater(pose['startup_delay_s'], .20)
                self.assertLess(pose['startup_delay_s'], .35)
                self.assertGreater(report['target_hold_s'], 2.5)
                self.assertAlmostEqual(wire['angular_mean_1s_rps'], target)
                self.assertAlmostEqual(pose['angular_mean_1s_rps'], actual)
                for dataset, speed, reached in ((wire, target, True), (pose, actual, actual == target)):
                    response = dataset['angular_response']
                    self.assertAlmostEqual(response['plateau_speed'], speed)
                    self.assertAlmostEqual(response['hold_mean_1s'], speed)
                    self.assertAlmostEqual(response['hold_error'], speed - target)
                    self.assertIs(response['hold_reached'], reached)
                    self.assertAlmostEqual(response['rise_10_90_s'], .8, places=4)
                    self.assertAlmostEqual(response['mean_acceleration'], speed, places=4)
                self.assertIsNone(pose['linear_response']['rise_10_90_s'])

    def test_pose_startup_requires_rest_and_comparable_source_time(self):
        self.write_wire(1.)
        for begin, background, skew in ((-.25, .4, 0.), (.2, 0., 0.), (-.25, 0., .1)):
            with self.subTest(begin=begin, background=background, wall_skew=skew):
                self.write_pose(lambda t: background if t < .3 else 1., begin=begin)
                report = self.summarize(1., wall_skew=skew)
                self.assertIsNotNone(report['wire']['startup_delay_s'])
                self.assertIsNone(report['pose']['startup_delay_s'])
                self.assertIsNotNone(report['pose']['startup_delay_reason'])
                self.assertIsNone(report['pose']['angular_response']['rise_10_90_s'])
                if skew:
                    self.assertIsNone(report['pose']['angular_response']['hold_reached'])

    def test_wire_target_uses_exact_serial_value_when_held_for_one_second(self):
        for target in (.4, -.4):
            with self.subTest(target=target):
                self.write_wire(target)
                exact = self.summarize(target)['wire']['angular_response']
                self.assertIs(exact['hold_reached'], True)
                self.assertEqual(exact['hold_mean_1s'], target)
                self.assertEqual(exact['hold_error'], 0.)
                unrepresentable = self.summarize(target * 1.001)['wire']['angular_response']
                self.assertIs(unrepresentable['hold_reached'], False)
                self.assertEqual(unrepresentable['hold_mean_1s'], target)

    def test_no_pulse_retains_startup_and_hold_fields_as_unavailable(self):
        report = summarize_run(self.root, requested=dict(linear_mps=0., angular_rps=1.),
                               pulse=None, base_from_lidar=np.eye(4))
        self.assertIsNone(report['target_hold_s'])
        for source in ('wire', 'pose'):
            record = report[source]
            self.assertIsNone(record['startup_delay_s'])
            self.assertIsNone(record['angular_response']['hold_reached'])

    def test_half_second_segments_and_reverse_samples_do_not_pass_angular_hold(self):
        self.write_wire(-1., end=1.9)
        self.write_pose(lambda t: 0. if t < .30 else -1.4)
        short = self.summarize(-1., stop=1.9)
        self.assertIsNone(short['wire']['angular_response']['hold_reached'])
        self.assertIsNone(short['pose']['angular_response']['hold_reached'])

        self.write_wire(-1.)
        self.write_pose(lambda t: 0. if t < .30 else -3. if t % 1. < .61 else .3)
        reversed_motion = self.summarize(-1.)['pose']['angular_response']
        self.assertLess(reversed_motion['hold_mean_1s'], -1.)
        self.assertIs(reversed_motion['hold_reached'], False)
        self.assertIsNone(reversed_motion['rise_10_90_s'])

    def test_missing_wire_logs_and_discontinuous_rise_remain_unavailable(self):
        self.write_pose(lambda t: min(1., max(0., t - .30)), bad_sample=14)
        no_wire = self.summarize(1.)
        self.assertIsNone(no_wire['target_hold_s'])
        self.assertIsNone(no_wire['pose']['angular_response']['hold_mean_1s'])
        self.write_wire(1., drop=range(8, 13))
        discontinuous = self.summarize(1.)
        for source in ('wire', 'pose'):
            response = discontinuous[source]['angular_response']
            self.assertIs(response['hold_reached'], True)
            self.assertIsNone(response['rise_10_90_s'])

    def braking_run(self, *, linear, velocity, bad_sample=None, wrong_token=False, clock_skew=0.,
                    missing_write=False, combined=False):
        token = 'a' * 32
        rows = []
        for i, sample in enumerate(range(-1, 80), start=1):
            if missing_write and sample == 33:
                continue
            t = sample / 20
            command = -800 if .3 <= t < 1.5 else 0
            units = [command, 0, 1] if linear else [0, command, 1]
            rows.append(dict(kind='wire_target', mono=self.start + t, write_started_mono=self.start + t - .001,
                units=units, wire_sequence=i, commissioning_token='b'*32 if wrong_token and sample == 31 else token))
        self.write_rows('chassis/events.jsonl', rows)
        self.write_pose(velocity, bad_sample=bad_sample, linear=linear)
        (self.root/'segment_window.json').write_text(json.dumps(dict(
            start_mono=self.start - .1, start_wall=self.wall - .1,
            end_mono=self.start + 4., end_wall=self.wall + 4. + clock_skew)))
        pulse = dict(token=token, start_mono=self.start, start_wall=self.wall, end_mono=self.start + 1.6,
                     end_wall=self.wall + 1.6, deadline_mono=self.start + 1.7)
        requested = dict(linear_mps=-.8 if linear or combined else 0., angular_rps=0. if linear else -.8)
        return summarize_run(self.root, requested=requested, pulse=pulse, base_from_lidar=np.eye(4))['braking']

    @staticmethod
    def braking_velocity(t):
        if t < .4:
            return 0.
        return -.8 if t < 1.6 else -max(0., .8 - 2. * (t - 1.6))

    def test_postroll_measures_signed_baseline_and_deceleration_magnitude(self):
        for linear in (True, False):
            with self.subTest(linear=linear):
                report = self.braking_run(linear=linear, velocity=self.braking_velocity)
                axis, idle = ('linear', 'angular') if linear else ('angular', 'linear')
                brake = report[axis]
                self.assertIsNone(brake['reason'], brake)
                self.assertIsNotNone(report[idle]['reason'])
                self.assertEqual(brake['deceleration_unit'], 'm/s²' if linear else 'rad/s²')
                self.assertAlmostEqual(brake['zero_write_after_pulse_s'], 1.5)
                self.assertAlmostEqual(brake['baseline_speed'], -.8)
                self.assertAlmostEqual(brake['fall_90_10_s'], .32)
                self.assertAlmostEqual(brake['mean_deceleration'], 2.)
                self.assertGreater(brake['speed_10_after_pulse_s'], 1.6)
                self.assertGreaterEqual(brake['stationary_intervals'], 3)

    def test_braking_requires_same_segment_clocks_stable_baseline_and_confirmed_rest(self):
        for changes in (dict(wrong_token=True), dict(clock_skew=.1), dict(bad_sample=34),
                        dict(missing_write=True), dict(combined=True),
                        dict(velocity=lambda t: -.4 if t < 1.45 else self.braking_velocity(t)),
                        dict(velocity=lambda t: self.braking_velocity(t) if t < 2.1 else -.15),
                        dict(velocity=lambda t: self.braking_velocity(t + .45))):
            with self.subTest(changes=changes):
                report = self.braking_run(**dict(dict(linear=False, velocity=self.braking_velocity), **changes))
                brake = report['angular']
                self.assertIsNone(brake['mean_deceleration'], brake)
                self.assertIsNotNone(brake['reason'])

    def test_two_segments_export_independent_logs_while_writer_is_open(self):
        log = self.root / 'chassis/events.jsonl'
        seq = 0
        with log.open('wb') as stream:
            for index, token in enumerate(('a' * 32, 'b' * 32)):
                start = self.start + 10 * index
                offsets = segment_log_offsets(self.root)
                for tick in range(-3, 28):
                    mono = start + tick * .05
                    seq += 1
                    row = dict(kind='wire_target', mono=mono, write_started_mono=mono - .001,
                               units=[100, 0, 1], wire_sequence=seq, commissioning_token=token)
                    stream.write((json.dumps(row) + '\n').encode())
                stream.flush()
                with (self.root / 'control.jsonl').open('a') as f:
                    for tick in (-10, 0, 10):
                        f.write(json.dumps({'stamp_s': self.wall + index * 10 + tick}) + '\n')
                segment = self.root / str(index)
                archive_segment(self.root, segment, offsets=offsets,
                                start_mono=start - .10, end_mono=start + 1.2,
                                start_wall=self.wall + index * 10 - .10, end_wall=self.wall + index * 10 + 1.2)
                self.assertEqual(len((segment/'control.jsonl').read_text().splitlines()), 1)
                recorded = [json.loads(line) for line in (segment/'chassis/events.jsonl').read_text().splitlines()]
                self.assertTrue(recorded)
                self.assertTrue(all(r['commissioning_token'] == token and start - .10 <= r['mono'] <= start + 1.2
                                    for r in recorded))
                self.assertTrue(_wire(segment, (start, start + 1), token)[0])
                self.assertFalse(_wire(segment, (start, start + 1), 'c' * 32)[0])
                del recorded[len(recorded) // 2]
                (segment/'chassis/events.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in recorded))
                self.assertFalse(_wire(segment, (start, start + 1), token)[0])

    def test_archive_ignores_unfinished_lines_at_both_boundaries(self):
        source = self.root / 'localization.jsonl'
        source.write_text('{"source_mono":1')
        offsets = segment_log_offsets(self.root)
        with source.open('a') as stream:
            stream.write('}\n{"source_mono":2}\n{"source_mono":3')
        archive_segment(self.root, self.root/'take', offsets=offsets, start_mono=1, end_mono=3,
                        start_wall=10, end_wall=12)
        self.assertEqual((self.root/'take/localization.jsonl').read_text(), '{"source_mono":2}\n')


if __name__ == '__main__':
    unittest.main()
