"""Check the fixed diagnostic presets without accessing devices or ROS."""
import contextlib
import hashlib
import io
import unittest
from unittest.mock import patch

from navigation.commissioning.diagnostics import measure


class MeasurementPresetTests(unittest.TestCase):
    def test_remaining_keeps_fixed_stage_order_and_limits(self):
        plan = measure.plan('remaining', ['forward_silence', 'right_braking'])
        right, forward = plan['profiles']
        self.assertEqual(right['name'], 'right_braking')
        self.assertEqual(right['profile']['maneuver'], 'spin_right')
        self.assertEqual(right['profile']['angular_rps'], .2)
        self.assertEqual(right['profile']['pulse_s'], 2.)
        self.assertIsNone(right['silence_s'])
        self.assertEqual(forward['name'], 'forward_silence')
        self.assertEqual(forward['profile']['linear_mps'], .10)
        self.assertEqual(forward['profile']['pulse_s'], 1.5)
        self.assertEqual(forward['silence_s'], 1.5)
        self.assertIsNone(plan['expected_elapsed_s'])
        self.assertFalse(plan['calibration_acceptance'])
        self.assertEqual(measure.plan('remaining')['expected_elapsed_s'], [30, 45])

    def test_profile_gaps_keeps_active_zero_stages_and_source_hashes(self):
        plan = measure.plan('profile-gaps')
        forward, reverse = plan['profiles']
        self.assertEqual(forward['name'], 'forward_active_zero')
        self.assertEqual(forward['profile']['linear_mps'], .10)
        self.assertEqual(reverse['name'], 'reverse_active_zero')
        self.assertEqual(reverse['profile']['maneuver'], 'reverse')
        self.assertEqual(reverse['profile']['linear_mps'], .05)
        self.assertEqual(reverse['profile']['linear_direction'], -1)
        for stage in (forward, reverse):
            self.assertEqual(stage['profile']['pulse_s'], 2.)
            self.assertIsNone(stage['silence_s'])
        self.assertEqual(plan['expected_elapsed_s'], [30, 60])
        self.assertFalse(plan['calibration_acceptance'])
        paths = (
            'navigation/commissioning/diagnostics/measure.py',
            'navigation/commissioning/diagnostics/measure_observer.py',
            'navigation/control/ground_probe.py',
        )
        self.assertEqual(plan['source_sha256'], {
            path: hashlib.sha256((measure.ROOT / path).read_bytes()).hexdigest()
            for path in paths
        })

    def test_rejects_invalid_arguments_before_execution(self):
        cases = (
            ['remaining', '--execute', '--dry-run'],
            ['remaining', '--exec'],
            ['remaining', '--execute', '--steps', 'reverse_active_zero'],
            ['profile-gaps', '--execute', '--steps', 'reverse_active_zero', 'reverse_active_zero'],
        )
        with patch.object(measure, 'execute') as execute, contextlib.redirect_stderr(io.StringIO()):
            for args in cases:
                with self.subTest(args=args), self.assertRaises(SystemExit) as error:
                    measure.main(args)
                self.assertEqual(error.exception.code, 2)
        execute.assert_not_called()


if __name__ == '__main__':
    unittest.main()
