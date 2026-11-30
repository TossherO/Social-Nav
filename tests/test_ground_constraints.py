"""Test relative offline floor corrections with measured local geometry."""
from types import SimpleNamespace
import unittest

import numpy as np

from perception.mapping_localization import ground_constraints as constraints


class GroundConstraintsTests(unittest.TestCase):
    @staticmethod
    def floor(gradient=0., step=0.):
        x = (np.arange(80)+.5)*.05
        z = np.broadcast_to(gradient*x+step*(x >= .5), (80, len(x)))
        return SimpleNamespace(layers=dict(ground_z=z, ground_support=np.ones_like(z, dtype=bool)),
                               metadata=dict(origin_xy=[0., 0.], resolution=.05))

    @staticmethod
    def view(index, x, y, z):
        return (*np.floor(np.array([x, y])/constraints.CELL_M), index, x, y, z)

    def test_gentle_grade_is_preserved_across_offset_observations(self):
        poses = np.array([[0., .5, .5, 1.], [90., .5, .5, 1.08]])
        gradient = .14
        views = []
        for x in [.32, .92, 1.52, 2.12]:
            views.append(self.view(0, x, .5, gradient*x))
            views.append(self.view(1, x+.08, .5, gradient*(x+.08)+.08))
        pairs = constraints.match_views(np.asarray(views), poses[:, 0], self.floor(gradient=gradient))
        np.testing.assert_allclose(pairs[:, 4], .08, atol=1e-12)
        revisits = constraints.revisit_pairs(poses)
        correction, reliable = constraints.solve_offsets(poses, pairs, revisits)
        self.assertEqual(reliable, 1)
        self.assertEqual(correction[0], 0.)
        self.assertAlmostEqual(correction[1], -.04, places=5)
        # The frame translation leaves the same-view grade unchanged.
        last_view = np.asarray(views)[1::2]
        corrected_z = last_view[:, 5]+correction[1]
        self.assertAlmostEqual(np.polyfit(last_view[:, 3], corrected_z, 1)[0], gradient)

    def test_different_sides_of_step_are_excluded_from_same_cell(self):
        floor = self.floor(step=.18)
        views = [self.view(0, .47, .5, 0.), self.view(1, .53, .5, .18),
                 self.view(0, .70, .5, .18), self.view(1, .75, .5, .20)]
        pairs = constraints.match_views(np.asarray(views), np.array([0., 90.]), floor)
        self.assertEqual(len(pairs), 1)
        self.assertAlmostEqual(pairs[0, 4], .02)

    def test_reversed_ramp_traversal_corrects_drift_and_retains_grade(self):
        ramp_x = np.linspace(.36, 3.36, 11)
        trajectory_x = np.r_[ramp_x, ramp_x[::-1]]
        times = np.arange(len(trajectory_x))*8.
        gradient = .14
        drift = .065*np.sin(times/39.)
        poses = np.column_stack((times, trajectory_x, np.full_like(times, .75),
                                 1+gradient*trajectory_x+drift))
        views = []
        for index, error in enumerate(drift):
            for x in ramp_x+(.015 if index % 2 == 0 else -.015):
                for y in [.55, 1.15, 1.75]:
                    views.append(self.view(index, x, y, gradient*x+error))
        pairs = constraints.match_views(np.asarray(views), times, self.floor(gradient=gradient))
        revisits = constraints.revisit_pairs(poses)
        for options, max_drift, max_grade_error in (({}, .002, .002),
                                                    ({'increment_prior_sigma_m': .07}, .004, .004)):
            with self.subTest(prior=options):
                correction, _ = constraints.solve_offsets(poses, pairs, revisits, **options)
                self.assertLess(np.std(drift+correction), max_drift)
                corrected_z = poses[:, 3]+correction
                for x, z in ((ramp_x, corrected_z[:11]), (ramp_x[::-1], corrected_z[11:])):
                    self.assertAlmostEqual(np.polyfit(x, z, 1)[0], gradient, delta=max_grade_error)

    def test_rejects_distinct_views_near_steep_or_unsupported_cells(self):
        steep = self.floor(gradient=.4)
        views = np.array([self.view(0, .41, .5, .164), self.view(1, .45, .5, .180)])
        times = np.array([0., 90.])
        self.assertFalse(len(constraints.match_views(views, times, steep)))
        unknown = self.floor()
        unknown.layers['ground_support'][10, 9] = False
        self.assertFalse(len(constraints.match_views(views, times, unknown)))

    def test_close_revisit_bound_retains_existing_height_difference(self):
        poses = np.array([[0., 0., 0., 1.], [32., 1., 0., 1.], [65., .2, 0., 1.02]])
        revisits = constraints.revisit_pairs(poses)
        pairs = np.array([[0, 2, 0., 0., -.12, 0, 0, 1.]])
        correction, reliable = constraints.solve_offsets(poses, pairs, revisits)
        self.assertEqual(reliable, 0)
        self.assertLess(abs(correction[2]), 1e-6)
        self.assertEqual(revisits.tolist(), [[0, 2]])

    def test_fixed_keyframes_and_acquisition_break_do_not_share_smoothness(self):
        poses = np.array([[0., 0., 0., 1.], [4., 1., 0., 1.], [90., 3., 0., 1.1],
                          [94., 4., 0., 1.1], [120., 5., 0., 1.1]])
        matches = np.array([[1, key, patch, 0., .1, patch, 0., 1.]
                            for key in (2, 3, 4) for patch in range(12)])
        options = dict(fixed_keyframes=[True, True, False, False, True],
                       increment_prior_sigma_m=.07)
        joined, _ = constraints.solve_offsets(poses, matches, np.empty((0, 2), int), **options)
        separated, _ = constraints.solve_offsets(poses, matches, np.empty((0, 2), int),
                                                   session_ids=[0, 0, 1, 1, 1], **options)
        np.testing.assert_array_equal(separated[[0, 1, 4]], 0.)
        self.assertAlmostEqual(joined[2], -.04, places=5)
        self.assertLess(separated[2], -.06)
        self.assertLessEqual(abs(separated[3]-separated[4]), .040001)


if __name__ == '__main__':
    unittest.main()
