"""Shared obstacle timing defaults and archived grid field name."""

EXPIRY_LAYER = 'obstacle_expiry_unknown'
HIT_TIME_TOLERANCE_S = 1e-6
OBSTACLE_TIMING_DEFAULTS = dict(obstacle_confirmation_window_s=.5,
    long_obstacle_max_gap_s=.35, long_obstacle_min_span_s=2., long_obstacle_hold_s=2.)
