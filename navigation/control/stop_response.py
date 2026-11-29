"""Nominal single-axis coast-down after braking begins, fitted to joystick releases."""
import math

import numpy as np


def validate_stop_response(model):
    if not isinstance(model, dict) or set(model) != {'forward', 'reverse', 'spin'}:
        raise ValueError('停车响应模型需要前进、倒车和转向三组样本')
    for action, points in model.items():
        if not isinstance(points, list) or not points:
            raise ValueError('停车响应样本缺失：' + action)
        previous = 0.
        for sample in points:
            if (not isinstance(sample, list) or len(sample) != 2 or
                    not all(type(x) in (int, float) and math.isfinite(x) and x > 0 for x in sample)
                    or sample[0] <= previous):
                raise ValueError('停车响应样本须按正速率递增排列，并填写正减速度：' + action)
            previous = sample[0]


def estimate_stop(model, linear, angular):
    """Hold the interpolated rate for this stop; the signed integral is travel or yaw."""
    if model is None or (linear and angular):
        return None
    linear, angular = float(linear), float(angular)
    action = 'spin' if angular else 'reverse' if linear < 0 else 'forward'
    velocity = angular if angular else linear
    speed = abs(velocity)
    samples = model[action]
    rate = float(np.interp(speed, [p[0] for p in samples], [p[1] for p in samples]))
    duration = speed / rate
    return dict(source='manual_joystick_release', axis=action, duration_s=duration,
                linear_deceleration_mps2=None if angular else rate,
                angular_deceleration_rps2=rate if angular else None,
                travel_m=linear * duration / 2, yaw_rad=angular * duration / 2,
                outside_sampled_speeds=speed < samples[0][0] or speed > samples[-1][0])
