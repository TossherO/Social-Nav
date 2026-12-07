"""Shared finite-horizon geometry settings; watchdogs are configured separately."""
import math
from pathlib import Path
import yaml


MAX_CHASSIS_AUTHORIZATION_S = .15


def load_safety_config(*, navigation_execution=False):
    settings = yaml.safe_load(Path(__file__).with_name('config.yaml').read_text())
    speed = settings['ramp_speed_mps']
    if type(speed) not in (float, int) or not math.isfinite(speed) or speed <= 0:
        raise ValueError('ramp_speed_mps must be finite and positive')
    execution_horizon = settings.pop('execution_prediction_s')
    if navigation_execution:
        settings['prediction_s'] = execution_horizon
    return settings
