"""Shared finite-horizon geometry settings; watchdogs are configured separately."""
from pathlib import Path
import yaml


def load_safety_config(*, navigation_execution=False):
    settings = yaml.safe_load(Path(__file__).with_name('config.yaml').read_text())
    execution_horizon = settings.pop('execution_prediction_s')
    if navigation_execution:
        settings['prediction_s'] = execution_horizon
    return settings
