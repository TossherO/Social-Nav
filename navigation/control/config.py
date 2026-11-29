"""Read a control section or an explicitly supplied flat profile."""
from pathlib import Path

import yaml

DEFAULT_CONTROL_CONFIG = Path(__file__).with_name('control.yaml')


def load_control_section(section, path=None):
    source = Path(path or DEFAULT_CONTROL_CONFIG)
    settings = yaml.safe_load(source.read_text())
    if not isinstance(settings, dict):
        raise ValueError('Control configuration must be a mapping: ' + str(source))
    if path and section not in settings:
        return settings
    section_settings = settings.get(section)
    if not isinstance(section_settings, dict):
        raise ValueError('Control section must be a mapping: ' + section)
    return section_settings


def load_motion_estimation_config():
    return load_control_section('motion_estimation')
