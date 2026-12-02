"""Immutable motion target and one-shot monotonic operator lease for live tests."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from sys import float_info
import time
from typing import Optional

from navigation.kinematics import turning_residual
from .chassis_protocol import encode_command
from .vehicle import controller_settings


CONTROL_MODE = 'commissioning_velocity'
MAX_HOLD_S = 30.0
LEASE_TIMEOUT_S = 0.35
# A bounded allowance for discrete safety decisions and serial writes to reach
# the target. The serial owner ends the hold from its first on-target write.
MAX_RAMP_DELAY_S = 0.5
MAP_SOURCE = 'roll_fast_lio'


def _finite(value):
    return type(value) in (int, float) and -float_info.max <= value <= float_info.max


def check_map_asset(directory, asset, coverage):
    from perception.mapping_localization.results import map_fingerprint

    metadata = asset.snapshot.metadata
    if (asset.manifest['source'].get('map_fingerprint') != map_fingerprint(directory) or
            metadata.get('map_id') != 'roll:' + coverage['map_asset_fingerprint'] or
            metadata.get('frame_id') != coverage['frame_id']):
        raise ValueError('Commissioning static map and localization map do not match')


def mapped_state(row):
    return (row is not None and row.get('source') == MAP_SOURCE and row.get('health') == 0 and
            row.get('status') == 'PRIOR_ASSOCIATED' and row.get('has_map_pose') is True)


def association_identity(prior):
    return tuple(prior.get(key) for key in ('map_id', 'map_frame', 'association_session',
                                          'association_generation', 'map_revision'))


def state_matches_scene(row, scene, now, max_age_s):
    prior = scene.record['prior']
    measured = prior.get('measurement_stamp_s')
    return (mapped_state(row) and _finite(row.get('stamp_s')) and 0 <= now - row['stamp_s'] <= max_age_s and
            _finite(measured) and measured <= row['stamp_s'] and
            all(row.get(key) == scene.record[key] for key in ('session_id', 'generation', 'frame_id')) and
            all(row.get(key) == prior.get(key) for key in ('map_frame', 'map_revision')))


def map_status(scene, asset, now):
    """Require a sealed navigation grid derived with the selected static map."""
    record, metadata = scene.record, scene.geometry.metadata
    prior, localization = record['prior'], record['localization']
    if (record.get('clock_domain') != 'runtime_live' or localization.get('source') != MAP_SOURCE or
            localization.get('world_from_lidar') != metadata.get('world_from_lidar') or
            not prior.get('valid') or prior != metadata.get('association') or
            record.get('as_of') != metadata.get('stamp_s')):
        return 'commissioning_map_association_unavailable'
    return _map_status(scene.geometry, asset, now, scene=scene)


def grid_map_status(grid, asset, now):
    return _map_status(grid, asset, now)


def _map_status(grid, asset, now, *, scene=None):
    from perception.environment.flat_map import (
        MAX_ASSOCIATION_AGE_S, METHOD, has_measured_floor_reference, verify_mapped_grid,
    )
    from perception.environment.navigation import association_reason

    metadata = grid.metadata
    association = metadata.get('association') or {}
    proof = metadata.get('navigation_fusion') or {}
    stamp = metadata.get('stamp_s')
    if (not isinstance(association, dict) or not association.get('valid') or
            metadata.get('localization_source') != MAP_SOURCE or not _finite(stamp) or
            not _finite(now) or stamp > now or not _finite(association.get('measurement_stamp_s'))):
        return 'commissioning_map_association_unavailable'
    if not isinstance(proof, dict):
        return 'commissioning_fusion_unavailable'
    max_age = proof.get('max_association_age_s')
    if (proof.get('method') != METHOD or proof.get('replay_fixed_map') is not False or
            metadata.get('geometry_status') != 'OBSERVED' or metadata.get('compute_backend') != 'cpu_flat' or
            not _finite(max_age) or not 0 < max_age <= MAX_ASSOCIATION_AGE_S or
            not _finite(proof.get('projected_floor_z'))):
        return 'commissioning_fusion_unavailable'
    try:
        if association_reason(grid, asset, max_age, now=now):
            return 'commissioning_map_association_unavailable'
        if not has_measured_floor_reference(metadata, asset):
            return 'commissioning_fusion_unavailable'
        if scene is None:
            verify_mapped_grid(grid, stamp=stamp, association=association, clock_domain='runtime_live',
                               now=now, asset=asset, check_asset=True)
        else:
            scene.verify_navigation(now=now, asset=asset, check_asset=True)
    except (ValueError, KeyError, TypeError, IndexError):
        return 'commissioning_fusion_unavailable'
    return None


def starting_linear_acceleration(motion, target_linear):
    if target_linear < 0:
        return motion.get('max_reverse_acceleration_mps2', motion['max_acceleration_mps2'])
    return motion['max_acceleration_mps2']


def ramp_duration(linear, angular, linear_accel, angular_accel):
    return max(abs(linear) / linear_accel, abs(angular) / angular_accel)


def max_window(total_s):
    return min(MAX_HOLD_S, total_s + MAX_RAMP_DELAY_S)


def expanded_commissioning_axes(motion, target, *, vehicle_limits=None):
    """Identify which command limits this segment extends beyond the baseline."""
    baseline = motion.get('commissioning_baseline', vehicle_limits)
    if baseline is None or target is None:
        return False, False
    linear, angular = target
    return (not -baseline['max_reverse_mps'] <= linear <= baseline['max_forward_mps'],
            abs(angular) > baseline['max_angular_rps'])


def validate_commissioning_target(linear, angular, motion, *, vehicle_limits=None):
    if not _finite(linear) or not _finite(angular):
        raise ValueError('Commissioning target values must be finite')
    reverse = motion['max_reverse_mps'] if motion['allow_reverse'] else 0.
    if not -reverse <= linear <= motion['max_forward_mps'] or abs(angular) > motion['max_angular_rps']:
        raise ValueError('Commissioning target exceeds selected vehicle motion profile')
    if linear and angular and any(expanded_commissioning_axes(motion, (linear, angular), vehicle_limits=vehicle_limits)):
        raise ValueError('Combined commissioning target exceeds the measured motion limits')
    if turning_residual((linear, angular), motion) < -1e-7:
        raise ValueError('Commissioning target violates turning radius')
    wire_limit = controller_settings(motion)['velocity_limit_field']
    if abs(linear) > wire_limit / 1000.:
        raise ValueError('Commissioning target exceeds the controller velocity limit field')
    encode_command(linear, angular, mode=1, velocity_limit_mm_s=wire_limit)
    if not any(int(speed * 1000.) for speed in (linear, angular)):
        raise ValueError('Commissioning target is zero at chassis wire resolution')


@dataclass(frozen=True)
class CommissioningPlan:
    path: Path
    token: str
    linear_mps: float
    angular_rps: float
    hold_s: float
    linear_accel_mps2: float
    angular_accel_rps2: float
    target_hold_s: Optional[float]

    @classmethod
    def load(cls, path, motion, *, vehicle_limits=None):
        path = Path(path).resolve()
        value = json.loads(path.read_text())
        original = {'token', 'linear_mps', 'angular_rps', 'hold_s'}
        ramp_fields = {'linear_accel_mps2', 'angular_accel_rps2', 'target_hold_s'}
        if not isinstance(value, dict) or set(value) not in (original, original | ramp_fields):
            raise ValueError('Incomplete or unknown commissioning request fields')
        token = value['token']
        if not isinstance(token, str) or re.fullmatch('[0-9a-f]{32}', token) is None:
            raise ValueError('Commissioning token must be a lowercase UUID hex string')
        if path.parent.parent.name == 'plans' and (path.parent.name != token or
                path.name != 'request.json' or not ramp_fields.issubset(value)):
            raise ValueError('Reusable commissioning requires a complete request in its own token directory')
        if any(not _finite(value[key]) for key in value.keys() - {'token'}):
            raise ValueError('Commissioning request values must be finite')
        linear_rate = value.get('linear_accel_mps2', starting_linear_acceleration(motion, value['linear_mps']))
        angular_rate = value.get('angular_accel_rps2', motion['max_angular_acceleration_rps2'])
        limit = motion if vehicle_limits is None else vehicle_limits
        if not (0 < linear_rate <= limit['max_acceleration_mps2'] and
                0 < angular_rate <= limit['max_angular_acceleration_rps2']):
            raise ValueError('Commissioning acceleration exceeds the selected vehicle profile or is not positive')
        target_hold = value.get('target_hold_s')
        plan = cls(path, token, value['linear_mps'], value['angular_rps'], value['hold_s'],
                   linear_rate, angular_rate, target_hold)
        if target_hold is not None and (target_hold <= 0 or
                plan.hold_s != ramp_duration(*plan.target, *plan.rates) + target_hold):
            raise ValueError('Commissioning total must equal ramp duration plus the positive target hold')
        if not 0 < plan.hold_s <= MAX_HOLD_S:
            raise ValueError(f'Commissioning hold_s must be in (0, {MAX_HOLD_S:g}]')
        validate_commissioning_target(*plan.target, motion, vehicle_limits=vehicle_limits)
        return plan

    @property
    def reusable(self):
        return self.path.name == 'request.json' and self.path.parent.name == self.token and self.path.parent.parent.name == 'plans'

    @property
    def binding(self):
        values = [self.token, *self.target, *self.rates, self.hold_s, self.target_hold_s]
        return hashlib.sha256(json.dumps(values, separators=(',', ':'), allow_nan=False).encode()).hexdigest()

    def next_segment(self, token, motion, *, vehicle_limits):
        """Read a distinct one-shot plan only from the same session's plans directory."""
        if (not self.reusable or not isinstance(token, str) or not re.fullmatch('[0-9a-f]{32}', token)
                or token == self.token):
            raise ValueError('Invalid commissioning segment transition')
        path = self.path.parent.parent / token / 'request.json'
        if path.resolve(strict=True) != path:
            raise ValueError('Commissioning segment must belong to this session')
        return type(self).load(path, motion, vehicle_limits=vehicle_limits)

    @property
    def goal_id(self):
        return 'commissioning-' + self.token

    @property
    def target(self):
        return (self.linear_mps, self.angular_rps)

    @property
    def rates(self):
        return self.linear_accel_mps2, self.angular_accel_rps2

    @property
    def window_s(self):
        return self.hold_s if self.target_hold_s is None else max_window(self.hold_s)

    def matches(self, request, scene=None):
        if request is None:
            return False
        identity = request.get('local_identity')
        if (request.get('task_id') != self.goal_id or request.get('request_id') != self.goal_id or
                type(request.get('goal_revision')) is not int or request['goal_revision'] != 1 or
                request.get('mode') != 'local' or request.get('target_reference') != 'base_link' or
                not isinstance(identity, list) or len(identity) != 3 or identity[2] != request.get('frame_id')):
            return False
        return scene is None or identity == [scene.record[k] for k in ('session_id', 'generation', 'frame_id')]

    def allows(self, target):
        return isinstance(target, (list, tuple)) and len(target) == 2 and all(
            _finite(component) and min(0., limit) <= component <= max(0., limit)
            for component, limit in zip(target, self.target))


class CommissioningWindow:
    """Pin one pulse per segment and permanently expire a lost active lease."""

    def __init__(self, plan):
        self.plan = plan
        self.pulse = None
        self.stopped = False

    def stop(self):
        self.stopped = True

    def _read(self, name, fields):
        with self.plan.path.with_name(name).open() as stream:
            value = json.loads(stream.read(4097))
        if (not isinstance(value, dict) or set(value) != {'token', *fields} or
                value['token'] != self.plan.token or any(not _finite(value[key]) for key in fields)):
            raise ValueError('commissioning_invalid_' + name)
        return tuple(value[key] for key in fields)

    def active(self, now=None):
        if self.stopped:
            raise ValueError('commissioning_stopped')
        try:
            pulse = self._read('pulse.json', ('start_mono', 'deadline_mono'))
            start, deadline = pulse
            if deadline != start + self.plan.window_s:
                raise ValueError('commissioning_pulse_time_invalid')
            if self.pulse is not None and self.pulse != pulse:
                raise ValueError('commissioning_pulse_changed')
            self.pulse = pulse
            (lease,) = self._read('lease.json', ('mono',))
            now = time.monotonic() if now is None else now
            if not start <= now < deadline:
                raise ValueError('commissioning_pulse_time_invalid')
            if not 0 <= now - lease < LEASE_TIMEOUT_S:
                raise ValueError('commissioning_lease_expired')
        except (OSError, ValueError) as error:
            if self.pulse is not None:
                self.stop()
            raise ValueError('commissioning_window_unavailable') from error
        return start, min(deadline, lease + LEASE_TIMEOUT_S)


def ramp_target(plan, elapsed_s):
    fraction = min(1., max(0., elapsed_s) / ramp_duration(*plan.target, *plan.rates))
    return [target * fraction for target in plan.target]
