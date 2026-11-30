"""Vehicle identity, confirmed limits, and optional commissioning speed bounds."""
import hashlib
import math
from pathlib import Path
from sys import float_info
import yaml
from navigation.planning.footprint import VehicleGeometry
from navigation.kinematics import validate_directional_rates


_SPEED_FIELDS = ('max_forward_mps', 'max_reverse_mps', 'max_angular_rps')
_ACCELERATION_FIELDS = ('max_acceleration_mps2', 'max_angular_acceleration_rps2')
_EXECUTION_SPEED_FIELDS = ('execution_max_longitudinal_speed_mps', 'execution_max_angular_rps')
_FEEDBACK_SPEED_FIELDS = ('feedback_max_linear_mps', 'feedback_max_angular_rps')
EXECUTION_REVERSE_SPEED_FIELD = 'execution_max_reverse_speed_mps'
FEEDBACK_REVERSE_SPEED_FIELD = 'feedback_max_reverse_mps'
_COMMISSIONING_FIELDS = {'commissioning_limits', 'commissioning_stop_response', 'commissioning_baseline_forward_mps'}


def _positive_limit(value):
    return type(value) in (int, float) and 0 < value <= float_info.max


def _commissioning_limits(profile):
    limits = profile['commissioning_limits']
    fields = _SPEED_FIELDS + _EXECUTION_SPEED_FIELDS + _FEEDBACK_SPEED_FIELDS
    if not isinstance(limits, dict) or set(limits) != set(fields):
        raise ValueError('commissioning_limits needs all command, execution and serial feedback speed fields')
    for name in fields:
        if not _positive_limit(limits[name]):
            raise ValueError('Positive commissioning speed limit required: '+name)
    return limits


def commissioning_speed_caps(profile):
    """Extract command cap candidates for the commissioning motion configuration."""
    limits = _commissioning_limits(profile) if 'commissioning_limits' in profile else profile['measured_limits']
    return {name: limits[name] for name in _SPEED_FIELDS}


def controller_settings(motion):
    """Explicit wire fields are distinct from host velocity command caps."""
    declared=motion.get('controller')
    if declared is None:
        return dict(velocity_limit_field=math.ceil(max(motion['max_forward_mps'],motion['max_reverse_mps'])*1000),
                    feedback_max_linear_mps=max(motion['max_forward_mps'],motion['max_reverse_mps']),
                    feedback_max_angular_rps=motion['max_angular_rps'])
    names={'velocity_limit_field','feedback_max_linear_mps','feedback_max_angular_rps'}
    if not isinstance(declared,dict) or not names <= declared.keys() <= names | {FEEDBACK_REVERSE_SPEED_FIELD}:
        raise ValueError('Controller needs explicit wire-limit and feedback-limit fields')
    limit=declared['velocity_limit_field']
    if type(limit) is not int or not 1<=limit<=32767:
        raise ValueError('Invalid controller velocity_limit_field')
    minimums = {'feedback_max_linear_mps': max(motion['max_forward_mps'], motion['max_reverse_mps']),
                'feedback_max_angular_rps': motion['max_angular_rps']}
    if FEEDBACK_REVERSE_SPEED_FIELD in declared:
        minimums['feedback_max_linear_mps'] = motion['max_forward_mps']
        minimums[FEEDBACK_REVERSE_SPEED_FIELD] = motion['max_reverse_mps']
    for key,minimum in minimums.items():
        value=declared[key]
        if not _positive_limit(value) or value<minimum:
            raise ValueError('Invalid controller feedback bound: '+key)
    return dict(declared)


def _read_commissioning_profile(profile, vehicle_path, vehicle_source):
    if 'commissioning_profile' not in profile:
        return profile
    reference = profile['commissioning_profile']
    if not isinstance(reference, str) or not reference.strip():
        raise ValueError('commissioning_profile must be a nonempty path')
    if _COMMISSIONING_FIELDS.intersection(profile) or 'commissioning_source' in profile:
        raise ValueError('Referenced commissioning profile conflicts with inline settings or source')
    path = (vehicle_path.parent / reference).resolve()
    data = path.read_bytes()
    extension = yaml.safe_load(data)
    if not isinstance(extension, dict) or extension.get('format') != 'wheelchair_commissioning_profile':
        raise ValueError('Expected wheelchair_commissioning_profile')
    if extension.get('vehicle_id') != profile['vehicle_id']:
        raise ValueError('Commissioning profile vehicle_id does not match the vehicle profile')
    fields = extension.keys() - {'format', 'vehicle_id'}
    if not fields or fields - _COMMISSIONING_FIELDS:
        raise ValueError('Commissioning profile must contain only supported commissioning settings')
    resolved = {key: value for key, value in profile.items() if key != 'commissioning_profile'}
    resolved.update({key: value for key, value in extension.items() if key in fields})
    resolved['commissioning_source'] = dict(
        path=str(path), sha256=hashlib.sha256(data).hexdigest(), vehicle_id=profile['vehicle_id'],
        vehicle_profile={key: vehicle_source[key] for key in ('path', 'sha256')},
    )
    return resolved


def _read_vehicle_geometry(path, *, commissioning=False):
    path = Path(path).expanduser().resolve()
    data = path.read_bytes()
    profile = yaml.safe_load(data)
    if not isinstance(profile, dict) or profile.get('format') != 'wheelchair_vehicle_profile':
        raise ValueError('Expected wheelchair_vehicle_profile')
    commissioning_only = profile.get('commissioning_only', False)
    if type(commissioning_only) is not bool:
        raise ValueError('commissioning_only must be a boolean')
    if commissioning_only and not commissioning:
        raise ValueError('Vehicle snapshot requires a dedicated commissioning session')
    verification = profile.get('verification', {})
    if not profile.get('vehicle_id') or not verification.get('source'):
        raise ValueError('Vehicle identity and measurement source are required')
    if verification.get('geometry_confirmed') is not True:
        raise ValueError('Vehicle profile is not confirmed: geometry_confirmed')
    source = dict(path=str(path), sha256=hashlib.sha256(data).hexdigest(),
                  vehicle_id=profile['vehicle_id'], verification=verification)
    geometry = VehicleGeometry(**profile['geometry'], source=source, assumed=False)
    if commissioning:
        profile = _read_commissioning_profile(profile, path, source)
    return geometry, profile


def load_observation_geometry(path):
    return _read_vehicle_geometry(path)[0]


def load_vehicle_profile(path, motion, *, require_execution=False, commissioning=False):
    if commissioning and not require_execution:
        raise ValueError('Commissioning speed limits require an execution session')
    geometry, profile = _read_vehicle_geometry(path, commissioning=commissioning)
    return _select_vehicle_profile(geometry, profile, motion, require_execution=require_execution,
                                   commissioning=commissioning)


def load_commissioning_vehicle_profile(path, motion):
    """Select the test speed caps using the same profile read as execution validation."""
    geometry, profile = _read_vehicle_geometry(path, commissioning=True)
    motion = dict(motion, **commissioning_speed_caps(profile))
    geometry, selected, profile = _select_vehicle_profile(
        geometry, profile, motion, require_execution=True, commissioning=True)
    return motion, geometry, profile, selected


def _select_vehicle_profile(geometry, profile, motion, *, require_execution, commissioning):
    source = geometry.source
    for name in ('motion_confirmed', 'protocol_confirmed'):
        if profile['verification'].get(name) is not True:
            raise ValueError('Vehicle profile is not confirmed: '+name)
    limits = profile['measured_limits']
    names = _SPEED_FIELDS + _ACCELERATION_FIELDS
    if not isinstance(limits, dict):
        raise ValueError('measured_limits must be a mapping')
    for name in names:
        if not _positive_limit(limits.get(name)):
            raise ValueError('Positive measured limit required: '+name)
    trial = _commissioning_limits(profile) if commissioning and 'commissioning_limits' in profile else {}
    for name in names:
        if commissioning and not _positive_limit(motion[name]):
            raise ValueError('Positive commissioning motion limit required: '+name)
        if motion[name] > trial.get(name, limits[name]):
            scope = 'commissioning' if name in trial else 'measured'
            raise ValueError(f'Selected motion exceeds {scope} limit: {name}')
    validate_directional_rates(motion, limits)
    selected=dict(motion,parameters_assumed=False,vehicle_source=source)
    minimum=profile.get('minimum_command_speeds')
    if minimum is not None:
        names={'forward_mps','reverse_mps','angular_rps'}
        if not isinstance(minimum,dict) or set(minimum)!=names:
            raise ValueError('Minimum command speeds require forward_mps, reverse_mps and angular_rps')
        for name,limit_name in zip(('forward_mps','reverse_mps','angular_rps'),_SPEED_FIELDS):
            value=minimum[name]
            if not _positive_limit(value) or value > min(motion[limit_name],limits[limit_name]):
                raise ValueError('Invalid minimum command speed: '+name)
        selected['minimum_command_speeds']=dict(minimum)
    if profile.get('controller') is not None:selected['controller']=profile['controller']
    if require_execution and profile.get('protocol') != 'af01_12_bf01_32_payload_sum_mode1_3':
        raise ValueError('Confirm the exact tested serial protocol before execution')
    if require_execution and profile.get('controller') is None:
        raise ValueError('Execution requires explicit tested controller wire and feedback fields')
    if require_execution:
        # Existing deployed profiles used a misleading planar name for this
        # same longitudinal-only check. Do not silently accept contradictions.
        bound=profile.get('execution_max_longitudinal_speed_mps')
        legacy=profile.get('execution_max_planar_speed_mps')
        if bound is None:bound=legacy
        elif legacy is not None and legacy!=bound:
            raise ValueError('Conflicting execution speed bounds')
        minimum = max(limits['max_forward_mps'], limits['max_reverse_mps'])
        if EXECUTION_REVERSE_SPEED_FIELD in profile:
            reverse = profile[EXECUTION_REVERSE_SPEED_FIELD]
            if not _positive_limit(reverse) or reverse < limits['max_reverse_mps']:
                raise ValueError('Invalid execution reverse-speed bound')
            selected[EXECUTION_REVERSE_SPEED_FIELD] = reverse
            minimum = limits['max_forward_mps']
        if not _positive_limit(bound) or bound < minimum:
            raise ValueError('Invalid execution longitudinal-speed bound')
        selected['execution_max_longitudinal_speed_mps']=bound
        angular = profile.get('execution_max_angular_rps', limits['max_angular_rps'])
        if not _positive_limit(angular) or angular < limits['max_angular_rps']:
            raise ValueError('Invalid execution angular-speed bound')
        selected['execution_max_angular_rps'] = angular
    if trial:
        controller = controller_settings(dict(selected, **{name: limits[name] for name in _SPEED_FIELDS}))
        selected['commissioning_baseline'] = {
            **{name: limits[name] for name in _SPEED_FIELDS},
            **{name: selected[name] for name in _EXECUTION_SPEED_FIELDS},
            **{name: controller[name] for name in _FEEDBACK_SPEED_FIELDS},
        }
        if EXECUTION_REVERSE_SPEED_FIELD in selected:
            selected['commissioning_baseline'][EXECUTION_REVERSE_SPEED_FIELD] = selected.pop(EXECUTION_REVERSE_SPEED_FIELD)
        if FEEDBACK_REVERSE_SPEED_FIELD in controller:
            selected['commissioning_baseline'][FEEDBACK_REVERSE_SPEED_FIELD] = controller.pop(FEEDBACK_REVERSE_SPEED_FIELD)
        # Older vehicle snapshots stored the commissioning boundary with the live guard settings.
        baseline_forward = profile.get('commissioning_baseline_forward_mps', profile.get('forward_braking_sweep_above_mps'))
        if baseline_forward is not None:
            if not _positive_limit(baseline_forward) or baseline_forward > limits['max_forward_mps']:
                raise ValueError('Invalid commissioning baseline forward speed')
            baseline = selected['commissioning_baseline']
            baseline['max_forward_mps'] = baseline_forward
            baseline['execution_max_longitudinal_speed_mps'] = baseline_forward
            baseline['feedback_max_linear_mps'] = baseline_forward
            baseline.setdefault(EXECUTION_REVERSE_SPEED_FIELD, selected['execution_max_longitudinal_speed_mps'])
            baseline.setdefault(FEEDBACK_REVERSE_SPEED_FIELD, controller['feedback_max_linear_mps'])
        longitudinal = max(trial['max_forward_mps'], trial['max_reverse_mps'])
        angular = trial['max_angular_rps']
        if longitudinal > controller['velocity_limit_field'] / 1000. or angular > 32.767:
            raise ValueError('Commissioning speed limits exceed the controller wire fields')
        for name, minimum in zip(_EXECUTION_SPEED_FIELDS, (longitudinal, angular)):
            if trial[name] < minimum:
                raise ValueError('Commissioning execution bound does not cover commands: '+name)
            selected[name] = trial[name]
        for name, minimum in zip(_FEEDBACK_SPEED_FIELDS, (longitudinal, angular)):
            if not minimum <= trial[name] <= 32.768:
                raise ValueError('Invalid commissioning serial feedback bound: '+name)
            controller[name] = trial[name]
        selected['controller'] = controller
    if commissioning and 'commissioning_stop_response' in profile:
        from .stop_response import validate_stop_response
        validate_stop_response(profile['commissioning_stop_response'])
        selected['commissioning_stop_response'] = profile['commissioning_stop_response']
    if commissioning and 'commissioning_source' in profile:
        selected['commissioning_source'] = profile['commissioning_source']
    controller_settings(selected)
    return geometry, selected, profile
