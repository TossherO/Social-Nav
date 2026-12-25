"""Explicit offline motion assumptions and causal velocity from algorithm poses."""
from pathlib import Path
import json
import math
import numpy as np
import yaml
from numba import njit
from perception.environment.context import fingerprint
from perception.environment.storage import content_hash
from navigation.kinematics import (DIRECTIONAL_RATE_AXES, edge_twist, minimum_turning_radius,
                                   sample_edge, stopping_travel, validate_directional_rates)
from .backend import ROOT


DEFAULT_MOTION_CONFIG = ROOT / 'configs' / 'wheelchair_vehicle.yaml'
MOTION_LIMIT_FIELDS = ('max_forward_mps', 'max_reverse_mps', 'max_angular_rps',
                       'max_acceleration_mps2', 'max_angular_acceleration_rps2')
_VEHICLE_FORMAT = 'wheelchair_vehicle_profile'
_DAILY_PROFILE = 'navigation_motion'
_DAILY_ALIASES = (None, _DAILY_PROFILE, 'normal', 'trial')


def _normalize_forward_acceleration(settings):
    """Keep one internal forward rate for new configurations and old frozen runs."""
    if 'max_forward_acceleration_mps2' not in settings:
        return settings
    if 'max_acceleration_mps2' in settings:
        raise ValueError('Motion configuration declares both max_forward_acceleration_mps2 and max_acceleration_mps2')
    settings = dict(settings)
    value = settings.pop('max_forward_acceleration_mps2')
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError('Expected a positive finite max_forward_acceleration_mps2')
    settings['max_acceleration_mps2'] = value
    return settings


def motion_profile_name(document, profile=None):
    """Record the canonical vehicle profile or the selected name in an older snapshot."""
    if not isinstance(document, dict):
        raise ValueError('Motion configuration must be a mapping')
    if document.get('format') == _VEHICLE_FORMAT and profile in _DAILY_ALIASES:
        return _DAILY_PROFILE
    return document.get('default_profile') if profile is None else profile


def _vehicle_motion(document):
    from navigation.control.config import load_motion_estimation_config

    measured = document.get('measured_limits')
    if not isinstance(measured, dict):
        raise ValueError('measured_limits must be a mapping')
    limits = {}
    for field in MOTION_LIMIT_FIELDS:
        value = measured.get(field)
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError('Positive measured limit required: ' + field)
        limits[field] = value

    if _DAILY_PROFILE in document:
        navigation = document[_DAILY_PROFILE]
        if not isinstance(navigation, dict):
            raise ValueError('navigation_motion must be a mapping')
        motion = {**limits, **_normalize_forward_acceleration(navigation)}
    else:
        # Older vehicle profiles did not select their own navigation settings.
        motion = load_motion_config()
        for field in DIRECTIONAL_RATE_AXES:
            motion.pop(field, None)

    for field, limit in limits.items():
        value = motion[field]
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError('Invalid motion setting: ' + field)
        if value > limit:
            if field == 'max_acceleration_mps2' and 'max_forward_acceleration_mps2' in document.get(_DAILY_PROFILE, {}):
                raise ValueError('max_forward_acceleration_mps2 exceeds measured limit: max_acceleration_mps2')
            raise ValueError('Selected motion exceeds measured limit: ' + field)

    estimation = load_motion_estimation_config()
    validate_directional_rates(motion, limits)
    if _DAILY_PROFILE in document and estimation.keys() & document[_DAILY_PROFILE].keys():
        raise ValueError('Motion estimation settings belong in the control configuration')
    return {**motion, **estimation}


def load_motion_config(path=None, *, profile=None, live=False):
    source=Path(path or DEFAULT_MOTION_CONFIG).expanduser()
    cfg=yaml.safe_load(source.read_text())
    name = motion_profile_name(cfg, profile)
    if cfg.get('format') == _VEHICLE_FORMAT:
        if name != _DAILY_PROFILE:
            if live:
                raise ValueError('Only navigation_motion can be selected from a vehicle profile in a live session')
            raise ValueError(f'Unknown motion profile: {name}. Use --motion-config for an offline comparison.')
        if source.resolve() == DEFAULT_MOTION_CONFIG and _DAILY_PROFILE not in cfg:
            raise ValueError('Default vehicle configuration requires navigation_motion')
        cfg = _vehicle_motion(cfg)
    elif 'profiles' in cfg or 'common' in cfg or 'default_profile' in cfg:
        if set(cfg)!={'default_profile','common','profiles'} or not isinstance(cfg['common'],dict) or not isinstance(cfg['profiles'],dict):
            raise ValueError('Motion profiles require default_profile, common and profiles')
        if not isinstance(name,str) or name not in cfg['profiles'] or not isinstance(cfg['profiles'][name],dict):
            raise ValueError('Unknown motion profile: '+str(name))
        selected=_normalize_forward_acceleration(cfg['profiles'][name])
        common=_normalize_forward_acceleration(cfg['common'])
        if not set(MOTION_LIMIT_FIELDS)<=selected.keys() or set(selected)&set(common):
            raise ValueError('Motion profile must declare all limits without overriding common settings')
        cfg=dict(common,**selected)
    elif profile is not None:
        raise ValueError('A flat motion configuration does not define profiles')
    else:
        from navigation.control.config import load_motion_estimation_config
        cfg=_normalize_forward_acceleration(cfg)
        defaults = load_motion_estimation_config()
        for key in ('stationary_min_window_s','stationary_position_span_m','stationary_yaw_span_rad',
                    'stationary_max_linear_mps','stationary_max_angular_rps'):
            cfg.setdefault(key,defaults[key])
    if cfg.get('performance_reference'):
        source=Path(cfg['performance_reference']);source=source if source.is_absolute() else ROOT/source
        reference=json.loads(source.read_text());profile=reference['profiles'][cfg['performance_profile']]['fields']
        names=dict(max_forward_mps='max_vel_x',max_reverse_mps='max_vel_x_backwards',max_angular_rps='max_vel_theta',
            max_acceleration_mps2='acc_lim_x',max_angular_acceleration_rps2='acc_lim_theta')
        for target,key in names.items():cfg.setdefault(target,profile[key])
        cfg['parameter_provenance']=dict(path=str(source),sha256=content_hash(source),source_image=reference['source_image'],
            status=reference['status'],profile=cfg['performance_profile'])
    cfg.setdefault('allow_in_place_rotation',False)
    if cfg['model']!='differential' or any(type(cfg[k]) is not bool for k in ('parameters_assumed','allow_reverse','allow_in_place_rotation')):
        raise ValueError('Explicit differential model and assumption/reverse flags are required')
    if minimum_turning_radius(cfg) is None:
        # Older differential-drive profiles also recorded a search radius.
        cfg.pop('min_turning_radius_m', None)
    if cfg.get('collision_backend','cpu') not in ('cpu','cuda'):raise ValueError('Unknown collision backend')
    near_range = cfg.get('person_detection_typical_near_m')
    if 'person_detection_typical_near_m' in cfg and (
            type(near_range) not in (int, float) or not math.isfinite(near_range) or near_range <= 0.):
        raise ValueError('Expected a positive finite person_detection_typical_near_m')
    validate_directional_rates(cfg)
    for k,v in cfg.items():
        if k not in ('model','parameters_assumed','allow_reverse','allow_in_place_rotation','performance_reference','performance_profile','parameter_provenance','collision_backend','collision_library'):
            if not np.isfinite(v) or v<=0:raise ValueError('Invalid motion setting: '+k)
    if cfg['state_window_s']<cfg['state_max_gap_s']:raise ValueError('Invalid state window')
    if cfg['stationary_min_window_s']>cfg['state_window_s']:raise ValueError('Stationary evidence exceeds pose window')
    if 'collision_library' in cfg:
        value=Path(cfg['collision_library']);cfg['collision_library']=str(value if value.is_absolute() else ROOT/value)
    return cfg


def planning_motion_constraints(motion):
    constraints = dict(allow_reverse=motion['allow_reverse'],
                       allow_in_place_rotation=motion.get('allow_in_place_rotation', False))
    for key in (*MOTION_LIMIT_FIELDS, *DIRECTIONAL_RATE_AXES):
        if key in motion:
            constraints[key] = motion[key]
    if motion.get('minimum_command_speeds'):
        constraints['minimum_command_speeds'] = dict(motion['minimum_command_speeds'])
    radius = minimum_turning_radius(motion)
    if radius is not None:
        constraints['min_turning_radius_m'] = radius
    return constraints


def identity(scene):
    r=scene.record
    return [r['session_id'],r['generation'],r['frame_id']]


def reference_start_motion(state, scene, limits):
    """Bind measured longitudinal and angular motion to the source of this search."""
    if not isinstance(state, dict) or state.get('status') != 'valid' or state.get('local_identity') != identity(scene):
        return None
    record = scene.record
    stamp = state.get('stamp_s')
    if (state.get('clock_domain') != record['clock_domain'] or not isinstance(stamp, (float, int))
            or not 0 <= record['as_of'] - stamp <= limits['state_max_age_s']):
        return None
    velocity = np.asarray(state.get('velocity'), float)
    if not np.isfinite(velocity).all():
        return None
    source = state.get('source', '')
    if source == 'causal_algorithm_pose_intervals' and state.get('input_fingerprint') and velocity.shape == (3,):
        if abs(velocity[1]) > limits['max_initial_lateral_mps']:
            return None
        velocity = velocity[[0, 2]]
        source_binding = state['input_fingerprint']
    elif record['clock_domain'] == 'simulation' and velocity.shape == (2,) and source.startswith('synthetic_'):
        source_binding = fingerprint(state)
    else:
        return None

    travel = stopping_travel(velocity, limits)
    return dict(scene_binding=record['input_fingerprint'], stamp_s=stamp, source=source,
                source_binding=source_binding, velocity_and_stopping_travel=velocity.tolist() + travel.tolist())


def _pose_jump(poses, rates, dt, config):
    # Reject an implausible adjacent pose before its rate can be hidden by the median.
    ratio = config.get('max_initial_profile_ratio', 1.)
    longitudinal = max(ratio * max(config['max_forward_mps'], config['max_reverse_mps']),
                       config.get('execution_max_longitudinal_speed_mps', 0.),
                       config.get('execution_max_reverse_speed_mps', 0.))
    planar = np.hypot(longitudinal, config['max_initial_lateral_mps'])
    angular = max(ratio * config['max_angular_rps'], config.get('execution_max_angular_rps', 0.))
    position_noise = config.get('pose_position_noise_m', config['stationary_position_span_m'])
    return (np.any(np.linalg.norm(np.diff(poses[:, :2], axis=0), axis=1) >
               planar * dt + 2. * position_noise) or
            np.any(abs(rates[:, 2]) * dt > angular * dt + 2. * config['stationary_yaw_span_rad']))


def _continuous_history_before(rows, boundary, selected, geometry, config, required_span):
    """Return only the contiguous suffix whose adjacent poses satisfy the motion model."""
    max_gap = config['state_max_gap_s']
    latest = selected[-1]['stamp_s']
    earlier = []
    next_stamp = selected[0]['stamp_s']
    key = tuple(selected[0][field] for field in ('session_id', 'generation', 'frame_id'))
    for index in range(boundary - 1, -1, -1):
        row = rows[index]
        stamp = row['stamp_s']
        if (row['health'] != 0 or tuple(row[field] for field in ('session_id', 'generation', 'frame_id')) != key
                or not 0. < next_stamp - stamp <= max_gap):
            break
        earlier.append(row)
        if latest - stamp >= required_span:
            break
        next_stamp = stamp
    if not earlier:
        return [], np.array([selected[0]['stamp_s']]), np.empty((0, 3))
    earlier.reverse()
    times = np.array([row['stamp_s'] for row in earlier] + [selected[0]['stamp_s']])
    dt = np.diff(times)
    poses = np.asarray([geometry.measured_pose(row) for row in [*earlier, selected[0]]])
    rates = twists(poses, dt)
    if _pose_jump(poses, rates, dt, config):
        return [], times[-1:], rates[:0]
    return earlier, times, rates


def _earlier_longitudinal_motion(rows, boundary, selected, steps, geometry, config):
    """Extend direction evidence across continuous history without changing the velocity window."""
    latest = selected[-1]['stamp_s']
    reverse_tolerance = config['reverse_tolerance_mps']
    noise_span = config.get('pose_position_noise_m', config['stationary_position_span_m'])
    required_span = max(config['state_window_s'], noise_span / reverse_tolerance)
    earlier, times, prior_rates = _continuous_history_before(rows, boundary, selected, geometry, config, required_span)
    if not earlier:
        return {}, False, 0.
    earlier_steps = prior_rates[:, 0] * np.diff(times)
    net_reverse = -np.cumsum(earlier_steps[::-1])[::-1] - steps.sum()
    available_span = latest - times[:-1]
    recent_reverse_rate = -steps.sum() / (latest - selected[0]['stamp_s'])
    # A sustained pause or forward interval ends the preceding reverse trend.
    history_times = np.r_[times, [row['stamp_s'] for row in selected[1:]]]
    history_distance = np.r_[0., np.cumsum(np.r_[earlier_steps, steps])]
    pause_start = np.searchsorted(history_times, history_times - config['stationary_min_window_s'], side='right') - 1
    ends = np.flatnonzero(pause_start >= 0)
    starts = pause_start[ends]
    quiet_rate = min(reverse_tolerance, recent_reverse_rate / 2)
    quiet_ends = ends[(history_distance[starts] - history_distance[ends]) <=
                     quiet_rate * (history_times[ends] - history_times[starts])]
    since_pause = times[:-1] >= history_times[quiet_ends[-1]] if len(quiet_ends) else True
    # An older reverse excursion cannot veto a newly stationary window once the
    # recent slowdown exceeds the configured reverse velocity tolerance.
    historical_rate = net_reverse / available_span
    ongoing = historical_rate <= recent_reverse_rate + min(recent_reverse_rate, reverse_tolerance)
    ongoing_reverse = float(np.max(net_reverse[ongoing & since_pause], initial=0.))
    provenance = dict(direction_source_binding=fingerprint([*earlier, *selected]),
                      direction_window_s=[float(times[0]), float(latest)])
    return provenance, available_span[0] >= required_span, ongoing_reverse


def _bounded_follow_reverse(rows, boundary, selected, steps, geometry, config, limit):
    """Bound the latest retreat without treating deceleration as a pause."""
    tolerance = config['reverse_tolerance_mps']
    pause_window = config['stationary_min_window_s']
    required_span = limit / tolerance + pause_window
    earlier, prior_times, prior_rates = _continuous_history_before(rows, boundary, selected, geometry, config, required_span)
    selected_start = len(earlier)
    history = [*earlier, *selected]
    times = np.asarray([row['stamp_s'] for row in history])
    history_steps = steps
    if earlier:
        earlier_steps = prior_rates[:, 0] * np.diff(prior_times)
        history_steps = np.r_[earlier_steps, steps]
    reverse_travel = np.r_[0., np.cumsum(np.maximum(0., -history_steps))]

    # Only a sustained interval with little actual backward travel ends the
    # preceding retreat. Faster backward motion earlier in the segment counts.
    starts = np.searchsorted(times, times - pause_window + 1e-7, side='right') - 1
    ends = np.flatnonzero(starts >= 0)
    quiet = ends[reverse_travel[ends] - reverse_travel[starts[ends]] <=
                 tolerance * (times[ends] - times[starts[ends]])]
    start = int(quiet[-1]) if len(quiet) else 0
    distance = reverse_travel[-1] - reverse_travel[min(start, selected_start)]
    if distance <= limit and not len(quiet) and times[-1] - times[0] < required_span - 1e-7:
        return {}
    evidence = history[min(start, selected_start):]
    result = dict(direction_source_binding=fingerprint(evidence),
                  direction_window_s=[float(evidence[0]['stamp_s']), float(evidence[-1]['stamp_s'])])
    if distance > limit:
        return dict(result, reverse_motion_evidence=True)
    return dict(result, bounded_reverse_travel_m=float(distance))


def _longitudinal_direction_evidence(rates, dt, config, *, stationary, rows, boundary, selected, geometry,
                                     follow_restart_reverse_span_m=0.):
    """Distinguish bounded sign changes from coherent longitudinal travel."""
    if len(dt) < 2 or dt.sum() < config['stationary_min_window_s'] - 1e-7:
        return {}
    steps = rates[:, 0] * dt
    # Ignore floating-point roundoff in the SE(2) projection of identical poses.
    steps[np.abs(steps) < 1e-9] = 0.
    displacement = np.r_[0., np.cumsum(steps)]
    backward_drawdown = float(np.max(np.maximum.accumulate(displacement) - displacement))
    noise_span = config.get('pose_position_noise_m', config['stationary_position_span_m'])
    forward_travel = float(np.maximum(steps, 0.).sum())
    backward_travel = float(-np.minimum(steps, 0.).sum())
    quiet_displacement = config['reverse_tolerance_mps'] * dt.sum()
    longitudinal = (np.abs(rates[:, 1]) <= config['max_initial_lateral_mps']).all()
    recent = {}
    if longitudinal and abs(displacement[-1]) > quiet_displacement:
        direction = 1 if displacement[-1] > 0. else -1
        same, opposite = (forward_travel, backward_travel) if direction > 0 else (backward_travel, forward_travel)
        progress = direction * displacement
        # A brief opposing interval can flip the median velocity. Only use the
        # net progress if the window is coherent and its tail has not reversed.
        if same >= 2 * opposite and progress.max() - progress[-1] <= quiet_displacement:
            recent['recent_longitudinal_direction'] = direction

    # A coherent forward window whose most recent interval is forward has
    # recovered from an earlier retreat. It supports restarting, not a
    # higher forward target based on mixed-direction measurements.
    forward_recovered=(recent.get('recent_longitudinal_direction')==1 and steps[-1]>0.
        and displacement[-1]-displacement.min()>noise_span)
    reverse_drawdown = backward_drawdown > noise_span and not forward_recovered
    follow_restart = longitudinal and 0. < backward_travel <= follow_restart_reverse_span_m
    provenance = {}
    sufficient_history = False
    ongoing_reverse = 0.
    if backward_travel > forward_travel and not reverse_drawdown:
        provenance, sufficient_history, ongoing_reverse = _earlier_longitudinal_motion(
            rows, boundary, selected, steps, geometry, config)
        recent.update(provenance)
    if follow_restart and not forward_recovered:
        recent.update(_bounded_follow_reverse(rows, boundary, selected, steps, geometry, config,
                                              follow_restart_reverse_span_m))
    if (recent.get('reverse_motion_evidence') or reverse_drawdown or
            (ongoing_reverse > noise_span and not forward_recovered)):
        return dict(recent, reverse_motion_evidence=True)
    # A mixed-sign window needs forward recovery of at least half its backward
    # travel. A lone positive sign amidst sustained displacement is insufficient.
    if not longitudinal:
        return recent
    if backward_travel > 2 * forward_travel:
        if stationary and (sufficient_history or backward_drawdown <= quiet_displacement):
            return dict(recent, forward_start_evidence=True)
        return recent
    if (steps > 0.).all() and forward_travel > noise_span:
        return dict(recent, forward_start_evidence=True, forward_motion_evidence=True)
    return dict(recent, forward_start_evidence=True)


def _progress_before_bounded_drift(rows, boundary, selected, rates, dt, velocity, geometry, config):
    """Require sustained signed travel immediately before a small opposing excursion."""
    v = velocity[0]
    noise_span = config.get('pose_position_noise_m', config['stationary_position_span_m'])
    if v == 0. or dt.sum() < config['stationary_min_window_s'] - 1e-7:
        return None
    direction = -1 if v > 0. else 1
    signed_rates = direction * rates[:, 0]
    opposing = signed_rates < -1e-9
    opposing_travel = float(-np.dot(signed_rates[opposing], dt[opposing]))
    # SE(2) interval twists already separate yaw from longitudinal travel. Use
    # accumulated opposing displacement: a short noisy scan interval may have
    # a large derivative while moving only millimetres inside the measured band.
    if (not 0. < opposing_travel <= noise_span or
            np.any(abs(rates[:, 1]) > config['max_initial_lateral_mps'])):
        return None
    first_opposite = int(np.flatnonzero(opposing)[0])
    # The preceding progress can extend beyond the short window used for the
    # median. Stop at a gap, identity change, or loss of same-direction travel.
    earlier, prior_times, prior_rates = _continuous_history_before(rows, boundary, selected, geometry, config,
                                         2. * config['state_window_s'])
    preceding_rates = np.concatenate((prior_rates, rates[:first_opposite]))
    preceding_dt = np.r_[np.diff(prior_times), dt[:first_opposite]]
    preceding_speed = direction * preceding_rates[:, 0]
    # A short near-zero interval can separate deceleration from the first
    # opposite sample. It must not hide an older pause or a direction change.
    moving = np.flatnonzero(preceding_speed > config['reverse_tolerance_mps'])
    if not len(moving) or preceding_dt[moving[-1]+1:].sum() >= config['stationary_min_window_s'] - 1e-7:
        return None
    preceding_speed = preceding_speed[:moving[-1]+1]
    preceding_rates = preceding_rates[:moving[-1]+1]
    preceding_dt = preceding_dt[:moving[-1]+1]
    breaks = np.flatnonzero((preceding_speed <= config['reverse_tolerance_mps']) |
                           (abs(preceding_rates[:, 1]) > config['max_initial_lateral_mps']))
    start = int(breaks[-1]) + 1 if len(breaks) else 0
    duration = float(preceding_dt[start:].sum())
    progress = float(np.dot(preceding_speed[start:], preceding_dt[start:]))
    if duration < config['stationary_min_window_s'] - 1e-7 or progress <= noise_span:
        return None
    evidence = [*earlier, *selected][start:]
    return dict(direction=direction, travel_m=progress, opposing_travel_m=opposing_travel,
                opposing_speed_error_mps=max(0., float(-signed_rates[opposing].min())-abs(v)),
                window_s=[evidence[0]['stamp_s'], selected[-1]['stamp_s']],
                source_binding=fingerprint(evidence))


def _lateral_check(rows, boundary, selected, rates, dt, geometry, config, noise):
    """Recheck a borderline median using coherent travel, never a clipped velocity."""
    limit = config['max_initial_lateral_mps']
    span = dt.sum()
    if span < config['stationary_min_window_s'] - 1e-7:
        return None
    # Even a short burst must fit inside the position uncertainty budget.
    excess = np.maximum(0., np.abs(rates[:, 1]) - limit) @ dt
    if excess > noise:
        return None
    earlier, prior_times, prior_rates = _continuous_history_before(rows, boundary, selected, geometry, config,
                                         span + config['stationary_min_window_s'] - 1e-7)
    if not earlier or selected[0]['stamp_s'] - earlier[0]['stamp_s'] < config['stationary_min_window_s'] - 1e-7:
        return None
    intervals = np.diff(prior_times)
    lateral = prior_rates[:, 1]
    travel = lateral @ intervals + rates[:, 1] @ dt
    speed = float(travel / (span + intervals.sum()))
    if abs(speed) <= limit:
        return speed, float(excess), earlier


def estimate_motion(rows,scene,geometry,config,*,continuation_evidence=False,follow_restart_reverse_span_m=0.):
    """Past-only median interval twists; an invalid boundary ends the usable history."""
    geometry=geometry.motion_frame
    cutoff=scene.record['as_of'];key=identity(scene);selected=[];reason='insufficient_pose_history'
    boundary = len(rows)
    for index in range(len(rows) - 1, -1, -1):
        row = rows[index]
        if row['stamp_s']>cutoff+1e-7:continue
        if cutoff-row['stamp_s']>config['state_window_s']:break
        if row['health']!=0 or [row['session_id'],row['generation'],row['frame_id']]!=key:break
        selected.append(row)
        boundary = index
    selected.reverse()
    if len(selected)>=2:
        times=np.array([r['stamp_s'] for r in selected]);dt=np.diff(times)
        if (dt<=0).any() or (dt>config['state_max_gap_s']).any():reason='pose_history_gap'
        elif cutoff-times[-1]>config['state_max_age_s']:reason='motion_state_stale'
        else:
            poses=np.array([geometry.measured_pose(r) for r in selected])
            rates=twists(poses,dt)
            position_noise = config.get('pose_position_noise_m', config['stationary_position_span_m'])
            if _pose_jump(poses, rates, dt, config):
                return dict(status='unavailable', reason='pose_history_jump', local_identity=key,
                            clock_domain=scene.record['clock_domain'])
            velocity=np.median(rates,axis=0)
            history = selected
            lateral = None
            if abs(velocity[1]) > config['max_initial_lateral_mps']:
                lateral = _lateral_check(rows, boundary, selected, rates, dt, geometry, config, position_noise)
                if lateral is not None:
                    velocity[1], excess, earlier = lateral
                    history = [*earlier, *selected]
            result=dict(status='valid',source='causal_algorithm_pose_intervals',stamp_s=float(times[-1]),
                local_identity=key,clock_domain=scene.record['clock_domain'],velocity=velocity.tolist(),
                window_s=[float(times[0]),float(times[-1])],samples=len(selected),
                input_fingerprint=fingerprint(history),assumed=False)
            if lateral is not None:
                result.update(lateral_excess_m=excess, lateral_start_s=history[0]['stamp_s'])
            span=float(times[-1]-times[0])
            position_span=float(np.linalg.norm(poses[:,:2]-poses[0,:2],axis=1).max())
            angles=np.unwrap(poses[:,2]);yaw_span=float(np.ptp(angles))
            linear=float(np.linalg.norm(rates[:,:2],axis=1).max());angular=float(abs(rates[:,2]).max())
            stationary = (len(selected)>=3 and span>=config['stationary_min_window_s']-1e-7 and
                    position_span<=config['stationary_position_span_m'] and yaw_span<=config['stationary_yaw_span_rad'] and
                    linear<=config['stationary_max_linear_mps'] and angular<=config['stationary_max_angular_rps'])
            result.update(_longitudinal_direction_evidence(rates, dt, config, stationary=stationary,
                rows=rows, boundary=boundary, selected=selected, geometry=geometry,
                follow_restart_reverse_span_m=follow_restart_reverse_span_m if velocity[0]<0. else 0.))
            if (continuation_evidence and not stationary and
                    not (result.get('forward_motion_evidence') or result.get('reverse_motion_evidence'))):
                progress = _progress_before_bounded_drift(rows, boundary, selected, rates, dt, velocity, geometry, config)
                if progress is not None:
                    result['progress_before_bounded_drift'] = progress
            if stationary:
                result.update(velocity_raw=velocity.tolist(),velocity=[0.,0.,0.],
                    stationary_evidence=dict(model='bounded_past_pose_noise',window_s=span,position_span_m=position_span,
                        yaw_span_rad=yaw_span,linear_bound_mps=max(.01,linear),angular_bound_rps=max(.01,angular)))
            return result
    return dict(status='unavailable',reason=reason,local_identity=key,clock_domain=scene.record['clock_domain'])


def motion_uncertainty_margin(state,geometry,horizon_s):
    """Keep the rechecked lateral displacement in the swept footprint."""
    extra = state.get('lateral_excess_m', 0.)
    if not np.isfinite(extra) or extra < 0.:
        raise ValueError('Invalid lateral uncertainty envelope')
    evidence=state.get('stationary_evidence')
    if evidence is None:
        drift=state.get('progress_before_bounded_drift')
        if not drift:return extra
        travel=drift['opposing_travel_m']
        error=drift.get('opposing_speed_error_mps',0.)
        if not np.isfinite([travel,error,horizon_s]).all() or min(travel,error,horizon_s)<0.:
            raise ValueError('Invalid longitudinal uncertainty envelope')
        return float(extra+travel+horizon_s*error)
    values=np.asarray([evidence[k] for k in ('position_span_m','yaw_span_rad','linear_bound_mps','angular_bound_rps')],float)
    if not np.isfinite(values).all() or (values<0).any() or not np.isfinite(horizon_s) or horizon_s<0:
        raise ValueError('Invalid stationary uncertainty envelope')
    return float(extra+evidence['position_span_m']+geometry.radius*evidence['yaw_span_rad']+
        horizon_s*(evidence['linear_bound_mps']+geometry.radius*evidence['angular_bound_rps']))


@njit(cache=True, nogil=True)
def _twists(poses, dt):
    rates = np.empty((len(dt), 3))
    for i in range(len(dt)):
        rates[i] = edge_twist(poses[i], poses[i + 1], dt[i])
    return rates


def twists(poses, dt):
    """SE(2) logarithm for each constant-twist interval."""
    poses = np.array(poses, float, order='C')
    if poses.ndim != 2 or poses.shape[1] != 3 or not len(poses):
        raise ValueError('Expected a planar path')
    return _twists(poses, np.broadcast_to(np.asarray(dt, float), (len(poses) - 1,)).copy())


def interpolate_se2(poses, resolution, limit):
    """Fine exponential interpolation and a bound on each chord's translation error."""
    dense, _, errors = interpolate_courses(np.asarray(poses)[None], resolution, limit)
    return dense, float(errors[0])


def interpolate_courses(courses, resolution, limit):
    """Pack independently interpolated courses, including each starting pose."""
    courses = np.array(courses, float, order='C')
    if courses.ndim != 3 or courses.shape[2] != 3 or not courses.shape[1] or not resolution > 0.:
        raise ValueError('Invalid interpolation input')
    return _pack_courses(courses, float(resolution), int(limit))


@njit(cache=True, nogil=True)
def _pack_courses(courses, resolution, limit):
    n, steps, _ = courses.shape
    counts = np.empty((n, steps - 1), np.int64)
    rates = np.empty((n, steps - 1, 3))
    errors = np.zeros(n)
    offsets = np.zeros(n + 1, np.int64)
    for j in range(n):
        size = 1
        for i in range(steps - 1):
            vx, vy, turn = edge_twist(courses[j, i], courses[j, i + 1], 1.)
            length = np.sqrt(vx * vx + vy * vy)
            samples = max(length / (resolution / 2), abs(turn) / .05)
            if not np.isfinite(samples) or samples > limit:
                raise ValueError('trajectory_sampling_budget_exceeded')
            count = max(1, int(np.ceil(samples)))
            rates[j, i] = (vx, vy, turn)
            counts[j, i] = count
            size += count
            errors[j] = max(errors[j], length / count * abs(turn / count) / 8)
        if size > limit:
            raise ValueError('trajectory_sampling_budget_exceeded')
        offsets[j + 1] = offsets[j] + size
    out = np.empty((offsets[-1], 3))
    for j in range(n):
        row = offsets[j]
        out[row] = courses[j, 0]
        for i in range(steps - 1):
            count = counts[j, i]
            for k in range(1, count + 1):
                row += 1
                out[row] = sample_edge(courses[j, i], rates[j, i], k / count)
    return out, offsets, errors


def warm_interpolation():
    poses = np.zeros((2, 3))
    twists(poses, .1)
    interpolate_se2(poses, .1, 2)
