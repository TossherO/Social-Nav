"""Planar differential-drive model quantities, never measured chassis dynamics."""
import numpy as np
from numba import njit


# Legacy profiles declared one rate per axis. The same axis bounds are used
# when validating a newer vehicle profile or an explicit motion override.
DIRECTIONAL_RATE_AXES = {
    'max_forward_deceleration_mps2': 'max_acceleration_mps2',
    'max_reverse_acceleration_mps2': 'max_acceleration_mps2',
    'max_reverse_deceleration_mps2': 'max_acceleration_mps2',
    'max_angular_deceleration_rps2': 'max_angular_acceleration_rps2',
}


def validate_directional_rates(motion, limits=None):
    for field, axis in DIRECTIONAL_RATE_AXES.items():
        if field in motion:
            value = motion[field]
            if type(value) not in (int, float) or not np.isfinite(value) or value <= 0:
                raise ValueError('Expected a positive finite motion rate: ' + field)
            if limits is not None and value > limits[axis]:
                raise ValueError('Selected motion exceeds measured limit: ' + field)


def minimum_turning_radius(motion):
    """Return the required arc radius, or None for a differential drive that can spin."""
    if motion.get('allow_in_place_rotation', False):
        return None
    radius = motion.get('min_turning_radius_m')
    if type(radius) not in (int, float) or not np.isfinite(radius) or radius <= 0:
        raise ValueError('Arc-only motion requires a positive finite min_turning_radius_m')
    return radius


def turning_residual(velocity,motion):
    """Curvature restriction for arc-only vehicles; differential spin has none.

    Speed, angular speed and acceleration limits are checked separately. The
    independent v/w domain also admits continuous bounded transitions to spin.
    """
    value=np.asarray(velocity,float)
    radius=minimum_turning_radius(motion)
    if radius is None:return np.zeros(value.shape[:-1])
    v=abs(value[...,0]) if motion['allow_reverse'] else value[...,0]
    return v/radius-abs(value[...,1])


def bound_target(velocity,motion):
    """Reduce a requested turn without inventing forward motion or reversing."""
    value=np.asarray(velocity,float);v,w=value[...,0],value[...,1]
    v=np.clip(v,-motion['max_reverse_mps'] if motion['allow_reverse'] else 0.,motion['max_forward_mps'])
    radius=minimum_turning_radius(motion)
    limit=motion['max_angular_rps']
    if radius is not None:limit=np.minimum(limit,abs(v)/radius)
    return np.stack([v,np.clip(w,-limit,limit)],axis=-1)


def motion_rates(motion):
    """Return forward, reverse, and angular acceleration/deceleration pairs."""
    linear = motion['max_acceleration_mps2']
    angular = motion['max_angular_acceleration_rps2']
    return (linear, motion.get('max_forward_deceleration_mps2', linear),
            motion.get('max_reverse_acceleration_mps2', linear),
            motion.get('max_reverse_deceleration_mps2', linear),
            angular, motion.get('max_angular_deceleration_rps2', angular))


def stopping_time(velocity, motion):
    """Nominal time to zero under common linear/angular interpolation."""
    value = np.asarray(velocity, float)
    _, forward_brake, _, reverse_brake, _, angular_brake = motion_rates(motion)
    return np.maximum(abs(value[..., 0]) / np.where(value[..., 0] < 0., reverse_brake, forward_brake),
                      abs(value[..., 1]) / angular_brake)


def stopping_travel(velocity, motion, response_s=0.):
    """Signed travel and yaw for a constant-speed response followed by a stop."""
    value = np.asarray(velocity, float)
    return value * (response_s + stopping_time(value, motion)[..., None] / 2.)


def velocity_window(velocity, motion, dt):
    """Component bounds reachable in one step before speed and geometry limits."""
    v, w = np.asarray(velocity, float)
    forward_accel, forward_brake, reverse_accel, reverse_brake, angular_accel, angular_brake = motion_rates(motion)
    low = np.array([v - dt * (forward_brake if v > 0. else reverse_accel),
                    w - dt * (angular_brake if w > 0. else angular_accel)])
    high = np.array([v + dt * (reverse_brake if v < 0. else forward_accel),
                     w + dt * (angular_brake if w < 0. else angular_accel)])
    # Acceleration in the opposite direction starts on a subsequent step
    # after the component has reached zero.
    if v > 0.:
        low[0] = max(0., low[0])
    elif v < 0.:
        high[0] = min(0., high[0])
    if any(key in motion for key in DIRECTIONAL_RATE_AXES):
        if w > 0.:
            low[1] = max(0., low[1])
        elif w < 0.:
            high[1] = min(0., high[1])
    return low, high


def integration_rates(motion, acceleration_limits=None):
    rates = tuple(map(float, motion_rates(motion)))
    directional = any(key in motion for key in DIRECTIONAL_RATE_AXES)
    overrides = (-1., -1.)
    if acceleration_limits is not None:
        overrides = tuple(map(float, np.broadcast_to(acceleration_limits, (2,))))
        if min(overrides) < 0. or not np.isfinite(overrides).all():
            raise ValueError('Invalid acceleration override')
    return rates, directional, overrides


@njit(cache=True, inline='always')
def next_velocity(v, w, tv, tw, dt, limits):
    """Brake before reversing and interpolate both axes by the same fraction."""
    rates, directional, overrides = limits
    if v * tv < 0.:
        tv, tw = 0., 0.
    if directional and w * tw < 0.:
        tw = 0.
    dv, dw = tv - v, tw - w
    reverse = v < 0. or (v == 0. and tv < 0.)
    linear = rates[2] if reverse else rates[0]
    if v * dv < 0.:
        linear = rates[3] if reverse else rates[1]
    elif overrides[0] >= 0.:
        linear = overrides[0]
    angular = rates[4] if overrides[1] < 0. else overrides[1]
    if w * dw < 0.:
        angular = rates[5]
    fraction = min(1., linear * dt / max(abs(dv), 1e-15), angular * dt / max(abs(dw), 1e-15))
    if directional and fraction == 1.:
        return tv, tw
    return v + fraction * dv, w + fraction * dw


@njit(cache=True, nogil=True)
def _velocity_steps(current, targets, dt, limits):
    out = np.empty_like(current)
    for i in range(len(current)):
        out[i, 0], out[i, 1] = next_velocity(current[i, 0], current[i, 1], targets[i, 0], targets[i, 1], dt, limits)
    return out


def velocity_step(velocity, target, motion, dt, *, acceleration_limits=None):
    current = np.asarray(velocity, float)
    if current.ndim == 0 or current.shape[-1] != 2:
        raise ValueError('Expected linear and angular velocity')
    targets = np.broadcast_to(np.asarray(target, float), current.shape)
    limits = integration_rates(motion, acceleration_limits)
    return _velocity_steps(current.reshape(-1, 2).copy(), targets.reshape(-1, 2).copy(),
                           float(dt), limits).reshape(current.shape)


@njit(cache=True, inline='always')
def advance_pose(x, y, yaw, v, w, dt):
    angle = w * dt
    heading = yaw + angle / 2
    length = v * dt * np.sinc(angle / (2 * np.pi))
    return x + length * np.cos(heading), y + length * np.sin(heading), yaw + angle


def advance(pose,velocity,dt):
    pose=np.asarray(pose);value=np.asarray(velocity,float);v,w=value[...,0],value[...,1]
    angle=w*dt;heading=pose[...,2]+angle/2
    length=v*dt*np.sinc(angle/(2*np.pi))
    return pose+np.stack([length*np.cos(heading),length*np.sin(heading),angle],axis=-1)


@njit(cache=True, inline='always')
def edge_twist(a, b, dt):
    """Body velocity on a constant-twist SE(2) interval."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    angle = (b[2] - a[2] + np.pi) % (2 * np.pi) - np.pi
    c, s = np.cos(a[2]), np.sin(a[2])
    x, y = c * dx + s * dy, -s * dx + c * dy
    A = np.sinc(angle / np.pi)
    B = angle / 2 * np.sinc(angle / (2 * np.pi)) ** 2
    denom = A * A + B * B
    return (A * x + B * y) / denom / dt, (-B * x + A * y) / denom / dt, angle / dt


@njit(cache=True, inline='always')
def sample_edge(a, rate, elapsed):
    theta = rate[2] * elapsed
    A = elapsed * np.sinc(theta / np.pi)
    B = elapsed * theta / 2 * np.sinc(theta / (2 * np.pi)) ** 2
    x, y = A * rate[0] - B * rate[1], B * rate[0] + A * rate[1]
    c, s = np.cos(a[2]), np.sin(a[2])
    return a[0] + c * x - s * y, a[1] + s * x + c * y, a[2] + theta


@njit(cache=True, nogil=True)
def _sample_trajectory(points, times):
    rates = np.empty((len(points) - 1, 3))
    stamps = points[:, 0]
    for i in range(len(rates)):
        duration = stamps[i + 1] - stamps[i]
        if not duration > 0.:
            raise ValueError('Expected increasing trajectory times')
        rates[i] = edge_twist(points[i, 1:], points[i + 1, 1:], duration)
    poses = np.empty((len(times), 3))
    selected = np.empty_like(poses)
    for j, time in enumerate(times):
        t = min(stamps[-1], max(stamps[0], time))
        i = min(len(rates) - 1, np.searchsorted(stamps, t, side='right') - 1)
        poses[j] = sample_edge(points[i, 1:], rates[i], t - stamps[i])
        selected[j] = rates[i]
    return poses, selected


def sample_trajectory(points, times):
    """Piecewise SE(2) samples and body rates, without extrapolation."""
    points = np.array(points, float, order='C')
    times = np.array(times, float, ndmin=1, order='C')
    if points.ndim != 2 or points.shape[1] != 4 or len(points) < 2 or times.ndim != 1:
        raise ValueError('Expected timed planar poses and sample times')
    if not np.isfinite(times).all():
        raise ValueError('Expected finite sample times')
    return _sample_trajectory(points, times)


@njit(cache=True, nogil=True)
def _constant_targets(start, initial, targets, steps, limits):
    poses = np.empty((len(steps) + 1, len(targets), 3))
    rates = np.empty((len(steps) + 1, len(targets), 2))
    travel = np.zeros(len(targets))
    for j in range(len(targets)):
        x, y, yaw = start
        v, w = initial
        poses[0, j], rates[0, j] = start, initial
        for i, dt in enumerate(steps):
            av, aw = next_velocity(v, w, targets[j, 0], targets[j, 1], dt, limits)
            mean = (v + av) / 2
            x, y, yaw = advance_pose(x, y, yaw, mean, (w + aw) / 2, dt)
            poses[i + 1, j] = (x, y, yaw)
            rates[i + 1, j] = (av, aw)
            travel[j] += abs(mean) * dt
            v, w = av, aw
    return poses, rates, travel


def constant_targets(start, initial, targets, steps, motion):
    """Roll a shared initial state toward each command, including response intervals."""
    targets = np.array(targets, float, order='C')
    if targets.ndim != 2 or targets.shape[1] != 2:
        raise ValueError('Expected command pairs')
    return _constant_targets(tuple(map(float, start)), tuple(map(float, initial)), targets,
                             np.array(steps, float), integration_rates(motion))


@njit(cache=True, nogil=True)
def _integrate(points, index, n, duration, v, w, tv, tw, limits):
    t, x, y, yaw = points[index]
    step = duration / n
    for i in range(1, n + 1):
        av, aw = next_velocity(v, w, tv, tw, step, limits)
        x, y, yaw = advance_pose(x, y, yaw, (v + av) / 2, (w + aw) / 2, step)
        points[index + i] = (t + (duration if i == n else i * step), x, y, yaw)
        v, w = av, aw
    return v, w


def append_ramp(points, index, n, duration, velocity, target, limits):
    """Append to a timed trajectory, starting at the last written sample."""
    if points.shape[1] != 4 or index < 0 or n < 1 or index + n >= len(points):
        raise ValueError('Invalid trajectory sample range')
    v, w = velocity
    tv, tw = target
    return _integrate(points, int(index), int(n), float(duration), float(v), float(w), float(tv), float(tw), limits)


def ramp_path(pose, velocity, target, motion, duration, dt=.1, *, timed=False, acceleration_limits=None):
    """Piecewise midpoint integration of bounded acceleration to a velocity target."""
    n = max(1, int(np.ceil(duration / dt)))
    points = np.empty((n + 1, 4))
    points[0, 0], points[0, 1:] = 0., pose
    final = append_ramp(points, 0, n, duration, velocity, target, integration_rates(motion, acceleration_limits))
    return (points if timed else points[:, 1:]), np.asarray(final)


def warm_kinematics(motion):
    sample_trajectory([[0., 0., 0., 0.], [.1, 0., 0., 0.]], [.05])
    constant_targets((0., 0., 0.), (0., 0.), [[0., 0.]], [.1], motion)
    ramp_path((0., 0., 0.), (0., 0.), (0., 0.), motion, .1)
    velocity_step((0., 0.), (0., 0.), motion, .1)
