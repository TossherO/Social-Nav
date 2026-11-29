"""Planar differential-drive model quantities, never measured chassis dynamics."""
import numpy as np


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


def velocity_step(velocity,target,motion,dt,*,acceleration_limits=None):
    """Apply the directional rates with a common interpolation fraction.

    A full stop scales both components to zero together. An optional
    acceleration override applies only while increasing a component's speed.
    """
    v=np.asarray(velocity,float);target=np.broadcast_to(np.asarray(target,float),v.shape)
    # The two signed velocity cones are not jointly convex. Brake in the
    # current cone before accelerating in the other, including before zero.
    target=np.where((v[...,0]*target[...,0]<0)[...,None],0.,target)
    directional = any(key in motion for key in DIRECTIONAL_RATE_AXES)
    if directional:
        angular_flip = v[..., 1] * target[..., 1] < 0.
        target = np.stack([target[..., 0], np.where(angular_flip, 0., target[..., 1])], axis=-1)
    delta = target - v
    if directional:
        forward_accel, forward_brake, reverse_accel, reverse_brake, angular_accel, angular_brake = motion_rates(motion)
        reversing = (v[..., 0] < 0.) | ((v[..., 0] == 0.) & (target[..., 0] < 0.))
        increasing = v * delta >= 0.
        linear = np.where(increasing[..., 0], np.where(reversing, reverse_accel, forward_accel),
                          np.where(reversing, reverse_brake, forward_brake))
        limits = np.stack([linear, np.where(increasing[..., 1], angular_accel, angular_brake)], axis=-1)
    else:
        limits = np.array([motion['max_acceleration_mps2'], motion['max_angular_acceleration_rps2']])
    if acceleration_limits is not None:
        limits = np.where(v * delta >= 0., acceleration_limits, limits)
    fraction=np.minimum(1.,np.min(limits*dt/np.maximum(abs(delta),1e-15),axis=-1))
    after = v + fraction[..., None] * delta
    return np.where(fraction[..., None] == 1., target, after) if directional else after


def advance(pose,velocity,dt):
    pose=np.asarray(pose);value=np.asarray(velocity,float);v,w=value[...,0],value[...,1]
    angle=w*dt;heading=pose[...,2]+angle/2
    length=v*dt*np.sinc(angle/(2*np.pi))
    return pose+np.stack([length*np.cos(heading),length*np.sin(heading),angle],axis=-1)


def sample_trajectory(points,times):
    """Vectorized piecewise-SE(2) samples and body rates, without extrapolation."""
    from navigation.planning.motion import twists
    points=np.asarray(points,float);times=np.atleast_1d(times).astype(float)
    durations=np.diff(points[:,0]);rates=twists(points[:,1:],durations)
    clipped=np.clip(times,points[0,0],points[-1,0])
    index=np.clip(np.searchsorted(points[:,0],clipped,side='right')-1,0,len(points)-2)
    elapsed=clipped-points[index,0];rate=rates[index];angle=rate[:,2]*elapsed
    A=elapsed*np.sinc(angle/np.pi);B=elapsed*angle/2*np.sinc(angle/(2*np.pi))**2
    local=np.c_[A*rate[:,0]-B*rate[:,1],B*rate[:,0]+A*rate[:,1]]
    pose=points[index,1:].copy();c,s=np.cos(pose[:,2]),np.sin(pose[:,2])
    pose[:,:2]+=np.c_[c*local[:,0]-s*local[:,1],s*local[:,0]+c*local[:,1]];pose[:,2]+=angle
    return pose,rate


def ramp_path(pose,velocity,target,motion,duration,dt=.1,*,timed=False,acceleration_limits=None):
    """Piecewise midpoint integration of bounded acceleration to a velocity target."""
    poses=[np.asarray(pose,float)];velocity=np.asarray(velocity,float)
    n=max(1,int(np.ceil(duration/dt)))
    for step in np.full(n,duration/n):
        after=velocity_step(velocity,target,motion,step,acceleration_limits=acceleration_limits)
        poses.append(advance(poses[-1],(velocity+after)/2,step));velocity=after
    return (np.c_[np.linspace(0,duration,n+1),poses] if timed else np.asarray(poses)),velocity
