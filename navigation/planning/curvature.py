"""Exact-endpoint circle/straight/circle and three-circle connections.

Common tangents and equal-radius circle intersections supply forward Dubins
families. Free final heading is sampled; mixed forward/reverse words are not
enumerated. Collision and motion limits are checked by each consumer.
"""
import numpy as np
from navigation.kinematics import minimum_turning_radius,motion_rates,turning_residual
from .motion import twists
from .footprint import wrap,compact_poses
from .rollout import project_action,reference_actions


def motion_valid(poses,policy):
    rates=twists(np.asarray(poses),np.ones(len(poses)-1))
    return bool(np.max(abs(rates[:,1]),initial=0.)<=1e-6 and
        np.min(turning_residual(rates[:,[0,2]],policy),initial=0.)>=-1e-7 and
        (policy['allow_reverse'] or np.min(rates[:,0],initial=0.)>=-1e-7))


def _sample_connection(start,goal,heading,segments,step,offset):
    pose=start.copy();pieces=[pose[None,:].copy()]
    for curvature,distance in segments:
        if distance<1e-9:continue
        n=max(1,int(np.ceil(max(distance/step,abs(curvature*distance)/.1))))
        travel=np.arange(1,n+1)*distance/n;angle=curvature*travel
        chord=travel*np.sinc(angle/(2*np.pi));yaw=pose[2]+angle/2
        piece=pose+np.c_[chord*np.cos(yaw),chord*np.sin(yaw),angle]
        pieces.append(piece);pose=piece[-1]
    poses=np.vstack(pieces);poses[:,2]-=offset
    if len(poses)==1:poses=np.vstack([poses,poses])
    if np.linalg.norm(poses[-1,:2]-goal[:2])>1e-6 or abs(wrap(poses[-1,2]-heading+offset))>1e-6:
        raise RuntimeError('Invalid constant-curvature endpoint')
    poses[-1,:2]=goal[:2]
    return poses


def terminal_arc(start, goal, position_tol, yaw_tol, policy):
    """Project the goal onto a single signed chord, reserving tracking tolerance."""
    start=np.asarray(start,float)
    delta=np.asarray(goal[:2])-start[:2]
    turn=wrap(goal[2]-start[2])
    if np.linalg.norm(delta)<=position_tol or abs(turn)>np.pi/2:return None
    # A constant-curvature chord bisects the endpoint headings. Pick the
    # nearest such heading, in either gear, inside half the allowed yaw error.
    correction=wrap(2*(np.arctan2(delta[1],delta[0])-start[2])-turn)
    turn+=np.clip(correction,-yaw_tol/2,yaw_tol/2)
    middle=start[2]+turn/2
    axis=np.array([np.cos(middle),np.sin(middle)])
    chord=delta@axis
    if abs(chord)<1e-6 or np.linalg.norm(delta-chord*axis)>.9*position_tol:return None
    travel=chord/np.sinc(turn/(2*np.pi))
    # This shortcut assumes continuous travel. Reject it if even the slowest
    # effective translation would need more yaw rate than the drive can send.
    floors=policy.get('minimum_command_speeds', {})
    floor=floors.get('forward_mps' if travel>0 else 'reverse_mps',0.)
    if floor and abs(turn)*floor>abs(travel)*policy['max_angular_rps']:
        return None
    fraction=np.linspace(0.,1.,1+max(1,int(np.ceil(max(abs(travel)/.1,abs(turn)/.1)))))
    angle=fraction*turn
    length=travel*fraction*np.sinc(angle/(2*np.pi))
    yaw=start[2]+angle/2
    return start+np.c_[length*np.cos(yaw),length*np.sin(yaw),angle]


def docking_time(path, policy):
    """Compare stop-to-stop maneuvers, independent of path sampling density."""
    poses, action, _ = reference_actions(path)
    if not len(action):
        return 0.
    rates = motion_rates(policy)
    def duration(distance, speed, accel, brake):
        ramp = .5 * (1. / accel + 1. / brake)
        if distance <= ramp * speed**2:
            return 2. * np.sqrt(distance * ramp)
        return distance / speed + ramp * speed

    angle = abs(wrap(np.diff(poses[:, 2])))
    travel = np.linalg.norm(np.diff(poses[:, :2], axis=0), axis=1) / np.sinc(angle / (2 * np.pi))
    # A continuous pivot may span several controller sections. Only a real
    # change of action requires braking and restarting.
    cuts = np.r_[0, np.flatnonzero(np.diff(action)) + 1, len(action)]
    total = 0.
    for lo, hi in zip(cuts, cuts[1:]):
        reverse = action[lo] == -1
        speed = policy['max_reverse_mps' if reverse else 'max_forward_mps']
        linear = duration(travel[lo:hi].sum(), speed, *(rates[2:4] if reverse else rates[:2]))
        angular = duration(angle[lo:hi].sum(), policy['max_angular_rps'], *rates[4:])
        # Coupled translation and steering share time, but tight arcs rarely
        # sustain both axis limits. This is a ranking estimate, not a limit.
        total += np.hypot(linear, angular)
    return total


def docking_paths(start, goal, policy):
    """Reach the exact XY along a tangent arc or a straight, then face the goal."""
    start, goal = np.asarray(start, float), np.asarray(goal, float)
    delta = goal[:2] - start[:2]
    distance = np.linalg.norm(delta)
    if distance < 1e-6:
        return
    bearing = np.arctan2(delta[1], delta[0])
    for gear in ((1, -1) if policy['allow_reverse'] else (1,)):
        heading = bearing if gear == 1 else bearing + np.pi
        turn = wrap(heading - start[2])
        if abs(turn) < np.pi / 4:
            # A circular arc turns twice the angle to the chord.
            angle = 2. * turn
            travel = distance / np.sinc(angle / (2 * np.pi))
            offset = np.pi if gear < 0 else 0.
            path = _sample_connection(start + [0., 0., offset], goal, start[2] + offset + angle,
                                      [(angle / travel, travel)], .1, offset)
            yield compact_poses(np.vstack((path, goal)))
        if abs(turn) > 1e-6:
            yield compact_poses([start, [*start[:2], heading], [*goal[:2], heading], goal])


def connections(start,goal,radius,step=.15,*,reverse=False):
    """Yield exact-endpoint arc paths in increasing length, without pose snapping."""
    start=np.asarray(start,float);goal=np.asarray(goal,float)
    offset=np.pi if reverse else 0.;a=start.copy();a[2]+=offset
    headings=[goal[2]+offset] if len(goal)==3 else list(dict.fromkeys([
        np.arctan2(*(goal[:2]-start[:2])[::-1]),a[2],*np.arange(16)*np.pi/8]))
    candidates=[]
    def mod(x):
        x=x%(2*np.pi)
        return 0. if min(x,2*np.pi-x)<1e-8 else x
    for heading in headings:
        for first in (-1.,1.):
            c1=a[:2]+first*radius*np.array([-np.sin(a[2]),np.cos(a[2])])
            for last in (-1.,1.):
                c2=goal[:2]+last*radius*np.array([-np.sin(heading),np.cos(heading)])
                delta=c2-c1;distance=np.linalg.norm(delta)
                if distance<1e-8:
                    if first!=last:continue
                    segments=[(first/radius,radius*mod(first*(heading-a[2])))]
                else:
                    sine=(last-first)*radius/distance
                    if abs(sine)>1.+1e-10:continue
                    tangent=np.arctan2(delta[1],delta[0])-np.arcsin(np.clip(sine,-1.,1.))
                    segments=[(first/radius,radius*mod(first*(tangent-a[2]))),
                        (0.,np.sqrt(max(0.,distance**2-((last-first)*radius)**2))),
                        (last/radius,radius*mod(last*(heading-tangent)))]
                candidates.append((sum(length for _,length in segments),segments,heading))
        for sign in (-1.,1.):
            c1=a[:2]+sign*radius*np.array([-np.sin(a[2]),np.cos(a[2])])
            c3=goal[:2]+sign*radius*np.array([-np.sin(heading),np.cos(heading)])
            delta=c3-c1;distance=np.linalg.norm(delta)
            if not 1e-8<distance<=4*radius:continue
            normal=np.array([-delta[1],delta[0]])/distance
            height=np.sqrt(max(0.,4*radius**2-distance**2/4))
            for side in (-1.,1.):
                c2=(c1+c3)/2+side*normal*height
                p12=(c1+c2)/2;p23=(c2+c3)/2
                yaw12=np.arctan2(*(p12-c1)[::-1])+sign*np.pi/2
                yaw23=np.arctan2(*(p23-c2)[::-1])-sign*np.pi/2
                segments=[(sign/radius,radius*mod(sign*(yaw12-a[2]))),
                    (-sign/radius,radius*mod(-sign*(yaw23-yaw12))),
                    (sign/radius,radius*mod(sign*(heading-yaw23)))]
                candidates.append((sum(length for _,length in segments),segments,heading))
    for length,segments,heading in sorted(candidates,key=lambda item:item[0]):
        yield _sample_connection(a,goal,heading,segments,step,offset),float(length)


def reconnect_paths(start,goal,policy,max_length,*,reverse):
    step=.1
    radius=minimum_turning_radius(policy)
    if radius is None:
        offset=np.pi if reverse else 0.
        a=np.asarray(start,float).copy();a[2]+=offset
        heading=goal[2]+offset;angle=wrap(heading-a[2])
        mid=a[2]+angle/2
        delta=goal[:2]-a[:2];chord=np.linalg.norm(delta)
        if chord>max_length:return
        longitudinal=delta@np.array([np.cos(mid),np.sin(mid)])
        lateral=delta@np.array([-np.sin(mid),np.cos(mid)])
        if longitudinal>1e-8 and abs(lateral)<=1e-9:
            distance=longitudinal/np.sinc(angle/(2*np.pi))
            if distance<=max_length:
                yield _sample_connection(a,goal,heading,[(angle/distance,distance)],step,offset)
        # Sample gentle and tight circles on the scale of the gap to the old route.
        radii=(2*chord,chord/2) if chord>1e-8 else ()
    else:
        radii=(radius,)
    for radius in radii:
        for path,total in connections(start,goal,radius,step,reverse=reverse):
            if total>max_length:break
            yield path


def reference_tails(reference,start,policy,*,preserve_start=False):
    """Retain nearby geometric guidance; consumers must certify actual-start motion."""
    reference,direction,cuts=reference_actions(reference);start=np.asarray(start)
    if not len(direction):return
    if preserve_start:
        for lo,hi in zip(cuts[:-1],cuts[1:]):
            _,_,_,target=project_action(start,reference[lo:hi+1],direction[lo])
            if np.linalg.norm(target[:2]-start[:2])<=.25 and abs(wrap(target[2]-start[2]))<=.4:
                # Only the controller can confirm which stop points have been passed.
                yield reference
                break
        return
    end=cuts[1];action=direction[0]
    i,_,progress,target=project_action(start,reference[:end+1],action)
    if np.linalg.norm(target[:2]-start[:2])>.25 or abs(wrap(target[2]-start[2]))>.4:return
    yield reference[i:]
    if abs(action)==2:
        if np.linalg.norm(reference[0,:2]-start[:2])<1e-6:
            done=np.sign(action)*wrap(start[2]-reference[0,2])
            total=np.sum(abs(wrap(np.diff(reference[:end+1,2]))))
            if -1e-10<=done<total-1e-7:
                candidate=compact_poses(np.vstack([start,reference[i+1:]]))
                if len(candidate)>=2 and motion_valid(candidate,policy):yield candidate
        return
    arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(reference[:end+1,:2],axis=0),axis=1))]
    indices=sorted(set(min(end,int(np.searchsorted(arc,progress+d))) for d in (.2,.5,.8,1.5,2.5)))
    reverse=action<0
    if reverse and not policy['allow_reverse']:return
    for index in indices:
        max_length=1.6*max(.1,arc[index]-progress)+.2
        for path in reconnect_paths(start,reference[index],policy,max_length,reverse=reverse):
            candidate=np.vstack([path,reference[index+1:]])
            if motion_valid(candidate,policy):yield candidate
