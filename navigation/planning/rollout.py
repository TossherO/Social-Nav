"""Ordered reference actions and projection onto a single action."""
import numpy as np
from numba import njit
from navigation.kinematics import advance
from .footprint import wrap
from .motion import twists


def distinct_reference_indices(poses):
    """Map action poses to indices in the original reference payload."""
    poses=np.asarray(poses,float)
    if poses.ndim!=2 or poses.shape[1]!=3 or not len(poses) or not np.isfinite(poses).all():
        raise ValueError('invalid_reference_path')
    length=np.linalg.norm(np.diff(poses[:,:2],axis=0),axis=1)
    turns=wrap(np.diff(poses[:,2]))
    return np.flatnonzero(np.r_[True,(length>1e-7)|(abs(turns)>1e-7)])


def reference_actions(poses):
    """Return distinct poses and edge directions with stop points between actions."""
    poses=np.asarray(poses,float)
    poses=poses[distinct_reference_indices(poses)]
    delta=np.diff(poses[:,:2],axis=0)
    turns=wrap(np.diff(poses[:,2]))
    middle=poses[:-1,2]+turns/2
    moving=np.linalg.norm(delta,axis=1)>1e-7
    gear=np.where(np.sum(delta*np.c_[np.cos(middle),np.sin(middle)],axis=1)<0,-1,1)
    direction=np.where(moving,gear,np.where(turns<0,-2,2))
    cuts=[0];accumulated=0.
    for i,action in enumerate(direction):
        rotating=abs(action)==2
        if i and (action!=direction[i-1] or rotating and accumulated+abs(turns[i])>np.pi/2):
            cuts.append(i);accumulated=0.
        if rotating:accumulated+=abs(turns[i])
    cuts.append(len(direction))
    return poses,direction,np.asarray(cuts)


def project_action(pose,path,direction,*,lower=0.,upper=np.inf):
    """Return edge, fraction, action progress, and projected pose in route order."""
    delta=np.diff(path[:,:2],axis=0)
    turns=wrap(np.diff(path[:,2]))
    if abs(direction)==2:
        length=abs(turns)
        arc=np.r_[0.,np.cumsum(length)]
        angle=np.sign(direction)*wrap(pose[2]-path[0,2])
        # Unwrap around the confirmed progress, including a small overshoot
        # of a single 180-degree edge. A fresh turn still starts at zero.
        progress=np.clip(lower+wrap(angle-lower),0.,arc[-1]) if lower else np.clip(angle,0.,arc[-1])
        i=min(int(np.searchsorted(arc,progress,side='right')-1),len(length)-1)
        fraction=(progress-arc[i])/length[i]
    else:
        length=np.linalg.norm(delta,axis=1)
        arc=np.r_[0.,np.cumsum(length)]
        lower=np.clip(lower,0.,arc[-1]);upper=np.clip(upper,lower,arc[-1])
        # Keep the edges touching either bound, including at an exact vertex.
        first=max(0,int(np.searchsorted(arc,lower,side='left'))-1)
        end=min(len(length),int(np.searchsorted(arc,upper,side='right')))
        edges=slice(first,end)
        origins=path[first:end];lengths=length[edges];starts=arc[first:end]
        minimum=np.clip((lower-starts)/lengths,0.,1.)
        maximum=np.clip((upper-starts)/lengths,0.,1.)
        offsets=pose[:2]-origins[:,:2]
        fractions=np.clip(np.sum(offsets*delta[edges],axis=1)/lengths**2,minimum,maximum)
        distance=np.linalg.norm(origins[:,:2]+fractions[:,None]*delta[edges]-pose[:2],axis=1)
        yaw=origins[:,2]+fractions*turns[edges]
        nearest=int(np.argmin(distance+.05*abs(wrap(yaw-pose[2]))))
        i=first+nearest
        fraction=fractions[nearest]
        progress=arc[i]+fraction*length[i]
    target=path[i]+fraction*np.r_[delta[i],turns[i]]
    return i,float(fraction),float(progress),target


def shared_suffix(previous,current):
    """Count consecutive identical endpoint poses from the end of two routes."""
    count=min(len(previous),len(current))
    if not count:return 0
    difference=previous[-count:]-current[-count:]
    same=(np.linalg.norm(difference[:,:2],axis=1)<1e-6)&(abs(wrap(difference[:,2]))<1e-6)
    mismatch=np.flatnonzero(~same)
    return count if not len(mismatch) else count-1-int(mismatch[-1])


def verified_translation_tail(poses, index, pose):
    """Project onto a confirmed translation edge and keep its arc and later actions."""
    poses=np.asarray(poses,dtype=float)
    tail=poses[index:]
    if len(tail)<2:return None
    following=1
    if np.linalg.norm(tail[1,:2]-tail[0,:2])<=1e-7 and abs(wrap(tail[1,2]-tail[0,2]))<=1e-7:
        indices=distinct_reference_indices(tail)
        if len(indices)<2:return None
        following=indices[1]
    delta=tail[following,:2]-tail[0,:2]
    length_sq=delta@delta
    if length_sq<1e-14:return None
    origin=tail[0]
    travel,lateral,turn=twists(tail[[0,following]],1.)[0]
    if abs(lateral)>1e-6 or abs(travel)<1e-7:return None
    offset=np.asarray(pose[:2])-origin[:2]
    if abs(turn)>1e-8:
        c,s=np.cos(origin[2]),np.sin(origin[2])
        forward=c*offset[0]+s*offset[1]
        sideways=-s*offset[0]+c*offset[1]
        curvature=turn/travel
        # Express the pose relative to the arc center in the edge's start frame.
        fraction=np.arctan2(curvature*forward,1.-curvature*sideways)/turn
        if not 0.<=fraction<=1.:
            # Outside the arc the nearest point is one of the two endpoints.
            end_offset=offset-delta
            fraction=float(end_offset@end_offset<offset@offset)
    else:
        fraction=np.clip(offset@delta/length_sq,0.,1.)
    projected=advance(origin,(travel,turn),fraction)
    if np.linalg.norm(projected[:2]-pose[:2])>.25 or abs(wrap(projected[2]-pose[2]))>.4:
        return None
    # Leave the final edge until the controller confirms the next action.
    if fraction<=0. or (1.-fraction)*np.sqrt(length_sq)<=1e-7:return tail
    return np.vstack((projected,tail[following:]))


def segments(reference):
    delta=np.diff(reference[:,:2],axis=0);length=np.linalg.norm(delta,axis=1);keep=length>1e-7
    return reference[:-1,:2][keep],delta[keep],length[keep],np.r_[0.,np.cumsum(length[keep])]


def project_progress(xy,reference,prepared=None):
    a,delta,length,arc=segments(reference) if prepared is None else prepared
    if not len(length):return None
    progress, distance = _project_progress(xy, a, delta, length, arc)
    return progress, distance, float(arc[-1])


@njit(cache=True, nogil=True)
def _project_progress(xy, origins, delta, lengths, arc):
    progress = np.empty(len(xy))
    distance = np.empty(len(xy))
    squared_lengths = lengths * lengths
    for i in range(len(xy)):
        progress[i], distance[i] = project_point(xy[i, 0], xy[i, 1], origins, delta, lengths, arc, squared_lengths)
    return progress, distance


@njit(cache=True, inline='always')
def project_point(px, py, origins, delta, lengths, arc, squared_lengths):
    nearest = np.inf
    along = 0.
    for j in range(len(lengths)):
        x, y = px - origins[j, 0], py - origins[j, 1]
        dx, dy = delta[j, 0], delta[j, 1]
        fraction = min(1., max(0., (x * dx + y * dy) / squared_lengths[j]))
        x -= fraction * dx
        y -= fraction * dy
        separation = np.sqrt(x * x + y * y)
        if separation < nearest:
            nearest = separation
            along = arc[j] + fraction * lengths[j]
    return along, nearest


def warm_progress_projection():
    path = np.array([[0., 0., 0.], [1., 0., 0.]])
    # Rollout slices and dense scores use strided and contiguous point arrays.
    project_progress(path[:, :2], path)
    project_progress(path[:, :2].copy(), path)
