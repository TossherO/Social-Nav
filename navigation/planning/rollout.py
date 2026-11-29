"""Ordered reference actions and projection onto a single action."""
import numpy as np
from .footprint import wrap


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
        progress=np.clip(np.sign(direction)*wrap(pose[2]-path[0,2]),0.,arc[-1])
        i=min(int(np.searchsorted(arc,progress,side='right')-1),len(length)-1)
        fraction=(progress-arc[i])/length[i]
    else:
        length=np.linalg.norm(delta,axis=1)
        arc=np.r_[0.,np.cumsum(length)]
        lower=np.clip(lower,0.,arc[-1]);upper=np.clip(upper,lower,arc[-1])
        minimum=np.clip((lower-arc[:-1])/length,0.,1.)
        maximum=np.clip((upper-arc[:-1])/length,0.,1.)
        fractions=np.clip(np.sum((pose[:2]-path[:-1,:2])*delta,axis=1)/length**2,minimum,maximum)
        distance=np.linalg.norm(path[:-1,:2]+fractions[:,None]*delta-pose[:2],axis=1)
        yaw=path[:-1,2]+fractions*turns
        valid=(arc[:-1]<=upper)&(arc[1:]>=lower)
        i=int(np.argmin(np.where(valid,distance+.05*abs(wrap(yaw-pose[2])),np.inf)))
        fraction=fractions[i]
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


def segments(reference):
    delta=np.diff(reference[:,:2],axis=0);length=np.linalg.norm(delta,axis=1);keep=length>1e-7
    return reference[:-1,:2][keep],delta[keep],length[keep],np.r_[0.,np.cumsum(length[keep])]


def project_progress(xy,reference,prepared=None):
    a,delta,length,arc=segments(reference) if prepared is None else prepared
    if not len(length):return None
    fraction=np.clip(np.sum((xy[:,None]-a)*delta,axis=2)/length**2,0,1)
    distance=np.linalg.norm(xy[:,None]-a-fraction[:,:,None]*delta,axis=2)
    index=np.argmin(distance,axis=1);rows=np.arange(len(xy))
    return arc[index]+fraction[rows,index]*length[index],distance[rows,index],float(arc[-1])
