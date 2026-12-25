"""Synthetic tracks and scene objects for pedestrian avoidance."""

import numpy as np

from perception.environment.context import fingerprint
from perception.environment.layers import load_config as environment_config
from perception.environment.scene import assemble_scene, people_observation

from tests.fixtures.navigation import grid
from tests.fixtures.scenes import person


def object_scene(tracks, *, background=0):
    initial=tracked_scene(tracks);data=people_observation(initial);raw=initial.geometry
    if background:
        raw = type(raw)(dict(raw.metadata), dict(occupancy=np.full_like(raw.layers['occupancy'], background)))
    raw.metadata['person_objects']=dict(method='tracked_person_circles',stamp_s=10.,
        local_identity=['test',0,'odom'],people_source=data['input_fingerprint'],objects=[
            dict(identity=[data['session_id'],data['generation'],str(t['track_id'])],xy=t['box'][:2],radius_m=.42,points=3)
            for t in tracks])
    return assemble_scene(raw,clock_domain='synthetic',settings=environment_config()['scene'],people=data)


def tracked_scene(tracks,*,stamp=10.,generation=0):
    current=grid(generation=generation);current.metadata['stamp_s']=stamp
    source=person(stamp);source['localization_binding']=dict(session_id='test',generation=generation,frame_id='odom')
    source['tracks']=tracks;source['covariance_order']=['x','y','z','dx','dy','dz','yaw','vx','vy','vz']
    source['input_fingerprint']=fingerprint(tracks)
    return assemble_scene(current,clock_domain='synthetic',settings=environment_config()['scene'],people=source)


def track(x=3.,y=2.,velocity=(0.,0.,0.),id='a',*,stamp=10.):
    return dict(track_id=id,box=[x,y,0.,.4,.4,1.7,.0,.9],confirmed=True,
        velocity_xyz_mps=velocity,covariance=np.zeros(100).tolist(),last_observed_stamp_s=stamp)
