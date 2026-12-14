"""Synthetic surveys and scan updates for the flat mapper."""

from types import SimpleNamespace

import numpy as np

from perception.environment.flat_map import FlatPrior
from perception.environment.layers import GridSnapshot


def flat_asset(*, future=False, ramp=False, edit=None, width=40):
    shape = (40,width)
    cells = np.zeros(shape,np.int8)
    cells[20,25] = 100
    cells[20,31] = -1
    ground = np.zeros(shape,np.float32)
    if ramp:
        ground[:,28:] = np.arange(width-28)*.042
    manual = np.zeros(shape,bool)
    manual[20,24] = True
    dates = np.full(shape,100. if future else 1.)
    dates[manual] = np.nan
    layers = dict(occupancy=cells, ground_z=ground, ground_support=np.ones(shape,bool),
                  manual_edit=manual, assumed_free=manual, last_observed=dates,
                  ground_estimated=np.zeros(shape,bool))
    if edit is not None:
        edit(layers)
    snapshot = GridSnapshot(
        dict(frame_id='map', map_id='floor', snapshot_id='static', origin_xy=[-2.,-2.], resolution=.1),
        layers).with_immutable_layers()
    return SimpleNamespace(snapshot=snapshot, flat_prior=FlatPrior.prepare(snapshot),
                           manifest=dict(snapshot_id='static', layers_sha256='map_layers'))


def update(engine, t, points=(), *, origins=None, valid=True, generation=0, people=None, sensor_x=0.):
    pose = np.eye(4)
    pose[:3,3] = [sensor_x,0.,1.]
    association = dict(
        valid=valid, status='PRIOR_ASSOCIATED' if valid else 'LOCAL_ONLY',
        stamp_s=t, measurement_stamp_s=t-.05, map_id='floor', map_frame='map',
        map_from_local=np.eye(4).tolist(), local_session_id='scan', local_generation=generation,
        association_session='match', association_generation=generation, map_revision='floor_1',
        local_frame='odom')
    return engine.update(np.asarray(points,np.float32).reshape(-1,3),pose,t,('scan',generation),
                         frame='odom',association=association,ray_origins=origins,
                         observation_id=f'scan:{t}',stamp_ns=round(t*1e9),people=people,
                         localization_source='roll_fast_lio', sensor_frame='lidar', clock_domain='runtime_live')


def person_scan(stamp, x):
    pose = np.eye(4)
    pose[2, 3] = 1.
    return dict(observation_id=f'scan:{stamp}', input_fingerprint=f'people:{stamp}',
                stamp_s=stamp, stamp_ns=round(stamp*1e9), clock_domain='runtime_live',
                frame_id='odom', detection_frame_id='lidar', session_id='tracker', generation=3, sequence_id='bag',
                covariance_order=[], velocity_semantics='world_motion',
                health='valid', pose_health='valid', pose_stamp_s=stamp, world_from_lidar=pose.tolist(),
                localization_binding=dict(session_id='scan',generation=0,frame_id='odom',source='roll_fast_lio'),
                detections=[[x,.05,-.12,.54,.34,1.4,0.,.9]],
                tracks=[dict(track_id='one',box=[x,.05,.88,.54,.34,1.4,0.,.9], detection_index=0,
                             state='observed',confirmed=True,hits=4,last_observed_stamp_s=stamp)])
