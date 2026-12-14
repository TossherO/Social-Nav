"""Synthetic poses, grid snapshots, people and camera measurements."""

import numpy as np

from perception.environment.layers import GridSnapshot


def pose(stamp, *, health=0, session='front', generation=0):
    return dict(stamp_s=stamp,frame_id='odom',session_id=session,generation=generation,
                source='fast_lio',health=health,reason='' if health == 0 else 'invalid',
                position=[stamp,0,0],quaternion_xyzw=[0,0,0,1],map_revision=0)


def match(stamp, *, health=0, generation=0):
    return dict(pose(stamp,health=health,session='map',generation=generation),
                has_map_pose=health == 0,map_frame='map',map_position=[stamp+20,0,0],
                map_quaternion_xyzw=[0,0,0,1],map_revision=4)


def snapshot():
    occupancy=np.array([[-1,-1,100],[-1,0,100],[-1,0,0]],np.int8)
    return GridSnapshot(dict(snapshot_id='local:0:1',session_id='local',generation=0,frame_id='odom',
        stamp_s=10.,geometry_status='OBSERVED',world_from_lidar=np.eye(4).tolist(),
        origin_xy=[-1,-1],resolution=1.,shape=[3,3]),
        dict(occupancy=occupancy,ground_z=np.zeros((3,3)),clearance=np.zeros((3,3)),
             coverage=np.ones((3,3)),last_observed=np.full((3,3),10.),unknown_distance=np.zeros((3,3))))


def observation(stamp):
    return dict(stamp_s=stamp, observation_id='people:'+str(stamp), input_fingerprint='synthetic',
        frame_id='odom', health='valid', clock_domain='synthetic',
        localization_binding=dict(session_id='local', generation=0, frame_id='odom'),
        tracks=[dict(box=[1.5, 0, 0, 1.2, 1.2, 1.8, 0, .99], state='observed', confirmed=True,
                     hits=5, last_observed_stamp_s=stamp)])


def wire_grid_layers(message, layers):
    """Both regular genpy and numpy_msg accept these optional empty array values."""
    from perception.environment.navigation import NAVIGATION_DTYPES
    from perception.environment.scene import HISTORY_DTYPES, DYNAMIC_DTYPES, GROUND_DTYPES, GRID_EVIDENCE_DTYPES
    for name,dtype in dict(HISTORY_DTYPES,**DYNAMIC_DTYPES,**GROUND_DTYPES,**NAVIGATION_DTYPES,
                           **GRID_EVIDENCE_DTYPES).items():
        if hasattr(message,name):setattr(message,name,b'' if dtype in (bool,np.uint8) else np.empty(0,dtype))
    for name,values in layers.items():
        if not hasattr(message,name):raise ValueError('Grid message cannot preserve layer '+name)
        setattr(message,name,values.tobytes() if values.dtype in (bool,np.uint8) else values.ravel())


def person(stamp=9.9):
    return dict(stamp_s=stamp,clock_domain='synthetic',health='valid',frame_id='odom',
        localization_binding=dict(session_id='local',generation=0,frame_id='odom'),
        observation_id='detector/9.9',session_id='tracker_session',generation=7,sequence_id='replay',
        pose_stamp_s=stamp-.02,world_from_lidar=np.eye(4).tolist(),input_fingerprint='cloud_binding',
        detection_frame_id='rslidar',detections=[],tracks=[],velocity_semantics='world_motion',covariance_order=[])


def rgb(stamp=9.95):
    return dict(stamp_s=stamp,frame_id='camera_optical',pixels=np.zeros((20,30,3),np.uint8),
                reference=dict(kind='synthetic',topic='/camera/color/image_raw'))
