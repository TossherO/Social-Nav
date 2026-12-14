"""Synthetic camera geometry and pedestrian observations."""

import numpy as np


CAMERA = dict(K=[320.,0.,320.,0.,320.,240.,0.,0.,1.],D=[0.]*5,
              width=640,height=480,distortion_model='plumb_bob')
TRANSFORM = np.array([[0.,-1.,0.,0.],[0.,0.,-1.,0.],[1.,0.,0.,0.],[0.,0.,0.,1.]])


def observation(stamp=1.0):
    box = [3, 0, 0, .6, .5, 1.7, 0, .9]
    track = dict(track_id='session:scene:1:7', lifecycle_generation=1, box=box.copy(),
                 state='observed', confirmed=True, velocity_xyz_mps=None)
    return dict(stamp_s=stamp, session_id='session', sequence_id='scene', generation=1,
                frame_id='odom', detection_frame_id='rslidar', health='valid',
                world_from_lidar=np.eye(4).tolist(), detections=[box], tracks=[track],
                pose_source='stationary_assumption')
