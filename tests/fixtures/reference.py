"""Recorded routes and planning worker inputs."""

import numpy as np

from tests.fixtures import POSE_SEARCH_LIBRARY
from tests.fixtures.navigation import bundle, dwa_inputs


def reference():
    return dict(route_id='demo',source='explicit_synthetic_route',anchors=dict(door=dict(
        map_id='map-a',map_frame='map',map_from_anchor=np.eye(3).tolist(),source='synthetic_portal')),
        segments=[dict(segment_id='inside',mode='mapped',floor_id='f1',map_id='map-a',frame_id='map',
                       points_xy=[[2,2],[5,2]],source='synthetic'),
                  dict(segment_id='outside',mode='local',floor_id='f1',anchor_id='door',
                       points_xy=[[2,2],[5,2]],source='synthetic'),
                  dict(segment_id='lift',mode='transition',from_floor='f1',to_floor='f2',
                       confirmation_source='external_confirmed_floor',source='synthetic')])


def reference_fixture():
    fixture = dwa_inputs()
    fixture.cfg['pose_search']['native_library'] = str(POSE_SEARCH_LIBRARY)
    fixture.scene = bundle()
    return fixture
