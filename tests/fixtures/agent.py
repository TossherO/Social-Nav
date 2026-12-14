"""Agent tools, scripted navigation feedback and synthetic camera images."""

import copy
import hashlib
import io
import json
from unittest.mock import patch

import numpy as np
from PIL import Image

from decision.agent.core.model import Model
from decision.agent.core.route import record_route_visit
from decision.agent.passage_site import (
    NORTH_DOOR_ID, NORTH_DOOR_LOCALIZATION_MAP_ID, NORTH_DOOR_MAP_SNAPSHOT_ID, RIDGE_ID,
)
from decision.agent.tools.framework import Reply
from decision.agent.tools.observations import Observation
from decision.agent.tools.places import Catalog
from perception.environment.context import fingerprint


def action(tool, **arguments):
    return dict(tool=tool, arguments=arguments)


def reply(tool, **arguments):
    return Reply.fixture(action(tool,**arguments))


def point_goal(target):
    return dict(goal_id=target,kind='point',target_id=target,description='Synthetic task requirement: '+target)


def query_map(session):
    """Explicit synthetic map input, unrelated to any real navigation result."""
    from decision.agent.tools.spatial import compact_map_layout
    from perception.environment.layers import GridSnapshot
    if not hasattr(session.navigation,'spatial_inputs'):
        session.navigation.spatial_inputs=lambda:dict(global_grid=GridSnapshot(
            dict(frame_id=session.catalog.value['frame_id'],shape=[100,140],resolution=.1,origin_xy=[0.,0.],snapshot_id='unit-static'),
            dict(occupancy=np.zeros((100,140),np.int8))),scene=None,
            pose=(session.navigation.snapshot().get('origin_pose') if session.navigation.snapshot().get('origin_frame_id')==session.catalog.value['frame_id']
                  else session.navigation.snapshot().get('pose') if session.navigation.snapshot().get('frame_id')==session.catalog.value['frame_id'] else None),
            stamp_s=session.navigation.snapshot()['stamp_s'],clock_domain=session.navigation.clock_domain)
    # State tests need valid map IDs and geometry. Pixel-level tests call the
    # tool directly at deployment resolution.
    with patch('decision.agent.tools.spatial.compact_map_layout',
               lambda bounds, *, max_edge: compact_map_layout(bounds, max_edge=256)):
        session.call('query_map')
    return session.spatial_view.record['view_id']


def navigate(session, target):
    """Explicit unit-fixture decisions using the production continuous-pose API."""
    if not session.task_goals.goals:
        session.call('record_task',goals=[point_goal(target)])
    query_map(session)
    return session.call('navigate',goal_id=target,pose=session.catalog.places[target]['pose'],
                        view_id=session.spatial_view.record['view_id'],orientation_source='autonomous')


class ScriptedFeedback:
    """Explicit unit test double; never used by the CLI or physics evaluation."""
    scope = clock_domain = 'simulation'

    def __init__(self):
        self.t = 0.
        self.state = dict(status='idle', handle=None, stamp_s=10., scope=self.scope, clock_domain=self.clock_domain,
                          session_id='unit', generation=0, frame_id='sim_odom', stopped=True, collision=False,
                          pose=[4.,4.,0.],source='synthetic_differential_drive_plant', execution_feedback=True)

    def snapshot(self):
        return copy.deepcopy(self.state)

    def tick(self):
        self.t += .1
        self.state['stamp_s'] = 10+self.t
        return self.snapshot()

    def check_route(self, place):
        return dict(reference_found=True, status='path_found', reason=None)

    def start(self, place, handle):
        self.target_pose = copy.deepcopy(place['pose'])
        self.state.update(status='running', handle=copy.deepcopy(handle), stopped=False)
        return dict(accepted=True, handle=copy.deepcopy(handle), execution_feedback=False)

    def cancel(self, handle):
        if handle != self.state['handle']:
            raise ValueError('wrong call')
        self.state['status'] = 'stopping'

    def arrive(self):
        handle = self.state['handle']
        self.state.update(status='arrived', pose=copy.deepcopy(self.target_pose), stopped=True, goal=dict(task_completed=True,
                          task_id=handle['task_id'], goal_revision=handle['goal_revision']))

    def stopped(self):
        self.state.update(status='stopped', stopped=True)


def stitched_catalog(base):
    door = dict(place_id=NORTH_DOOR_ID, name='北门', reference='base_link',
                status='manual_annotation', pose=[8.36, 16.37])
    dining = dict(place_id='p-02-3', name='食堂门', reference='base_link',
                  status='manual_annotation', pose=[-13.74, 64.21])
    ridge = dict(region_id=RIDGE_ID, name='地面凸起',
                 polygon=[[6.1581, 50.53929], [7.85956, 51.36217], [7.74636, 51.59623], [6.0449, 50.77335]])
    junction = dict(region_id='a-04-1', name='路口1', polygon=[[5., 49.], [9., 49.], [9., 52.], [5., 52.]])
    return Catalog(dict(base.value, places=[door, dining], regions=[ridge, junction], floor_id='floor1', frame_id='map',
                        scope='development_prior', map_snapshot_id=NORTH_DOOR_MAP_SNAPSHOT_ID,
                        localization_map_id=NORTH_DOOR_LOCALIZATION_MAP_ID))


def unit_rgb(nav, stamp=None):
    stamp = nav.state['stamp_s'] if stamp is None else stamp
    pixels = np.zeros((12,16,3),np.uint8)
    buffer = io.BytesIO();Image.fromarray(pixels).save(buffer,format='PNG')
    image = buffer.getvalue()
    r = dict(observation_id='unit-rgb-'+str(stamp),stamp_s=stamp,clock_domain=nav.clock_domain,
        local_identity=[nav.state[k] for k in ('session_id','generation','frame_id')],
        scene_binding='unit-scene',localization_status='valid',base_pose=nav.state['pose'],map_base_pose=None,
        pose_reference='base_link',geometry_reference='synthetic_fixture',map_binding=None,
        geometry=dict(status='valid',stamp_s=stamp),people=dict(status='missing',count=None),
        scope='synthetic_visual_input_not_accuracy_evidence',
        rgb=dict(status='valid',stamp_s=stamp-.05,age_s=.05,encoded_sha256=hashlib.sha256(image).hexdigest(),
                 pixel_sha256=hashlib.sha256(pixels.tobytes()).hexdigest(),shape=list(pixels.shape)),source={'kind':'unit_fixture'})
    r['input_fingerprint'] = fingerprint(r)
    return Observation(r,image).verify()


class RouteFeedback(ScriptedFeedback):
    def start_route(self,place,handle):
        self.handle=copy.deepcopy(handle)
        self.route=copy.deepcopy(place['route'])
        self.visits=[]
        self.points=iter(self.route['waypoints'])
        self.final_yaw=place['route']['final_yaw']
        self.start_stamp=None
        self.state.update(handle=copy.deepcopy(handle),status='running',stopped=False,goal=None,
                          route_count=len(self.route['waypoints']),route_index=0,route_visits=[],route_start_stamp_s=None,
                          planning_observation=None)
        return dict(accepted=True,handle=copy.deepcopy(handle))

    def tick(self):
        self.t+=.11;self.state['stamp_s']=10+self.t
        self.state.update(stop_measurement_stamp_s=self.state['stamp_s'],localization_status='valid')
        if self.state['status']=='running':
            point=next(self.points,None)
            if point is None:
                self.state.update(status='arrived',stopped=True,goal=dict(task_completed=True,
                    task_id=self.handle['task_id'],goal_revision=self.handle['goal_revision']))
            else:
                self.state['pose']=[*point,self.final_yaw or 0.]
                measured=dict(self.state,origin_pose=self.state['pose'],origin_frame_id='sim_odom',
                              origin_stamp_s=self.state['stamp_s'])
                record_route_visit(self.route,self.visits,self.handle,measured,len(self.visits),.2)
                self.state['route_visits']=copy.deepcopy(self.visits)
                self.state['route_index']=min(len(self.visits),len(self.route['waypoints'])-1)
                if self.start_stamp is None:self.start_stamp=self.state['stamp_s']
                self.state['route_start_stamp_s']=self.start_stamp
        return self.snapshot()


def wire(calls=None, text=None, fragments=None):
    chunks = fragments or [dict(content=text,tool_calls=[] if calls is None else
                               [dict(call,index=i) for i,call in enumerate(calls)])]
    finish = 'tool_calls' if calls else 'stop'
    values = [dict(model=Model.model,choices=[dict(delta=chunk,finish_reason=None)]) for chunk in chunks]
    values += [dict(model=Model.model,choices=[dict(delta={},finish_reason=finish)]),
               dict(choices=[],usage=dict(prompt_tokens=100,completion_tokens=20))]
    return ''.join('data: '+json.dumps(value)+'\n\n' for value in values)+'data: [DONE]\n\n'


def follow_goal(goal_id):
    return dict(goal_id=goal_id, kind='skill', stage_type='follow', target_id='',
                description='跟随目标直到指定地点')
