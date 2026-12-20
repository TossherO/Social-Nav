"""T2 target references, candidate observations and tracking frames."""

import base64
import copy
import hashlib
from types import SimpleNamespace

import numpy as np

from decision.agent.tools.observations import Observation
from decision.vlm.t2.target import candidates, reference as visual_reference
from perception.environment.context import fingerprint
from perception.environment.layers import load_config as environment_config
from perception.environment.scene import assemble_scene

from tests.fixtures.decision import observation
from tests.fixtures.navigation import bundle
from tests.fixtures.tracking import track, tracked_scene


def install_reference(inbox,handle,description='red jacket',*,obs=None):
    if obs is None:obs=candidate_observation(10.,mapped=True)
    ref,_,_=visual_reference(obs,0,description,task_id=handle['task_id'],revision=handle['plan_revision'],goal_id=handle['goal_id'])
    state=inbox.agent_state
    current=state.snapshot()['control']
    state.publish_control(dict(request=current['request'],stamp_s=10.,clock_domain='synthetic',feedback={}),
                          map_binding=obs.record['map_binding'])
    frame=SimpleNamespace(source=obs.record,encoded=None,
        materialize=lambda:(obs.record,base64.b64encode(obs.image).decode('ascii')))
    state.offer_follow_frame(frame,None)
    assert state.snapshot(with_image=True,with_follow_candidates=True)['observation']==obs.record
    return ref,obs.record['map_binding']


def scene(stamp, x=4., *, y=2., support=None, state='observed', generation=7, present=True, velocity=(.5,0.,0.)):
    value=track(x,y,velocity,stamp=stamp if support is None else support)
    value.update(state=state,lifecycle_generation=generation)
    return tracked_scene([value] if present else [],stamp=stamp)


def reference(value, task_id='f'):
    row=value.record['people']['data'];raw=row['tracks'][0]
    result=dict(task_id=task_id,scene_binding=value.record['input_fingerprint'],stamp_s=value.record['as_of'],
        rgb_stamp_s=value.record['as_of']-.02,clock_domain=value.record['clock_domain'],
        local_identity=[value.record[k] for k in ('session_id','generation','frame_id')],
        track=dict(identity=[row['session_id'],row['generation'],raw['track_id']],
                   lifecycle_generation=raw['lifecycle_generation'],people_fingerprint=row['input_fingerprint'],
                   people_stamp_s=row['stamp_s'],support_stamp_s=raw['last_observed_stamp_s']))
    result['reference_id']=fingerprint(result)
    return result


def candidate_observation(stamp,track_id='a',*,associated=True,mapped=False):
    row,arrays,_,scene=observation(stamp)
    row['tracks'][0]['track_id']=track_id
    row['input_fingerprint']=fingerprint({k:v for k,v in row.items() if k!='input_fingerprint'})
    if mapped:
        scene.geometry.metadata['association']=copy.deepcopy(bundle().geometry.metadata['association'])
        scene.geometry.metadata['association'].update(stamp_s=stamp,measurement_stamp_s=stamp-.1)
    scene=assemble_scene(scene.geometry,clock_domain='synthetic',people=row,settings=environment_config()['scene'])
    detections=[dict(box=[20.,5.,35.,40.],score=.9,class_id=0)]
    association=dict(status='complete',tracks={track_id+'/g7':dict(status='matched' if associated else 'unmatched',
        rgb_box=[20.,5.,35.,40.],detection_index=0 if associated else None)})
    value=candidates(scene,arrays['rgb'],stamp-.02,detections,association,detector=dict(backend='test'))
    return Observation.from_scene(scene,rgb=dict(pixels=arrays['rgb'],stamp_s=stamp-.02,frame_id='camera'),
                                  follow_candidates=value)


def frame(stamp, *, ambiguous=False, corrupt=False, lost=False, associated=False,
          box=None, position=None, vehicle=None, occupied=None, predicted=False, generation=0,
          missing=False, proposal=None, track_generation=None, competitor=None, competitor_matched=False, wrong_appearance=False,
          rgb_stamp_ns=None, map_id='map-a', velocity=None):
    people, arrays, association, scene = observation(stamp,generation=generation)
    pixels = arrays['rgb']
    pixels[:] = (245, 10, 10)
    if corrupt:
        pixels[:] = (10, 245, 10)
    else:
        if wrong_appearance:
            pixels[:] = (10, 245, 10)
        association['image_input']['raw_rgb_sha256'] = hashlib.sha256(pixels.tobytes()).hexdigest()
    if rgb_stamp_ns is not None:
        association['image_input']['rgb_stamp_ns'] = rgb_stamp_ns
    association['image_input']['camera_frame'] = 'camera'
    box = [20., 5., 40., 45.] if box is None else box
    association.update(detector_identity='synthetic', detections=[dict(box=box, score=.9, class_id=0)])
    association['result']['tracks']['a/g7'].update(detection_index=0, rgb_box=box)
    if ambiguous:
        association['detections'].append(dict(box=[40., 5., 60., 45.], score=.9, class_id=0))
    if lost:
        association['detections'].clear()
        association['result']['tracks']['a/g7'] = dict(status='unmatched')
    if proposal is not None:
        association['result']['tracks']['a/g7'].update(proposal)
    if associated or position is not None or velocity is not None or predicted or missing or track_generation is not None or competitor is not None:
        grid = scene.geometry
        if vehicle is not None:
            pose = np.eye(4)
            pose[:2, 3] = vehicle
            grid.metadata['world_from_lidar'] = pose.tolist()
            people['world_from_lidar'] = pose.tolist()
        if occupied is not None:
            cells = grid.layers['occupancy'].copy()
            cells[occupied] = 100
            grid.layers['occupancy'] = cells
        if associated:
            grid.metadata['association'] = dict(valid=True, map_id=map_id, map_frame='map', local_frame='odom',
                local_session_id='test', local_generation=generation, stamp_s=stamp, measurement_stamp_s=stamp,
                map_from_local=np.eye(4).tolist(), association_session='association', association_generation=0)
        if position is not None:
            people['tracks'][0]['box'][:2] = position
        if velocity is not None:
            people['tracks'][0]['velocity_xyz_mps']=list(velocity)
        if predicted:
            people['tracks'][0].update(state='predicted',last_observed_stamp_s=stamp-.1)
        if track_generation is not None:
            people['tracks'][0]['lifecycle_generation'] = track_generation
            association['result']['tracks'][f'a/g{track_generation}'] = association['result']['tracks'].pop('a/g7')
        if missing:
            people['tracks'].clear()
            association['result']['tracks'].clear()
        if competitor is not None:
            people['tracks'].append(dict(track(*competitor, id='b', stamp=stamp),
                                         lifecycle_generation=7, state='observed'))
            association['result']['tracks']['b/g7'] = (
                dict(status='matched', detection_index=0, rgb_box=box) if competitor_matched else dict(status='unmatched'))
        people['input_fingerprint'] = fingerprint({key: value for key, value in people.items()
                                                    if key != 'input_fingerprint'})
        association['perception_input_fingerprint'] = people['input_fingerprint']
        scene = assemble_scene(grid, clock_domain='synthetic', settings=environment_config()['scene'], people=people)
    return people, arrays, association, scene
