"""Bounded structured T2 requests; scheduling and motion remain with the caller."""
import base64
import copy
import hashlib
import json
import string
import io
from PIL import Image
from interfaces.runtime import rgb_age_s

from perception.environment.context import fingerprint
from ..annotation.rules import digest
from ..project_config import load_config, project_path
from ..vlm_api_common import request_dspark
from .schema import parse_selection, selection_regex


LABELS = string.ascii_uppercase + string.ascii_lowercase


def observation_options(scene, _context):
    """Bind visual assessments to the current observation without issuing a goal."""
    record=scene.record
    value=dict(clock_domain=record['clock_domain'],source_stamp_s=record['as_of'],
               scene_binding=record['input_fingerprint'],
               candidates=[dict(id=index,kind=kind,pose=None)
                           for index,kind in enumerate(('wait','visual_only','lost'))])
    value['binding']=fingerprint(value)
    return value


def _image(payload, *, jpeg_quality=None):
    if not isinstance(payload,(bytes,Image.Image)):
        raise ValueError('Expected a PNG or an RGB canvas')
    if jpeg_quality is not None:
        if type(jpeg_quality) is not int or not 1<=jpeg_quality<=95:
            raise ValueError('JPEG quality must be an integer between 1 and 95')
        image=payload if isinstance(payload,Image.Image) else Image.open(io.BytesIO(payload)).convert('RGB')
        out=io.BytesIO();image.save(out,format='JPEG',quality=jpeg_quality,subsampling=0,optimize=True)
        payload=out.getvalue()
    elif isinstance(payload,Image.Image):
        out=io.BytesIO()
        payload.save(out,format='PNG')
        payload=out.getvalue()
    mime='image/png' if jpeg_quality is None else 'image/jpeg'
    return dict(type='image_url', image_url=dict(
        url='data:'+mime+';base64,' + base64.b64encode(payload).decode('ascii')))



def prepare(window, images, description, observations, *, reference_image=None, reference=None, task=None, jpeg_quality=None):
    """Bind selectable person IDs and visual assessments to the source window."""
    if (not isinstance(window, dict) or window.get('input_fingerprint') !=
            digest({k:v for k,v in window.items() if k != 'input_fingerprint'})):
        raise ValueError('Invalid source window')
    raw=window.get('image_mode')=='raw_rgb_with_separate_bev'
    image_count=6 if raw else 3
    if (not isinstance(description,str) or not description.strip() or
            not isinstance(images,(tuple,list)) or len(images)!=image_count or len(window.get('images',[]))!=image_count):
        raise ValueError('T2 requires a description and three causal images')
    for image,spec in zip(images,window['images']):
        if spec.get('encoding')=='rgb_pixels':
            pixels=(image.tobytes() if isinstance(image,Image.Image) and image.mode=='RGB' and
                    list(image.size)==spec.get('size') else None)
        else:
            pixels=image if isinstance(image,bytes) else None
        if pixels is None or hashlib.sha256(pixels).hexdigest()!=spec.get('sha256'):
            raise ValueError('Image differs from source window')
    if (not isinstance(observations,dict) or observations.get('binding') !=
            fingerprint({k:v for k,v in observations.items() if k!='binding'}) or
            observations.get('clock_domain') != window.get('clock_domain') or
            observations.get('source_stamp_s') != window.get('stamp_s') or
            observations.get('scene_binding', (window.get('scene') or {}).get('input_fingerprint')) !=
            (window.get('scene') or {}).get('input_fingerprint')):
        raise ValueError('Visual assessment options must bind the source observation')
    options=observations.get('candidates')
    if (not isinstance(options,list) or not options or
            not any(v.get('kind')=='wait' for v in options) or
            any(type(v.get('id')) is not int or v.get('kind') not in ('wait','visual_only','lost') or
                v.get('pose') is not None for v in options) or
            len({v['id'] for v in options})!=len(options)):
        raise ValueError('T2 requires distinct visual assessment options including wait')
    ids=window.get('pid_to_track')
    if (not isinstance(ids,dict) or sorted(map(int,ids))!=window['fields']['v'] or
            len(options)>len(LABELS)):
        raise ValueError('Invalid or excessive T2 candidates')
    choices={}
    source=window.get('scene') or {}
    people=(source.get('people') or {}).get('data') or {}
    from navigation.planning.people import stable_identity
    tracks={stable_identity(people,t):t for t in people.get('tracks',[])}
    people_observations={row[0]:row for row in window['fields']['o']}
    for pid in sorted(map(int,ids)):
        identity=ids[str(pid)];track=tracks.get(tuple(identity));row=people_observations.get(pid)
        # A predicted point without an associated RGB person cannot establish
        # visual identity, even though it remains visible on the BEV.
        if (not track or track.get('state')!='observed' or not track.get('confirmed') or
                not row or (not raw and not row[2][-1])):
            continue
        choices['P'+str(pid)]=dict(kind='person',pid=pid,identity=copy.deepcopy(identity),
            lifecycle_generation=track['lifecycle_generation'])
    for index,option in enumerate(options):
        choices[LABELS[index]]=dict(kind='observation',candidate=copy.deepcopy(option))
    user=dict(target_description=description.strip(),people=[label
        for label,value in choices.items() if value['kind']=='person'],
        observation_options={label:value['candidate'] for label,value in choices.items()
                             if value['kind']=='observation'},
        observation_fields=window['fields'])
    content=[]
    if reference_image is not None or reference is not None:
        if (not isinstance(reference_image,bytes) or not isinstance(reference,dict) or
                reference.get('reference_id')!=fingerprint({k:v for k,v in reference.items() if k!='reference_id'}) or
                reference.get('crop_sha256')!=hashlib.sha256(reference_image).hexdigest() or
                reference.get('description')!=description.strip() or
                reference.get('clock_domain')!=window['clock_domain'] or
                type(reference.get('rgb_stamp_s')) not in (int,float) or
                rgb_age_s(window['stamp_s'],reference['rgb_stamp_s'],source.get('stamp_ns'),reference.get('rgb_stamp_ns'))<0):
            raise ValueError('Reference image does not match its causal metadata')
        content.extend([dict(type='text',text='Fixed target reference'),_image(reference_image,jpeg_quality=jpeg_quality)])
    for i,image in enumerate(images):
        label=('Observation '+str(i//2)+(' raw RGB' if i%2==0 else ' independent LiDAR BEV')) if raw else 'Observation '+str(i)
        content.extend([dict(type='text',text=label),_image(image,jpeg_quality=jpeg_quality)])
    content.append(dict(type='text',text=json.dumps(user,ensure_ascii=False,separators=(',',':'))))
    config=load_config()
    prompt_path=config['tasks']['follow']['raw_rgb_prompt' if raw else 'prompt']
    prompt=project_path(prompt_path).read_text(encoding='utf-8').rstrip('\n')
    body=dict(model=config['model']['served_name'],
        messages=[dict(role='system',content=prompt),dict(role='user',content=content)],
        chat_template_kwargs=dict(enable_thinking=False),temperature=0,max_tokens=24,
        regex=selection_regex(choices),stream=True,stream_options=dict(include_usage=True))
    prepared=dict(window_binding=window['input_fingerprint'],observation_binding=observations['binding'],
        source_stamp_s=window['stamp_s'],clock_domain=window['clock_domain'],
        scene_binding=(window.get('scene') or {}).get('input_fingerprint'),
        reference_id=None if reference is None else reference['reference_id'],task=copy.deepcopy(task),
        choices=choices,body=body)
    prepared['binding']=fingerprint(prepared)
    return prepared


def _infer(prepared, *, client_factory=None, backend='dspark', private_config=None, budget_factory=None):
    if prepared.get('binding')!=fingerprint({k:v for k,v in prepared.items() if k!='binding'}):
        raise ValueError('T2 request changed')
    if backend=='dspark':
        result=request_dspark(prepared['body'],client_factory=client_factory,timeout_s=5)
        result['backend']='dspark'
    elif backend=='hosted':
        from .hosted import request_hosted
        options={}
        if private_config is not None:options['private_config']=private_config
        if budget_factory is not None:options['budget_factory']=budget_factory
        result=request_hosted(prepared['body'],client_factory=client_factory,timeout_s=5,**options)
    else:raise ValueError('Unknown T2 backend')
    result.update(request_binding=prepared['binding'])
    if result['status']=='complete':
        try:selection=parse_selection(result['raw_content'],prepared['choices'])
        except ValueError:result.update(status='unavailable',reason='invalid_t2_response')
        else:
            result['selection']=selection
            result['choice']=copy.deepcopy(prepared['choices'][selection])
    return result


def selected_reference(prepared, result, window, *, task_id, revision, goal_id):
    """Build a reference for the selected source track; the controller rechecks history."""
    if (prepared.get('binding')!=fingerprint({k:v for k,v in prepared.items() if k!='binding'}) or
            result.get('request_binding')!=prepared['binding'] or result.get('status')!='complete' or
            parse_selection(result.get('raw_content'),prepared['choices'])!=result.get('selection') or
            prepared['choices'].get(result.get('selection'))!=result.get('choice') or
            window.get('input_fingerprint')!=prepared['window_binding'] or
            digest({k:v for k,v in window.items() if k!='input_fingerprint'})!=window['input_fingerprint']):
        raise ValueError('Unbound T2 result or observation')
    choice=result['choice']
    if choice['kind']!='person':raise ValueError('T2 did not select a person')
    scene=window['scene'];people=scene['people']['data']
    from navigation.planning.people import stable_identity
    track=next((t for t in people['tracks'] if list(stable_identity(people,t))==choice['identity']),None)
    rgb_input=window['sources'][-1]['rgb_input']
    rgb_ns=rgb_input['rgb_stamp_ns']
    rgb=rgb_ns/1_000_000_000
    if (track is None or track['state']!='observed' or not track['confirmed'] or
            track['lifecycle_generation']!=choice['lifecycle_generation'] or
            track['last_observed_stamp_s']!=people['stamp_s'] or
            not 0<=rgb_age_s(scene['as_of'],rgb,scene.get('stamp_ns'),rgb_ns)<=.15):
        raise ValueError('T2 person lacks same-source observation')
    ref=dict(task_id=task_id,task_revision=revision,goal_id=goal_id,
        scene_binding=scene['input_fingerprint'],stamp_s=scene['as_of'],rgb_stamp_s=rgb,rgb_stamp_ns=rgb_ns,
        rgb_pixel_sha256=rgb_input.get('raw_rgb_sha256'),
        clock_domain=scene['clock_domain'],
        local_identity=[scene[k] for k in ('session_id','generation','frame_id')],
        track=dict(identity=choice['identity'],lifecycle_generation=choice['lifecycle_generation'],
            people_fingerprint=people['input_fingerprint'],people_stamp_s=people['stamp_s'],
            support_stamp_s=track['last_observed_stamp_s']),
        t2_request_binding=prepared['binding'],t2_response=result['raw_content'])
    ref['reference_id']=fingerprint(ref)
    return ref


class FollowRequest:
    """One in-flight source-bound T2 request, with no implicit retry."""
    def __init__(self, prepared):
        self.prepared=copy.deepcopy(prepared)
        self.binding=prepared['binding']
        self.attempted=False
        self.result=None

    def infer(self, *, client_factory=None, backend='dspark', private_config=None, budget_factory=None):
        if self.attempted:raise ValueError('T2 request already attempted')
        self.attempted=True
        self.result=_infer(self.prepared,client_factory=client_factory,backend=backend,
                           private_config=private_config,budget_factory=budget_factory)
        return copy.deepcopy(self.result)

    def accept(self, result):
        if self.result is None or result!=self.result or result.get('status')!='complete':
            raise ValueError('A complete, unchanged T2 response is required')
        self.result=None
        return copy.deepcopy(result['choice'])
