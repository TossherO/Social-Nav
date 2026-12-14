"""Bind T1 images and identities and accept one response for the original observation."""
import base64
import copy
import hashlib
import json
import math

from perception.environment.context import fingerprint
from ..annotation.rules import digest
from ..project_config import load_config, project_path
from ..vlm_api_common import parse_response, request_dspark
from .schema import groups_schema


class DecisionRequest:
    """One task's original observation stays bound while newer scenes arrive."""
    def __init__(self,policy,*,deadline_s=None):
        self.policy=policy;self.pending=None;self.last_response=None
        self.deadline=load_config()['inference']['deadline_s'] if deadline_s is None else deadline_s
        if not math.isfinite(self.deadline) or self.deadline<=0:raise ValueError('Positive response deadline required')

    def begin(self,scene,*,window,now):
        if self.policy.kind=='follow':
            raise ValueError('Follow uses the structured T2 interface')
        if self.policy.cancelled:raise ValueError('Task is cancelled')
        if self.pending is not None:raise ValueError('A request is already in flight; do not queue old frames')
        scene.verify();r=scene.record
        if not 0<=now-r['as_of']<=self.deadline:raise ValueError('Request observation is already expired')
        if window is None or digest({k:v for k,v in window.items() if k!='input_fingerprint'})!=window['input_fingerprint']:
            raise ValueError('A frozen task window is required')
        if window.get('scene')!=r or window['clock_domain']!=r['clock_domain'] or abs(window['stamp_s']-r['as_of'])>1e-6:
            raise ValueError('Window must bind the original navigation scene')
        mapping={int(k):v for k,v in window['pid_to_track'].items()}
        if sorted(mapping)!=window['fields']['v']:raise ValueError('Rendered PIDs and navigation identities differ')
        ticket=self.policy.observe(scene,pid_to_track=mapping)
        schema=groups_schema(sorted(mapping))
        envelope=dict(ticket=ticket,response_schema=schema,deadline_s=ticket['stamp_s']+self.deadline,
            input_fingerprint=window['input_fingerprint'])
        envelope['binding']=digest(envelope);self.pending=copy.deepcopy(envelope)
        return envelope

    def accept(self,envelope,raw_response,*,scene,now):
        # Retain exactly what arrived, including malformed or late content.
        self.last_response=dict(envelope=copy.deepcopy(envelope),raw_response=copy.deepcopy(raw_response),accepted=False)
        if self.pending is None or envelope!=self.pending:raise ValueError('Unknown or cancelled request')
        self.pending=None
        if not envelope['ticket']['stamp_s']<=now<=envelope['deadline_s']:
            raise ValueError('Decision response deadline exceeded')
        response=parse_response(raw_response) if isinstance(raw_response,str) else raw_response
        result=self.policy.respond(envelope['ticket'],response,scene=scene,now=now)
        self.last_response.update(accepted=True,result=copy.deepcopy(result))
        return result

    def expire(self,now):
        if self.pending is not None and now>self.pending['deadline_s']:
            self.last_response=dict(envelope=self.pending,raw_response=None,accepted=False,reason='deadline')
            self.pending=None
            return True
        return False

    def cancel(self):
        self.pending=None
        return self.policy.cancel()


class GroupsDecision:
    def __init__(self, policy, *, deadline_s=None):
        if policy.kind != 'social':
            raise ValueError('Expected social policy')
        self.policy = policy
        self.gate = DecisionRequest(policy, deadline_s=deadline_s)
        self.active = None
        self.attempted = False
        self.response = None

    def social(self, scene, window, images, *, now):
        if not isinstance(images, (list, tuple)) or len(images) != 3 or len(window.get('images', [])) != 3:
            raise ValueError('T1 requires three bound causal images')
        for image, spec in zip(images, window['images']):
            if not isinstance(image, bytes) or hashlib.sha256(image).hexdigest() != spec.get('sha256'):
                raise ValueError('T1 image differs from source window')
        envelope = self.gate.begin(scene, window=window, now=now)
        try:
            return self._prepare(scene, envelope, window['fields'], images)
        except BaseException:
            self.gate.pending = None
            raise

    def _prepare(self, scene, envelope, fields, images):
        settings = load_config()
        task = settings['tasks']['groups']
        prompt = project_path(task['prompt']).read_text()
        content = []
        for index, image in enumerate(images):
            url = 'data:image/png;base64,' + base64.b64encode(image).decode('ascii')
            content.extend([dict(type='text', text=f'IMAGE_{index}'), dict(type='image_url', image_url=dict(url=url))])
        content.append(dict(type='text', text=json.dumps(fields, ensure_ascii=False, separators=(',', ':'))))
        body = dict(model=settings['model']['served_name'],
            messages=[dict(role='system', content=prompt), dict(role='user', content=content)],
            chat_template_kwargs=dict(enable_thinking=False), temperature=0,
            max_tokens=task.get('max_tokens',settings['inference']['max_tokens']),
            response_format=dict(type='json_schema',json_schema=dict(name='social_nav_REL', strict=True,
                                                                     schema=envelope['response_schema'])),
            stream=True, stream_options=dict(include_usage=True))
        result = dict(kind=self.policy.kind, envelope=copy.deepcopy(envelope),
                      scene_binding=scene.record['input_fingerprint'], body=body,
                      request_binding=fingerprint(body))
        self.active = fingerprint(result)
        self.attempted = False
        self.response = None
        return result

    def _check(self, prepared):
        if (self.active is None or fingerprint(prepared)!=self.active or
                fingerprint(prepared['body'])!=prepared['request_binding']):
            raise ValueError('Online decision request changed or is no longer active')

    def infer(self, prepared, *, client_factory=None):
        """One explicit DSPARK call; the caller retains the returned raw result."""
        self._check(prepared)
        if self.attempted:raise ValueError('This request was already attempted; no automatic retry')
        self.attempted=True
        result=dict(kind=self.policy.kind,request_binding=prepared['request_binding'],
                    **request_dspark(prepared['body'],client_factory=client_factory))
        self.response=copy.deepcopy(result)
        return result

    def accept(self, prepared, response, *, scene, now):
        self._check(prepared)
        if (response!=self.response or response.get('status')!='complete' or response.get('request_binding')!=prepared['request_binding'] or
                not isinstance(response.get('raw_content'),str)):
            raise ValueError('A complete bound model response is required')
        try:return self.gate.accept(prepared['envelope'],response['raw_content'],scene=scene,now=now)
        finally:self.active=None

    def discard(self, prepared, response):
        """Release one failed attempt without retrying or refreshing its source."""
        self._check(prepared)
        if (not isinstance(response,dict) or response!=self.response or response.get('request_binding')!=prepared['request_binding'] or
                response.get('status')!='unavailable'):
            raise ValueError('A bound failed response is required')
        self.gate.last_response=dict(envelope=copy.deepcopy(prepared['envelope']),
            raw_response=response.get('raw_content'),accepted=False,reason=response.get('reason'))
        self.gate.pending=None
        self.active=None
        return copy.deepcopy(self.gate.last_response)

    def cancel(self):
        self.active=None
        return self.gate.cancel()
