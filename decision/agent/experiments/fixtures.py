"""Only used by explicitly selected software tests. No real transports or motor interfaces."""
import copy
import json
import uuid
from time import perf_counter

import numpy as np
from ..adapters.simulation import SimulationNavigation
from ..core.model import Model
from ..core.async_model import request_timing
from ..core.store import Store
from ..tools.observations import Observation
from ..tools.framework import Reply, native_tools
from .data import compact, require


class TestNavigation(SimulationNavigation):
    obstruction=None

    def check_route(self,place):
        return dict(reference_found=True,source='synthetic_skill_ack')

    def observe(self):
        scene=self.spatial_inputs()['scene']
        return Observation.from_scene(scene,rgb=dict(pixels=np.full((90,160,3),round(10*self.t)%255,np.uint8),
                     stamp_s=10+self.t,frame_id='test_camera'),source={'kind':'fixture'},geometry=self.geometry)

    def tick(self):
        self.t=round(self.t+0.1,4)
        if self.status=='running' and self.obstruction:
            stamp=10+self.t
            self.planning_observation=dict(source='reference',status='blocked',kind=self.obstruction,
                     goal_binding=self.handle['call_id'],reason='goal_occupied',source_stamp_s=stamp,valid_until_s=stamp+.5,
                     scene_binding=str(stamp),blocked_position=list(self.request['goal'][:2]))
        elif self.status=='running':
            target=np.array(self.request['goal'])
            delta=target[:2]-self.pose[:2]
            distance=np.linalg.norm(delta)
            if distance>.051:
                self.pose[:2]+=delta*.05/distance
                self.velocity[0]=.5
            else:
                self.velocity[:]=0
                self.pose[:len(target)]=target
                self.status='arrived'
                self.goal=dict(task_completed=True,task_id=self.handle['task_id'],goal_revision=self.handle['goal_revision'])
        elif self.status=='stopping':
            self.obstruction=None
            self.planning_observation=None
            self.velocity[:]=0
            self.status='stopped'
        return self.snapshot()


class TestModel(Model):
    """Run production message construction and native parsing with deterministic responses."""
    def __init__(self,store,reply,phase,thinking_mode='off'):
        self.store,self.reply,self.decision_phase=store,reply,phase
        self.session_transport=None
        self.thinking_mode=thinking_mode
        self.cache_mode='implicit'

    def request(self,system,messages,*,tool_names,projection,**options):
        tools=projection.tools(native_tools(tool_names))
        request=dict(messages=[dict(role='system',content=system),*messages],tools=tools,
                     model='offline_fixture',thinking_mode=self.thinking_mode)
        timing=request_timing(perf_counter())
        ident=uuid.uuid4().hex
        timing['call_id']=ident
        self.store.event('api_request',dict(call_id=ident,request=request,timing=timing,decision_phase=self.decision_phase))
        timing['transport_started_s']=perf_counter()
        value=self.reply(request)
        if 'role' in value:
            message=value
        else:
            message=dict(role='assistant',content=None,tool_calls=[dict(id='test_'+ident,type='function',
                function=dict(name=value['tool'],arguments=compact(value['arguments'])))])
        timing['transport_complete_s']=perf_counter()
        self.store.event('api_response',dict(call_id=ident,message=message,timing=timing,
                         tool_calls=message.get('tool_calls',[]),decision_phase=self.decision_phase))
        reply=Reply.parse(message,report_argument_error=True,model_schema=True,validate_action=projection.validate_action)
        if reply.action:
            require(reply.action['tool'] in [item['function']['name'] for item in tools],'test called hidden tool')
            resolved=projection.resolve_action(reply.action)
            projection.validate_resolved(resolved)
            reply=Reply(reply.message,resolved)
        return reply


def call(tool,**arguments):
    return dict(tool=tool,arguments=arguments)


def point(ident='g1',place='elevator'):
    return dict(goal_id=ident,stage='point',description='在标注点停稳',target=dict(id=place))


def fixture_work(path,steps):
    steps=iter(steps)
    def work(payload,observation,spatial_view):
        store=Store(path)
        try:
            model=TestModel(store,lambda _:next(steps),payload['decision_phase'])
            return model.decide(payload,observation=observation,spatial_view=spatial_view)
        finally:
            store.close()
    return work
