"""Agent sessions with synthetic navigation, observations and model responses."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np

from decision.agent import CONFIG_DIR, ROOT
from decision.agent.adapters.manual import ManualNavigation
from decision.agent.core.model import Model
from decision.agent.core.session import AgentSession
from decision.agent.core.store import Budget, Store
from decision.agent.tools.places import Catalog
from perception.environment.layers import GridSnapshot

from tests.fixtures.agent import ScriptedFeedback, reply, unit_rgb, wire
from tests.fixtures.follow import candidate_observation


class AgentCase(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        # State transitions use real SQLite tables. Reopen and multi-client tests
        # create their own file-backed stores.
        self.store = Store(':memory:')
        self.addCleanup(self.store.close)
        self.catalog = Catalog.load(ROOT / 'decision/agent/configs/simulation.json')
        self.nav = ScriptedFeedback()


class ModelCase(AgentCase):
    """A session with a private test budget and an injected HTTP responder."""
    def setUp(self):
        super().setUp()
        self.budget = Budget(':memory:')
        self.addCleanup(self.budget.close)
        self.config = self.root / 'private.json'
        self.config.write_text(json.dumps(dict(base_url='https://unit.invalid/v1', api_key='unit-secret')))
        self.session = AgentSession(self.instruction, self.catalog, self.nav, self.store)

    def client(self, handler):
        return Model(self.config, self.budget, self.store, transport=httpx.MockTransport(handler))


class ManualCase(unittest.TestCase):
    def setUp(self):
        value=copy.deepcopy(Catalog.load(CONFIG_DIR/'simulation.json').value)
        value.update(scope='development_prior',map_snapshot_id='static',localization_map_id='map-id')
        for place in value['places']:place['status']='manual_annotation'
        self.catalog=Catalog(value)
        self.binding=dict(valid=True,map_id='map-id',map_frame='sim_odom')
        self.feedback=dict(status='valid',source='causal_algorithm_poses_not_chassis_feedback',
            local_identity=['s',0,'odom'],stamp_s=10.,pose=[4.,4.,0.],velocity=[0.,0.])
        self.control=dict(clock_domain='runtime_live',stamp_s=10.,request=None,feedback={},idle_feedback=self.feedback,
            localization=dict(session_id='s',generation=0,frame_id='odom',health=0),map_binding=self.binding)
        self.obs=dict(local_identity=['s',0,'odom'],clock_domain='runtime_live',map_binding=self.binding,
            map_base_pose=[4.,4.,0.],stamp_s=10.)
        self.state=dict(control=self.control,observation=self.obs,received_age_s=.01,vehicle_context=None)
        self.client=SimpleNamespace(require_observation_only=lambda:None,snapshot=lambda **_:self.state)
        self.nav=ManualNavigation(self.catalog,self.client)


class VisualContextCase(AgentCase):
    def setUp(self):
        super().setUp()
        self.budget = Budget(':memory:')
        self.addCleanup(self.budget.close)
        self.grid = GridSnapshot(dict(frame_id='sim_odom',shape=[100,140],resolution=.1,
            origin_xy=[0.,0.],snapshot_id='unit-static'),dict(occupancy=np.zeros((100,140),np.int8)))
        self.nav.reference_grid = lambda:self.grid
        self.nav.spatial_inputs = lambda:dict(global_grid=self.grid,scene=None,pose=self.nav.state['pose'],
            stamp_s=self.nav.state['stamp_s'],clock_domain=self.nav.clock_domain)
        self.nav.observe = lambda:unit_rgb(self.nav)
        self.session = AgentSession('先到电梯口再到大厅', self.catalog, self.nav, self.store)
        config = self.root/'unit.json'
        config.write_text(json.dumps(dict(base_url='https://unit.invalid/v1',api_key='unit-fixture')))
        self.requests = []
        def handle(request):
            self.requests.append(json.loads(request.content))
            return httpx.Response(200,text=wire(reply('lookup_places',name='').message['tool_calls']))
        self.client = Model(config,self.budget,self.store,transport=httpx.MockTransport(handle))

    def request(self):
        payload = self.session.prompt()
        self.client.decide(payload,observation=self.session.observation,spatial_view=self.session.spatial_view)
        return self.requests[-1]

    def save(self):
        self.session.prompt()
        response = reply('save_keyframe',observation_id=self.session.observation.record['observation_id'],reason='重要入口')
        result = self.session.call('save_keyframe',_context=self.session.context(),**response.action['arguments'])
        self.assertEqual(result['status'],'saved')
        self.session.conversation.commit(response,result,keyframe=result['keyframe'])
        return result['keyframe']


class CompositionCase(unittest.TestCase):
    def setUp(self):
        self.store = Store(':memory:')
        catalog = copy.deepcopy(Catalog.load(ROOT/'decision/agent/configs/simulation.json').value)
        catalog['scope'] = 'development_prior'
        for place in catalog['places']:
            place['status'] = 'manual_annotation'
        self.nav = ScriptedFeedback()
        self.nav.scope = 'live'
        self.nav.clock_domain = 'synthetic'
        self.nav.state.update(scope='live', clock_domain='synthetic', session_id='test', generation=0,
            frame_id='odom', localization_status='valid', input_stale=False,
            origin_pose=[4.,4.,0.], origin_frame_id=catalog['frame_id'], origin_stamp_s=10.,
            arrival_observation=False, stop_observation=False, chassis_state='armed', chassis_status_fresh=True)
        original_tick = self.nav.tick
        def tick():
            feedback = original_tick()
            self.nav.state['origin_stamp_s'] = feedback['stamp_s']
            return self.nav.snapshot()
        self.nav.tick = tick
        self.nav.check_route = lambda _: dict(reference_found=True, proposal_allowed=True, status='available')
        def hold(handle):
            self.nav.state.update(status='stopped', stopped=True, arrival_observation=False, stop_observation=True)
        self.nav.hold = hold
        def start_follow(intent, handle):
            self.nav.state.update(status='running', handle=copy.deepcopy(handle), stopped=False, stop_observation=False,
                follow_status=dict(status='running', handle=copy.deepcopy(handle), target_identity=['tracker_session',7,'a'],
                                   target_generation=7))
            return dict(accepted=True, handle=copy.deepcopy(handle))
        def finish_follow(handle):
            self.nav.state.update(status='stopping', follow_status=dict(status='stopped', handle=copy.deepcopy(handle)))
        self.nav.start_follow = start_follow
        self.nav.finish_follow = finish_follow
        self.session = AgentSession('先导航，再跟随两人，最后导航', Catalog(catalog), self.nav, self.store)

    def tearDown(self):
        self.store.close()

    def observation(self, track_id):
        obs = candidate_observation(self.nav.state['stamp_s'], track_id)
        self.nav.observe = lambda: obs
        self.assertEqual(self.session.call('observe_scene')['status'], 'available')
        return obs

    def select_follow(self,description='红衣人物'):
        obs=self.observation('a')
        result=self.session.call('select_follow_target',_context=self.session.context(),goal_id='person',
            observation_id=obs.record['observation_id'],candidate_id=0,target_description=description)
        self.assertEqual(result['status'],'selected',result)
        return result['reference_id']
