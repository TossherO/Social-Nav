"""Agent tool calls, navigation feedback and readiness to start a task."""

import copy
import json
import unittest
from contextlib import closing
from types import SimpleNamespace

import httpx

from decision.agent import ROOT
from decision.agent.adapters.shadow import RuntimeShadowNavigation, SavedShadowNavigation
from decision.agent.core.loop import AgentLoop
from decision.agent.core.memory import EvidenceMemory
from decision.agent.core.model import ApiError, Model
from decision.agent.core.session import AgentSession
from decision.agent.core.store import Budget
from decision.agent.tools.observations import ObservationSet
from decision.agent.tools.places import Catalog
from decision.agent.workflows.interaction import dispatch

from tests.fixtures.agent import ScriptedFeedback, action, navigate, point_goal, reply
from tests.fixtures.sessions import AgentCase


class AgentTests(AgentCase):
    def setUp(self):
        super().setUp()
        self.tools = AgentSession('先去电梯口，再回起点', self.catalog, self.nav, self.store)

    def test_ack_is_not_arrival_and_cannot_finish(self):
        ack = navigate(self.tools, 'elevator')
        self.assertEqual(ack['status'], 'accepted')
        self.tools.tick()
        self.assertEqual(self.tools.skill.record['completed'], [])
        self.assertEqual(self.tools.call('finish_task', status='succeeded', evidence='ACK received')['status'], 'refused')

    def test_navigation_wait_and_explicit_finish_require_bound_feedback(self):
        navigate(self.tools, 'elevator')
        self.tools.call('wait_for_event', event='navigation')
        self.tools.tick()
        self.assertEqual(self.tools.state['status'], 'waiting_navigation')
        with self.assertRaises(ValueError):
            navigate(self.tools, 'lobby_center')
        self.nav.arrive()
        self.tools.tick()
        self.assertEqual(self.tools.state['status'], 'ready')
        self.assertEqual(self.tools.skill.record['completed'][0]['place_id'], 'elevator')
        self.assertEqual(self.tools.call('check_goal',goal_id='elevator')['status'],'completed')
        self.assertEqual(self.tools.call('finish_task', status='succeeded', evidence='到达停稳')['status'], 'succeeded')

    def test_wrong_task_and_old_call_cannot_supply_arrival(self):
        navigate(self.tools, 'elevator')
        real = copy.deepcopy(self.nav.state['handle'])
        self.nav.arrive()
        self.nav.state['goal']['task_id'] = 'foreign'
        self.tools.tick()
        self.assertEqual(self.tools.skill.record['completed'], [])
        self.nav.state['handle'] = dict(real, call_id='old')
        self.nav.state['goal']['task_id'] = real['task_id']
        self.tools.tick()
        self.assertEqual(self.tools.skill.record['completed'], [])

    def test_localization_health_failure_requests_stop_without_reset(self):
        for published in (True, False):
            with self.subTest(goal_published_in_feedback=published):
                nav = ScriptedFeedback()
                tools = AgentSession('health test', self.catalog, nav, self.store)
                navigate(tools, 'elevator')
                tools.call('wait_for_event', event='navigation')
                nav.state['localization_status'] = 'invalid'
                if not published:
                    original_tick = nav.tick
                    nav.tick = lambda: dict(original_tick(), handle=None)
                tools.tick()
                self.assertEqual(tools.skill.record['status'], 'stopping')
                self.assertEqual(tools.skill.record['reason'], 'navigation_state_unavailable')
                self.assertEqual(tools.skill.record['completed'], [])

    def test_cancel_and_replacement_wait_for_stop(self):
        original = self.tools.state['instruction']
        navigate(self.tools, 'elevator')
        self.tools.event('replace', '改去大厅中央')
        self.tools.tick()
        self.assertEqual((self.tools.state['status'], self.tools.state['instruction']), ('stopping', original))
        self.nav.stopped()
        self.tools.tick()
        self.assertEqual(self.tools.state['instruction'], '改去大厅中央')
        self.assertEqual(self.tools.state['revision'], 2)
        self.assertIsNone(self.tools.skill.record['handle'])

    def test_pause_resume_new_call_and_cancel(self):
        navigate(self.tools, 'elevator')
        previous = copy.deepcopy(self.tools.skill.record['handle'])
        self.tools.event('pause')
        self.nav.stopped()
        self.tools.tick()
        self.assertEqual(self.tools.state['status'], 'paused')
        self.tools.event('resume')
        navigate(self.tools, 'elevator')
        self.assertGreater(self.tools.skill.record['handle']['goal_revision'], previous['goal_revision'])
        self.tools.event('cancel')
        self.tools.tick()
        self.assertEqual(self.tools.state['status'], 'stopping')
        self.nav.stopped()
        self.tools.tick()
        self.assertEqual(self.tools.state['status'], 'cancelled')

    def test_final_stage_waits_for_the_registered_signal_before_finishing(self):
        self.tools.call('ask_user',question='到达后有什么安排？')
        self.tools.event('answer','到了等我通知')
        result=self.tools.call('record_task',goals=[dict(point_goal('elevator'),wait_after='等我通知')])
        self.assertEqual(result['status'],'recorded')
        navigate(self.tools,'elevator')
        self.nav.arrive();self.tools.tick()
        self.assertFalse(self.tools.prompt()['current_state']['completion_evidence']['missing'])
        result=self.tools.call('complete_subtask',_context=self.tools.context(),goal_id='elevator',evidence='已在目标停稳')
        self.assertEqual(result['task_status'],'waiting_user')
        self.tools.tick()
        self.assertFalse(self.tools.state['completed_revisions'])
        self.tools.event('continue')
        self.assertEqual(self.tools.state['status'],'succeeded')
        self.assertEqual(self.tools.state['completed_revisions'],[1])

    def test_shadow_cannot_finish_with_recorded_arrival(self):
        value = copy.deepcopy(self.catalog.value)
        value['scope'] = 'development_prior'
        for p in value['places']:
            p.update(allow_shadow=True)
        self.nav.scope = 'shadow'
        self.nav.state['scope'] = 'shadow'
        tools = AgentSession('shadow', Catalog(value), self.nav, self.store)
        navigate(tools, 'elevator')
        self.nav.arrive(); tools.tick()
        self.assertEqual(tools.skill.record['completed'], [])
        self.assertEqual(tools.call('finish_task', status='succeeded', evidence='recorded pose')['status'], 'refused')

    def test_budget_shared_across_sessions_and_failures(self):
        path = self.root/'budget.sqlite'
        budget = Budget(path, limit=.1)
        budget.reserve(50000, 1024)
        budget.close()
        budget = Budget(path, limit=.1)
        with self.assertRaises(RuntimeError):
            budget.reserve(50000, 1024)
        self.assertEqual(budget.summary()['calls'], 1)
        budget.close()

    def client(self, reply):
        config = self.root/'private.json'
        config.write_text(json.dumps(dict(base_url='https://example.invalid/v1', api_key='test-secret')))
        budget = Budget(self.root/'budget.sqlite')
        return Model(config, budget, self.store, transport=httpx.MockTransport(reply)), budget

    def test_api_error_is_redacted_not_retried_and_keeps_reservation(self):
        requests = []
        def reply(request):
            requests.append(request)
            return httpx.Response(401, text='private test-secret service details')
        client, budget = self.client(reply)
        try:
            with self.assertRaises(ApiError) as caught:
                client.decide(self.tools.prompt())
            self.assertEqual(len(requests), 1)
            self.assertNotIn('test-secret', str(caught.exception))
            self.assertNotIn('test-secret', str(self.store.db.execute('SELECT value FROM events').fetchall()))
            self.assertGreater(budget.summary()['accounted_rmb'], 0)
        finally:
            budget.close()

    def test_streamed_thinking_keeps_tool_call_and_reserves_estimated_output(self):
        native = reply('lookup_places', name='').message['tool_calls'][0]
        chunks = [dict(model='qwen3.8-flash', choices=[dict(delta=dict(reasoning_content='thought'), finish_reason=None)]),
                  dict(model='qwen3.8-flash', choices=[dict(delta=dict(tool_calls=[dict(native, index=0)]),
                                                           finish_reason='tool_calls')]),
                  dict(choices=[], usage=dict(prompt_tokens=100, completion_tokens=80))]
        wire = ''.join('data: '+json.dumps(v)+'\n\n' for v in chunks)+'data: [DONE]\n\n'
        config = self.root/'private.json'
        config.write_text(json.dumps(dict(base_url='https://example.invalid/v1', api_key='test-secret')))
        requests = []

        def respond(request):
            requests.append(json.loads(request.content))
            return httpx.Response(200, text=wire)

        for effort, limit in (('low', 6144), ('medium', 24576)):
            with self.subTest(effort=effort), closing(Budget(':memory:')) as budget:
                model = Model(config, budget, self.store, transport=httpx.MockTransport(respond), thinking_mode=effort)
                result = model.decide(self.tools.prompt())
                self.assertEqual(result.action, action('lookup_places', name=''))
                self.assertNotIn('reasoning_content', result.message)
                sent = requests.pop()
                self.assertTrue(sent['enable_thinking'])
                self.assertEqual(sent['reasoning_effort'], effort)
                self.assertFalse(sent['preserve_thinking'])
                self.assertEqual(sent['max_completion_tokens'], limit)
                self.assertFalse({'max_tokens', 'thinking_budget'} & sent.keys())
                if effort == 'low':
                    reservation = budget.db.execute('SELECT reserved FROM calls').fetchone()[0]
                    event = json.loads(self.store.db.execute(
                        "SELECT value FROM events WHERE kind='api_request' ORDER BY seq DESC LIMIT 1").fetchone()[0])
                    self.assertEqual(event['estimated_output_tokens'], 1024)
                    self.assertAlmostEqual(reservation, (event['input_token_reservation']*1.2+1024*4)/1e6)

    def test_bad_native_tool_arguments_remain_raw_without_unwrapping(self):
        for arguments in ([{}],dict(question='wrong argument')):
            with self.subTest(arguments=arguments):
                native = dict(index=0,id='invalid-call',type='function',function=dict(name='navigate',arguments=json.dumps(arguments)))
                chunk = dict(model='qwen3.8-flash', choices=[dict(delta=dict(tool_calls=[native]), finish_reason='tool_calls')],
                             usage=dict(prompt_tokens=10, completion_tokens=10))
                client, budget = self.client(lambda request: httpx.Response(200,text='data: '+json.dumps(chunk)+'\n\ndata: [DONE]\n\n'))
                try:
                    with self.assertRaises(ApiError):
                        client.decide(self.tools.prompt())
                    saved = json.loads(self.store.db.execute("SELECT value FROM events WHERE kind='api_response' ORDER BY seq DESC LIMIT 1").fetchone()[0])
                    self.assertEqual(json.loads(saved['tool_calls'][0]['function']['arguments']), arguments)
                finally:
                    budget.close()


class AgentReadinessTests(AgentCase):

    def tools(self):
        return AgentSession('返回本次起点', self.catalog, self.nav, self.store)

    @unittest.skipUnless((ROOT/'data/datasets/wheelchair_agent/floor1/observations.sqlite').exists(),'Local observation fixture unavailable')
    def test_saved_start_is_from_matching_map_and_shared_asset_stays_unbound(self):
        catalog = Catalog.load(ROOT/'decision/agent/configs/floor1.json')
        dataset = ObservationSet(ROOT/'data/datasets/wheelchair_agent/floor1/observations.sqlite')
        try:
            r = dataset.read(1)
            tools = AgentSession('返回本次起点', catalog, SavedShadowNavigation(catalog,r), self.store)
            self.assertEqual(tools.state['task_start']['pose'], r.record['map_base_pose'])
            self.assertIsNone(catalog.places['mission_start']['pose'])
        finally:
            dataset.close()

    def test_disconnect_during_cancel_does_not_resend_or_overwrite_user_intent(self):
        tools = self.tools()
        navigate(tools, 'elevator')
        calls = []
        def cancel(handle):
            calls.append(handle)
            raise ConnectionError('ACK unknown')
        self.nav.cancel = cancel
        tools.event('cancel')
        self.nav.tick = lambda: (_ for _ in ()).throw(ConnectionError('offline'))
        tools.tick(); tools.tick()
        self.assertEqual(len(calls),1)
        self.assertEqual(tools.state['status'],'stopping')
        self.assertEqual(tools.state['stop_target'],'cancelled')
        self.assertIsNotNone(self.store.load()['navigation']['handle'])

    def test_goal_ack_loss_is_not_resent_or_successful(self):
        tools = self.tools()
        calls=[]
        def start(place,handle):
            calls.append(handle)
            self.nav.state.update(handle=copy.deepcopy(handle),status='running',stopped=False)
            raise TimeoutError('ACK lost')
        self.nav.start=start
        result=navigate(tools, 'elevator')
        tools.tick(); tools.tick()
        self.assertEqual(result['status'],'uncertain')
        self.assertEqual(len(calls),1)
        self.assertEqual(tools.skill.record['status'],'stopping')
        self.assertEqual(tools.skill.record['completed'],[])

    def test_answer_survives_tool_history_eviction_and_replace_clears_it(self):
        tools=self.tools()
        actor=AgentLoop(tools,lambda *_:reply('observe_scene'))
        try:
            tools.call('ask_user',question='哪个入口？')
            dispatch('answer 玻璃门内侧',actor)
            for _ in range(30):
                tools.call('get_navigation_state')
            self.assertEqual(tools.prompt()['current_state']['clarifications'][0]['answer'],'玻璃门内侧')
            self.assertEqual(tools.state['instruction'],'返回本次起点')
            dispatch('replace 改去大厅中央',actor)
            self.assertEqual(tools.prompt()['current_state']['clarifications'],[])
        finally:
            actor.close()

    def runtime(self, **snapshot_fields):
        value=dict(control=dict(clock_domain='runtime_bag',stamp_s=10.,request=None,feedback={},
                    localization={'session_id':'s','generation':0,'frame_id':'odom','health':0}),received_age_s=.01, **snapshot_fields)
        client=SimpleNamespace(snapshot=lambda **kw:value,exchange=lambda *a:{'accepted':True})
        return RuntimeShadowNavigation(self.catalog,client),value,client

    def test_runtime_cancel_requires_processed_identity(self):
        nav,value,_=self.runtime()
        handle=dict(task_id='task',goal_revision=2,call_id='call')
        nav.handle=handle;nav.cancel(handle)
        self.assertFalse(nav.snapshot()['proposal_cancelled'])
        value['control']['cancelled_request']=dict(task_id='other',goal_revision=2)
        self.assertFalse(nav.snapshot()['proposal_cancelled'])
        value['control']['cancelled_request']=dict(task_id='task',goal_revision=2)
        self.assertTrue(nav.snapshot()['proposal_cancelled'])
        self.assertFalse(nav.snapshot()['execution_feedback'])

    def test_runtime_disconnect_hides_cached_image_and_map_context_is_independent(self):
        nav,value,client=self.runtime()
        value['control']['map_binding']=dict(valid=True,map_id='map')
        self.assertEqual(nav.snapshot()['map_binding'],value['control']['map_binding'])
        self.assertFalse(nav.check_route({'pose':[1,2]})['proposal_allowed'])
        client.snapshot=lambda **kw:(_ for _ in ()).throw(ConnectionError('outage'))
        with self.assertRaises(ConnectionError):
            nav.tick()
        self.assertTrue(nav.snapshot()['input_stale'])
        self.assertIsNone(nav.observe())


class MemoryTests(unittest.TestCase):
    def test_bounded_causal_recall_preserves_contradictions_without_reviving_space(self):
        memory=EvidenceMemory(capacity=2)
        context=dict(task_id='task',observation_id='o',observation_binding='input',source_stamp_s=10.,local_identity=['s',0,'odom'])
        for stamp,verdict in ((9.,'unknown'),(10.,'supported'),(11.,'contradicted')):
            memory.remember(dict(verdict=verdict),dict(context,source_stamp_s=stamp,observation_id=str(stamp)),
                            place_id='entrance',clock_domain='bag',map_binding={'map_id':'map'})
        self.assertEqual(len(memory.snapshot()),2)
        self.assertEqual(len(memory.recall(place_ids=['entrance'],now=10.,clock_domain='bag')),1)
        memory.invalidate(local_identity=['s',1,'odom'],clock_domain='bag',map_binding={'map_id':'map'})
        memory.invalidate(local_identity=['s',0,'odom'],clock_domain='bag',map_binding={'map_id':'map'})
        recalled=memory.recall(place_ids=['entrance'],now=12.,clock_domain='bag')
        self.assertEqual([e['semantic']['verdict'] for e in recalled],['supported','contradicted'])
        self.assertTrue(all(not e['spatial_valid'] and not e['proves_arrival'] for e in recalled))
