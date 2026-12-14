"""Hosted model settings, mock HTTP requests and streamed responses."""

import io
import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from PIL import Image

from decision.agent import CONFIG_DIR
from decision.agent.core.media import png_part
from decision.agent.core.model import ApiError, Model, ModelTemporarilyUnavailable
from decision.agent.core.model_settings import DEFAULT_MODEL, GPT_MODEL, credentials_for
from decision.agent.core.session import AgentSession
from decision.agent.core.store import Budget, Store
from decision.agent.tools.places import Catalog
from decision.agent.workflows.common import make_loop

from tests.fixtures.agent import ScriptedFeedback, reply, wire as chat_wire
from tests.fixtures.responses import completed, wire


def call(arguments='{"question":"继续吗？"}'):
    return dict(type='function_call', status='completed', id='fc_response_item', call_id='call_original',
                name='ask_user', arguments=arguments)


class ResponsesTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.config = root/'private.json'
        self.store = Store(':memory:')
        self.addCleanup(self.store.close)
        self.budget = Budget(':memory:')
        self.addCleanup(self.budget.close)
        self.key = patch.dict('os.environ', {'OPENAI_API_KEY':'unit-fixture-key'})
        self.key.start()
        self.addCleanup(self.key.stop)

    def model(self, handler=None, **kwargs):
        transport = None if handler is None else httpx.MockTransport(handler)
        return Model(self.config, self.budget, self.store, model_name=GPT_MODEL, transport=transport, **kwargs)

    def events(self, kind):
        return [json.loads(row[0]) for row in self.store.db.execute(
            'SELECT value FROM events WHERE kind=? ORDER BY seq',(kind,))]

    def test_histories_convert_tool_ids_and_images_without_duplicate_storage(self):
        picture = io.BytesIO()
        Image.new('RGB', (8,8)).save(picture, format='PNG')
        image = png_part(picture.getvalue())
        text = dict(type='message', role='assistant', status='completed',
                    content=[dict(type='output_text', text='我需要确认。', annotations=[])])
        delta = dict(type='response.output_text.delta', delta='我需要确认。')
        response = completed(text, call())
        requests = []

        def send(request):
            requests.append(request)
            return httpx.Response(200, text=wire(delta, response))

        messages = [dict(role='assistant',content='先了解位置。',tool_calls=[dict(id='call_previous',type='function',
            function=dict(name='lookup_places',arguments='{}'))]),
            dict(role='tool',tool_call_id='call_previous',content='{"places":[]}'),
            dict(role='user',content=[dict(type='text',text='现在的位置'),image])]
        reply = self.model(send, thinking_mode='xhigh', decision_phase='execution').request('系统',messages)
        self.assertEqual(reply.message['content'], '我需要确认。')
        self.assertEqual(reply.message['tool_calls'][0]['id'], 'call_original')
        self.assertEqual(reply.action, dict(tool='ask_user',arguments=dict(question='继续吗？')))
        request, = requests
        self.assertEqual(str(request.url),'https://api.openai.com/v1/responses')
        self.assertEqual(request.headers['Authorization'],'Bearer unit-fixture-key')
        body = json.loads(request.content)
        self.assertEqual(body['reasoning'],dict(effort='xhigh'))
        self.assertEqual(body['max_output_tokens'],6144)
        self.assertFalse(body['store'])
        self.assertFalse(body['parallel_tool_calls'])
        self.assertTrue(all(tool['type']=='function' and tool['strict'] is False for tool in body['tools']))
        self.assertEqual(body['input'], [dict(role='system',content='系统'),
            dict(role='assistant',content='先了解位置。'),
            dict(type='function_call',call_id='call_previous',name='lookup_places',arguments='{}'),
            dict(type='function_call_output',call_id='call_previous',output='{"places":[]}'),
            dict(role='user',content=[dict(type='input_text',text='现在的位置'),
                dict(type='input_image',detail='auto',image_url=image['image_url']['url'])])])
        saved_request, = self.events('api_request')
        for key,value in dict(provider='openai',api_format='responses',decision_phase='execution',thinking_mode='xhigh').items():
            self.assertEqual(saved_request[key],value)
        self.assertNotIn('input',saved_request['request'])
        self.assertEqual(self.store.db.execute('SELECT count(*) FROM request_images').fetchone(),(1,))
        self.assertNotIn('unit-fixture-key',json.dumps(saved_request))
        saved_response, = self.events('api_response')
        self.assertEqual(saved_response['raw_chunks'],[delta,response])
        self.assertEqual(saved_response['usage']['completion_tokens_details']['reasoning_tokens'],4)
        self.assertEqual(saved_response['cache']['cached_tokens'],8)
        self.assertEqual(saved_response['decision_phase'],'execution')

    def test_requires_completed_matching_result_and_classifies_interruption(self):
        cases = (
            (dict(type='response.output_text.delta',delta='partial'), ModelTemporarilyUnavailable),
            (dict(type='response.failed',response=dict(error=dict(code='server_error'))), ModelTemporarilyUnavailable),
            (dict(type='error',code='rate_limit_exceeded'), ModelTemporarilyUnavailable),
            (dict(type='response.failed',response=dict(error=dict(code='invalid_request_error'))), ApiError),
            (dict(type='response.incomplete',response=dict(incomplete_details=dict(reason='max_output_tokens'))), ApiError),
            (completed(call(),model='wrong-model'), ApiError),
            (completed(call(),status='incomplete'), ApiError),
        )
        for event,error in cases:
            with self.subTest(event=event):
                model=self.model(lambda _:httpx.Response(200,text=wire(event),headers={'Retry-After':'30'}))
                with self.assertRaises(error) as caught:
                    model.request('系统', [])
                self.assertIs(type(caught.exception),error)
                if error is ModelTemporarilyUnavailable:
                    self.assertEqual(caught.exception.retry_after_s,30.)
        self.assertFalse(self.events('api_response'))
        self.assertEqual(len(self.events('api_failure')),len(cases))

    def test_invalid_tool_arguments_are_reported_and_kept_as_returned(self):
        args = '{"question": "one", "question": "two"}'
        model = self.model(lambda _:httpx.Response(200,text=wire(completed(call(args)))))
        reply = model.request('系统', [])
        self.assertIsNone(reply.action)
        self.assertEqual(reply.argument_error['reason'],'invalid_tool_arguments')
        self.assertEqual(reply.message['tool_calls'][0]['function']['arguments'],args)


class TransportTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.budget = root/'test-budget.sqlite'
        self.session_path = root/'session.sqlite'
        self.store = Store(self.session_path)
        self.addCleanup(lambda:self.store.close())
        self.session = AgentSession('到电梯口',Catalog.load(CONFIG_DIR/'simulation.json'),
                                    ScriptedFeedback(),self.store)
        config = root/'private.json'
        config.write_text(json.dumps(dict(base_url='https://unit.invalid/v1',api_key='fixture')))
        self.args = SimpleNamespace(actions=None,api_config=config,cache_mode='implicit',
                                    thinking_mode='planning',planning_thinking_mode='medium',max_requests=4)
        budget_patch = patch('decision.agent.core.model.shared_budget',side_effect=lambda:Budget(self.budget))
        budget_patch.start()
        self.addCleanup(budget_patch.stop)

    def make_actor(self, handler):
        client = httpx.Client(transport=httpx.MockTransport(handler),trust_env=False)
        self.addCleanup(client.close)
        client_patch = patch('decision.agent.core.model.http_client',return_value=client)
        factory = client_patch.start()
        self.addCleanup(client_patch.stop)
        actor = make_loop(self.args,self.session,self.session_path)
        self.addCleanup(actor.close)
        return actor,client,factory

    def events(self, kind):
        return [json.loads(row[0]) for row in self.store.db.execute(
            'SELECT value FROM events WHERE kind=? ORDER BY seq',(kind,))]

    def test_uses_one_client_across_phase_change_and_correlates_tool_timing(self):
        registration = reply('record_task',goals=[dict(goal_id='g1',stage='point',
            target=dict(id='elevator'),description='到电梯口')])
        requests = []

        def handle(request):
            requests.append(request)
            choice = registration if len(requests)==1 else reply('ask_user',question='现在出发吗？')
            return httpx.Response(200,headers={'Set-Cookie':'ignored=1'},text=chat_wire(choice.message['tool_calls']))

        actor,client,factory = self.make_actor(handle)
        factory.assert_not_called()
        actor.tick()
        actor.model.thread.join(5)
        actor.tick()
        self.assertTrue(self.session.prompt()['current_state']['requirements_registered'])
        actor.model.thread.join(5)
        actor.tick()

        factory.assert_called_once()
        self.assertEqual(len(requests),2)
        planning,execution = (json.loads(request.content) for request in requests)
        self.assertEqual(planning['reasoning_effort'],'medium')
        self.assertTrue(planning['enable_thinking'])
        self.assertFalse(execution['enable_thinking'])
        self.assertEqual(execution['tool_choice'],'required')
        self.assertNotIn('Cookie',requests[1].headers)

        responses = self.events('api_response')
        consumed = self.events('model_result_consumed')
        tools = self.events('model_tool_processed')
        self.assertEqual((len(responses),len(consumed),len(tools)),(2,2,2))
        for index,(response,result,tool) in enumerate(zip(responses,consumed,tools),1):
            self.assertEqual(result['request_index'],index)
            self.assertEqual(tool['request_index'],index)
            self.assertEqual(response['call_id'],result['timing']['call_id'])
            self.assertEqual(response['call_id'],tool['timing']['call_id'])
            phases = ('prepare_started_s','submitted_s','worker_started_s','prepare_completed_s',
                      'transport_started_s','transport_first_delta_s','transport_complete_s',
                      'http_body_complete_s','worker_finished_s','consumed_s','tool_processing_started_s',
                      'tool_invoked_s','tool_returned_s','tool_processing_finished_s')
            timing = dict(result['timing'],**tool['timing'])
            times = [timing[phase] for phase in phases]
            self.assertEqual(times,sorted(times))
            self.assertGreaterEqual(response['first_token_s'],
                                    timing['transport_first_delta_s']-timing['transport_started_s'])
            self.assertGreaterEqual(response['full_return_s'],
                                    timing['transport_complete_s']-timing['transport_started_s'])
        self.assertFalse(client.is_closed)
        actor.close()
        self.assertTrue(client.is_closed)
        with self.assertRaises(RuntimeError):
            actor.model.submit('tool',{},lambda:None)

    def test_closing_inflight_work_defers_client_close_and_discards_late_reply(self):
        entered,release = threading.Event(),threading.Event()

        def handle(request):
            entered.set()
            release.wait(5)
            return httpx.Response(200,text=chat_wire(reply('ask_user',question='过期问题').message['tool_calls']))

        actor,client,factory = self.make_actor(handle)
        actor.tick()
        try:
            self.assertTrue(entered.wait(5))
            self.assertTrue(actor.close()['request_unresolved'])
            self.assertFalse(client.is_closed)
        finally:
            self.store.close()
            release.set()
            actor.model.thread.join(5)
            self.session.store = self.store = Store(self.session_path)
        self.assertTrue(client.is_closed)
        self.assertIsNone(actor.model.poll())
        self.assertFalse(self.events('api_response'))
        self.assertFalse(self.events('model_result_consumed'))
        failure, = self.events('api_failure')
        self.assertIsNone(failure['full_return_s'])
        self.assertNotIn('transport_complete_s',failure['timing'])
        budget = Budget(self.budget)
        self.addCleanup(budget.close)
        row = budget.db.execute('SELECT status FROM calls WHERE id=?',(failure['call_id'],)).fetchone()
        self.assertEqual(row,('usage_unknown',))
        factory.assert_called_once()


class AgentModelSettingsTests(unittest.TestCase):
    def test_keys_and_endpoints_are_isolated(self):
        with TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True):
            folder = Path(directory)
            config = folder / 'agent.json'
            config.write_text(json.dumps({'base_url': 'https://example.invalid/v1', 'api_key': 'qwen-fixture',
                                          'openai_api_key_file': 'openai.txt'}))
            self.assertEqual(credentials_for(DEFAULT_MODEL, config),
                             ('https://example.invalid/v1/chat/completions', 'qwen-fixture'))
            token = 'sk-' + 'x' * 24
            (folder / 'openai.txt').write_text(f'OpenAI\n{token}\n')
            self.assertEqual(credentials_for(GPT_MODEL, config),
                             ('https://api.openai.com/v1/responses', token))
            (folder / 'openai.txt').write_text(f'{token}\n{token}\n')
            with self.assertRaises(ValueError) as failure:
                credentials_for(GPT_MODEL, config)
            self.assertNotIn(token, str(failure.exception))
            os.environ['OPENAI_API_KEY'] = 'env-fixture'
            self.assertEqual(credentials_for(GPT_MODEL, folder / 'absent.json')[1], 'env-fixture')
            self.assertEqual(credentials_for(DEFAULT_MODEL, config)[1], 'qwen-fixture')

    def test_configured_gpt_endpoint_uses_its_own_inline_key(self):
        with TemporaryDirectory() as directory, patch.dict(os.environ, {'OPENAI_API_KEY': 'env-key'}, clear=True):
            config = Path(directory) / 'agent.json'
            values = dict(base_url='https://qwen.invalid/v1', api_key='qwen-key',
                          openai_base_url='https://gpt.invalid/v1/', openai_api_key='gpt-key')
            config.write_text(json.dumps(values))
            self.assertEqual(credentials_for(GPT_MODEL, config), ('https://gpt.invalid/v1/responses', 'gpt-key'))
            self.assertEqual(credentials_for(DEFAULT_MODEL, config), ('https://qwen.invalid/v1/chat/completions', 'qwen-key'))
            values['openai_base_url'] = 'http://gpt.invalid/v1'
            config.write_text(json.dumps(values))
            with self.assertRaises(ValueError):
                credentials_for(GPT_MODEL, config)
            values['openai_base_url'] = 'https://gpt.invalid/v1/responses'
            del values['openai_api_key']
            config.write_text(json.dumps(values))
            with self.assertRaises(ValueError):
                credentials_for(GPT_MODEL, config)
