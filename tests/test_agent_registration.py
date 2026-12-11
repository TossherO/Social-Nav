"""Registration tool policy and native responses, using only mock services."""
import json
from pathlib import Path
import tempfile
import unittest

import httpx
from decision.agent import CONFIG_DIR
from decision.agent.core.loop import AgentLoop
from decision.agent.core.model import ApiError,Model,REGISTRATION_TOOLS
from decision.agent.core.session import AgentSession
from decision.agent.core.store import Budget,Store
from decision.agent.tools.framework import Reply
from decision.agent.tools.places import Catalog
from tests.test_agent import ScriptedFeedback,point_goal,reply
from tests.test_agent_conversation import wire


class RegistrationTests(unittest.TestCase):
    def test_seating_registration_accepts_named_tables_without_shape_annotations(self):
        from types import SimpleNamespace
        from decision.agent.core.tasks import TaskGoals

        catalog = SimpleNamespace(value=dict(floor_id='floor1', localization_map_id='map-test'),
                                  places={'p-03-2': dict(pose=[1., 2.]), 'other': dict(pose=[2., 3.])},
                                  regions={}, require_complete=lambda: None)
        tasks = TaskGoals(catalog)
        stage = dict(goal_id='g1', stage='seating', description='在指定桌旁停靠', table_id='unknown')
        with self.assertRaisesRegex(ValueError, 'seating_table_not_annotated'):
            tasks.record([stage])
        stage['table_id'] = 'other'
        requirement = tasks.record([stage])[0]['requirement']
        self.assertEqual(requirement['table_id'], 'other')
        self.assertEqual(requirement['target_id'], '')
        from unittest.mock import patch

        stub = SimpleNamespace(task_goals=tasks)
        with patch('decision.agent.core.seating.start_selection') as start:
            AgentSession.start_local_task(stub, 'g1', 'seating')
            self.assertEqual(start.call_args.kwargs, {'table_id': 'other'})
            self.assertEqual(start.call_args.args[2:], ('在指定桌旁停靠', None))
            refusal = AgentSession.start_local_task(stub, 'g1', 'seating', table_id='p-03-1')
            self.assertEqual(refusal['reason'], 'seating_use_registered_table')
            self.assertEqual(start.call_count, 1)

    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.store=Store(self.root/'session.sqlite');self.budget=Budget(self.root/'budget.sqlite')
        self.config=self.root/'private.json';self.config.write_text(json.dumps(dict(base_url='https://unit.invalid/v1',api_key='fixture')))
        self.session=AgentSession('先到电梯，再到大厅',Catalog.load(CONFIG_DIR/'simulation.json'),ScriptedFeedback(),self.store)

    def tearDown(self):
        self.budget.close();self.store.close();self.temp.cleanup()

    def client(self,handler):
        return Model(self.config,self.budget,self.store,transport=httpx.MockTransport(handler))

    def test_initial_phase_offers_registration_tools_then_restores_execution_tools(self):
        requests=[]
        def handler(request):
            requests.append(json.loads(request.content))
            return httpx.Response(200,text=wire(reply('lookup_places',name='电梯').message['tool_calls']))
        client=self.client(handler)
        self.assertEqual(client.decide(self.session.prompt()).action['tool'],'lookup_places')
        first=requests[-1]
        self.assertEqual(first['tool_choice'],'required')
        self.assertEqual({t['function']['name'] for t in first['tools']},set(REGISTRATION_TOOLS))
        self.assertNotIn('navigate',{t['function']['name'] for t in first['tools']})
        self.assertIn('任务登记阶段',first['messages'][0]['content'])
        self.session.call('record_task',goals=[point_goal('elevator')])
        client.decide(self.session.prompt())
        second=requests[-1]
        self.assertEqual(second['tool_choice'],'required')
        self.assertFalse(second['parallel_tool_calls'])
        self.assertIn('navigate',{t['function']['name'] for t in second['tools']})
        execution={t['function']['name'] for t in second['tools']}
        self.assertIn('complete_subtask',execution)
        self.assertTrue({'finish_local_task','check_goal','finish_task','navigate_route','start_local_task',
                         'select_follow_target','restart_map_localization','read_keyframe'}.isdisjoint(execution))

    def test_unoffered_stage_tool_preserves_response_without_running_it(self):
        self.session.call('record_task',goals=[point_goal('elevator')])
        native=reply('start_local_task',goal_id='elevator',task_type='follow').message['tool_calls']
        client=self.client(lambda _:httpx.Response(200,text=wire(native)))
        result=client.decide(self.session.prompt())
        self.assertEqual(result.message['tool_calls'],native)
        self.assertIsNone(result.action)
        self.assertEqual(result.argument_error['reason'],'tool_unavailable_for_current_stage')
        self.assertIsNone(self.session.skill.record['handle'])

    def test_unoffered_tool_is_preserved_but_never_accepted_or_retried(self):
        native=reply('get_navigation_state').message['tool_calls']
        calls=[]
        def handler(request):
            calls.append(request);return httpx.Response(200,text=wire(native))
        with self.assertRaises(ApiError):self.client(handler).decide(self.session.prompt())
        self.assertEqual(len(calls),1)
        record=json.loads(self.store.db.execute("SELECT value FROM events WHERE kind='api_response'").fetchone()[0])
        self.assertEqual(record['tool_calls'],native)
        self.assertEqual(self.session.task_goals.goals,[])

    def test_active_follow_omits_restart_tools_and_handles_an_unoffered_cancel(self):
        self.session.call('record_task',goals=[point_goal('elevator')])
        payload=self.session.prompt()
        payload['current_state']['navigation'].update(stage_type='follow',status='shadow_proposed',
                                                      handle={'call_id':'running-follow'},follow_phase='searching')
        requests=[]
        def handler(request):
            requests.append(json.loads(request.content))
            return httpx.Response(200,text=wire(reply('cancel_navigation').message['tool_calls']))
        result=self.client(handler).decide(payload)
        self.assertIsNone(result.action)
        self.assertEqual(result.argument_error['reason'],'local_follow_owns_recovery')
        offered={entry['function']['name'] for entry in requests[0]['tools']}
        self.assertTrue({'cancel_navigation','fail_task','select_follow_target','start_local_task'}.isdisjoint(offered))
        self.assertTrue({'wait_for_event','complete_subtask'}.issubset(offered))

    def test_model_registration_uses_only_advertised_contract(self):
        requests=[]
        legacy=reply('record_task',goals=[point_goal('elevator')]).message['tool_calls']
        def handler(request):
            requests.append(request)
            return httpx.Response(200,text=wire(legacy))
        result=self.client(handler).decide(self.session.prompt())
        self.assertIsNone(result.action)
        self.assertEqual(result.argument_error['reason'],'invalid_tool_arguments')
        self.assertEqual(len(requests),1)
        self.assertEqual(self.session.task_goals.goals,[])

    def test_model_accepts_new_registration_contract(self):
        action=reply('record_task',goals=[dict(goal_id='g1',stage='point',
            target=dict(id='elevator'),description='到电梯口')])
        client=self.client(lambda _:httpx.Response(200,text=wire(action.message['tool_calls'])))
        result=client.decide(self.session.prompt())
        self.assertEqual(result.action['arguments']['goals'][0]['stage'],'point')

    def test_text_correction_respects_request_limit_without_registering(self):
        raw='建议按航点前往。'
        actor=AgentLoop(self.session,lambda *_:Reply.parse(dict(role='assistant',content=raw)),max_requests=1)
        try:
            actor.tick();actor.model.thread.join(2);actor.tick();actor.tick()
            self.assertEqual(actor.requests,1)
            self.assertEqual(actor.state['reason'],'model_request_limit')
            self.assertFalse(self.session.task_goals.goals)
            event=json.loads(self.store.db.execute("SELECT value FROM events WHERE kind='model_action_missing'").fetchone()[0])
            self.assertFalse(event['correction_requested'])
        finally:actor.close()

    def test_plain_text_correction_can_lead_to_a_real_clarifying_question(self):
        raw='请问您需要我帮您做什么？'
        question='请选择入口一还是入口二？'
        responses=iter([Reply.parse(dict(role='assistant',content=raw)),reply('ask_user',question=question)])
        actor=AgentLoop(self.session,lambda *_:next(responses))
        try:
            for _ in range(2):
                actor.tick();actor.model.thread.join(2);actor.tick()
            self.assertEqual(self.session.state['status'],'needs_clarification')
            self.assertEqual(self.session.state['reason'],question)
            self.assertEqual(actor.requests,2)
            self.assertFalse(self.session.task_goals.goals)
        finally:actor.close()

    def test_execution_handoff_keeps_plan_and_consumed_ids_only(self):
        lookup=reply('lookup_places',name='planning-only-query')
        register=reply('record_task',goals=[dict(goal_id='goal-elevator',stage='point',
            target={'id':'elevator'},description='到电梯口',monitor={'interval_s':8.},
            execution_notes='到达后核对电梯入口')])
        self.session.conversation.commit(lookup,dict(status='planning-only-result'))
        self.session.state['clarifications']=[dict(question='哪一处？',answer='电梯入口')]
        requests=[]
        def work(payload,*_):
            requests.append(payload)
            return register if not payload['current_state']['requirements_registered'] else reply('get_navigation_state')
        actor=AgentLoop(self.session,work)
        try:
            actor.tick();actor.model.thread.join(2);actor.tick();actor.model.thread.join(2)
            execution=json.dumps(requests[1],default=str,ensure_ascii=False)
            for value in ('planning-only-query','planning-only-result',register.message['tool_calls'][0]['id']):
                self.assertNotIn(value,execution)
            self.assertIn('到达后核对电梯入口',execution)
            self.assertIn('哪一处？',execution)
            self.assertEqual(self.session.monitor.settings['interval_s'],8.)
            with self.assertRaises(ValueError):self.session.conversation.validate(register)
        finally:actor.close()

    def test_invalid_arguments_are_returned_to_model_without_dispatch(self):
        native=reply('record_task',goals=[point_goal('elevator')]).message['tool_calls']
        native[0]['function']['arguments']='{"goals":"not an array"}'
        client=self.client(lambda _:httpx.Response(200,text=wire(native)))
        message=client.decide(self.session.prompt())
        actor=AgentLoop(self.session,lambda *_:message)
        try:
            actor.tick();actor.model.thread.join(2);actor.tick()
            feedback=json.loads(self.session.conversation.messages()[-1]['content'])
            self.assertEqual(feedback['path'],['goals'])
            self.assertEqual(self.session.task_goals.goals,[])
            self.assertEqual(self.session.state['status'],'ready')
            self.assertEqual(self.store.db.execute("select count(*) from events where kind='tool_intent'").fetchone()[0],0)
        finally:actor.close()

    def test_clarifying_tool_is_still_available(self):
        response=reply('ask_user',question='请选择哪个入口？')
        result=self.client(lambda _:httpx.Response(200,text=wire(response.message['tool_calls']))).decide(self.session.prompt())
        self.assertEqual(result.action['tool'],'ask_user')
        self.assertEqual(self.session.call('ask_user',**result.action['arguments'])['status'],'waiting_user_answer')

    def test_bad_map_reference_can_be_corrected_without_changing_original_call(self):
        self.session.call('record_task',goals=[point_goal('elevator')])
        native=reply('check_candidate',view_id='invented',pose=[1,2,0]).message['tool_calls']
        requests=[]
        def handler(request):
            requests.append(json.loads(request.content))
            return httpx.Response(200,text=wire(native))
        client=self.client(handler)
        result=client.decide(self.session.prompt())
        self.assertEqual(result.argument_error['reason'],'invalid_tool_reference')
        self.assertIsNone(result.action)
        self.session.conversation.commit(result,result.argument_error)
        client.decide(self.session.prompt())
        previous=next(m for m in requests[-1]['messages'] if m['role']=='assistant')
        self.assertEqual(previous['tool_calls'][0]['function']['arguments'],native[0]['function']['arguments'])


if __name__=='__main__':unittest.main()
