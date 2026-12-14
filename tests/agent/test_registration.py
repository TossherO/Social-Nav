"""Task registration, input validation and reuse of saved plans."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from decision.agent import CONFIG_DIR
from decision.agent.core.loop import AgentLoop
from decision.agent.core.model import ApiError, REGISTRATION_TOOLS
from decision.agent.core.reuse import load_registered_task, verify_registered_task
from decision.agent.core.session import AgentSession
from decision.agent.core.store import Store
from decision.agent.core.tasks import TaskGoals
from decision.agent.tools.framework import validate_call
from decision.agent.tools.places import Catalog

from tests.fixtures.agent import point_goal, reply, wire
from tests.fixtures.sessions import ModelCase


class RegistrationTests(ModelCase):
    instruction = '先到电梯，再到大厅'

    def test_seating_registration_accepts_named_tables_without_shape_annotations(self):
        from types import SimpleNamespace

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

        stub = SimpleNamespace(task_goals=tasks)
        with patch('decision.agent.core.seating.start_selection') as start:
            AgentSession.start_local_task(stub, 'g1', 'seating')
            self.assertEqual(start.call_args.kwargs, {'table_id': 'other'})
            self.assertEqual(start.call_args.args[2:], ('在指定桌旁停靠', None))
            refusal = AgentSession.start_local_task(stub, 'g1', 'seating', table_id='p-03-1')
            self.assertEqual(refusal['reason'], 'seating_use_registered_table')
            self.assertEqual(start.call_count, 1)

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
        self.assertEqual(first['messages'][0]['content'], (CONFIG_DIR/'registration_prompt.txt').read_text().strip())
        self.session.call('record_task',goals=[point_goal('elevator')])
        client.decide(self.session.prompt())
        second=requests[-1]
        self.assertEqual(second['tool_choice'],'required')
        self.assertFalse(second['parallel_tool_calls'])
        self.assertEqual(second['messages'][0]['content'], (CONFIG_DIR/'system_prompt.txt').read_text().strip())
        execution = {t['function']['name'] for t in second['tools']}
        self.assertTrue({'navigate', 'complete_subtask'} <= execution)
        self.assertTrue({'finish_local_task','check_goal','finish_task','navigate_route','start_local_task',
                         'select_follow_target','restart_map_localization','read_keyframe'}.isdisjoint(execution))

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


class RegistrationContractTests(unittest.TestCase):
    def setUp(self):
        self.catalog = Catalog.load(CONFIG_DIR/'simulation.json')

    def test_structured_requirements_keep_numeric_and_visual_constraints(self):
        goal=dict(goal_id='g1',stage='reference',description='到窗户附近，必须看到门，尽量看到电梯',
            target=dict(id='front_window'),conditions=dict(max_distance_m=2.,facing='elevator',
                visual=[dict(description='看到门',priority='required'),
                        dict(description='看到电梯',priority='preferred')]),
            monitor=dict(interval_s=15.),execution_notes='核对实际观察')
        validate_call(dict(tool='record_task',arguments=dict(goals=[goal])))
        task=TaskGoals(self.catalog);task.record([goal])
        req=task.goals[0]['requirement']
        self.assertEqual((req['kind'],req['target_id']),('reference','front_window'))
        self.assertEqual(req['max_distance_m'],2.)
        self.assertEqual(req['facing'],'elevator')
        self.assertEqual(req['semantic_conditions'],['看到门'])
        self.assertEqual(req['visual_preferences'],['看到电梯'])
        self.assertEqual(req['execution_notes'],'核对实际观察')
        self.assertEqual(task.monitor_for(req),dict(interval_s=15.))

    def test_bad_target_is_rejected_and_task_remains_unregistered(self):
        task=TaskGoals(self.catalog)
        goal=dict(goal_id='g',stage='point',description='去电梯',target=dict(id='elevator',position=[5.,4.]))
        with self.assertRaisesRegex(ValueError,'exactly one'):
            task.record([goal])
        self.assertEqual(task.goals,[])

    def test_wait_clause_must_come_from_user_and_is_preserved_in_execution_plan(self):
        task=TaskGoals(self.catalog)
        goal=dict(goal_id='g',stage='point',description='到电梯口',target=dict(id='elevator'),
                  conditions=dict(wait_after='等我通知再乘梯'))
        with self.assertRaisesRegex(ValueError,'wait_after'):
            task.record([goal],user_messages=['到电梯口，再乘梯'])
        self.assertFalse(task.goals)
        task.record([goal],user_messages=['到电梯口，等我通知再乘梯'])
        self.assertEqual(task.execution_plan()[0]['wait_after'],'等我通知再乘梯')

    def test_local_task_plan_includes_required_follow_selection_only_for_follow(self):
        task=TaskGoals(self.catalog)
        task.record([dict(goal_id='f',stage='follow',description='跟随指定人物'),
                     dict(goal_id='s',stage='seating',description='到桌边停靠')])
        follow,seating=task.execution_plan()
        self.assertEqual(follow['execution_tools'],['select_follow_target','start_local_task','complete_subtask'])
        self.assertEqual(seating['execution_tools'],['start_local_task','complete_subtask'])


class ReuseTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.path=Path(self.temp.name)/'session.sqlite'
        self.goal=dict(goal_id='a',kind='point',target_id='door',description='到门')
        self.state=dict(task_id='old',revision=1,instruction='到门',initial_floor='floor2',clarifications=[],
            task_goals=[dict(requirement=self.goal,status='completed',selected=dict(pose=[1,2,0]),completion={'proof':'old'})])
        self.annotations=dict(points=[dict(place_id='door',name='门',pose=[1,2,0],reference='base_link')],regions=[])
        self.asset=dict(frame_id='map',localization_map_id='map-id',global_binding='static',annotations=self.annotations)
        self.catalog = Catalog(dict(floor_id='floor2', frame_id='map', localization_map_id='map-id',
                                    map_snapshot_id='static', places=self.annotations['points']))
        self.catalogs = {'floor2': self.catalog}
        store=Store(self.path)
        store.save(self.state,'task_created',{})
        store.event('reference_map_prepared',dict(frame_id='map',global_binding='static',annotations=self.annotations))
        store.event('model_action_applied',dict(call=dict(tool='record_task'),context=dict(task_id='old',revision=1,
            map_binding=dict(valid=True,map_id='map-id')),result=dict(status='recorded',original_instruction='到门',
            goals=[dict(requirement=self.goal)])))
        store.close()

    def test_cross_floor_provenance_covers_each_registered_floor(self):
        db=Store(self.path)
        second=dict(self.asset,localization_map_id='floor1-map',global_binding='floor1-static')
        db.event('task_asset_provenance',dict(floors={'floor2':self.asset,'floor1':second}))
        elevator=dict(goal_id='lift',kind='skill',target_id='',description='乘梯',stage_type='elevator',
                      floor_id='floor2',to_floor='floor1')
        state=copy.deepcopy(self.state);state['task_goals']=[dict(requirement=elevator,status='pending')]
        db.save(state,'user_event',{})
        db.event('model_action_applied',dict(call=dict(tool='record_task'),context=dict(task_id='old',revision=1,
            map_binding=dict(valid=True,map_id='map-id')),result=dict(status='recorded',original_instruction='到门',
            goals=[dict(requirement=elevator)])))
        db.close()
        plan=load_registered_task(self.path)
        self.assertEqual(set(plan['assets']),{'floor1','floor2'})
        first_floor = Catalog(dict(self.catalog.value, floor_id='floor1', localization_map_id='floor1-map',
                                   map_snapshot_id='floor1-static'))
        with patch('decision.agent.core.reuse.catalog_assets',return_value={'floor2':self.asset,'floor1':second}):
            verify_registered_task(plan,dict(self.catalogs, floor1=first_floor),'floor2')
            with self.assertRaisesRegex(ValueError,'全部楼层'):verify_registered_task(plan,self.catalogs,'floor2')
