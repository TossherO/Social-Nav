"""Model selection by task phase and projection of tool results into messages."""

import copy
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx

from decision.agent.cli import main
from decision.agent.core.model import Model
from decision.agent.core.model_projection import ModelProjection, ModelReferenceNames
from decision.agent.core.model_settings import DEFAULT_MODEL, GPT_MODEL
from decision.agent.core.session import AgentSession
from decision.agent.core.store import Budget, Store
from decision.agent.tools.framework import EXECUTION_TOOLS, native_tools
from decision.agent.workflows.common import make_loop, model_options

from tests.fixtures.agent import follow_goal, navigate, point_goal, reply, wire
from tests.fixtures.sessions import AgentCase, CompositionCase


class ModelPhaseTests(AgentCase):
    def setUp(self):
        super().setUp()
        self.path = self.root / 'session.sqlite'
        self.session = AgentSession('到电梯口', self.catalog, self.nav, self.store)
        api = patch('decision.agent.core.model.api_work')
        self.api = api.start()
        self.addCleanup(api.stop)

    def make_actor(self):
        args = SimpleNamespace(actions=None, api_config='unused', cache_mode='implicit', max_requests=8,
                               model=GPT_MODEL, planning_thinking_mode='medium', execution_thinking_mode='off',
                               monitor_thinking_mode='low')
        actor = make_loop(args, self.session, self.path)
        self.addCleanup(actor.close)
        return actor

    def turn(self, actor, response, phase, effort):
        self.api.reset_mock()
        self.api.side_effect = response if isinstance(response, Exception) else None
        self.api.return_value = response
        limit = actor.requests + 1
        actor.before_request = lambda current: current.requests < limit
        actor.tick()
        self.assertEqual(actor.requests, limit)
        actor.model.thread.join(3)
        self.assertFalse(actor.model.thread.is_alive())
        actor.tick()
        self.api.assert_called_once()
        kwargs = self.api.call_args.kwargs
        self.assertEqual((kwargs['model_name'], kwargs['decision_phase'], kwargs['thinking_mode']),
                         (GPT_MODEL, phase, effort))

    def test_registration_and_ordinary_execution_use_their_own_efforts(self):
        actor = self.make_actor()
        self.turn(actor, reply('record_task', goals=[point_goal('elevator')]), 'registration', 'medium')
        self.assertIsNotNone(self.session.monitor.settings)
        self.turn(actor, reply('ask_user', question='现在出发吗？'), 'execution', 'off')

    def test_timer_and_confirmed_arrival_are_monitor_requests(self):
        self.session.call('record_task', goals=[point_goal('elevator')])
        self.session.call('set_navigation_monitor', goal_id='elevator', focus='电梯口', interval_s=5)
        self.assertEqual(navigate(self.session, 'elevator')['status'], 'accepted')
        self.session.call('wait_for_event', event='navigation')
        self.session.tick()
        actor = self.make_actor()
        self.nav.t = 5.1
        self.turn(actor, reply('wait_for_event', event='navigation'), 'monitor', 'low')
        self.nav.arrive()
        self.turn(actor, reply('check_goal', goal_id='elevator'), 'monitor', 'low')

    def test_registered_elevator_uses_monitor_only_during_the_independent_request(self):
        self.session.call('record_task', goals=[point_goal('elevator')])
        self.session.elevator = SimpleNamespace(transition=SimpleNamespace(status='monitoring_ride'))
        actor = self.make_actor()
        for phase in ('monitoring_ride', 'awaiting_destination_localization'):
            self.session.elevator.transition.status = phase
            payload = dict(current_state=dict(requirements_registered=True, ride=dict(status=phase)),
                           ride_inputs=[('current_elevator_rgb', {}, b'', 'JPEG')])
            payload['decision_phase'] = self.session.take_model_phase(payload)
            actor.work(payload, None, None)
            self.assertEqual(self.api.call_args.kwargs['decision_phase'], 'monitor')
        self.turn(actor, reply('ask_user', question='现在出发吗？'), 'execution', 'off')

    def test_follow_starts_in_execution_and_monitors_only_matching_live_feedback(self):
        fixture = CompositionCase()
        fixture.setUp()
        self.addCleanup(fixture.tearDown)
        session = fixture.session
        session.call('record_task', goals=[follow_goal('person')])
        ref = fixture.select_follow()
        self.assertEqual(session.take_model_phase(session.prompt()), 'execution')
        self.assertEqual(session.call('start_local_task', goal_id='person', task_type='follow',
                                      reference_id=ref)['status'], 'accepted')
        self.assertEqual(session.take_model_phase(session.prompt()), 'execution')
        session.tick()
        self.assertEqual(session.take_model_phase(session.prompt()), 'monitor')
        fixture.nav.state['follow_status']['handle'] = None
        self.assertEqual(session.take_model_phase(session.prompt()), 'execution')

    def test_model_defaults_and_global_override(self):
        for mode in ('off','low','medium'):
            self.assertEqual(model_options(SimpleNamespace(planning_thinking_mode=mode)),
                             (DEFAULT_MODEL,dict(registration=mode,execution='off',monitor='off')))
        self.assertEqual(model_options(SimpleNamespace()),
                         (DEFAULT_MODEL, dict(registration='low', execution='off', monitor='off')))
        self.assertEqual(model_options(SimpleNamespace(model=GPT_MODEL)),
                         (GPT_MODEL, dict(registration='low', execution='low', monitor='low')))
        self.assertEqual(model_options(SimpleNamespace(model=GPT_MODEL, thinking_mode='xhigh')),
                         (GPT_MODEL, dict(registration='xhigh', execution='xhigh', monitor='xhigh')))

    def test_live_workflows_reject_scripted_actions_before_dispatch(self):
        for mode, module in (('manual', 'manual'), ('execute', 'live')):
            args = ['agent', mode, '--instruction', '到电梯口', '--output', 'unused',
                    '--runtime-socket', 'unused', '--actions', 'unused']
            with self.subTest(mode=mode), patch('sys.argv', args), redirect_stderr(StringIO()), \
                    patch(f'decision.agent.workflows.{module}.run') as dispatch:
                with self.assertRaises(SystemExit) as error:
                    main()
                self.assertEqual(error.exception.code, 2)
                dispatch.assert_not_called()


class ModelProjectionTests(unittest.TestCase):
    @staticmethod
    def state(*, goal_id='g1', view='original-view', rgb='original-rgb', **selected):
        return dict(
            next_goal_id=goal_id, selected_goal=dict(goal_id=goal_id, **selected),
            visual_inputs=dict(maps=dict(available=True, view_id=view),
                               rgb=dict(available=True, observation_id=rgb)),
        )

    def test_model_can_use_registered_first_point_without_retyping_pose_or_ids(self):
        captured = []
        message = [dict(id='compact-navigation', type='function',
                        function=dict(name='navigate', arguments='{}'))]

        def handle(request):
            captured.append(json.loads(request.content))
            return httpx.Response(200, text=wire(message))

        projection = ModelProjection()
        projection.allow(self.state(selection=None, initial_pose=[3, 4, 1.2], initial_point_id='elevator',
                                    heading_required=True, allowed_orientation_sources=['user']))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root/'fixture.json'
            config.write_text(json.dumps(dict(base_url='https://unit.invalid/v1', api_key='fixture')))
            store = Store(root/'session.sqlite')
            budget = Budget(root/'budget.sqlite')
            try:
                reply = Model(config, budget, store, transport=httpx.MockTransport(handle)).request(
                    'test', [], tool_names=('navigate',), projection=projection)
            finally:
                budget.close()
                store.close()

        schema = captured[0]['tools'][0]['function']['parameters']
        self.assertEqual(schema['required'], [])
        self.assertFalse({'goal_id', 'view_id', 'orientation_source'} & schema['properties'].keys())
        self.assertEqual(reply.message['tool_calls'], message)
        self.assertEqual(reply.action, dict(tool='navigate', arguments=dict(
            goal_id='g1', view_id='original-view', point_id='elevator', yaw=1.2, orientation_source='user')))

    def test_held_navigation_only_offers_future_events(self):
        from decision.agent.experiments.protocol import Projection
        for projection in (ModelProjection(), Projection()):
            pending=dict(missing=['matching_task_navigation_and_stop_not_proven'])
            projection.allow(dict(self.state(), navigation=dict(status='held'),completion_evidence=pending))
            self.assertNotIn('cancel_navigation',projection.available_tools(('cancel_navigation',)))
            self.assertNotIn('complete_subtask',projection.available_tools(('complete_subtask',)))
            wait, = projection.tools(native_tools(('wait_for_event',)))
            events = wait['function']['parameters']['properties']['event']['enum']
            self.assertNotIn('navigation', events)
            self.assertIn('observation', events)

    def test_navigation_and_visual_review_availability_tracks_the_current_stop(self):
        names = ('navigate', 'record_monitor_review', 'wait_for_event', 'complete_subtask')
        state = self.state(visual_adjustment=dict(review=None))
        before_arrival = ModelProjection()
        before_arrival.allow(state)
        self.assertEqual(before_arrival.available_tools(names), ('navigate', 'wait_for_event', 'complete_subtask'))

        state.update(completion_evidence=dict(arrival_stamp_s=10.))
        arrived = ModelProjection()
        arrived.allow(state)
        self.assertEqual(arrived.available_tools(names), ('record_monitor_review', 'wait_for_event', 'complete_subtask'))
        review = dict(tool='record_monitor_review', arguments=dict(result='partly_satisfied', evidence='看见门，另一侧被挡'))
        self.assertEqual(arrived.resolve_action(arrived.validate_action(review))['arguments']['observation_id'],
                         'original-rgb')

        state['selected_goal']['visual_adjustment']['review'] = dict(result='partly_satisfied')
        state.update(task_monitor=dict(continuous_region_id='lobby', conditional_review=dict(phase='reviewing')))
        reviewing = ModelProjection()
        reviewing.allow(state)
        self.assertEqual(reviewing.available_tools(names), names)
        self.assertNotIn('observation_id', reviewing.validate_action(review)['arguments'])
        review['arguments']['visual_priority'] = 'required'
        self.assertEqual(reviewing.resolve_action(reviewing.validate_action(review))['arguments']['observation_id'],
                         'original-rgb')

        state['task_monitor'] = {}
        state['completion_evidence']['missing'] = ['current_rgb']
        waiting = ModelProjection()
        waiting.allow(state)
        self.assertNotIn('record_monitor_review',waiting.available_tools(names))
        self.assertIn('wait_for_event',waiting.available_tools(names))
        self.assertNotIn('complete_subtask',waiting.available_tools(names))
        wait = waiting.tools(native_tools(('wait_for_event',)))[0]['function']
        self.assertIn('event="observation"', wait['description'])
        state['completion_evidence']['missing'] = ['new_rgb_after_unsatisfied_visual_review']
        again = ModelProjection()
        again.allow(state)
        self.assertNotIn('complete_subtask', again.available_tools(names))
        self.assertIn('navigate', again.available_tools(names))

    def test_known_execution_stage_keeps_its_actions_and_common_controls(self):
        actions = {'navigate', 'navigate_route', 'select_follow_target', 'start_local_task',
                   'pause_map_localization', 'restart_map_localization', 'record_elevator_observation'}
        controls = {'wait_for_event', 'cancel_navigation', 'lookup_places', 'ask_user', 'fail_task',
                    'complete_subtask', 'observe_scene', 'check_candidate', 'set_navigation_monitor'}
        for stage, kind, expected in (
            ('navigation', 'point', {'navigate'}),
            ('navigation', 'region', {'navigate'}),
            ('navigation', 'reference', {'navigate'}),
            ('navigation', 'route', {'navigate_route'}),
            ('navigation', 'sequence', {'navigate_route'}),
            ('follow', 'skill', {'select_follow_target', 'start_local_task'}),
            ('seating', 'skill', {'start_local_task'}),
            ('observation', 'skill', set()),
            ('elevator', 'skill', {'pause_map_localization'}),
        ):
            with self.subTest(stage=stage, kind=kind):
                state = self.state()
                state['completion_evidence'] = dict(requirement=dict(goal_id='g1', stage_type=stage, kind=kind))
                if stage == 'follow':
                    state['visual_inputs']['rgb']['has_numbered_people'] = True
                    state['follow_reference'] = dict(reference_id='person')
                if stage == 'seating':
                    state['seating_start'] = dict(stopped=True)
                projection = ModelProjection()
                projection.allow(state)
                offered = set(projection.available_tools(EXECUTION_TOOLS))
                self.assertEqual(offered & actions, expected)
                expected_controls = controls
                if stage == 'seating':
                    expected_controls = controls - {'check_candidate', 'complete_subtask', 'set_navigation_monitor'}
                self.assertTrue(expected_controls <= offered)
                self.assertNotIn('read_keyframe', offered)
                self.assertNotIn('record_monitor_review', offered)

        state.update(keyframes=[dict(keyframe_id='stored-keyframe')],
                     task_monitor=dict(continuous_region_id='lobby', conditional_review=dict(phase='reviewing')))
        projection = ModelProjection()
        projection.allow(state)
        self.assertTrue({'read_keyframe', 'record_monitor_review'} <= set(projection.available_tools(EXECUTION_TOOLS)))
        del state['completion_evidence']
        uncertain = ModelProjection()
        uncertain.allow(state)
        self.assertEqual(uncertain.available_tools(EXECUTION_TOOLS), EXECUTION_TOOLS)

    def test_follow_requires_a_numbered_view_to_select_and_a_saved_person_to_start(self):
        state = self.state()
        state['completion_evidence'] = dict(requirement=dict(goal_id='g1', stage_type='follow', kind='skill'))
        first = ModelProjection()
        first.allow(state)
        self.assertTrue({'select_follow_target', 'start_local_task'}.isdisjoint(first.available_tools(EXECUTION_TOOLS)))
        state['saved_follow_references'] = [dict(reference_id='person')]
        selected = ModelProjection()
        selected.allow(state)
        schema = selected.tools(native_tools(('start_local_task',)))[0]['function']['parameters']
        self.assertEqual(list(schema['properties']), ['reference_id'])
        self.assertEqual(schema['required'], ['reference_id'])
        action = selected.validate_action(dict(tool='start_local_task',arguments=dict(reference_id='r1')))
        self.assertEqual(selected.resolve_action(action)['arguments'],
                         dict(goal_id='g1', task_type='follow', reference_id='person'))

    def test_registered_round_table_offers_bound_t3_start_only_when_ready(self):
        state = self.state()
        state['completion_evidence'] = dict(
            requirement=dict(goal_id='g1', stage_type='seating', kind='skill', table_id='p-03-2'))
        state['seating_start'] = dict(table_id='p-03-2', stopped=True)
        projection = ModelProjection()
        projection.allow(state)
        offered = projection.available_tools(EXECUTION_TOOLS)
        self.assertIn('start_local_task', offered)
        self.assertNotIn('check_candidate', offered)
        self.assertNotIn('navigate', offered)
        tool, = projection.tools(native_tools(['start_local_task']))
        self.assertEqual(set(tool['function']['parameters']['properties']), {'target_description'})
        self.assertEqual(tool['function']['parameters']['required'], [])
        action = projection.validate_action(dict(tool='start_local_task', arguments={}))
        self.assertEqual(action['arguments'], dict(goal_id='g1', task_type='seating'))

        state['seating_start']['stopped'] = False
        moving = ModelProjection()
        moving.allow(state)
        self.assertNotIn('start_local_task', moving.available_tools(EXECUTION_TOOLS))
        self.assertIn('wait_for_event', moving.available_tools(EXECUTION_TOOLS))

    def test_projected_references_resolve_without_changing_source_or_native_protocol(self):
        raw_view='a'*64;raw_observation='scene:'+'b'*64;raw_candidate='c'*64
        native_id='tool_call_'+'d'*32
        content=dict(source='runtime_current_state',state=dict(task_id='e'*32,
            map=dict(valid=True,catalog_fingerprint='f'*64),
            visual_inputs=dict(maps=dict(view_id=raw_view),rgb=dict(observation_id=raw_observation)),
            follow_candidates=dict(binding=raw_candidate),image_sha256='1'*64))
        messages=[dict(role='user',content=json.dumps(content)),
                  dict(role='assistant',content=None,tool_calls=[dict(id=native_id,type='function',
                       function=dict(name='check_candidate',arguments=json.dumps(dict(view_id=raw_view,pose=[0,0,0]))))]),
                  dict(role='tool',tool_call_id=native_id,content=json.dumps(dict(status='available',view_id=raw_view)))]
        original=copy.deepcopy(messages);projection=ModelProjection();projection.allow(content['state'])
        projected=projection.messages(messages)
        result=json.loads(projected[0]['content'])['state']
        self.assertNotIn('task_id',result);self.assertNotIn('image_sha256',result)
        self.assertNotIn('catalog_fingerprint',result['map']);self.assertTrue(result['map']['valid'])
        view=result['visual_inputs']['maps']['view_id'];obs=result['visual_inputs']['rgb']['observation_id']
        self.assertNotIn('binding',result['follow_candidates'])
        self.assertEqual((view,obs),('v1','o1'))
        self.assertEqual(json.loads(projected[1]['tool_calls'][0]['function']['arguments'])['view_id'],view)
        self.assertEqual(json.loads(projected[2]['content'])['view_id'],view)
        self.assertEqual(projected[1]['tool_calls'][0]['id'],native_id)
        self.assertEqual(projected[2]['tool_call_id'],native_id)
        action=dict(tool='test',arguments=dict(view_id=view,observation_id=obs))
        self.assertEqual(projection.resolve_action(action)['arguments'],dict(view_id=raw_view,
            observation_id=raw_observation))
        self.assertEqual(messages,original)
        self.assertEqual(ModelProjection(projection.names).reference('view',raw_view),view)

    def test_unknown_or_wrong_kind_reference_is_never_guessed(self):
        projection=ModelProjection();projection.allow(dict(visual_inputs=dict(maps=dict(view_id='a'*64))))
        view=projection.reference('view','a'*64)
        for value in ('o99','a'*64,view):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    projection.resolve_action(dict(tool='x',arguments=dict(observation_id=value)))

    def test_current_follow_reference_and_keyframe_lookup(self):
        projection=ModelProjection()
        track=['tracking-session-'+'a'*32,2,'43']
        state=dict(visual_inputs={},keyframes=[dict(keyframe_id='b'*64)],visible_keyframe_ids=['b'*64],
                   follow_reference=dict(reference_id='c'*64,track=dict(identity=track)),
                   navigation=dict(feedback=dict(target_identity=track)),
                   map_binding=dict(valid=True,map_id='d'*64))
        projection.allow(state)
        result=projection.project(state)
        self.assertTrue(result['map_binding']['valid']);self.assertNotIn('map_id',result['map_binding'])
        self.assertEqual(result['follow_reference']['track']['identity'],'p1')
        self.assertEqual(result['navigation']['feedback']['target_identity'],'p1')
        self.assertEqual(projection.resolve_action(dict(tool='read_keyframe',
            arguments=dict(keyframe_id=result['visible_keyframe_ids'][0])))['arguments']['keyframe_id'],'b'*64)
        self.assertEqual(projection.resolve_action(dict(tool='start_local_task',
            arguments=dict(reference_id=result['follow_reference']['reference_id'])))['arguments']['reference_id'],'c'*64)

    def test_history_keeps_source_aliases_without_granting_access_after_a_source_change(self):
        first_state = dict(visual_inputs=dict(maps=dict(view_id='a'*64),rgb=dict(observation_id='b'*64)),
                           follow_reference=dict(reference_id='c'*64),keyframes=[dict(keyframe_id='d'*64)])
        names=ModelReferenceNames()
        first = ModelProjection(names)
        first.allow(first_state)
        old = first.project(first_state)
        args = dict(goal_id='g1', task_type='follow', reference_id=old['follow_reference']['reference_id'])
        protocol = 'tool_call_'+'1'*32
        history = [
            dict(role='assistant',content=None,tool_calls=[dict(id=protocol,type='function',
                 function=dict(name='start_local_task',arguments=json.dumps(args)))]),
            dict(role='tool',tool_call_id=protocol,content=json.dumps(dict(status='accepted',evidence=first_state))),
        ]
        second = ModelProjection(names)
        second.allow(dict(visual_inputs=dict(maps=dict(view_id='e'*64),rgb=dict(observation_id='f'*64)),
                          follow_reference=dict(reference_id='2'*64),keyframes=[dict(keyframe_id='3'*64)]))
        projected = second.messages(history)
        self.assertEqual(projected[0],history[0])
        self.assertEqual(json.loads(projected[1]['content'])['evidence'],old)
        for key, reference in (
            ('view_id', old['visual_inputs']['maps']['view_id']),
            ('observation_id', old['visual_inputs']['rgb']['observation_id']),
            ('reference_id', old['follow_reference']['reference_id']),
            ('keyframe_id', old['keyframes'][0]['keyframe_id']),
        ):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                second.resolve_action(dict(tool='test',arguments={key:reference}))
        self.assertEqual(second.resolve_action(dict(tool='start_local_task',
            arguments=dict(reference_id=second.reference('ref','2'*64))))['arguments']['reference_id'],'2'*64)
        self.assertEqual(second.reference('ref','2'*64),'r2')

    def test_map_labels_feedback_and_rejected_arguments_preserve_semantic_evidence(self):
        original_view='a'*64
        original_map='b'*64
        rejected_value='c'*64
        protocol='tool_call_'+'d'*32
        content = [dict(type='text',text=json.dumps(dict(source='current_spatial_view',
                        view=dict(view_id=original_view,annotation_reference=dict(reference_map_id=original_map))))),
                   dict(type='text',text='current map | view_id='+original_view),
                   dict(type='image_url',image_url=dict(url='data:image/png;base64,unit'))]
        args = dict(pose=[1,2,3], view_id=rejected_value, point_ids=['elevator'])
        rejected = dict(status='refused',reason='invalid_tool_arguments',tool='check_candidate',path=['view_id'],
                        detail=f'{rejected_value!r} is too long for view_id')
        original = [
            dict(role='assistant',content=None,tool_calls=[dict(id=protocol,type='function',
                 function=dict(name='check_candidate',arguments=json.dumps(args)))]),
            dict(role='tool',tool_call_id=protocol,content=json.dumps(rejected)),
            dict(role='user',content=content),
        ]
        projection=ModelProjection()
        projection.allow(dict(visual_inputs=dict(maps=dict(view_id=original_view))))
        projected=projection.messages(original)
        metadata=json.loads(projected[-1]['content'][0]['text'])
        view=metadata['view']['view_id']
        self.assertEqual(projected[-1]['content'][1]['text'],'current map | view_id='+view)
        self.assertEqual(projected[-1]['content'][2],content[2])
        self.assertEqual(metadata['view']['annotation_reference']['reference_map_id'],projection.reference('map',original_map))
        self.assertEqual(projected[0]['tool_calls'][0]['id'],projected[1]['tool_call_id'])
        cleaned=json.loads(projected[0]['tool_calls'][0]['function']['arguments'])
        self.assertEqual(cleaned,dict(args,view_id='[internal ID]'))
        feedback=json.loads(projected[1]['content'])
        self.assertEqual(feedback,dict(rejected,detail="'[internal ID]' is too long for view_id"))
        self.assertIn(rejected_value,original[0]['tool_calls'][0]['function']['arguments'])
        self.assertIn(rejected_value,original[1]['content'])
