"""Native tool protocol, causal media and bounded dialogue; no live API."""

import copy
import json
from unittest.mock import patch

import httpx

from decision.agent.core.conversation import Conversation
from decision.agent.core.loop import AgentLoop
from decision.agent.core.model import ApiError, ModelTemporarilyUnavailable, cache_messages
from decision.agent.tools.framework import Reply

from tests.fixtures.agent import navigate, point_goal, query_map, reply, wire
from tests.fixtures.sessions import ModelCase


class ConversationTests(ModelCase):
    instruction = '到电梯口'

    def test_cancel_during_network_retry_wait_prevents_another_request(self):
        def work(*_args):
            raise ModelTemporarilyUnavailable()
        actor=AgentLoop(self.session,work)
        with patch('decision.agent.core.loop.time') as clock:
            clock.monotonic.return_value=100.
            actor.tick()
            actor.model.thread.join(1)
            actor.tick()
            self.assertEqual(actor.state['reason'],'model_temporarily_unavailable')
            actor.event('cancel')
            clock.monotonic.return_value=106.
            actor.tick()
            self.assertEqual(actor.state['status'],'cancelled')
            self.assertEqual(actor.requests,1)
        actor.close()

    def test_network_retry_backs_off_and_obeys_longer_service_delay(self):
        failures=iter([None,None,None,None,None,75.,None])
        def work(*_args):
            raise ModelTemporarilyUnavailable(retry_after_s=next(failures))
        actor=AgentLoop(self.session,work)
        with patch('decision.agent.core.loop.time') as clock:
            now=100.
            clock.monotonic.return_value=now
            actor.tick()
            for count,delay in enumerate((5.,10.,20.,40.,60.,75.,60.),start=1):
                actor.model.thread.join(1)
                actor.tick()
                self.assertEqual(actor.model_retry_at,now+delay)
                clock.monotonic.return_value=now+delay-.1
                actor.tick()
                self.assertEqual(actor.requests,count)
                now+=delay
                clock.monotonic.return_value=now
                if count<7:
                    actor.tick()
        actor.close()

    def test_history_budget_counts_utf8_and_resets_after_registration(self):
        from decision.agent.core.store import encode
        conversation = Conversation('去电梯', {}, lambda *_: None)
        for i in range(2):
            conversation.notice('test', index=i, text='电梯口')
        budget = len(encode(list(conversation.exchanges)).encode())
        conversation.history_bytes = budget
        conversation.notice('test', index=2, text='电梯口')
        self.assertEqual(len(conversation.exchanges), 2)
        conversation.history_bytes -= 1
        conversation.notice('test', index=3, text='电梯口')
        self.assertEqual(len(conversation.exchanges), 1)
        conversation.begin_execution([], [])
        for i in range(2):
            conversation.notice('test', index=i)
        self.assertEqual(len(conversation.exchanges), 2)

    def test_native_tool_result_pair_is_sent_on_the_next_request(self):
        seen=[]
        def handle(request):
            seen.append(json.loads(request.content))
            return httpx.Response(200,text=wire(reply('lookup_places',name='').message['tool_calls']))
        client=self.client(handle)
        first=client.decide(self.session.prompt())
        value=self.session.call(first.action['tool'],**first.action['arguments'])
        self.session.conversation.commit(first,value)
        client.decide(self.session.prompt())
        messages=seen[1]['messages']
        assistant=next(m for m in messages if m['role']=='assistant')
        result=next(m for m in messages if m['role']=='tool')
        self.assertEqual(assistant,first.message)
        self.assertEqual(result['tool_call_id'],first.message['tool_calls'][0]['id'])
        self.assertEqual(json.loads(result['content']),value)

    def test_explicit_cache_marks_stable_prefixes_and_preserves_fresh_tail(self):
        original=self.session.prompt()['messages']
        native=reply('lookup_places',name='').message
        original += [native,dict(role='tool',tool_call_id=native['tool_calls'][0]['id'],content='{"status":"available"}'),
                     dict(role='user',content=[dict(type='text',text='current state'),
                          dict(type='image_url',image_url=dict(url='data:image/png;base64,unit'))])]
        frozen=copy.deepcopy(original)
        first=cache_messages('fixed system',original,'explicit')
        self.assertEqual(original,frozen)
        marks=[i for i,m in enumerate(first) if isinstance(m.get('content'),list)
               and any('cache_control' in p for p in m['content'])]
        self.assertEqual(marks,[0,2,len(first)-2])
        self.assertEqual(first[-1],original[-1])
        self.assertEqual(first[-2]['tool_call_id'],native['tool_calls'][0]['id'])
        self.assertEqual(json.loads(first[-2]['content'][0]['text']),dict(status='available'))
        changed=copy.deepcopy(original);changed[-1]['content'][0]['text']='new current state'
        second=cache_messages('fixed system',changed,'explicit')
        self.assertEqual(first[:-1],second[:-1])
        self.assertNotEqual(first[-1],second[-1])
        self.assertNotIn('cache_control',json.dumps(cache_messages('fixed system',original,'implicit')))

    def test_multiple_tool_calls_are_recorded_and_rejected_without_execution_or_retry(self):
        calls=[reply('observe_scene').message['tool_calls'][0],reply('get_navigation_state').message['tool_calls'][0]]
        seen=[]
        def handle(request):
            seen.append(request)
            return httpx.Response(200,text=wire(calls))
        with self.assertRaises(ApiError):self.client(handle).decide(self.session.prompt())
        self.assertEqual(len(seen),1)
        saved=json.loads(self.store.db.execute("SELECT value FROM events WHERE kind='api_response'").fetchone()[0])
        self.assertEqual(saved['tool_calls'],calls)
        self.assertEqual(self.session.conversation.snapshot()['consumed_tool_calls'],0)

    def test_arrival_text_corrected_once_using_current_evidence(self):
        self.assertEqual(navigate(self.session,'elevator')['status'],'accepted')
        self.session.call('wait_for_event',event='navigation')
        self.session.tick()
        self.nav.arrive()
        evidence=[]
        def work(payload,*_):
            state=payload['current_state']
            evidence.append(state['completion_evidence'])
            if len(evidence)==1:
                return Reply.parse(dict(role='assistant',content='已经到达。'))
            self.assertTrue(state['decision_feedback'].strip())
            return reply('complete_subtask',goal_id='elevator',evidence='到达电梯口且已停稳')
        actor=AgentLoop(self.session,work)
        try:
            actor.tick();actor.model.thread.join(2);actor.tick()
            self.assertEqual(self.session.state['status'],'ready')
            self.nav.t+=.1
            actor.tick();actor.model.thread.join(2);actor.tick()
            self.assertEqual(self.session.state['status'],'succeeded')
            self.assertEqual([row['missing'] for row in evidence],[[],[]])
            self.assertGreater(evidence[1]['measurement_stamp_s'],evidence[0]['measurement_stamp_s'])
            self.assertEqual(actor.requests,2)
            self.assertFalse(self.session.state['clarifications'])
        finally:actor.close()

    def test_accepted_goal_waits_for_feedback_before_next_model_request(self):
        self.session.call('record_task',goals=[point_goal('elevator')])
        query_map(self.session)
        calls=[]
        def work(_payload,_observation,view):
            calls.append(1)
            if len(calls)==1:
                return reply('navigate',goal_id='elevator',pose=[5,4,0],
                             view_id=view.record['view_id'],orientation_source='autonomous')
            return reply('check_goal',goal_id='elevator',review_result='satisfied',review_evidence='已到达目标并停稳')
        actor=AgentLoop(self.session,work)
        try:
            actor.tick();actor.model.thread.join(1);actor.tick()
            self.assertEqual(self.session.state['status'],'waiting_navigation')
            self.assertEqual(self.nav.state['status'],'running')
            for _ in range(5):actor.tick()
            self.assertEqual(len(calls),1)
            self.assertEqual(self.session.skill.record['completed'],[])
            self.nav.arrive()
            actor.tick();actor.model.thread.join(1)
            self.assertEqual(len(calls),2)
            actor.tick()
            self.assertEqual(self.session.task_goals.goals[0]['status'],'completed')
        finally:
            actor.close()

    def test_user_cancel_still_cancels_while_waiting_for_navigation(self):
        self.session.call('record_task',goals=[point_goal('elevator')])
        query_map(self.session)
        actor=AgentLoop(self.session,lambda _payload,_observation,view:reply('navigate',goal_id='elevator',
                        pose=[5,4,0],view_id=view.record['view_id'],orientation_source='autonomous'))
        try:
            actor.tick();actor.model.thread.join(1);actor.tick()
            self.assertEqual(self.session.state['status'],'waiting_navigation')
            actor.event('cancel')
            self.assertEqual(self.nav.state['status'],'stopping')
            self.nav.stopped();actor.tick()
            self.assertEqual(self.session.state['status'],'cancelled')
            self.assertFalse(self.session.state['completed_revisions'])
        finally:
            actor.close()

    def test_reused_call_identity_is_rejected_before_second_tool_execution(self):
        response=reply('get_navigation_state')
        actor=AgentLoop(self.session,lambda *_:response)
        try:
            actor.tick();actor.model.thread.join(1);actor.tick()
            actor.model.thread.join(1);actor.tick()
            self.assertEqual(self.session.state['status'],'needs_clarification')
            count=self.store.db.execute("SELECT COUNT(*) FROM events WHERE kind='tool_intent'").fetchone()[0]
            self.assertEqual(count,1)
        finally:actor.close()

    def test_trim_keeps_whole_pairs_original_task_and_authoritative_requirements(self):
        self.session.call('record_task',goals=[point_goal('elevator')])
        self.session.conversation.max_exchanges=2
        for _ in range(5):
            self.session.conversation.commit(reply('get_navigation_state'),dict(status='idle'))
        prompt=self.session.prompt()
        self.assertEqual(prompt['messages'][0]['content'],'到电梯口')
        self.assertEqual(json.loads(prompt['messages'][2]['content'])['source'],'registered_task_plan')
        pairs=prompt['messages'][3:]
        self.assertEqual([m['role'] for m in pairs],['assistant','tool','assistant','tool'])
        for a,b in zip(pairs[::2],pairs[1::2]):self.assertEqual(a['tool_calls'][0]['id'],b['tool_call_id'])
        self.assertEqual(prompt['current_state']['task_goals'][0],dict(goal_id='elevator',status='pending'))
        self.assertEqual(json.loads(prompt['messages'][2]['content'])['requirements'][0]['target_id'],'elevator')
        self.assertNotIn('history',prompt)
        self.assertGreater(self.store.db.execute("SELECT COUNT(*) FROM events WHERE kind='conversation_exchange'").fetchone()[0],2)

    def test_maps_are_current_attachments_and_not_retained_as_history_pixels(self):
        self.session.call('record_task',goals=[point_goal('elevator')])
        view_id=query_map(self.session)
        seen=[]
        outputs=[reply('navigate',goal_id='elevator',pose=[5,4,0],view_id=view_id,orientation_source='autonomous'),
                 reply('wait_for_event',event='navigation')]
        def handle(request):
            body=json.loads(request.content);seen.append(body)
            selected=outputs[len(seen)-1].message['tool_calls']
            if len(seen)==1:
                selected=copy.deepcopy(selected)
                args=json.loads(selected[0]['function']['arguments'])
                state=json.loads(body['messages'][-1]['content'][0]['text'])['state']
                args['view_id']=state['visual_inputs']['maps']['view_id']
                selected[0]['function']['arguments']=json.dumps(args)
            return httpx.Response(200,text=wire(selected))
        client=self.client(handle)
        first=client.decide(self.session.prompt(),spatial_view=self.session.spatial_view)
        self.assertEqual(first.action['arguments']['view_id'],view_id)
        result=self.session.call(first.action['tool'],**first.action['arguments'])
        self.assertEqual(result['status'],'accepted')
        self.session.conversation.commit(first,result)
        client.decide(self.session.prompt(),spatial_view=self.session.spatial_view)
        def images(body):
            return [part for m in body['messages'] if isinstance(m.get('content'),list)
                    for part in m['content'] if part['type']=='image_url']
        self.assertEqual(len(images(seen[0])),3)
        self.assertEqual(len(images(seen[1])),3)
        self.assertEqual(seen[0]['messages'][1],seen[1]['messages'][1])
        self.assertEqual(sum(p['type']=='image_url' for p in seen[1]['messages'][-1]['content']),2)
        self.assertNotIn('data:image',json.dumps(self.session.conversation.messages()))
        self.assertEqual(self.session.spatial_view.record['source_stamp_s'],self.nav.state['stamp_s'])
