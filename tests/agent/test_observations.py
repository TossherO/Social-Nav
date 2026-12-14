"""Causal observations, asynchronous cancellation and nonexecuting boundaries."""

import base64
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from decision.agent.adapters.runtime import ObservationWorker, RuntimeClient
from decision.agent.core.async_model import AsyncModel
from decision.agent.core.loop import AgentLoop
from decision.agent.core.session import AgentSession
from decision.agent.tools.observations import Observation
from perception.environment.layers import load_config
from perception.environment.scene import assemble_scene
from runtime.command import AgentState, CommandInbox

from tests.fixtures.agent import follow_goal, navigate, reply
from tests.fixtures.follow import candidate_observation
from tests.fixtures.scenes import snapshot
from tests.fixtures.sessions import AgentCase


class ObservationLoopTests(AgentCase):
    def setUp(self):
        super().setUp()
        self.scene = assemble_scene(snapshot(), clock_domain='synthetic', settings=load_config()['scene'])
        self.observation = Observation.from_scene(self.scene, rgb=dict(pixels=np.zeros((20, 30, 3), np.uint8),
            stamp_s=9.95, frame_id='camera', source=dict(kind='unit_fixture')), source=dict(scene='fixture', expected='not_for_model'))
        self.nav.clock_domain = 'synthetic'
        self.nav.state.update(clock_domain='synthetic', session_id='local', frame_id='odom')
        self.nav.observe = lambda: self.observation
        self.tools = AgentSession('unit task', self.catalog, self.nav, self.store)

    def test_rgb_future_or_stale_rejected_before_model(self):
        for stamp in (10.01, 9.7):
            with self.assertRaises(ValueError):
                Observation.from_scene(self.scene, rgb=dict(pixels=np.zeros((20, 30, 3), np.uint8), stamp_s=stamp, frame_id='camera'))

    def test_async_cancel_returns_without_wait_and_late_result_is_invalidated(self):
        worker = AsyncModel()
        gate = threading.Event()
        worker.submit('plan', {'task_id': 'old'}, lambda: gate.wait(1))
        began = time.monotonic()
        worker.invalidate()
        self.assertLess(time.monotonic()-began, .1)
        gate.set()
        worker.thread.join(1)
        self.assertTrue(worker.poll()['stale'])
        worker.close()

    def test_async_queue_is_bounded(self):
        worker = AsyncModel()
        gate = threading.Event()
        worker.submit('plan', {}, lambda: gate.wait(1))
        with self.assertRaises(RuntimeError):
            worker.submit('plan', {}, lambda: {})
        gate.set()
        worker.thread.join(1)
        worker.poll()
        worker.close()

    def test_localization_failure_discards_an_inflight_observation_before_agent_or_seating(self):
        started=threading.Event()
        resume=threading.Event()
        published=[]
        seats=[]
        invalidated=[]
        seating=SimpleNamespace(observe=lambda *args:seats.append(args[0]),invalidate_observations=invalidated.append)
        worker=ObservationWorker(lambda record,image:published.append(record),seating=seating)
        from_scene=Observation.from_scene

        def delayed(*args,**kwargs):
            started.set()
            if not resume.wait(3):raise TimeoutError('Test did not release observation')
            return from_scene(*args,**kwargs)

        try:
            with patch.object(Observation,'from_scene',side_effect=delayed):
                pixels=np.zeros((20,30,3),np.uint8)
                self.assertTrue(worker.submit(self.scene,pixels,9.95,'camera'))
                self.assertTrue(started.wait(3))
                worker.invalidate_observations('localization_invalid')
                self.assertTrue(worker.submit(self.scene,pixels,9.95,'camera'))
                resume.set()
                worker.close()
        finally:
            resume.set()
            if not worker.closed:worker.close()
        self.assertEqual(invalidated,['localization_invalid'])
        self.assertEqual(seats,[self.scene])
        self.assertEqual(len(published),1)

    def test_oversized_png_drops_only_one_frame_for_agent_and_seating(self):
        state, seated, dropped = AgentState(), [], threading.Event()
        metrics = SimpleNamespace(transfer=lambda *_: None, event=lambda *_: dropped.set())
        seating = SimpleNamespace(observe=lambda *args: seated.append(args[1]),
                                  invalidate_observations=lambda *_: None)
        worker = ObservationWorker(state.publish_observation, metrics=metrics, seating=seating)
        try:
            pixels = np.random.default_rng(1).integers(0, 256, (720, 1280, 3), dtype=np.uint8)
            self.assertTrue(worker.submit(self.scene, pixels, 9.95, 'camera'))
            self.assertTrue(dropped.wait(3))
            worker.invalidate_observations('reset')
            self.assertTrue(worker.submit(self.scene, pixels[:30, :20], 9.95, 'camera'))
        finally:
            report = worker.close()
        self.assertEqual(report['dropped'], 1)
        self.assertEqual(report['last_drop'], 'image_exceeds_ipc_budget')
        self.assertIsNone(report['error'])
        self.assertEqual(len(seated), 1)
        self.assertEqual(state.observation, seated[0].record)

    def test_runtime_state_reads_do_not_update_source_time_or_claim_execution(self):
        state = AgentState()
        state.publish_control(dict(stamp_s=10., clock_domain='runtime_bag', feedback={}, request=None))
        first, second = state.snapshot(), state.snapshot()
        self.assertEqual(first['control']['stamp_s'], second['control']['stamp_s'])
        self.assertFalse(second['execution_feedback'])

    def test_localization_goal_evidence_is_bound_and_never_chassis_completion(self):
        from perception.environment.context import fingerprint
        state=AgentState()
        state.enable_goal_observations()
        request=dict(task_id='t',goal_revision=1,mode='mapped',goal=[1.,2.,0.])
        binding=dict(valid=True,map_id='map',association_session='s',association_generation=0)
        feedback=dict(status='valid',source='causal_algorithm_poses_not_chassis_feedback',
                      local_identity=['s',0,'odom'])
        def publish(stamp,**diag):
            value=dict(stamp_s=stamp,clock_domain='runtime_live',request=request,
                feedback=dict(feedback,stamp_s=stamp),recorded_goal_diagnostic=dict(
                    request_binding=fingerprint(request),criteria_met=True,stopped=True,**diag))
            state.publish_control(value,map_binding=binding)
            return state.snapshot()['control']['goal_observation']
        self.assertEqual(publish(10.)['status'],'holding')
        for stamp in (10.1,10.2,10.3,10.4):publish(stamp)
        held=publish(10.51)
        self.assertEqual(held['status'],'criteria_held')
        self.assertFalse(held['physical_acceptance']);self.assertFalse(held['execution_feedback'])
        self.assertEqual(publish(12.)['status'],'holding')
        state.publish_control(dict(stamp_s=12.1,clock_domain='runtime_live',request=None,feedback={}),map_binding=binding)
        self.assertEqual(state.snapshot()['control']['goal_observation']['status'],'unavailable_or_not_met')

    def test_agent_runtime_client_rejects_safety_override_before_connection(self):
        client = RuntimeClient(self.root/'does-not-exist.sock')
        with self.assertRaises(ValueError):
            client.exchange('override', dict(emergency_stop=False, manual_override=False))

    def test_runtime_query_ipc_is_read_only_and_preserves_observation_binding(self):
        sent = []
        inbox = CommandInbox(self.root/'commands.sock', SimpleNamespace(command=lambda *args: sent.append(args)))
        try:
            inbox.agent_state.publish_control(dict(stamp_s=10., clock_domain='synthetic', feedback={}, request=None))
            inbox.agent_state.publish_observation(self.observation.record, self.observation.image)
            client = RuntimeClient(self.root/'commands.sock')
            metadata = client.snapshot()
            self.assertIsNone(metadata['image_base64'])
            metadata['observation']['stamp_s'] = -1.
            inbox.agent_state.publish_control(dict(stamp_s=10.1, clock_domain='synthetic', feedback={}, request=None))
            wire = client.exchange('agent_state', dict(with_image=False,
                known_observation=self.observation.record['input_fingerprint']))
            self.assertIsNone(wire['observation'])
            self.assertEqual(wire['unchanged_observation'], self.observation.record['input_fingerprint'])
            latest = client.snapshot()
            self.assertEqual(latest['control']['stamp_s'], 10.1)
            self.assertEqual(latest['observation'], self.observation.record)
            full = client.snapshot(with_image=True)
            self.assertEqual(client.observation(full).record, self.observation.record)
            inbox.agent_state.invalidate_environment(
                SimpleNamespace(identity=('local',0), frame='odom', stamp_ns=10_100_000_000, reason='reset'), 1)
            self.assertIsNone(client.snapshot()['observation'])
            self.assertEqual(sent, [])
            self.assertEqual(inbox.drain(), [])
        finally:
            inbox.close()

    def test_active_follow_ticks_fetch_images_only_for_model_review(self):
        from decision.agent.adapters.shadow import RuntimeShadowNavigation
        from perception.environment.context import fingerprint

        first = candidate_observation(10.)
        second = candidate_observation(11.1)
        third = candidate_observation(11.2)
        base_record = {key:value for key,value in first.record.items()
                       if key not in ('follow_candidates','input_fingerprint')}
        base_record['input_fingerprint'] = fingerprint(base_record)
        requests, received = [], []

        def token(record):
            result = {k:record[k] for k in ('observation_id','stamp_s','scene_binding','clock_domain',
                                           'local_identity','map_binding')}
            return dict(result, rgb_stamp_s=record['rgb']['stamp_s'])

        class Client:
            observation = staticmethod(RuntimeClient.observation)
            local_grid = staticmethod(RuntimeClient.local_grid)
            current = first
            stamp = 10.
            handle = None
            newer_on_fetch = False

            def snapshot(self, *, with_image=False, **options):
                requests.append((with_image, options))
                observation = third if with_image and self.newer_on_fetch else self.current
                stamp = observation.record['stamp_s'] if with_image and self.newer_on_fetch else self.stamp
                follow = None if self.handle is None else dict(handle=self.handle, status='running')
                request = None if self.handle is None else dict(request_id=self.handle['call_id'])
                control = dict(clock_domain='synthetic',stamp_s=stamp,request=request,
                    localization=dict(zip(('session_id','generation','frame_id'), first.record['local_identity']),health=0),
                    map_binding=first.record['map_binding'], feedback={})
                record = observation.record if with_image else base_record
                return dict(control=control, received_age_s=.01, observation=record,
                    follow_frame=None if follow is None else token(observation.record), follow=follow,
                    image_base64=base64.b64encode(observation.image).decode() if with_image else None)

            def exchange(self, kind, value):
                if kind=='follow_start':
                    self.handle = value['handle']
                return dict(accepted=True)

        client = Client()
        navigation = RuntimeShadowNavigation(self.catalog, client)
        navigation.check_route = lambda _:dict(proposal_allowed=True)
        session = AgentSession('跟随行人', self.catalog, navigation, self.store)
        session.prepare_reference = lambda: None
        session.call('record_task', goals=[follow_goal('person')])
        requirement = session.task_goals.current('person')['requirement']
        started = session.skill.start_follow('person', {}, 1, requirement)
        self.assertEqual(started['status'], 'accepted')
        session.set_navigation_monitor('person', '观察目标', interval_s=1.)
        session.wait_for_event('navigation')

        def work(payload, observation, spatial_view):
            received.append((payload['current_state']['task_monitor']['last_trigger'], observation))
            return reply('wait_for_event', event='monitor')

        actor = AgentLoop(session, work)
        try:
            actor.tick()
            actor.model.thread.join(1)
            actor.tick()
            self.assertEqual(actor.requests, 1)
            self.assertEqual(received[0][1].record, first.record)
            self.assertIs(navigation.observe(), navigation.observe())
            original_rgb = session._monitor_observation_key(session.navigation.snapshot())
            for stamp in (10.2, 10.5, 10.9):
                client.stamp = stamp
                actor.tick()
                self.assertEqual(session._monitor_observation_key(session.navigation.snapshot()), original_rgb)
            self.assertEqual(sum(flag for flag,_ in requests),1)
            self.assertTrue(all(options=={'follow_call_id':started['handle']['call_id']}
                                for flag,options in requests[1:] if not flag))

            client.stamp, client.current, client.newer_on_fetch = 11.1, second, True
            actor.tick()
            actor.model.thread.join(1)
            self.assertEqual(actor.requests, 2)
            last_trigger, image = received[-1]
            self.assertEqual(last_trigger['reasons'][0]['kind'], 'semantic_review_due')
            self.assertEqual(image.record, third.record)
            self.assertEqual(navigation.snapshot()['stamp_s'], 11.2)
            self.assertNotEqual(session._monitor_observation_key(session.navigation.snapshot()), original_rgb)
            self.assertEqual(sum(flag for flag,_ in requests),2)

            client.stamp, client.current = 15., third
            navigation.tick()
            self.assertIsNone(navigation.observe())
            self.assertEqual(sum(flag for flag,_ in requests),2)
        finally:
            actor.close()

    def test_user_cancel_does_not_wait_for_model_or_apply_late_tool(self):
        gate = threading.Event()
        actor = AgentLoop(self.tools, lambda *_: (gate.wait(1), reply('navigate', goal_id='elevator', pose=[5,4,0], view_id='not_applied', orientation_source='autonomous'))[1])
        try:
            actor.tick()
            actor.event('cancel')
            self.assertEqual(self.tools.state['status'], 'cancelled')
            gate.set(); actor.model.thread.join(1)
            actor.tick()
            self.assertEqual(self.tools.skill.record['attempts'], [])
            self.assertEqual(actor.requests, 1)
        finally:
            gate.set()
            actor.close()

    def test_arrival_during_monitor_inference_reconsiders_without_waiting_for_a_new_frame(self):
        self.tools.call('record_task', goals=[dict(goal_id='elevator',kind='point',target_id='elevator',description='到电梯')])
        self.tools.call('set_navigation_monitor', goal_id='elevator', focus='检查入口', interval_s=5)
        navigate(self.tools, 'elevator')
        self.tools.call('wait_for_event', event='navigation')
        self.tools.tick()
        grid = snapshot()
        grid.metadata['stamp_s'] = 15.1
        scene = assemble_scene(grid, clock_domain='synthetic', settings=load_config()['scene'])
        self.observation = Observation.from_scene(scene, rgb=dict(pixels=np.zeros((20, 30, 3), np.uint8),
            stamp_s=15.05, frame_id='camera'))
        gate = threading.Event()
        actor = AgentLoop(self.tools, lambda *_: (gate.wait(2), reply('wait_for_event',event='navigation'))[1])
        try:
            self.nav.t = 5.2
            actor.tick()
            self.assertEqual(actor.requests, 1)
            self.nav.arrive()
            actor.tick()
            gate.set()
            actor.model.thread.join(1)
            actor.tick()
            self.assertEqual(actor.requests, 2)
            self.assertNotEqual(self.tools.state['status'], 'waiting_observation')
            self.assertEqual(self.tools.skill.record['status'], 'succeeded')
        finally:
            gate.set()
            if actor.model.thread is not None:
                actor.model.thread.join(1)
            actor.close()

    def test_delayed_image_keeps_original_source_time(self):
        self.tools.call('observe_scene')
        context = self.tools.context()
        self.nav.state['stamp_s'] = 14.
        self.assertTrue(self.tools.valid_context(context))
        self.assertEqual(context['source_stamp_s'], 10.)

    def test_localization_reset_revokes_spatial_memory_but_keeps_semantics(self):
        self.tools.call('observe_scene')
        context = self.tools.context()
        self.tools.memory.remember(dict(verdict='supported', evidence='doorway'), context, place_id='elevator',
                                   clock_domain='synthetic', map_binding=None)
        self.nav.state['generation'] = 1
        self.tools.tick()
        saved = self.store.load()['evidence_memory'][0]
        self.assertFalse(saved['spatial_valid'])
        self.assertEqual(saved['semantic']['evidence'], 'doorway')
        self.assertFalse(self.tools.valid_context(context))
        self.assertEqual(self.tools.state['status'], 'needs_clarification')

    def test_model_error_is_not_automatically_retried(self):
        def fail(*args):
            raise RuntimeError('explicit model failure')
        actor = AgentLoop(self.tools, fail)
        try:
            actor.tick(); actor.model.thread.join(1); actor.tick()
            for _ in range(4):
                actor.tick()
            self.assertEqual(actor.requests, 1)
            self.assertEqual(self.tools.state['status'], 'needs_clarification')
        finally:
            actor.close()

    def test_run_error_cancels_and_confirms_an_active_navigation(self):
        navigate(self.tools, 'elevator')
        original_tick = self.nav.tick
        def tick():
            if self.nav.state['status'] == 'stopping':
                self.nav.stopped()
            return original_tick()
        self.nav.tick = tick
        actor = AgentLoop(self.tools, lambda *_: reply('wait_for_event', event='navigation'))
        def fail(actor):
            raise RuntimeError('explicit driver failure')
        try:
            with self.assertRaisesRegex(RuntimeError, 'explicit driver failure'):
                actor.run(driver=SimpleNamespace(poll=fail))
            self.assertEqual(actor.exit_reason, 'run_error')
            self.assertEqual(self.tools.state['status'], 'cancelled')
            self.assertIsNone(self.tools.skill.record['handle'])
            self.assertEqual(self.tools.skill.record['completed'], [])
        finally:
            if actor.model.thread is not None:
                actor.model.thread.join(1)
            actor.close()

    def test_shutdown_retains_unconfirmed_cancel_without_resending(self):
        navigate(self.tools, 'elevator')
        calls = []
        cancel = self.nav.cancel
        def tracked_cancel(handle):
            calls.append(handle)
            return cancel(handle)
        self.nav.cancel = tracked_cancel
        self.tools.event('cancel')
        self.nav.tick = lambda: (_ for _ in ()).throw(ConnectionError('offline'))
        actor = AgentLoop(self.tools, lambda *_: reply('observe_scene'))
        try:
            actor.stop(timeout_s=.01)
            self.assertEqual(len(calls), 1)
            self.assertEqual(self.tools.state['status'], 'stopping')
            self.assertEqual(self.tools.state['stop_target'], 'cancelled')
            self.assertIsNotNone(self.tools.skill.record['handle'])
            self.assertEqual(self.store.load()['status'], 'stopping')
        finally:
            actor.close()
