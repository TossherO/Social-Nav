"""Causal observations, asynchronous cancellation and nonexecuting boundaries."""
import base64
import copy
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from decision.agent.core.async_model import AsyncModel
from decision.agent import ROOT
from decision.agent.tools.places import Catalog
from decision.agent.core.loop import AgentLoop
from decision.agent.tools.observations import Observation, ObservationSet
from decision.agent.adapters.runtime import ObservationWorker, RuntimeClient
from decision.agent.core.store import Store
from decision.agent.core.session import AgentSession
from decision.agent.workflows.drivers import SavedObservationDriver, SimulationDriver
from decision.agent.workflows.replay import ActionReplay
from perception.environment.layers import load_config
from perception.environment.scene import assemble_scene
from runtime.command import AgentState, CommandInbox
from tests.test_environment_consumers import snapshot
from tests.test_agent import ScriptedFeedback, reply, navigate, action


class ObservationLoopTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.store = Store(self.root/'session.sqlite')
        self.scene = assemble_scene(snapshot(), clock_domain='synthetic', settings=load_config()['scene'])
        self.observation = Observation.from_scene(self.scene, rgb=dict(pixels=np.zeros((20, 30, 3), np.uint8),
            stamp_s=9.95, frame_id='camera', source=dict(kind='unit_fixture')), source=dict(scene='fixture', expected='not_for_model'))
        self.catalog = Catalog.load(ROOT/'decision/agent/configs/simulation.json')
        self.nav = ScriptedFeedback()
        self.nav.clock_domain = 'synthetic'
        self.nav.state.update(clock_domain='synthetic', session_id='local', frame_id='odom')
        self.nav.observe = lambda: self.observation
        self.tools = AgentSession('unit task', self.catalog, self.nav, self.store)

    def tearDown(self):
        self.store.close()
        self.temp.cleanup()

    def test_rgb_future_or_stale_rejected_before_model(self):
        for stamp in (10.01, 9.7):
            with self.assertRaises(ValueError):
                Observation.from_scene(self.scene, rgb=dict(pixels=np.zeros((20, 30, 3), np.uint8), stamp_s=stamp, frame_id='camera'))

    def test_observation_assets_and_metadata_bound_and_labels_excluded(self):
        self.observation.verify()
        with self.assertRaises(ValueError):
            Observation(self.observation.record, b'changed').verify()
        self.assertNotIn('source', self.observation.prompt())
        self.assertNotIn('not_for_model', json.dumps(self.observation.prompt()))
        path = self.root/'observations.sqlite'
        db = ObservationSet(path, create=True)
        db.add(self.observation)
        self.assertEqual(db.read(1).record, self.observation.record)
        db.close()

    def test_missing_people_count_is_unknown_including_legacy_frozen_input(self):
        from perception.environment.context import fingerprint
        self.assertIsNone(self.observation.record['people']['count'])
        record = copy.deepcopy(self.observation.record)
        record['people']['count'] = 0
        record['input_fingerprint'] = fingerprint({k: v for k, v in record.items() if k != 'input_fingerprint'})
        old = Observation(record, self.observation.image)
        self.assertIsNone(old.prompt()['people']['count'])
        self.assertEqual(old.record['people']['count'], 0)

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

    def test_observation_worker_copies_only_rgb_before_slot_release(self):
        published = []
        worker = ObservationWorker(lambda record, image: published.append(Observation(record, image)))
        pixels = np.zeros((20, 30, 3), np.uint8)
        self.assertTrue(worker.submit(self.scene, pixels, 9.95, 'camera'))
        pixels[:] = 255
        worker.close()
        self.assertEqual(len(published), 1)
        self.assertEqual(published[0].record['rgb']['pixel_sha256'], self.observation.record['rgb']['pixel_sha256'])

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

    def test_local_occupancy_projection_is_bound_and_immutable(self):
        from perception.environment.context import fingerprint
        grid_source=snapshot()
        grid_source.metadata['association']=dict(valid=True,local_session_id='local',local_generation=0,
            stamp_s=10.,measurement_stamp_s=10.,map_from_local=np.eye(4).tolist())
        scene=assemble_scene(grid_source,clock_domain='synthetic',settings=load_config()['scene'])
        observation=Observation.from_scene(scene,include_local_grid=True)
        grid=observation.local_grid()
        self.assertIsNotNone(grid)
        np.testing.assert_array_equal(grid.layers['occupancy'],scene.geometry.layers['occupancy'])
        self.assertFalse(grid.layers['occupancy'].flags.writeable)
        modified=copy.deepcopy(observation.record)
        modified['local_grid']['occupancy_zlib_base64']='AAAA'
        with self.assertRaises(ValueError):
            Observation(modified,observation.image).local_grid()
        modified['input_fingerprint']=fingerprint({k:v for k,v in modified.items() if k!='input_fingerprint'})
        with self.assertRaises((ValueError, __import__('zlib').error)):
            Observation(modified,observation.image).local_grid()

    def test_runtime_observation_uses_the_supplied_vehicle_geometry(self):
        from navigation.planning.footprint import VehicleGeometry
        transform = np.eye(4);transform[0,3] = .7
        geometry = VehicleGeometry([[-.3,-.3],[.5,-.3],[.5,.3],[-.3,.3]],transform,
                                   source={'vehicle_id':'fixture'},assumed=False)
        observed = Observation.from_scene(self.scene,geometry=geometry)
        self.assertEqual(observed.record['geometry_reference']['source']['vehicle_id'],'fixture')
        self.assertFalse(observed.record['geometry_reference']['assumed'])
        np.testing.assert_allclose(observed.record['base_pose'],geometry.pose(
            self.scene.record['localization']['world_from_lidar']))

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

    def test_invalid_runtime_localization_cannot_offer_shadow_goal(self):
        from decision.agent.adapters.shadow import RuntimeShadowNavigation
        value = dict(control=dict(clock_domain='runtime_bag', stamp_s=10., feedback={}, request=None,
                                  localization=dict(session_id='s', generation=0, frame_id='odom', health=1)), received_age_s=.01)
        nav = RuntimeShadowNavigation(self.catalog, SimpleNamespace(snapshot=lambda **kw: value))
        result = nav.check_route(dict(pose=[0, 0]))
        self.assertFalse(result['proposal_allowed'])

    def test_runtime_query_ipc_is_read_only_and_preserves_observation_binding(self):
        sent = []
        inbox = CommandInbox(self.root/'commands.sock', SimpleNamespace(command=lambda *args: sent.append(args)))
        try:
            inbox.agent_state.publish_control(dict(stamp_s=10., clock_domain='synthetic', feedback={}, request=None))
            inbox.agent_state.publish_observation(self.observation.record, self.observation.image)
            client = RuntimeClient(self.root/'commands.sock')
            metadata = client.snapshot()
            self.assertIsNone(metadata['image_base64'])
            full = client.snapshot(with_image=True)
            self.assertEqual(client.observation(full).record, self.observation.record)
            self.assertEqual(sent, [])
            self.assertEqual(inbox.drain(), [])
        finally:
            inbox.close()

    def test_active_follow_ticks_fetch_images_only_for_model_review(self):
        from decision.agent.adapters.shadow import RuntimeShadowNavigation
        from perception.environment.context import fingerprint
        from tests.test_agent_composition import follow_goal
        from tests.test_follow_recovery import candidate_observation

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
            original_rgb = session._monitor_observation_key()
            for stamp in (10.2, 10.5, 10.9):
                client.stamp = stamp
                actor.tick()
                self.assertEqual(session._monitor_observation_key(), original_rgb)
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
            self.assertNotEqual(session._monitor_observation_key(), original_rgb)
            self.assertEqual(sum(flag for flag,_ in requests),2)

            client.stamp, client.current = 15., third
            navigation.tick()
            self.assertIsNone(navigation.observe())
            self.assertEqual(sum(flag for flag,_ in requests),2)
        finally:
            actor.close()

    def run_two_actions(self, work):
        actor = AgentLoop(self.tools, work)
        actor.tick()
        actor.model.thread.join(1)
        actor.tick()
        if actor.model.thread is not None:
            actor.model.thread.join(1)
        actor.tick()
        return actor

    def test_first_model_turn_receives_current_rgb_without_redundant_observe_call(self):
        received = []
        def work(payload, observation, spatial_view=None):
            received.append((payload, observation))
            return reply('observe_scene') if observation is None else reply('ask_user', question='请确认入口。')
        actor = self.run_two_actions(work)
        try:
            self.assertEqual(actor.requests, 1)
            self.assertEqual(self.tools.state['status'], 'needs_clarification')
            self.assertEqual(received[0][1].image, self.observation.image)
            self.assertFalse(any(m['role']=='assistant' for m in received[0][0]['messages']))
            self.assertEqual(self.tools.memory.snapshot()[0]['semantic']['kind'], 'historical_model_tool_choice')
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

    def test_delayed_static_lookup_is_kept_but_old_motion_intent_is_refused(self):
        actor = AgentLoop(self.tools, lambda *_: reply('lookup_places', name=''))
        try:
            actor.tick(); actor.model.thread.join(1)
            self.nav.t = 4.
            actor.tick()
            self.assertEqual(self.tools.state['history'][-1]['value']['result']['status'], 'available')
            self.assertEqual(self.store.db.execute("SELECT COUNT(*) FROM events WHERE kind='model_result_discarded'").fetchone()[0], 0)
        finally:
            actor.close()
        # A separate late motion reply must never be silently rebound to a new view.
        self.nav.t = 0.
        self.nav.state['stamp_s'] = 10.
        self.tools.call('record_task',goals=[dict(goal_id='elevator',kind='point',target_id='elevator',description='到电梯')])
        actor = AgentLoop(self.tools, lambda *_: reply('navigate', goal_id='elevator', pose=[5,4,0], view_id='old', orientation_source='autonomous'))
        try:
            actor.tick(); actor.model.thread.join(1)
            self.nav.t = 4.
            actor.tick()
            result = self.tools.state['history'][-1]['value']['result']
            self.assertEqual(result['reason'], 'model_view_not_current')
            self.assertEqual(self.tools.skill.record['attempts'], [])
        finally:
            actor.close()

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

    def test_waiting_for_observation_does_not_poll_the_model(self):
        from perception.environment.context import fingerprint
        def work(payload, observation, spatial_view=None):
            return reply('observe_scene') if observation is None else reply('wait_for_event', event='observation')
        actor = self.run_two_actions(work)
        try:
            self.assertEqual(self.tools.state['status'], 'waiting_observation')
            for _ in range(5):
                actor.tick()
            self.assertEqual(actor.requests, 1)
            record = copy.deepcopy(self.observation.record)
            record['stamp_s'] = 10.05
            record['input_fingerprint'] = fingerprint({k:v for k,v in record.items() if k != 'input_fingerprint'})
            fresh = Observation(record, self.observation.image).verify()
            self.nav.observe = lambda: fresh
            actor.tick()
            self.assertEqual(actor.requests, 2)
        finally:
            actor.close()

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

    def test_idle_map_change_prevents_model_request(self):
        self.nav.state['map_binding'] = dict(valid=False)
        actor = AgentLoop(self.tools, lambda *_: reply('observe_scene'))
        try:
            actor.tick()
            self.assertEqual(actor.requests, 0)
            self.assertTrue(self.tools.skill.record['context_lost'])
        finally:
            actor.close()

    def test_run_processes_actions_until_user_answer_is_needed(self):
        actor = AgentLoop(self.tools, ActionReplay([
            action('lookup_places', name=''), action('ask_user', question='请选择下一步。')]))
        try:
            state = actor.run(timeout_s=1.)
            self.assertEqual(state['status'], 'needs_clarification')
            self.assertEqual(actor.exit_reason, 'needs_clarification')
            self.assertEqual(actor.requests, 2)
            self.assertEqual(len(state['history']), 2)
        finally:
            actor.close()

    def test_run_console_can_cancel_while_model_is_pending(self):
        gate = threading.Event()
        actor = AgentLoop(self.tools, lambda *_: (gate.wait(2), reply('navigate', goal_id='elevator', pose=[5,4,0], view_id='not_applied', orientation_source='autonomous'))[1])
        def poll(actor, emit):
            if actor.model.busy:
                actor.event('cancel')
        try:
            state = actor.run(console=SimpleNamespace(poll=poll), timeout_s=1.)
            self.assertEqual(state['status'], 'cancelled')
            self.assertTrue(actor.model.thread.is_alive())
            gate.set(); actor.model.thread.join(1)
            actor.tick()
            self.assertEqual(self.tools.skill.record['attempts'], [])
            self.assertEqual(actor.requests, 1)
        finally:
            gate.set()
            actor.model.thread.join(1)
            actor.close()

    def test_run_wall_budget_invalidates_pending_work_without_retry(self):
        gate = threading.Event()
        actor = AgentLoop(self.tools, lambda *_: (gate.wait(2), reply('navigate', goal_id='elevator', pose=[5,4,0], view_id='not_applied', orientation_source='autonomous'))[1])
        try:
            state = actor.run(timeout_s=.03)
            self.assertEqual(actor.exit_reason, 'wall_time_limit')
            self.assertEqual(state['status'], 'cancelled')
            gate.set(); actor.model.thread.join(1)
            actor.tick()
            self.assertEqual(self.tools.skill.record['attempts'], [])
            self.assertEqual(actor.requests, 1)
        finally:
            gate.set()
            actor.model.thread.join(1)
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

    def test_run_simulation_limit_is_supplied_by_driver(self):
        self.nav.t = 50.
        actor = AgentLoop(self.tools, lambda *_: reply('wait_for_event', event='observation'))
        try:
            actor.run(driver=SimulationDriver(self.nav, max_s=.3, fast=True), timeout_s=1.)
            self.assertEqual(actor.exit_reason, 'simulation_time_limit')
            self.assertGreaterEqual(self.nav.t, 50.3)
        finally:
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

    def test_saved_driver_freezes_input_during_request_and_advances_on_wait(self):
        from perception.environment.context import fingerprint
        fresh_record = copy.deepcopy(self.observation.record)
        fresh_record.update(observation_id='next', stamp_s=10.1)
        fresh_record['rgb'].update(stamp_s=10.05, age_s=.05)
        fresh_record['input_fingerprint'] = fingerprint({k:v for k,v in fresh_record.items() if k != 'input_fingerprint'})
        fresh = Observation(fresh_record, self.observation.image).verify()
        self.nav.current = self.observation
        self.nav.update = lambda value: setattr(self.nav, 'current', value)
        self.nav.observe = lambda: self.nav.current
        reads, calls = [], []
        def read(sequence):
            reads.append(sequence)
            return fresh
        def work(payload, observation, spatial_view=None):
            calls.append(self.nav.current.record['observation_id'])
            return (reply('wait_for_event', event='observation') if len(calls) == 1 else
                    reply('ask_user', question='已读取下一观察。'))
        actor = AgentLoop(self.tools, work)
        def inspect(actor):
            if actor.requests == 1:
                self.assertEqual(reads, [])
        try:
            driver = SavedObservationDriver(self.nav, SimpleNamespace(read=read), [1, 2])
            state = actor.run(driver=driver, on_tick=inspect, timeout_s=1.)
            self.assertEqual(state['status'], 'needs_clarification')
            self.assertEqual(reads, [2])
            self.assertEqual(calls, [self.observation.record['observation_id'], 'next'])
        finally:
            actor.close()

    def test_saved_input_exhaustion_does_not_reissue_model_request(self):
        actor = AgentLoop(self.tools, lambda *_: reply('wait_for_event', event='observation'))
        try:
            driver = SavedObservationDriver(self.nav, SimpleNamespace(), [1])
            state = actor.run(driver=driver, timeout_s=1.)
            self.assertEqual(actor.exit_reason, 'input_exhausted')
            self.assertEqual(state['status'], 'waiting_observation')
            self.assertEqual(actor.requests, 1)
        finally:
            actor.close()


if __name__ == '__main__':
    unittest.main()
