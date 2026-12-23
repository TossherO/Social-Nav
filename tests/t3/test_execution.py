"""Seating updates, route validation and Agent feedback during parking."""

import copy
import json
import tempfile
import threading
import time
import unittest
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from decision.agent.core.seating import footprint_approved, poll_navigation, poll_selection, start_selection
from decision.agent.tools.navigation import spatial_context
from decision.agent.tools.observations import Observation
from decision.vlm.t3.direct import T3_DECISION_TIMEOUT_S
from navigation.planning.footprint import VehicleGeometry
from navigation.planning.inputs import load_config
from navigation.planning.motion import load_motion_config
from runtime.command import AgentState, CommandInbox
from runtime.seating import SeatingWorker

from tests.fixtures.navigation import asset, bundle, scene_at


class SeatingUpdateTests(unittest.TestCase):
    def test_parking_keeps_pose_and_only_approves_the_checked_front_cells_once(self):
        from navigation.control.vehicle import load_observation_geometry
        from runtime.command import validate
        worker = self.worker
        worker.geometry = load_observation_geometry('configs/wheelchair_vehicle.yaml')
        cells = np.zeros((60,60),np.int8)
        cells[20,37] = 100
        worker.asset = asset(cells.copy())
        scene = bundle(cells)
        worker.latest_geometry = (scene,(10.,100.))
        worker._current = Mock(return_value=(scene,10.))
        worker._same_stop = Mock(return_value=True)
        pose = [3.,2.,0.]
        proposal = ('park',pose,None,worker._binding(scene),9.,10.)
        observation = worker._check('sample',0,('observe',*proposal[1:]))
        self.assertEqual(observation['reason'],'seating_local_footprint_occupied')
        worker.proposal = proposal
        identity = dict(selection_id='sample',task_binding='task',request_binding='input')
        worker.result = dict(identity,status='selected')
        selected = worker.recheck(identity)
        self.assertEqual(selected['path_status'],'path_found')
        self.assertEqual(selected['pose'],pose)
        self.assertTrue(footprint_approved(None,{},selected,selected['parking_footprint_check']))
        self.assertEqual(selected['t3_parking']['contacts'],[[3.75,2.05]])
        request = dict(goal=pose,t3_parking=selected['t3_parking'],map_snapshot_id='static-a')
        with self.assertRaisesRegex(ValueError,'rechecked Agent'):
            validate('goal',request)
        worker.consume_parking(request)
        with self.assertRaisesRegex(ValueError,'not_current'):
            worker.consume_parking(request)
        worker.recheck(identity)
        self.clock.return_value += .521
        with self.assertRaisesRegex(ValueError,'seating_parking_geometry_expired'):
            worker.consume_parking(request)
        with self.assertRaisesRegex(ValueError,'not_current'):
            worker.consume_parking(request)
        cells[20,30] = 100
        current = bundle(cells.copy())
        worker._current.return_value = current,10.
        self.assertEqual(worker.recheck(identity)['reason'],'seating_local_footprint_occupied')
        with self.assertRaisesRegex(ValueError,'not_current'):
            worker.consume_parking(request)

    def setUp(self):
        self.geometry = VehicleGeometry([[-.15,-.15],[.2,-.15],[.2,.15],[-.15,.15]],
                                        np.eye(4), source='synthetic', assumed=False)
        self.files = tempfile.TemporaryDirectory()
        self.addCleanup(self.files.cleanup)
        self.output = Path(self.files.name)
        self.worker = SeatingWorker(self.geometry, load_config(), load_motion_config(), output=self.output)
        self.addCleanup(self.worker.close)
        self.clock = self.enterContext(patch('runtime.seating.time.monotonic', return_value=100.))
        self.scene = bundle()
        self.feedback(self.scene, [9.4, 9.5, 9.6, 9.7, 9.8, 9.9, 10.])
        self.observation = self.offer(self.scene)

    def feedback(self, scene, stamps, *, velocity=(0., 0.), request=None):
        identity, clock_domain, mapping = self.worker._binding(scene)
        session, generation, frame = identity
        localization = dict(health=0, session_id=session, generation=generation, frame_id=frame)
        pose = self.geometry.pose(scene.record['localization']['world_from_lidar']).tolist()
        for stamp in stamps:
            self.worker.note_control(dict(request=request, clock_domain=clock_domain, stamp_s=stamp,
                map_binding=mapping, localization=localization, idle_feedback=dict(stamp_s=stamp,
                    clock_domain=clock_domain, local_identity=identity, status='valid', velocity=list(velocity), pose=pose,
                    source='causal_algorithm_poses_not_chassis_feedback')))

    def offer(self, scene):
        stamp = scene.record['as_of']
        observation = Observation.from_scene(scene, geometry=self.geometry,
            rgb=dict(pixels=np.full((32, 48, 3), 170, np.uint8), stamp_s=stamp, frame_id='camera'))
        clock = stamp, self.clock.return_value
        self.worker.observe(scene, observation, clock)
        self.worker.update_scene(scene, clock)
        return observation

    def selection(self, identifier, *, observation=None, **kwargs):
        observation = self.observation if observation is None else observation
        return dict(selection_id=identifier, task_binding='task-stage', instruction='在桌边停靠',
                    observation_binding=observation.record['input_fingerprint'], **kwargs)

    @staticmethod
    def respond(prepared, **_):
        return dict(status='complete', input_binding=prepared.input_binding, source=prepared.source,
                    decision='park', goal=[3., 2., 0.], raw_content='{"decision":"park"}')

    def finish_selection(self, selection):
        self.assertTrue(self.worker.select(selection)['accepted'])
        self.worker.thread.join(3.)
        self.assertFalse(self.worker.thread.is_alive())
        return self.worker.snapshot()

    def test_manual_preselection_and_cancel_are_scoped_to_seating_stage(self):
        self.worker.configure_operator(dict(task_binding='task-stage',mode='manual'))
        def point(action,pose=None):
            self.worker.set_point(dict(task_binding='task-stage',action=action,pose=pose))
        point('observe',[2.,2.,0.])
        point('clear')
        point('park',[3.,2.,0.])
        with patch('runtime.seating.request_direct') as infer:
            selected=self.finish_selection(self.selection('manual',operator_mode='manual'))
            infer.assert_not_called()
        self.assertEqual(selected['status'],'selected',selected)
        self.assertEqual(selected['pose_source'],'operator')
        self.assertEqual(selected['path_status'],'path_found')
        point('park',[3.,2.,0.])
        self.worker.configure_operator(dict(task_binding='other-stage',mode='manual'))
        self.assertFalse(self.worker.panel()['points'])
        with self.assertRaises(ValueError):
            point('park',[3.,2.,0.])

    def test_manual_rejection_waits_and_rechecks_same_pose(self):
        self.worker.configure_operator(dict(task_binding='task-stage',mode='manual'))
        point=dict(task_binding='task-stage',action='park',pose=[3.,2.,0.])
        self.worker.set_point(point)
        selected=self.finish_selection(self.selection('retry',operator_mode='manual'))
        occupied=np.zeros((60,60),np.int8)
        occupied[20,30]=100
        self.offer(bundle(occupied))
        reply=self.worker.recheck({k:selected[k] for k in ('task_binding','selection_id','request_binding','sequence')})
        self.assertEqual(reply['status'],'selecting')
        self.assertTrue(self.worker.panel()['rejection']['conflicts'])
        self.worker.set_point(point)
        with self.worker.changed:
            self.assertTrue(self.worker.changed.wait_for(lambda:self.worker.waiting and not self.worker.points,2.))
        self.offer(self.scene)
        self.worker.set_point(point)
        self.worker.thread.join(3.)
        self.assertEqual(self.worker.snapshot()['status'],'selected')
        self.assertEqual(self.worker.snapshot()['sequence'],3)
        self.assertIsNone(self.worker.panel()['rejection'])

    def test_assisted_manual_view_does_not_wait_for_or_execute_late_advice(self):
        started, release = threading.Event(), threading.Event()
        def slow(prepared, **kwargs):
            started.set()
            release.wait(3.)
            return self.respond(prepared)
        self.worker.configure_operator(dict(task_binding='task-stage',mode='assisted'))
        for phase,pose in [('park',[3.,2.,0.]),('observe',[2.6,2.,0.])]:
            self.worker.set_point(dict(task_binding='task-stage',action=phase,pose=pose))
        with patch('runtime.seating.request_direct',side_effect=slow):
            try:
                selected = self.finish_selection(self.selection('view',operator_mode='assisted'))
                self.assertTrue(started.wait(1.))
                self.assertEqual(selected['status'],'observation',selected)
                self.assertEqual(self.worker.panel()['points'],dict(park=[3.,2.,0.]))
            finally:
                release.set()
            path = self.output/selected['keyframe']['directory']/'advice.json'
            for _ in range(100):
                if path.is_file() and path.stat().st_size:break
                time.sleep(.01)
            self.assertFalse(json.loads(path.read_text())['current'])
            self.assertEqual(self.worker.snapshot()['status'],'observation')
            self.assertIsNone(self.worker.panel()['advice'])

    def test_assisted_advice_needs_explicit_selection(self):
        self.worker.configure_operator(dict(task_binding='task-stage',mode='assisted'))
        with patch('runtime.seating.request_direct',side_effect=self.respond):
            self.worker.select(self.selection('advice',operator_mode='assisted'))
            for _ in range(100):
                if self.worker.panel()['advice']:break
                time.sleep(.01)
            self.assertEqual(self.worker.snapshot()['status'],'selecting')
            self.assertEqual(self.worker.panel()['advice']['phase'],'park')
            self.worker.set_point(dict(task_binding='task-stage',action='adopt',selection_id='advice'))
            self.worker.thread.join(3.)
        self.assertEqual(self.worker.snapshot()['pose_source'],'adopted')
        self.assertEqual(self.worker.snapshot()['status'],'selected')

    def test_model_pose_uses_real_route_check_and_archives_original_rgb(self):
        with patch('runtime.seating.request_direct', side_effect=self.respond) as infer:
            selected = self.finish_selection(self.selection('initial', roi=[.1, .1, .7, .6]))
            self.assertEqual(selected['status'], 'selected', selected)
            self.assertEqual(selected['pose'], [3., 2., 0.])
            self.assertEqual(selected['path_status'], 'path_found')
            self.assertEqual(selected['source_observation_binding'], self.observation.record['input_fingerprint'])
            folder = self.output / selected['keyframe']['directory']
            self.assertEqual((folder / 'rgb.png').read_bytes(), self.observation.image)
            self.assertEqual((folder / 'bev.png').read_bytes(), infer.call_args.args[0].bev_bytes)
            self.assertTrue((folder / 'proposal.json').is_file())

            newer = scene_at(10.1)
            self.feedback(newer, [10.1])
            self.offer(newer)
            rechecked = self.worker.recheck({k: selected[k] for k in
                ('task_binding', 'selection_id', 'request_binding', 'sequence')})
            self.assertEqual(rechecked['status'], 'selected', rechecked)
            self.assertEqual(rechecked['source_stamp_s'], 10.)
            self.assertEqual(rechecked['geometry_stamp_s'], 10.1)
            self.assertEqual(rechecked['source_observation_binding'], selected['source_observation_binding'])
            infer.assert_called_once()

    def test_geometry_recheck_rejects_a_new_occupied_endpoint(self):
        with patch('runtime.seating.request_direct', side_effect=self.respond) as infer:
            selected = self.finish_selection(self.selection('initial'))
            self.assertEqual(selected['status'], 'selected', selected)
            occupied = np.zeros((60, 60), np.int8)
            occupied[20, 30] = 100
            current = bundle(occupied)
            self.offer(current)
            rechecked = self.worker.recheck({k: selected[k] for k in
                ('task_binding', 'selection_id', 'request_binding')})
            self.assertEqual(rechecked['status'], 'unavailable', rechecked)
            self.assertEqual(rechecked['reason'], 'seating_local_footprint_occupied')
            infer.assert_called_once()

    def test_slow_selection_checks_new_geometry_once_without_repeating_the_model(self):
        from runtime.seating import Planner
        query = Planner.query
        newer = scene_at(10.6)

        def slow_first_search(planner, *args, **kwargs):
            route = query(planner, *args, **kwargs)
            if kwargs['scene'] is self.scene:
                self.clock.return_value += .6
                self.feedback(newer, [10.1, 10.2, 10.3, 10.4, 10.5, 10.6])
                self.offer(newer)
            return route

        with patch('runtime.seating.request_direct', side_effect=self.respond) as infer, \
                patch.object(Planner, 'query', autospec=True, side_effect=slow_first_search) as search:
            result = self.finish_selection(self.selection('cold'))
        self.assertEqual(result['status'], 'selected', result)
        self.assertEqual(result['source_rgb_stamp_s'], 10.)
        self.assertEqual(result['geometry_stamp_s'], 10.6)
        self.assertEqual(result['geometry_scene_binding'], newer.record['input_fingerprint'])
        self.assertEqual(search.call_count, 2)
        infer.assert_called_once()

    def test_a_second_expiry_does_not_extend_the_geometry_deadline(self):
        from runtime.seating import Planner
        query = Planner.query

        def slow_search(planner, *args, **kwargs):
            route = query(planner, *args, **kwargs)
            start = kwargs['scene'].record['as_of']
            self.clock.return_value += .6
            newer = scene_at(start + .6)
            self.feedback(newer, [start + i / 10 for i in range(1, 7)])
            self.offer(newer)
            return route

        with patch('runtime.seating.request_direct', side_effect=self.respond) as infer, \
                patch.object(Planner, 'query', autospec=True, side_effect=slow_search) as search:
            result = self.finish_selection(self.selection('timeout'))
        self.assertEqual(result['reason'], 'seating_checked_geometry_expired', result)
        self.assertEqual(search.call_count, 2)
        self.assertIsNone(self.worker.proposal)
        infer.assert_called_once()

    def test_unmarked_l_counter_accepts_an_offset_approach_and_rejects_its_corner(self):
        from decision.vlm.t3.direct import _decode

        occupancy = np.zeros((60, 60), dtype=np.int8)
        occupancy[17:32, 35:38] = 100
        occupancy[27:32, 29:38] = 100
        scene = bundle(occupancy)
        observed = self.offer(scene)
        self.feedback(scene, [10.])
        # The fixed reply specifies a base origin beside the counter and an oblique heading.
        def reply(prepared, **_):
            raw = json.dumps(dict(decision='park', center=dict(u=2/3, v=.5), facing=dict(u=.75, v=.48)))
            action, goal = _decode(prepared, raw)
            return dict(status='complete', input_binding=prepared.input_binding, source=prepared.source,
                        decision=action, goal=goal, raw_content=raw)

        with patch('runtime.seating.request_direct', side_effect=reply):
            outcome = self.finish_selection(self.selection('unmarked-counter', observation=observed))
        self.assertEqual(outcome['status'], 'selected', outcome)
        self.assertEqual(outcome['path_status'], 'path_found')
        np.testing.assert_allclose(outcome['pose'], [3., 2., np.arctan2(.12, .5)])
        # A new obstacle protruding from the corner now occupies the same proposed body.
        occupancy[20:22, 30:37] = 100
        self.offer(bundle(occupancy))
        rechecked = self.worker.recheck({k: outcome[k] for k in ('selection_id','task_binding','request_binding')})
        self.assertEqual(rechecked['reason'], 'seating_local_footprint_occupied')

    def test_annotated_table_keeps_the_model_heading_and_requires_a_clear_route(self):
        self.worker.asset = asset()
        table = dict(id='round', map_id='map-a', center_xy_m=[3.7, 2.], radius_m=.35)

        def respond(prepared, **_):
            clearance = max(self.worker.planning['safety_margin_m'], self.worker.seating['table_clearance_m'])
            self.assertEqual(json.loads(prepared.view_text)['geometry']['round_table']['park_gap_min_m'], clearance)
            return dict(self.respond(prepared), goal=[3., 2., np.pi/2])

        with patch('runtime.seating.request_direct', side_effect=respond) as infer, \
             patch('runtime.seating.Planner.query', return_value=dict(status='no_path', reason='path_blocked')) as route:
            result = self.finish_selection(self.selection('round', round_table=table))
        self.assertEqual(result['status'], 'unavailable', result)
        self.assertEqual(result['reason'], 'path_blocked')
        self.assertEqual(result['proposed_pose'], [3., 2., np.pi/2])
        self.assertEqual(route.call_args.args[0]['map_keepout_circle'],
                         {'center_xy_m': [3.7, 2.], 'radius_m': .35})
        self.assertNotIn('use_local_approach', route.call_args.args[0])
        infer.assert_called_once()

    def test_after_stop_selection_reuses_frozen_keyframe_and_only_requests_at_events(self):
        with patch('runtime.seating.request_direct', side_effect=self.respond) as infer:
            first = self.finish_selection(self.selection('initial'))
            self.assertEqual(first['status'], 'selected', first)
            newer = scene_at(10.1)
            self.feedback(newer, [10.1])
            current_observation = self.offer(newer)
            infer.assert_called_once()
            event = dict(after_s=10.05, visited_xy_m=[[2., 2.]])
            wrong = self.worker.select(self.selection('old-frame', manual_observation=event))
            self.assertEqual(wrong['error'], 'seating_waiting_for_new_view')
            second = self.finish_selection(self.selection('new-frame', observation=current_observation,
                                                           manual_observation=event))
            self.assertEqual(second['status'], 'selected', second)
            current = infer.call_args.args[0]
            prior = infer.call_args_list[0].args[0]
            self.assertEqual([view.source for view in current.history], [prior.source])
            self.assertEqual(current.history[0].visual_message(), prior.visual_message())
            self.assertEqual(second['source_stamp_s'], 10.1)
            self.assertEqual(infer.call_count, 2)

    def test_cancel_wakes_selection_and_interrupts_transport_before_next_view(self):
        started, disconnected = threading.Event(), threading.Event()

        def stall(*args):
            progress = args[-2]
            progress['connection'] = SimpleNamespace(shutdown=lambda _: disconnected.set())
            started.set()
            disconnected.wait(2.)

        with patch('decision.vlm.t3.direct._perform_request', side_effect=stall):
            self.assertTrue(self.worker.select(self.selection('old'))['accepted'])
            self.assertTrue(started.wait(2.))
            self.assertTrue(self.worker.cancel('old')['accepted'])
            self.assertTrue(disconnected.wait(.5))
            self.worker.thread.join(.5)
            self.assertFalse(self.worker.thread.is_alive())
            self.assertEqual(self.worker.snapshot()['status'], 'cancelled')

        scene = scene_at(10.1)
        self.feedback(scene, [10.1])
        with patch('runtime.seating.request_direct', side_effect=self.respond) as infer:
            result = self.finish_selection(self.selection('new', observation=self.offer(scene)))
            self.assertEqual(result['status'], 'selected', result)
            self.assertEqual(len(infer.call_args.args[0].history), 1)
            self.assertFalse(infer.call_args.kwargs['signal'].cancelled)

    def test_motion_and_cancellation_prevent_late_model_commit(self):
        gate, started = threading.Event(), threading.Event()

        def delayed(*args, **kwargs):
            started.set()
            gate.wait(2.)
            return self.respond(*args, **kwargs)

        for mode in ('cancel', 'motion', 'timeout'):
            with self.subTest(mode=mode), patch('runtime.seating.request_direct', side_effect=delayed):
                gate.clear()
                started.clear()
                stamp = self.worker.frames[-1][0].record['as_of'] + .7
                scene = scene_at(stamp)
                self.feedback(scene, [stamp-.6, stamp-.5, stamp-.4, stamp-.3, stamp-.2, stamp-.1, stamp])
                observation = self.offer(scene)
                self.assertTrue(self.worker.select(self.selection(mode, observation=observation))['accepted'])
                try:
                    self.assertTrue(started.wait(2.))
                    if mode == 'cancel':
                        self.worker.cancel(mode)
                        expected = 'seating_selection_cancelled'
                    elif mode == 'motion':
                        self.feedback(scene, [stamp], request={'goal': [3., 2.]}, velocity=(.1, 0.))
                        expected = 'seating_vehicle_no_longer_stopped'
                    else:
                        self.clock.return_value += 61.
                        expected = 'seating_selection_timeout'
                    self.assertEqual(self.worker.snapshot()['reason'], expected)
                finally:
                    gate.set()
                    self.worker.thread.join(3.)
                self.assertEqual(self.worker.snapshot()['reason'], expected)
                self.assertIsNone(self.worker.proposal)

    def test_displayed_exact_source_can_outlive_the_current_frame_buffer(self):
        state = AgentState()
        state.seating = self.worker
        state.publish_observation(self.observation.record, self.observation.image)
        state.snapshot(with_image=True)
        for stamp in np.arange(10.1, 19., .1):
            scene = scene_at(float(stamp))
            self.feedback(scene, [float(stamp)])
            if round(float(stamp)*10) % 10 == 0:
                self.offer(scene)
        self.clock.return_value += 10.
        latest = scene_at(19.)
        self.feedback(latest, [19.])
        self.offer(latest)
        self.assertNotIn(self.observation.record['input_fingerprint'],
                         [observation.record['input_fingerprint'] for _, observation, _ in self.worker.frames])
        with patch('runtime.seating.request_direct', side_effect=self.respond):
            result = self.finish_selection(self.selection('displayed', roi=[.2,.2,.7,.7]))
        self.assertEqual(result['status'], 'selected', result)
        self.assertEqual(result['source_stamp_s'], 10.)
        self.assertEqual(result['geometry_stamp_s'], 19.)
        self.feedback(latest, [19.], velocity=(.2, 0.))
        self.assertEqual(self.worker.displayed_frames, {})

    def test_observation_path_audits_occupied_cells_beyond_the_first_unknown(self):
        from perception.environment.layers import GridSnapshot

        cells = np.zeros((60, 60), dtype=np.int8)
        cells[18:24, 23:28] = -1
        grid = GridSnapshot(dict(origin_xy=[0., 0.], resolution=.1), dict(occupancy=cells))
        scene = SimpleNamespace(geometry=grid)
        route = dict(path=[[2., 2., 0.], [4., 2., 0.]], reference_overlay={'status': 'valid'},
                     local_check={'status': 'unknown'}, conditional_reference=False)
        self.worker._audit_view(scene, route, grid, np.eye(3))
        cells[20, 33] = 100
        with self.assertRaisesRegex(ValueError, 'seating_view_current_path_occupied'):
            self.worker._audit_view(scene, route, grid, np.eye(3))

    def test_unmarked_parking_requires_rechecked_fused_free_footprint(self):
        from tests.fixtures.navigation import mapped_scan, surveyed_asset
        from perception.environment.layers import load_config as environment_config
        from perception.environment.scene import assemble_scene
        cells = np.zeros((60,60), np.int8)
        cells[20,30] = 100
        self.worker.asset = surveyed_asset(cells)
        self.worker.asset.parking_mask = cells == 100
        self.worker.asset.parking_binding = 'movable-chairs'
        config = environment_config()
        heights = np.linspace(config['min_obstacle_height_m'],config['max_height_m'],
                              2*config['ray_height_layers']+1)[1::2] - .85
        raw = mapped_scan(self.worker.asset, points=[[3.04,2.05,-.85],[3.06,2.05,-.85]] +
                          [[4.,2.05,z] for z in heights],
                          ray_origins=[[2.,2.05,0.]]*2 + [[2.,2.05,z] for z in heights])
        scene = assemble_scene(raw, clock_domain='synthetic', settings=config['scene'])
        proposal = ('park', [3.,2.,0.], None, self.worker._binding(scene), 9., 10.)
        with patch.object(self.worker, '_current', return_value=(scene,10.)):
            result = self.worker._check('unmarked',0,proposal)
        self.assertTrue(result.get('conditional_prior_cleared'),result)
        checked = dict(status='available', static_footprint={'status':'occupied'}, local_footprint={'status':'free'})
        for scope in ('manual','live'):
            session = SimpleNamespace(navigation=SimpleNamespace(scope=scope))
            pending = {'manual_observation': {}}
            self.assertTrue(footprint_approved(session,pending,result,checked))
            self.assertFalse(footprint_approved(session,pending,{},checked))
            for status in ('unknown','occupied','not_covered'):
                conflict = dict(checked,local_footprint=dict(status=status))
                self.assertFalse(footprint_approved(session,pending,result,conflict))

    def test_manual_retarget_updates_preview_and_clears_arrival_evidence(self):
        from decision.agent.adapters.manual import ManualNavigation
        nav=object.__new__(ManualNavigation)
        old=dict(call_id='call',goal_revision=1);new=dict(call_id='call',goal_revision=2)
        nav.handle=copy.deepcopy(old);nav.status='running';nav.follow_active=False
        nav.request=dict(pose=[1.,2.,0.],require_yaw=True)
        nav.confirmation={'old':True};nav.automatic_evidence={'old':True}
        nav.arrival_since=nav.arrival_last_stamp=5.
        nav.retarget(dict(pose=[2.,2.,1.]),old,new)
        self.assertEqual(nav.request['pose'],[2.,2.,1.])
        self.assertEqual(nav.handle,new)
        self.assertIsNone(nav.confirmation);self.assertIsNone(nav.automatic_evidence)
        with self.assertRaisesRegex(ValueError,'no longer active'):
            nav.retarget(dict(pose=[3.,2.,1.]),old,new)

    def test_live_retarget_requires_same_owner_and_fresh_armed_state(self):
        inbox=object.__new__(CommandInbox)
        inbox.agent_execution=True;inbox.lock=threading.Lock();inbox.pending=deque()
        inbox.live_goal_revisions={'task':1}
        inbox.agent_owner=dict(request_id='call',task_id='task',goal_revision=1,arm_revision=4)
        goal=dict(request_id='call',task_id='task',goal_revision=1,mode='mapped',frame_id='map',
                  target_reference='base_link',goal=[1.,2.,0.],map_snapshot_id='map-a')
        control=dict(request=copy.deepcopy(goal),map_binding=dict(valid=True))
        inbox.agent_state=SimpleNamespace(snapshot=lambda:dict(control=control,received_age_s=.1))
        inbox.session=SimpleNamespace(status=lambda:dict(chassis=dict(state='armed',status_fresh=True,arm_revision=4)),
                                      note_command=Mock())
        events=[];inbox.safety=SimpleNamespace(command=lambda *v:events.append(v))
        next_goal=dict(goal,goal_revision=2,goal=[1.2,2.,0.])
        with self.assertRaisesRegex(ValueError,'ownership_or_state'):
            inbox.agent_live_retarget(dict(previous_revision=1,goal=dict(next_goal,task_id='other')))
        self.assertEqual(events,[])
        self.assertTrue(inbox.agent_live_retarget(dict(previous_revision=1,goal=next_goal))['accepted'])
        self.assertEqual(events[-1],('goal',next_goal))
        with self.assertRaisesRegex(ValueError,'ownership_or_state'):
            inbox.agent_live_retarget(dict(previous_revision=1,goal=next_goal))
        inbox.agent_live_cancel_owned(dict(task_id='task',call_id='call'))
        self.assertEqual(events[-1],('cancel',dict(task_id='task',goal_revision=2)))


class SeatingTests(unittest.TestCase):
    def reset_selection(self):
        self.handle = dict(call_id='view')
        self.feedback = dict(stamp_s=10., clock_domain='runtime_live', session_id='s', generation=0,
                             frame_id='odom', map_binding=dict(valid=True, map_id='m', map_frame='map'))
        self.context = spatial_context(self.feedback)
        self.selection = dict(selection_id='selection', handle=self.handle, revision=1, context=self.context,
                              instruction='在凹形桌边停靠', observation_binding='first', task_binding='task',
                              goal_id='seat', started=time.monotonic())
        self.goal = dict(binding='goal', requirement={}, selected=None, seating_views=[[1.,2.]])
        self.skill = SimpleNamespace(record=dict(handle=self.handle, connected=True, status='holding', completed=[]),
                                     current_planning_observation=Mock(return_value=None), start=Mock(),
                                     blockage_matches_feedback=Mock(return_value=True), cancel=Mock())
        self.nav = SimpleNamespace(scope='live', snapshot=lambda:self.feedback, value={},
                                    client=SimpleNamespace(exchange=Mock(side_effect=self.exchange)), tick=Mock())
        self.session = SimpleNamespace(skill=self.skill, navigation=self.nav,
            state=dict(status='waiting_navigation', revision=1), seating_active=None, seating_pending=None,
            observation_stop=Mock(return_value=False), task_goals=SimpleNamespace(current=lambda _:self.goal),
            _save=Mock(), stop=Mock(), conversation=SimpleNamespace(notice=Mock()),
            catalog=SimpleNamespace(value=dict(frame_id='map')), prepare_current_images=Mock())

    @staticmethod
    def exchange(kind, request):
        return dict(request, accepted=True)

    def observe(self, stamp, binding):
        self.nav.value['observation'] = dict(input_fingerprint=binding, stamp_s=stamp,
            clock_domain=self.feedback['clock_domain'], local_identity=self.context['local_identity'],
            map_binding=self.context['map_binding'], rgb=dict(stamp_s=stamp,status='valid'))

    def test_manual_and_live_both_submit_exact_rgb_captured_after_confirmed_stop(self):
        for scope in ('manual', 'live'):
            with self.subTest(scope=scope):
                self.reset_selection()
                self.nav.scope = scope
                self.session.seating_active = dict(self.selection, observation_pose=[1.,2.,.3])
                self.observe(10., 'before_stop')
                poll_navigation(self.session)
                self.nav.client.exchange.assert_not_called()
                if scope == 'manual':
                    self.skill.record.update(status='succeeded', handle=None)
                    self.feedback.update(manual_arrival_observation=True, manual_arrival_evidence=dict(handle=self.handle))
                else:
                    self.skill.record.update(status='held')
                self.skill.record['completed'] = [dict(handle=self.handle)]
                self.session.observation_stop.return_value = True
                poll_navigation(self.session)
                self.nav.client.exchange.assert_not_called()
                self.feedback['stamp_s'] = 10.2
                self.observe(10.1, 'after_stop')
                poll_navigation(self.session)
                self.assertEqual(self.session.state['status'], 'waiting_seating')
                self.assertIsNone(self.session.seating_active)
                self.assertIsNone(self.goal['selected'])
                self.assertEqual([call.args[0] for call in self.nav.client.exchange.call_args_list],
                                 ['agent_seating_cancel', 'agent_seating_select'])
                request = self.nav.client.exchange.call_args.args[1]
                self.assertEqual(request['observation_binding'], 'after_stop')
                self.assertEqual(request['task_binding'], 'task')
                self.assertEqual(request['manual_observation'], dict(after_s=10.,visited_xy_m=[[1.,2.]]))
                self.assertNotIn('round_table', request)
                self.assertNotIn('roi', request)

    def test_blocked_observation_waits_for_matching_cancel_and_stop(self):
        self.reset_selection()
        self.nav.scope = 'manual'
        self.session.seating_active = dict(self.selection, observation_pose=[1.,2.,.3])
        self.skill.record.update(status='blocked', blockage=dict(current=True))
        observation = self.skill.current_planning_observation
        observation.return_value = dict(status='blocked', reason='start_footprint_occupied')
        poll_navigation(self.session)
        self.skill.cancel.assert_not_called()
        self.assertEqual(self.session.state['reason'], 'seating_observation_start_occupied')
        observation.return_value = dict(status='blocked', reason='route_occupied')
        poll_navigation(self.session)
        self.skill.cancel.assert_called_once_with(reason='seating_observation_path_blocked')
        self.skill.record.update(status='cancelled', handle=None, recovery_stop=dict(handle=self.handle))
        self.observe(10., 'not_stopped')
        poll_navigation(self.session)
        self.nav.client.exchange.assert_not_called()
        self.feedback['stamp_s'] = 11.
        self.session.observation_stop.return_value = True
        poll_navigation(self.session)
        self.feedback['stamp_s'] = 12.
        self.observe(11.5, 'after_cancel_stop')
        poll_navigation(self.session)
        self.assertEqual(self.session.seating_pending['manual_observation']['after_s'], 11.)
        self.assertEqual(self.session.seating_pending['observation_binding'], 'after_cancel_stop')

    def test_parking_dispatch_refreshes_only_explicit_expiry_without_rendering(self):
        for second in ('accepted','refused','uncertain'):
            with self.subTest(second=second):
                self.reset_selection()
                self.selection.pop('handle')
                self.session.seating_pending=dict(self.selection,operator_mode='manual')
                self.session.observation_stop.return_value=True
                proposal=dict(status='selected',selection_id='selection',task_binding='task',
                              source_observation_binding='first',request_binding='bound',sequence=1,
                              source_stamp_s=9.,pose=[4.,4.,0.],geometry_stamp_s=10.,**self.context)
                self.nav.value['seating']=proposal
                checked=dict(proposal,accepted=True,path_status='path_found',conditional_prior_cleared=True,
                    t3_parking=dict(selection='selection',contacts=[]),
                    parking_footprint_check=dict(status='available',static_footprint=dict(status='occupied'),
                                                 local_footprint=dict(status='free')))
                self.nav.client.exchange.side_effect=lambda kind,_: checked if kind=='agent_seating_recheck' else {}
                expired=dict(status='refused',reason='seating_parking_geometry_expired')
                self.skill.start.side_effect=[expired,dict(expired,status=second,handle=dict(call_id='park'))]
                poll_selection(self.session)
                self.assertEqual(self.session.state['status'],'waiting_seating')
                self.feedback['stamp_s']=checked['geometry_stamp_s']=10.6
                poll_selection(self.session)
                self.assertEqual(self.skill.start.call_count,2)
                self.assertIsNone(self.session.seating_pending)
                self.session.prepare_current_images.assert_not_called()
                if second!='refused':
                    self.assertEqual(self.goal['selected']['seating']['geometry_stamp_s'],10.6)

    def test_manual_final_footprint_conflict_keeps_selection_open(self):
        self.reset_selection()
        self.session.seating_pending=dict(self.selection,operator_mode='manual')
        self.session.observation_stop.return_value=True
        self.session.spatial_view=None
        self.session.check_candidate=lambda *_:dict(status='available',static_footprint=dict(status='occupied'),
                                                    local_footprint=dict(status='free'))
        proposal=dict(status='selected',selection_id='selection',task_binding='task',
                      source_observation_binding='first',request_binding='bound',sequence=1,
                      source_stamp_s=9.,pose=[4.,4.,0.],geometry_stamp_s=10.,**self.context)
        self.nav.value['seating']=proposal
        self.nav.client.exchange.side_effect=[dict(proposal,accepted=True),dict(proposal,accepted=True,status='selecting')]
        poll_selection(self.session)
        self.assertEqual(self.nav.client.exchange.call_args.args[0],'agent_seating_reselect')
        self.assertEqual(self.session.state['status'],'waiting_seating')
        self.assertIsNotNone(self.session.seating_pending)
        self.skill.start.assert_not_called()

    def test_runtime_recheck_denial_and_context_change_prevent_navigation(self):
        for reject in ('geometry', 'context'):
            with self.subTest(reject=reject):
                self.reset_selection()
                self.session.seating_pending = dict(self.selection, manual_observation={})
                self.session.observation_stop.return_value = True
                proposal = dict(status='selected', selection_id='selection', task_binding='task',
                    source_observation_binding='first', request_binding='bound', sequence=1, source_stamp_s=3.,
                    pose=[4.,4.,0.], geometry_stamp_s=3., **self.context)
                self.nav.value['seating'] = proposal
                if reject=='context':
                    self.feedback['generation'] += 1

                def reject_geometry(kind, request):
                    if kind == 'agent_seating_recheck':
                        return dict(proposal, accepted=True, status='unavailable', reason='seating_local_footprint_occupied')
                    return self.exchange(kind, request)
                self.nav.client.exchange.side_effect = reject_geometry

                poll_selection(self.session)
                self.skill.start.assert_not_called()
                self.assertIsNone(self.session.seating_pending)
                self.assertEqual(self.nav.client.exchange.call_args.args[0], 'agent_seating_cancel')
                self.assertEqual(self.session._save.call_args.args[1]['reason'],
                    'seating_local_footprint_occupied' if reject=='geometry'
                    else 'seating_proposal_expired_or_context_changed')
                rejected = self.goal.get('seating_rejected_poses',[])
                self.assertEqual(len(rejected), 1 if reject=='geometry' else 0)

    def test_initial_park_and_observe_rejections_reach_next_proposal(self):
        for phase, reason, geometry_rejection in (
            ('park', 'returned_path_no_curvature_route', 'no_curvature_route'),
            ('observe', 'seating_view_current_path_occupied', None),
            ('park', 'seating_checked_geometry_expired', None),
        ):
            with self.subTest(phase=phase,reason=reason):
                self.reset_selection()
                self.session.seating_pending = dict(self.selection, manual_observation={})
                self.session.observation_stop.return_value = True
                pose = [4.,4.,.5]
                result = dict(status='unavailable', reason=reason, selection_id='selection', task_binding='task',
                              source_observation_binding='first', request_binding='bound', proposal_phase=phase,
                              proposed_pose=pose, **self.context)
                if geometry_rejection:
                    result['geometry_rejection'] = geometry_rejection
                self.nav.value['seating'] = result
                poll_selection(self.session)
                self.assertEqual(self.session.state['status'], 'ready')
                self.session._applying_context = dict(observation_binding='latest')
                self.session._current_rgb_context = Mock(return_value=True)
                self.session.observation = Mock()
                self.session.state['task_id'] = 'task'
                self.skill.record['handle'] = None
                self.goal['requirement']['goal_id'] = 'seat'
                self.observe(9.9, 'latest')
                started = start_selection(self.session,self.goal,'在凹形桌边停靠',None)
                self.assertEqual(started['status'], 'selecting')
                history = self.nav.client.exchange.call_args.args[1]['manual_observation']
                if reason == 'seating_checked_geometry_expired':
                    self.assertNotIn('rejected_views',history)
                else:
                    self.assertEqual(history['rejected_views'],[dict(pose=pose,reason=geometry_rejection or reason)])

    def test_text_request_uses_latest_rgb_and_roi_keeps_the_original_binding(self):
        for roi in (None, [.1,.2,.5,.6]):
            with self.subTest(roi=roi):
                self.reset_selection()
                self.session._applying_context = dict(observation_binding='presented')
                self.session._current_rgb_context = Mock(return_value=True)
                self.session.observation = Mock()
                self.session.observation_stop.return_value = True
                self.session.state['task_id'] = 'task'
                self.skill.record['handle'] = None
                self.goal['requirement']['goal_id'] = 'seat'
                self.observe(9.5, 'latest')
                result = start_selection(self.session,self.goal,'在凹形桌边停靠',roi)
                self.assertEqual(result['status'], 'selecting')
                request = self.nav.client.exchange.call_args.args[1]
                self.assertEqual(request['observation_binding'], 'latest' if roi is None else 'presented')
                self.assertEqual(request.get('roi'), roi)

    def test_expired_selection_never_applies_a_late_valid_proposal(self):
        self.reset_selection()
        self.session.seating_pending = dict(self.selection, started=time.monotonic()-T3_DECISION_TIMEOUT_S)
        self.session.observation_stop.return_value = True
        self.nav.value['seating'] = dict(status='selected', selection_id='selection', task_binding='task',
            source_observation_binding='first', request_binding='bound', sequence=1, source_stamp_s=10.,
            pose=[4.,4.,0.], geometry_stamp_s=10., **self.context)
        self.observe(10., 'newer')
        poll_selection(self.session)
        self.assertEqual(self.session._save.call_args.args[1]['reason'], 'seating_selection_timeout')
        self.nav.client.exchange.assert_called_once_with('agent_seating_cancel',dict(selection_id='selection'))
        self.skill.start.assert_not_called()
