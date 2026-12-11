"""Stopped T3 proposals, current safety geometry and navigation ownership."""
import copy
import json
import tempfile
import threading
import unittest
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from decision.agent.core.seating import footprint_approved
from decision.agent.tools.observations import Observation
from navigation.planning.footprint import VehicleGeometry
from navigation.planning.inputs import load_config
from navigation.planning.motion import load_motion_config
from runtime.command import AgentState, CommandInbox
from runtime.seating import SeatingWorker
from tests.navigation_fixtures import asset, bundle, scene_at


class SeatingUpdateTests(unittest.TestCase):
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

    def test_manual_round_schema_accepts_sixteen_headings_and_excludes_blocked(self):
        from math import pi
        from jsonschema import ValidationError
        from decision.vlm.t3.geometry import round_candidates
        from decision.vlm.t3.inference import validate_selection

        table = dict(id='table',map_id='map',center_xy_m=[0.,0.],radius_m=.35)
        count = 16
        poses = round_candidates(table,[[.8,.3]],.1,count=count)
        self.assertEqual([p['id'] for p in poses],list(range(16)))
        self.assertAlmostEqual(poses[1]['pose'][2]-poses[0]['pose'][2], pi/8)
        candidates = dict(instruction='停靠',observation_id='scan',stamp_s=1.,frame_id='odom',
                          clock_domain='runtime_live',session_id='s',generation=0,revision=0,
                          round_table=table,candidates=poses)
        validate_selection(dict(s='v',p=15),candidates)
        poses[15]['geometry'] = 'blocked'
        with self.assertRaises(ValidationError):
            validate_selection(dict(s='v',p=15),candidates)
        del candidates['round_table']
        with self.assertRaisesRegex(ValueError,'At most 8'):
            validate_selection(dict(s='v',p=7),candidates)

    def test_round_parking_front_overlap_moves_goal_back_but_checks_full_body(self):
        import numpy as np
        from decision.vlm.t3.geometry import round_parking_approach
        from navigation.planning.footprint import VehicleGeometry
        from perception.environment.layers import GridSnapshot

        geometry = VehicleGeometry([[-.28,-.33],[.82,-.33],[.82,.33],[-.28,.33]],
                                   np.eye(4),source='test')
        metadata = dict(resolution=.05,origin_xy=[0.,0.])
        cells = np.zeros((100,100),dtype=np.int8)
        pose = [2.,2.,0.]
        cells[40,55] = 100

        def evaluate():
            grid = GridSnapshot(metadata,dict(occupancy=cells))
            return round_parking_approach(grid,geometry,pose,.05,.20)

        self.assertEqual(evaluate(),([1.8,2.,0.],'free',.20))
        cells[40,31] = 100  # The backoff would move into this cell.
        self.assertEqual(evaluate(),(pose,'occupied',0.))
        cells[40,31] = 0
        cells[40,48] = 100  # Occupancy outside the front allowance.
        self.assertEqual(evaluate(),(pose,'occupied',0.))

    def test_manual_round_static_override_requires_local_free_and_bound_result(self):
        session = SimpleNamespace(navigation=SimpleNamespace(scope='manual'))
        pending = {'manual_observation': {}}
        result = {'conditional_prior_cleared': True}
        checked = dict(status='available', static_footprint={'status':'occupied'}, local_footprint={'status':'free'})
        self.assertTrue(footprint_approved(session,pending,result,checked))
        self.assertFalse(footprint_approved(session,pending,{},checked))
        session.navigation.scope = 'live'
        self.assertFalse(footprint_approved(session,pending,result,checked))
        session.navigation.scope = 'manual'
        checked['local_footprint']['status'] = 'unknown'
        self.assertFalse(footprint_approved(session,pending,result,checked))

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


if __name__=='__main__':unittest.main()
