"""Goal selection, recorded routes and shadow navigation during bag replay."""

import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import numpy as np

from navigation.planning.footprint import VehicleGeometry, footprint_status, goal_obstruction
from navigation.planning.inputs import load_config
from navigation.planning.planner import Planner
from navigation.planning.route_replay import RouteReplay
from perception.environment.context import fingerprint
from perception.environment.layers import load_config as environment_config
from perception.environment.scene import assemble_scene
from perception.mapping_localization.results import file_fingerprint
from runtime.bag_shadow import BagShadow, RecordedRoute, SCOPE
from runtime.command import CommandInbox
from runtime.interactive import cancel_operator_goal
from runtime.session import InteractiveSession

from tests.fixtures.navigation import asset, bundle, grid, request, shadow_inputs, square_vehicle_geometry
from tests.fixtures.reference import reference


def scene_at(stamp,*,associated=True,generation=0,x=2.):
    snapshot=grid(generation=generation);snapshot.metadata.update(stamp_s=stamp,snapshot_id=str((stamp,x,generation)))
    snapshot.metadata['world_from_lidar'][0][3]=x
    snapshot.metadata['association']=dict(valid=associated,map_id='map-a',map_frame='map',local_frame='odom',
        local_session_id='test',local_generation=generation,stamp_s=stamp,measurement_stamp_s=stamp-.1,
        map_from_local=np.eye(4).tolist(),association_session='association',association_generation=0)
    return assemble_scene(snapshot,clock_domain='synthetic',settings=environment_config()['scene'])


class RouteReplayCase(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.directory=Path(self.tmp.name)
        self.bag=self.directory/'source.bag';self.bag.write_bytes(b'synthetic reference identity, no ROS bag decoding')
        self.record=reference();self.record['source']=dict(bag_fingerprint=file_fingerprint(self.bag),
            source_start_s=0.,not_blind_evaluation=True)
        self.record['segments'][0].update(source=dict(start_offset_s=9,end_offset_s=12))
        self.record['segments'][1].update(source=dict(start_offset_s=12,end_offset_s=20))
        self.path=self.directory/'route.json'
        self.geometry=square_vehicle_geometry()
        self.settings=dict(lookahead_m=3.,min_update_s=2.,goal_shift_m=1.)

    def replay(self):
        self.path.write_text(json.dumps(self.record))
        return RouteReplay(self.path,self.bag,'f1',self.geometry,load_config(),self.settings,asset())


class RouteReplayTests(RouteReplayCase):
    def step(self,replay,stamp,**kwargs):
        scene=scene_at(stamp,**kwargs)
        state={k:scene.record[k] for k in ('session_id','generation','frame_id')};state.update(stamp_s=stamp,health=0)
        return replay.step(scene,state,now=stamp,clock_domain='synthetic')

    def test_mapped_to_local_uses_only_a_pre_exit_anchor(self):
        replay=self.replay();first=self.step(replay,10.)
        self.assertEqual(first[0],'goal');self.assertEqual(first[1]['mode'],'mapped')
        self.step(replay,11.8)
        action=self.step(replay,12.1,associated=False)
        self.assertEqual(action[1]['mode'],'local')
        self.assertEqual(replay.anchors['door'].stamp_s,11.8)
        self.assertEqual(action[1]['route_anchor_observation'],replay.anchors['door'].observation_binding)
        json.dumps(replay.drain_events(),allow_nan=False)

    def test_map_loss_cancels_and_recovery_uses_a_new_revision(self):
        replay=self.replay();old=self.step(replay,10.)[1]
        cancel=self.step(replay,10.3,associated=False)
        self.assertEqual(cancel,('cancel',dict(task_id=old['task_id'],goal_revision=old['goal_revision'])))
        new=self.step(replay,10.6)[1]
        self.assertGreater(new['goal_revision'],old['goal_revision'])

    def test_source_identity_and_overlapping_windows_are_rejected(self):
        self.record['source']['bag_fingerprint']['sha256']='wrong'
        with self.assertRaisesRegex(ValueError,'same bag'):self.replay()
        self.record['source']['bag_fingerprint']=file_fingerprint(self.bag)
        self.record['segments'][1]['source']['start_offset_s']=11
        with self.assertRaisesRegex(ValueError,'nonoverlapping'):self.replay()

    def test_manual_preemption_cannot_resume_from_another_observation(self):
        replay=self.replay();self.step(replay,10.);replay.disable('manual')
        self.assertEqual(self.step(replay,10.2)[0],'cancel')
        self.assertIsNone(self.step(replay,11.))
        self.assertEqual(replay.disabled,'manual')


class EndpointTests(unittest.TestCase):
    def setUp(self):
        self.cfg=load_config();self.cfg['algorithm']='hybrid_astar'
        self.geometry=VehicleGeometry([[-.3,-.2],[.7,-.2],[.7,.2],[-.3,.2]],np.eye(4),source='synthetic')

    def test_xy_blocked_disk_rejects_before_costmap_and_search(self):
        for value in (-1,100):
            cells=np.zeros((60,60),np.int8);cells[20,41]=value
            with patch('navigation.planning.costmap.build_costmap',side_effect=AssertionError('Unnecessary full-grid work')):
                result=Planner(self.cfg,self.geometry).query(request('local',goal=[4.,2.]),scene=bundle(cells),now=10.,clock_domain='synthetic')
            self.assertEqual(result['reason'],'goal_footprint_'+('unknown' if value==-1 else 'occupied'))
            self.assertNotIn('search_attempts',result);self.assertEqual(cells[20,41],value)

    def test_failure_of_one_heading_cannot_reject_free_heading_goal(self):
        cells=np.zeros((60,60),np.int8);cells[20,25]=100;snapshot=grid(cells)
        self.assertEqual(goal_obstruction(snapshot,self.geometry,[2.,2.,0.],.05),'occupied')
        self.assertIsNone(goal_obstruction(snapshot,self.geometry,[2.,2.],.05))
        self.assertEqual(footprint_status(snapshot,self.geometry,[2.,2.,np.pi/2],.05),'free')

    def test_exact_goal_position_is_not_the_cell_centre(self):
        cells=np.zeros((60,60),np.int8);cells[20,23]=100;snapshot=grid(cells)
        self.assertIsNone(goal_obstruction(snapshot,self.geometry,[2.01,2.05],.05))
        self.assertEqual(goal_obstruction(snapshot,self.geometry,[2.09,2.05],.05),'occupied')

    def test_offset_base_and_map_edge_do_not_invent_an_inner_disk(self):
        offset=VehicleGeometry(self.geometry.footprint+[1.,0.],np.eye(4),source='offset')
        self.assertIsNone(goal_obstruction(grid(),offset,[0.,2.],.05))
        self.assertEqual(goal_obstruction(grid(),self.geometry,[.1,2.],.05),'outside')

    def test_route_budget_never_increases_global_budget_and_detour_is_explicit(self):
        base=request('local',goal=[4.,2.],route_binding='synthetic',route_segment_id='segment')
        planner=Planner(self.cfg,self.geometry,require_actual_start=True)
        selection=dict(search_budget_s=.05,max_path_length_m=1.)
        result=planner.query(dict(base,route_goal_selection=selection),scene=bundle(),now=10.,clock_domain='synthetic')
        self.assertEqual(result['reason'],'route_candidate_detour');self.assertEqual(result['path'],[])
        result=planner.query(dict(base,route_goal_selection=dict(selection,search_budget_s=2.)),scene=bundle(),now=10.,clock_domain='synthetic')
        self.assertEqual(result['status'],'invalid_input')
        self.assertEqual(planner.config['pose_search']['max_search_s'],.8)


class RouteSelectionTests(RouteReplayCase):
    def setUp(self):
        super().setUp()
        self.record['segments'][0].update(points_xy=[[2,2],[10,2]],source=dict(start_offset_s=9,end_offset_s=30))
        self.record['segments'][1]['source']=dict(start_offset_s=30,end_offset_s=40)

    def failure(self,req):
        return dict(request_binding=fingerprint(req),reason='returned_path_search_budget_exceeded',as_of=10.,job_id=1)

    def step(self,replay,stamp,*,failure=None,**kw):
        scene=scene_at(stamp,**kw)
        state=dict(stamp_s=stamp,health=0,session_id='test',generation=0,frame_id='odom')
        return replay.step(scene,state,now=stamp,clock_domain='synthetic',failure=failure)

    def test_late_failure_for_old_goal_is_ignored(self):
        replay=self.replay();first=self.step(replay,10.)[1]
        second=self.step(replay,10.1,failure=self.failure(first))[1]
        self.assertIsNone(self.step(replay,10.2,failure=self.failure(first)))
        self.assertEqual(replay.current,second)

    def test_stale_scene_cannot_switch_a_failed_goal(self):
        replay=self.replay();req=self.step(replay,10.)[1]
        scene=scene_at(10.)
        state=dict(stamp_s=11.,health=0,session_id='test',generation=0,frame_id='odom')
        self.assertIsNone(replay.step(scene,state,now=11.,clock_domain='synthetic',failure=self.failure(req)))
        self.assertEqual(replay.current,req);self.assertEqual(replay.cancels,0)

    def test_stop_endpoint_is_not_replaced_by_an_intermediate_goal(self):
        self.record['segments'][0].update(points_xy=[[2,2],[5,2]],goal_behavior='stop')
        replay=self.replay();req=self.step(replay,10.)[1]
        self.assertEqual(req['goal_behavior'],'stop');self.assertFalse(replay.pending_goals)
        self.assertIsNone(self.step(replay,10.1,failure=self.failure(req)))
        self.assertEqual(replay.current['goal'],[5.,2.])

    def test_passed_intermediate_goal_advances_without_waiting_for_hysteresis(self):
        replay=self.replay();req=self.step(replay,10.)[1]
        new=self.step(replay,10.1,x=5.1)[1]
        self.assertGreater(new['goal'][0],5.1);self.assertGreater(new['goal_revision'],req['goal_revision'])


def mapped_row(stamp, x, *, healthy=True):
    return dict(stamp_s=stamp, source='roll_fast_lio', status='PRIOR_ASSOCIATED' if healthy else 'LOCAL_ONLY',
                health=0, has_map_pose=healthy, map_frame='map', session_id='test', generation=0, frame_id='odom',
                map_revision=0, map_position=[x, 2., 0.], map_quaternion_xyzw=[0., 0., 0., 1.])


class BagShadowTests(unittest.TestCase):
    def test_route_goal_stays_fixed_until_vehicle_nears_it(self):
        geometry=square_vehicle_geometry()
        settings=dict(route_replay=dict(lookahead_m=3.,min_update_s=2.,goal_shift_m=1.),
                      input_python='/usr/bin/python3')
        shadow=BagShadow(None,None,settings,geometry,asset(),start=0.,duration=None,cache=Path('/tmp'),
                         route_run=None,output=Path('/tmp'))
        shadow.route=RecordedRoute([mapped_row(10.+k*.2,2.+k*.1) for k in range(100)],geometry,'map')
        shadow.enabled=True
        def select(stamp,x):
            row=mapped_row(stamp,x)
            scene=SimpleNamespace(record=dict(row,as_of=stamp))
            return shadow.select(scene,row,now=stamp,clock_domain='runtime_bag',planning={'max_geometry_age_s':.5})
        with patch('navigation.planning.inputs.scene_status',return_value=None), \
                patch('navigation.planning.inputs.association_status',return_value=None):
            first=select(10.,2.)
            self.assertEqual(first['goal_behavior'],'pass_through')
            self.assertIs(first,select(12.4,3.2))
            self.assertGreater(select(14.2,4.1)['goal_revision'],first['goal_revision'])
            end=select(25.8,9.9)
            self.assertEqual(end['goal_behavior'],'stop')
            self.assertIs(end,select(29.6,11.8))
            self.assertIs(end,select(29.8,11.9))

    def test_route_breaks_on_loss_and_does_not_bridge_untrusted_samples(self):
        track=RecordedRoute([mapped_row(10.,2.),mapped_row(10.2,2.4),mapped_row(10.4,2.8),
                             mapped_row(10.6,3.2,healthy=False),mapped_row(10.8,3.6),
                             mapped_row(11.,4.),mapped_row(11.2,4.4)],square_vehicle_geometry(),'map')
        first, reason=track.target(10.,[2.,2.,0.],3.)
        self.assertIsNone(reason)
        self.assertAlmostEqual(first[1][0],2.8)
        self.assertEqual(track.target(10.6,[3.2,2.,0.],3.),(None,'outside_recorded_route_section'))
        later,reason=track.target(10.8,[3.6,2.,0.],3.)
        self.assertIsNone(reason)
        self.assertGreater(later[0],first[0])

    def test_current_goal_reaches_frozen_and_continuous_dwa_with_no_goal_feedback(self):
        from navigation.control.shadow import DwaShadowController
        from navigation.planning.frozen import preview
        from navigation.safety.shadow import ShadowSafety

        fixture=shadow_inputs()
        scene=assemble_scene(fixture.scene.geometry,clock_domain='runtime_bag',settings=environment_config()['scene'])
        prior=asset()
        geometry=fixture.geometry
        controller=DwaShadowController(fixture.config,fixture.motion,geometry,asset=prior)
        settings=dict(route_replay=dict(lookahead_m=2.,min_update_s=2.,goal_shift_m=1.),input_python='/usr/bin/python3')
        with tempfile.TemporaryDirectory() as folder:
            output=Path(folder)
            shadow=BagShadow(None,None,settings,geometry,prior,start=0.,duration=None,cache=output,route_run=None,output=output)
            shadow.route=RecordedRoute([mapped_row(10.+k*.2,2.+k*.2) for k in range(11)],geometry,'map')
            safety=Mock()
            session=InteractiveSession(live=False,safety=safety,output=output,bag_shadow=shadow)
            self.addCleanup(session.close)
            self.assertTrue(session.handle('shadow_navigation',{'enabled':True})['accepted'])
            row=mapped_row(10.,2.)
            goal=shadow.select(scene,row,now=10.,clock_domain='runtime_bag',planning=fixture.config)
            self.assertEqual(goal['source'],SCOPE)
            self.assertEqual(goal['goal'][:2],[4.,2.])
            self.assertIs(shadow.select(scene,row,now=10.,clock_domain='runtime_bag',planning=fixture.config),goal)

            inbox=CommandInbox.__new__(CommandInbox)
            inbox.lock,inbox.safety,inbox.session=threading.Lock(),safety,session
            self.assertEqual(inbox.bag_shadow_goal(None,goal),goal)
            frozen=preview(goal,scene,fixture.rows,controller.controller,fixture.config,asset=prior,scope=SCOPE)
            self.assertTrue(frozen['reference_available'],frozen['reason'])
            self.assertTrue(frozen['generated'],frozen['reason'])
            self.assertEqual(frozen['scope'],SCOPE)
            packet=controller.step(goal,scene,fixture.rows,frozen['reference'],now=10.,clock_domain='runtime_bag',
                                   mono=.01,goal_diagnostic=False)
            self.assertEqual(packet['proposal']['status'],'candidate',packet['proposal'].get('reason'))
            self.assertIsNone(packet['recorded_goal_diagnostic'])
            self.assertFalse(packet['execution_feedback'] or packet['executable'] or packet['task_completed'])
            guard=ShadowSafety(fixture.config,fixture.motion,geometry,asset=prior,clock_domain='runtime_bag')
            guard.command('goal',goal)
            guard.push_grid(scene.geometry,mono=.01);guard.push_record(scene.record)
            for state in fixture.rows:guard.push_state(state)
            guard.push_packet(packet,mono=.01)
            outcome=guard.tick(10.,mono=.01)
            self.assertEqual(outcome['state'],'allowed',outcome)
            self.assertFalse(outcome['execution_feedback'] or outcome['executable'] or outcome['task_completed'])

            session.note_command('goal',{})
            self.assertEqual(shadow.status()['reason'],'manual_override')
            self.assertIsNone(inbox.bag_shadow_goal(goal,goal))
            self.assertEqual(safety.command.call_args_list,[call('goal',goal),call('cancel',{
                'task_id':goal['task_id'],'goal_revision':goal['goal_revision']})])
            self.assertIsNone(session.status()['shadow_navigation']['goal'])

    def test_live_session_cannot_enable_route_review(self):
        shadow=Mock()
        session=InteractiveSession(live=True,safety=Mock(),output=Path('/tmp'),bag_shadow=shadow)
        self.addCleanup(session.close)
        with self.assertRaisesRegex(ValueError,'requires a bag'):
            session.handle('shadow_navigation',{'enabled':True})
        shadow.toggle.assert_not_called()

    def test_operator_cancel_preserves_manual_revision_and_live_disarming(self):
        bridge=Mock(last_submitted={'goal_revision':1},lock=threading.RLock())
        send=Mock()
        self.assertIs(cancel_operator_goal(bridge,send,bag_ready=True,execute=False),bridge.cancel.return_value)
        bridge.cancel.assert_called_once_with()
        send.assert_not_called()

        send.return_value={'accepted':False}
        cancel_operator_goal(bridge,send,bag_ready=False,execute=True)
        send.assert_called_once_with('operator_cancel',{})
        self.assertEqual(bridge.last_submitted,{'goal_revision':1})
        send.return_value={'accepted':True}
        cancel_operator_goal(bridge,send,bag_ready=False,execute=True)
        self.assertIsNone(bridge.last_submitted)
        bridge.cancel.assert_called_once_with()
