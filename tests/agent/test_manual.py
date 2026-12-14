"""Operator-driven Agent checks use synthetic observations only."""

import io
import math
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from decision.agent.adapters.runtime import ManualRuntimeClient
from decision.agent.core.session import AgentSession
from decision.agent.core.store import Store
from decision.agent.tools.places import Catalog
from decision.agent.workflows.manual import RouteDisplay, display_final_yaw
from perception.environment.layers import GridSnapshot

from tests.fixtures.agent import navigate, point_goal
from tests.fixtures.sessions import ManualCase


def session_store():
    return closing(Store(':memory:'))


class ManualTests(ManualCase):
    def use_map(self, shape=(100, 140), origin=(0., 0.)):
        grid = GridSnapshot(dict(frame_id='sim_odom', shape=list(shape), resolution=.1,
                                 origin_xy=list(origin), snapshot_id='unit-static'),
                            dict(occupancy=np.zeros(shape, np.int8)))
        self.nav.spatial_inputs = lambda: dict(
            global_grid=grid, scene=None, stamp_s=self.control['stamp_s'], clock_domain='runtime_live',
            pose=list(self.obs['map_base_pose']), geometry=self.nav.geometry)

    def start_circuit(self):
        self.use_map(shape=(200, 200), origin=(-5., -5.))
        polygon = self.catalog.regions['lobby_area']['polygon']
        center = np.mean(polygon, axis=0)
        radius = max(np.linalg.norm(np.asarray(v) - center) for v in polygon) + 1
        points = [[float(center[0] + radius * math.cos(-2 * math.pi * i / 8)),
                   float(center[1] + radius * math.sin(-2 * math.pi * i / 8))] for i in range(9)]
        self.update([*points[0], 0.], 10.)
        return points

    def submit_circuit(self, store):
        points = self.start_circuit()
        session = AgentSession('绕一圈', self.catalog, self.nav, store)
        session.call('record_task', goals=[dict(goal_id='loop', kind='route', target_id='lobby_area',
                                                description='绕一圈')])
        session.call('query_map')
        result = session.call('navigate_route', goal_id='loop', view_id=session.spatial_view.record['view_id'],
                              orientation_source='autonomous', waypoints=points, final_yaw=0.,
                              waypoint_reason='合成测试需要逐段验证')
        self.assertEqual(result['status'], 'accepted', result)
        return session, points

    def update(self,pose,stamp,velocity=(0.,0.)):
        self.control['stamp_s']=self.feedback['stamp_s']=self.obs['stamp_s']=stamp
        self.obs['map_base_pose']=list(pose)
        self.feedback['velocity']=list(velocity)

    def test_skip_active_route_waits_for_cancel_then_advances_without_claiming_arrival(self):
        self.nav.automatic_arrival=True
        self.use_map()
        with session_store() as store:
            session=AgentSession('绕行后到电梯',self.catalog,self.nav,store)
            session.call('record_task',goals=[dict(goal_id='route',kind='route',target_id='',description='绕行'),point_goal('elevator')])
            session.call('query_map')
            result=session.call('navigate_route',goal_id='route',view_id=session.spatial_view.record['view_id'],
                orientation_source='autonomous',waypoints=[[4.,4.],[5.,4.],[6.,4.]])
            self.assertEqual(result['status'],'accepted',result)
            session.event('skip')
            self.assertEqual(session.state['status'],'stopping')
            self.assertEqual(session.task_goals.goals[0]['status'],'pending')
            self.update([4.,4.,0.],10.2);session.tick()
            self.assertEqual(session.task_goals.goals[0]['status'],'skipped')
            self.assertIsNone(session.task_goals.goals[0]['completion'])
            self.assertEqual(session.state['status'],'ready')
            self.assertEqual(session.task_goals.current('elevator')['status'],'pending')
            self.assertFalse(session.task_goals.finished())
            self.assertEqual(store.db.execute("select count(*) from events where kind='subtask_skipped'").fetchone()[0],1)
            session.call('query_map')
            result=session.call('navigate',goal_id='elevator',pose=self.catalog.places['elevator']['pose'],
                view_id=session.spatial_view.record['view_id'],orientation_source='autonomous')
            self.assertEqual(result['status'],'accepted',result)
            pose=self.catalog.places['elevator']['pose']
            for stamp in (10.4,10.7,11.):self.update(pose,stamp);session.tick()
            self.assertEqual(session.call('check_goal',goal_id='elevator')['status'],'completed')
            self.assertEqual(session.call('finish_task',status='succeeded',evidence='到达')['status'],'partial')
            self.assertEqual(session.state['completed_revisions'],[])

    def test_skipping_last_stage_ends_partial_not_succeeded(self):
        with session_store() as store:
            session=AgentSession('到电梯',self.catalog,self.nav,store)
            session.call('record_task',goals=[point_goal('elevator')])
            session.event('skip')
            self.assertEqual(session.state['status'],'partial')
            self.assertEqual(session.task_goals.goals[0]['status'],'skipped')
            self.assertTrue(session.task_goals.resolved())
            self.assertFalse(session.task_goals.finished())
            self.assertEqual(session.state['completed_revisions'],[])

    def test_manual_client_refuses_motion_commands(self):
        client=ManualRuntimeClient('/unused')
        for kind in ('goal','cancel','hold','arm'):
            with self.assertRaisesRegex(ValueError,'read-only'):
                client.exchange(kind,{})

    def _association_navigation(self, store):
        self.nav.automatic_arrival=True
        self.binding.update(map_revision=4,association_session='roll-s',association_generation=0)
        grid=GridSnapshot(dict(frame_id='sim_odom',shape=[100,140],resolution=.1,origin_xy=[0.,0.],snapshot_id='unit-static'),
                          dict(occupancy=np.zeros((100,140),np.int8)))
        self.nav.spatial_inputs=lambda:dict(global_grid=grid,scene=None,stamp_s=self.control['stamp_s'],
            clock_domain='runtime_live',pose=self.nav.snapshot()['origin_pose'],geometry=self.nav.geometry)
        session=AgentSession('到电梯',self.catalog,self.nav,store)
        result=navigate(session,'elevator')
        self.assertEqual(result['status'],'accepted',result)
        return session,result['handle'],session.catalog.places['elevator']['pose']

    def _association_feedback(self, pose, stamp, binding, *, measured=None, velocity=(0.,0.)):
        self.update(pose,stamp,velocity)
        self.control['map_binding']=binding
        self.obs['map_binding']=binding
        self.control['agent_mapped_pose']=(None if binding is None else dict(
            pose=list(pose),stamp_s=stamp,map_binding=binding,clock_domain='runtime_live',
            local_identity=['s',0,'odom'],association_stamp_s=stamp if measured is None else measured))

    def test_same_map_recovers_arrived_target_and_requires_new_stop_and_completion_evidence(self):
        with session_store() as store:
            session,handle,target=self._association_navigation(store)
            for stamp in (10.1,10.4,10.7):
                self._association_feedback(target,stamp,self.binding);session.tick()
            self.assertEqual(session.skill.record['status'],'succeeded')
            previous=session.context()
            self._association_feedback(target,10.8,None);session.tick()
            self.assertTrue(session.skill.record['association_waiting'])
            self.assertEqual(session.skill.record['handle'],handle)
            self.assertFalse(session.skill.record['context_lost'])
            self.assertFalse(session.valid_context(previous))
            self.assertEqual(session.call('check_goal',goal_id='elevator')['reason'],'waiting_for_map_association')
            new_binding=dict(self.binding,association_generation=1)
            for stamp, measured, velocity in ((10.9,10.7,(0.,0.)),(11.0,11.0,(.2,0.))):
                self._association_feedback(target,stamp,new_binding,measured=measured,velocity=velocity)
                session.tick()
                self.assertTrue(session.skill.record['association_waiting'])
            self._association_feedback(target,11.2,new_binding);session.tick()
            self.assertFalse(session.skill.record['association_waiting'])
            self.assertEqual(session.skill.record['handle'],handle)
            self.assertFalse(self.nav.snapshot()['manual_arrival_observation'])
            for stamp in (11.3,11.6,11.9):
                self._association_feedback(target,stamp,new_binding);session.tick()
            self.assertEqual(session.skill.record['status'],'succeeded')
            self.assertEqual(session.skill.record['completed'][-1]['context']['map_binding'],new_binding)
            self.assertEqual(session.call('check_goal',goal_id='elevator')['status'],'completed')
            self.assertFalse(session.valid_context(previous))

    def test_changed_map_revision_or_local_session_is_not_a_same_map_recovery(self):
        for change in ('map','revision','local_generation'):
            with self.subTest(change=change), session_store() as store:
                self.setUp()
                session,_,target=self._association_navigation(store)
                self._association_feedback(target,10.5,None);session.tick()
                self.assertTrue(session.skill.record['association_waiting'])
                new_binding=dict(self.binding,association_generation=1)
                if change=='map':new_binding['map_id']='other'
                if change=='revision':new_binding['map_revision']+=1
                self._association_feedback(target,10.7,new_binding)
                if change=='local_generation':self.control['localization']['generation']=1
                session.tick()
                self.assertFalse(session.skill.record['association_waiting'])
                self.assertTrue(session.skill.record['context_lost'])
                self.assertNotEqual(session.task_goals.current('elevator')['status'],'completed')

    def test_operator_cancel_remains_available_during_association_wait(self):
        with session_store() as store:
            session,_,target=self._association_navigation(store)
            self._association_feedback(target,10.5,None);session.tick()
            self.assertTrue(session.skill.record['association_waiting'])
            session.event('cancel')
            session.tick()
            self.assertEqual(session.state['status'],'cancelled')
            self.assertIsNone(session.skill.record['handle'])

    def test_environment_reset_preserves_task_but_retires_arrival_and_model_evidence(self):
        self.nav.automatic_arrival=True
        with session_store() as store:
            session=AgentSession('到电梯',self.catalog,self.nav,store)
            session.call('record_task',goals=[point_goal('elevator')])
            target=self.catalog.places['elevator']['pose']
            handle=dict(task_id='task',call_id='call',goal_revision=1)
            self.nav.start(dict(place_id='elevator',pose=target),handle)
            session.skill.record.update(handle=handle,status='running')
            for stamp in (10.1,10.4,10.7):
                self.update(target,stamp);self.nav.tick()
            self.assertTrue(self.nav.snapshot()['manual_arrival_observation'])
            old_context=session.context()
            old_status=session.state['status']
            self.control.update(environment_epoch=1,environment_fault='localization_invalid',
                                map_binding=None,agent_mapped_pose=None)
            self.state['observation']=None
            self.update(target,10.8);session.tick()
            self.assertFalse(session.skill.record['context_lost'])
            self.assertEqual(session.skill.record['handle'],handle)
            self.assertEqual(session.state['status'],old_status)
            self.assertFalse(session.valid_context(old_context))
            self.assertFalse(self.nav.snapshot()['manual_arrival_observation'])
            self.control.update(environment_fault=None,map_binding=self.binding)
            self.control.pop('agent_mapped_pose')
            self.state['observation']=self.obs
            self.update(target,10.9);session.tick()
            self.assertFalse(self.nav.snapshot()['manual_arrival_observation'])
            self.assertFalse(session.skill.record['context_lost'])
            self.assertEqual(session.skill.record['handle'],handle)
            self.assertFalse(session.valid_context(old_context))

    def test_follow_waits_for_matching_status_and_current_measured_stop(self):
        self.client.exchange = MagicMock(return_value=dict(accepted=True))
        handle = dict(task_id='task', goal_revision=1, call_id='follow')
        self.nav.start_follow(dict(target_description='人物'), handle)
        self.state['follow'] = dict(handle=handle, status='running')
        self.update([4.,4.,0.], 10.1)
        self.assertEqual(self.nav.tick()['pose'], self.feedback['pose'])
        self.nav.finish_follow(handle)
        self.state['follow'] = dict(handle=dict(handle, call_id='old'), status='stopped')
        self.assertFalse(self.nav.tick()['stop_observation'])
        self.state['follow'] = dict(handle=handle, status='stopped')
        self.update([4.,4.,0.], 10.2, velocity=(.2,0.))
        self.assertFalse(self.nav.tick()['stop_observation'])
        self.update([4.,4.,0.], 10.3)
        state = self.nav.tick()
        self.assertTrue(state['stop_observation'])
        self.assertEqual(state['stop_measurement_stamp_s'], 10.3)
        self.assertEqual([call.args[0] for call in self.client.exchange.call_args_list],
                         ['follow_start','follow_finish'])
        self.state['follow'] = dict(handle=handle, status='preempted')
        interrupted = self.nav.tick()
        self.assertEqual(interrupted['status'], 'preempted')
        self.assertFalse(interrupted['stop_observation'])

    def test_automatic_arrival_uses_fresh_stopped_localization_and_dwell(self):
        self.nav.automatic_arrival=True
        handle=dict(task_id='task',goal_revision=1,call_id='first')
        self.nav.start(dict(place_id='elevator',pose=[5.,4.,0.],requirement={}),handle)
        self.update([5.,4.,0.],10.1,velocity=(.2,0.));self.nav.tick()
        self.update([5.,4.,0.],10.2);self.nav.tick()
        self.update([5.,4.,0.],10.6);self.assertFalse(self.nav.tick()['manual_arrival_observation'])
        self.update([5.,4.,0.],10.8);state=self.nav.tick()
        self.assertTrue(state['manual_arrival_observation'])
        self.assertIsNone(state['manual_confirmation'])
        self.assertEqual(state['manual_arrival_evidence']['source'],'automatic_localization_and_stop_estimate')
        self.update([5.5,4.,0.],10.9);self.assertFalse(self.nav.tick()['manual_arrival_observation'])

    def test_arrival_advances_to_elevator_automatically(self):
        self.check_elevator_entry(wait_for_user=False)

    def test_arrival_waits_for_requested_signal_before_starting_elevator(self):
        self.check_elevator_entry(wait_for_user=True)

    def check_elevator_entry(self,*,wait_for_user):
        self.nav.automatic_arrival=True
        source=Catalog(dict(self.catalog.value,floor_id='floor2'))
        target=Catalog(dict(self.catalog.value,floor_id='floor1',localization_map_id='map-1'))
        pose=source.places['elevator']['pose']
        self.use_map()
        clause='等我通知再乘梯'
        instruction='到二楼电梯口，'+(clause if wait_for_user else '再乘梯')
        with session_store() as store:
            session=AgentSession(instruction,source,self.nav,store,floor_catalogs={'floor2':source,'floor1':target})
            session.elevator=MagicMock()
            session.elevator.start.return_value=dict(status='accepted')
            point=dict(goal_id='elevator',stage='point',floor_id='floor2',target=dict(id='elevator'),description='到电梯口')
            if wait_for_user:point['conditions']=dict(wait_after=clause)
            lift=dict(goal_id='lift',stage='elevator',description='乘梯',floor_id='floor2',to_floor='floor1')
            self.assertEqual(session.call('record_task',goals=[point,lift])['status'],'recorded')
            session.call('query_map')
            result=session.call('navigate',goal_id='elevator',view_id=session.spatial_view.record['view_id'],
                                pose=pose,orientation_source='autonomous')
            self.assertEqual(result['status'],'accepted')
            with patch.object(session,'prepare_reference'),patch.object(session,'prepare_current_images'):
                self.update(pose,10.1,velocity=(.2,0.));session.tick()
                self.assertTrue(session.prompt()['current_state']['completion_evidence']['missing'])
                self.assertEqual(session.call('complete_subtask',_context=session.context(),goal_id='elevator',
                                              evidence='刚到电梯口')['status'],'unproven')
                session.call('wait_for_event',event='navigation')
                self.update(pose,10.2);session.tick()
                self.assertEqual(session.state['status'],'waiting_navigation')
                for stamp in (10.5,10.8):
                    self.update(pose,stamp);session.tick()
                self.assertFalse(session.prompt()['current_state']['completion_evidence']['missing'])
                result=session.call('complete_subtask',_context=session.context(),goal_id='elevator',evidence='定位与停稳反馈有效')
            self.assertEqual(result['status'],'completed')
            if wait_for_user:
                self.assertEqual(session.state['status'],'waiting_user')
                session.event('pause');session.event('resume');session.tick()
                self.assertNotIn('entered',session.task_goals.goals[1])
                session.elevator.start.assert_not_called()
                session.event('continue')
            session.tick()
            session.elevator.start.assert_called_once_with(session,'lift')

    def test_manual_map_pose_never_falls_back_after_loss_or_identity_change(self):
        self.nav.automatic_arrival=True
        self.nav.start(dict(place_id='elevator',pose=[4.,4.,0.],requirement={}),
                       dict(task_id='task',goal_revision=1,call_id='first'))
        mapped=dict(pose=[4.,4.,0.],stamp_s=10.,clock_domain='runtime_live',
                    local_identity=['s',0,'odom'],map_binding=self.binding)
        self.control['agent_mapped_pose']=mapped
        self.assertIsNotNone(self.nav.tick()['origin_pose'])
        for change in (None,dict(mapped,local_identity=['other',0,'odom']),
                       dict(mapped,map_binding=dict(self.binding,map_id='wrong')),
                       dict(mapped,stamp_s=9.0),dict(mapped,clock_domain='runtime_bag')):
            self.control['agent_mapped_pose']=change
            state=self.nav.tick()
            self.assertIsNone(state['origin_pose'])
            self.assertFalse(state['manual_arrival_observation'])

    def test_two_manual_goals_advance_without_operator_confirmation(self):
        self.nav.automatic_arrival=True
        self.use_map()
        with session_store() as store:
            session=AgentSession('依次到两个位置',self.catalog,self.nav,store)
            session.call('record_task',goals=[point_goal('elevator'),point_goal('lobby_entrance')])
            for index,target in enumerate(('elevator','lobby_entrance')):
                session.call('query_map')
                pose=self.catalog.places[target]['pose']
                result=session.call('navigate',goal_id=target,pose=pose,
                    view_id=session.spatial_view.record['view_id'],orientation_source='autonomous')
                self.assertEqual(result['status'],'accepted',result)
                for offset in (.2,.5,.8):
                    self.update(pose,10.+index+offset);session.tick()
                result=session.call('check_goal',goal_id=target)
                self.assertEqual(result['status'],'completed',result)
                self.assertEqual(result['evidence_kind'],'automatic_localization_and_stop_estimate')
            self.assertEqual(session.call('finish_task',status='succeeded',evidence='到达')['status'],'succeeded')

    def test_recovery_does_not_reuse_waypoint_evidence_with_changed_identity(self):
        self.nav.automatic_arrival=True
        handle=dict(task_id='task',goal_revision=1,call_id='route')
        place=dict(place_id='goal',pose=[6.,4.,0.],requirement={},
                   route=dict(waypoints=[[4.,4.],[5.,4.],[6.,4.]],final_yaw=None))
        self.nav.start_route(place,handle)
        for stamp,pose in [(10.2,[4.,4.,0.]),(10.4,[5.,4.,0.]),(10.6,[6.,4.,0.]),
                           (10.9,[6.,4.,0.]),(11.2,[6.,4.,0.])]:
            self.update(pose,stamp);self.nav.tick()
        self.update([6.,4.,0.],11.3,velocity=(.1,0.));self.nav.tick()
        self.nav.route_visits[1]['handle']=dict(handle,call_id='wrong')
        for stamp in (11.4,11.7,12.):self.update([6.,4.,0.],stamp);state=self.nav.tick()
        self.assertFalse(state['manual_arrival_observation'])
        self.assertEqual(len(self.nav.route_visits),3)
        with self.assertRaisesRegex(ValueError,'final waypoint'):self.nav.confirm_arrival()

    def test_manual_goal_heading_reaches_rviz_and_route_refresh_preserves_it(self):
        from decision.agent.workflows import manual_rviz
        single=[1.,2.,math.pi/2]
        route=dict(waypoints=[[1.,2.],[3.,4.]],final_yaw=-math.pi/2)
        self.assertEqual(display_final_yaw(single,None),math.pi/2)
        self.assertIsNone(display_final_yaw(single[:2],None))
        self.assertEqual(display_final_yaw(single,route),-math.pi/2)
        self.assertIsNone(display_final_yaw(single,dict(route,final_yaw=None)))
        display=RouteDisplay('map');display.process=MagicMock()
        display.send([[1.,2.,.3]],None,display_final_yaw(single,None))
        display.send([[1.,2.,.3],[3.,4.,.5]],1,display_final_yaw(single,route))
        display.send([[1.,2.,.3],[3.,4.,.5]],1,None)
        lines=''.join(call.args[0] for call in display.process.stdin.write.call_args_list)

        class Marker:
            ARROW=0;SPHERE=2;LINE_LIST=5;TEXT_VIEW_FACING=9;ADD=0;DELETEALL=3
            def __init__(self):
                self.header=SimpleNamespace(frame_id='')
                self.pose=SimpleNamespace(position=None,orientation=SimpleNamespace(x=0.,y=0.,z=0.,w=0.))
                self.scale=SimpleNamespace(x=0.,y=0.,z=0.)
                self.color=SimpleNamespace(r=0.,g=0.,b=0.,a=0.)
                self.points=[]
        published=[]
        publisher=SimpleNamespace(publish=published.append)
        rospy=SimpleNamespace(init_node=lambda *a,**k:None,Publisher=lambda *a,**k:publisher,
                              Timer=lambda *a,**k:SimpleNamespace(shutdown=lambda:None),Duration=lambda x:x)
        point=lambda x,y,z:SimpleNamespace(x=x,y=y,z=z)
        modules={'rospy':rospy,'geometry_msgs':SimpleNamespace(msg=SimpleNamespace(Point=point)),
                 'geometry_msgs.msg':SimpleNamespace(Point=point),
                 'visualization_msgs':SimpleNamespace(msg=SimpleNamespace(Marker=Marker,MarkerArray=None)),
                 'visualization_msgs.msg':SimpleNamespace(Marker=Marker,MarkerArray=lambda markers:SimpleNamespace(markers=markers))}
        with patch.dict('sys.modules',modules),patch('sys.stdin',io.StringIO(lines)):
            manual_rviz.main()
        arrows=[[m for m in msg.markers if getattr(m,'ns',None)=='manual_goal_heading'] for msg in published[:3]]
        self.assertEqual([len(items) for items in arrows],[1,1,0])
        self.assertAlmostEqual(arrows[0][0].pose.orientation.z,math.sin(math.pi/4))
        self.assertAlmostEqual(arrows[1][0].pose.orientation.z,math.sin(-math.pi/4))
        self.assertEqual((arrows[1][0].pose.position.x,arrows[1][0].pose.position.y),(3.,4.))
        self.assertAlmostEqual(arrows[1][0].pose.position.z,.62)
        self.assertIsNone(manual_rviz.heading_geometry([[1.,2.,None]],0.))

    def test_manual_client_refuses_runtime_with_hardware_output(self):
        client=ManualRuntimeClient('/unused')
        with patch('decision.agent.adapters.runtime.exchange_request') as exchange:
            for status in (dict(live=True,hardware_enabled=True),dict(live=False,hardware_enabled=False),{}):
                exchange.return_value=status
                with self.assertRaisesRegex(ValueError,'without chassis output'):
                    client.require_observation_only()
            exchange.return_value=dict(live=True,hardware_enabled=False)
            client.require_observation_only()
            exchange.assert_called_with(client.path,'session_status',{},timeout=.5)

    def test_confirmation_requires_current_position_heading_and_stopped_estimate(self):
        handle=dict(task_id='task',goal_revision=1,call_id='first')
        self.nav.start(dict(place_id='elevator',pose=[5.,4.,0.],requirement=dict(required_yaw=0.)),handle)
        with self.assertRaisesRegex(ValueError,'Outside target tolerance'):self.nav.confirm_arrival()
        self.update([5.,4.,0.],10.1,velocity=(.2,0.))
        with self.assertRaisesRegex(ValueError,'stopped estimate'):self.nav.confirm_arrival()
        self.update([5.,4.,.3],10.2)
        with self.assertRaisesRegex(ValueError,'Outside target tolerance'):self.nav.confirm_arrival()
        self.update([4.84,4.,0.],10.3)
        self.nav.confirm_arrival()
        self.assertTrue(self.nav.snapshot()['manual_arrival_observation'])
        self.update([5.5,4.,0.],11.)
        self.assertFalse(self.nav.snapshot()['manual_arrival_observation'])

    def prepared_arrival(self, store):
        self.use_map()
        session=AgentSession('到电梯',self.catalog,self.nav,store)
        session.call('record_task',goals=[point_goal('elevator')])
        session.call('query_map')
        pose=self.catalog.places['elevator']['pose']
        result=session.call('navigate',goal_id='elevator',pose=pose,
            view_id=session.spatial_view.record['view_id'],orientation_source='autonomous')
        self.assertEqual(result['status'],'accepted',result)
        self.update(pose,10.2);session.tick();session.event('arrived')
        self.update(pose,10.3);session.tick()
        return session,pose

    def test_goal_check_never_reuses_confirmation_after_movement(self):
        with session_store() as store:
            session,pose=self.prepared_arrival(store)
            self.obs['stamp_s']=9.
            original_tick=self.nav.tick
            def moved():
                self.update(pose,10.4,velocity=(.2,0.))
                return original_tick()
            with patch.object(self.nav,'tick',side_effect=moved) as tick:
                result=session.call('check_goal',goal_id='elevator')
            self.assertEqual(result['status'],'unproven',result)
            self.assertIn('manual_arrival_evidence_missing_or_mismatched',result['details'])
            self.assertIn('stopped_estimate_unavailable',result['details'])
            self.assertEqual(tick.call_count,1)
            self.assertNotEqual(session.task_goals.goals[0]['status'],'completed')

    def test_manual_circuit_requires_measured_route_and_operator_confirmation(self):
        with session_store() as store:
            session, points = self.submit_circuit(store)
            with self.assertRaisesRegex(ValueError,'intermediate waypoints'):session.event('arrived')
            for i,point in enumerate(points):
                self.update([*point,0.],10.2+i*.2)
                session.tick()
            self.assertEqual(self.nav.route_index,len(points)-1)
            self.assertEqual(session.skill.record['completed'],[])
            session.event('arrived')
            self.update([*points[-1],0.],12.1);session.tick()
            outcome=session.call('check_goal',goal_id='loop')
            self.assertEqual(outcome['status'],'completed',outcome)
            self.assertEqual(outcome['checks']['route_progress']['status'],'met')
            self.assertEqual(outcome['checks']['route_progress']['source'],'ordered_measured_waypoint_visits_not_semantic_completion')
            self.assertFalse(outcome['real_robot_success'])

    def test_manual_sequence_uses_measured_order(self):
        self.use_map()
        with session_store() as store:
            session=AgentSession('依次经过',self.catalog,self.nav,store)
            session.call('record_task',goals=[dict(goal_id='visit',kind='sequence',target_id='',
                checkpoints=['elevator','lobby_entrance'],description='依次经过')])
            session.call('query_map')
            result=session.call('navigate_route',goal_id='visit',view_id=session.spatial_view.record['view_id'],
                orientation_source='autonomous',waypoints=[[5.,4.],[6.,4.]],final_yaw=0.)
            self.assertEqual(result['status'],'accepted',result)
            for stamp,pose in [(10.2,[5.,4.,0.]),(10.4,[5.5,4.,0.]),(10.6,[6.,4.,0.])]:
                self.update(pose,stamp);session.tick()
            session.event('arrived')
            self.update([6.,4.,0.],10.8);session.tick()
            outcome=session.call('check_goal',goal_id='visit')
            self.assertEqual(outcome['status'],'completed',outcome)
            self.assertEqual(outcome['checks']['route_progress']['waypoint_count'],2)
