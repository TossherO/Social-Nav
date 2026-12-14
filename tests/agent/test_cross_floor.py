"""Floor changes and rebinding of maps and observations."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import numpy as np

from decision.agent import CONFIG_DIR
from decision.agent.core.completion import stage_evidence
from decision.agent.core.elevator_transition import ElevatorTransition
from decision.agent.core.loop import AgentLoop
from decision.agent.core.model import Model
from decision.agent.core.session import AgentSession
from decision.agent.core.store import Budget, Store
from decision.agent.core.tasks import TaskGoals
from decision.agent.tools.framework import Reply
from decision.agent.tools.places import Catalog

from tests.fixtures.agent import ScriptedFeedback, point_goal, reply, wire


class Navigation:
    scope='manual'
    ros_master_uri='http://sensor-host:11315'
    def __init__(self,catalog,map_id,session,stamp):
        self.catalog=catalog;self.handle=None;self.status='idle';self.route=None
        self.geometry=SimpleNamespace(base_from_lidar=np.eye(4))
        self.binding=dict(valid=True,map_id=map_id,map_frame='sim_odom',association_session='assoc-'+session,association_generation=0)
        self.state=dict(scope='manual',source='runtime_manual_observer',clock_domain='runtime_live',stamp_s=stamp,
            session_id=session,generation=0,frame_id='odom',localization_status='valid',input_stale=False,
            origin_pose=[4.,4.,0.],origin_stamp_s=stamp,origin_frame_id='sim_odom',map_binding=self.binding,stopped=True)
        self.value=dict(control=dict(agent_mapped_pose=dict(source='current_localization_and_scene_association',
            association_stamp_s=stamp,local_identity=[session,0,'odom'],map_binding=self.binding)))
    def tick(self):return copy.deepcopy(self.state)
    def snapshot(self):return self.tick()
    def reference_grid(self):return object()


class Camera:
    def __init__(self):self.sequence=-1
    def start(self,extrinsic,*,ros_master_uri):
        self.ros_master_uri=ros_master_uri
    def close(self):pass
    def snapshot(self):
        self.sequence+=1
        return dict(status='available',record=dict(source='ros_camera_independent_of_localization',clock_domain='ros_time',
            frame_id='camera',stamp_s=10.+self.sequence,sequence=self.sequence),image=b'\xff\xd8test\xff\xd9',
            scan_image=b'scan',base_xy_dm=[[10,20]],
            scan_record=dict(source='local_lidar_returns',frame_id='lidar',clock_domain='ros_time',stamp_s=10.+self.sequence))


class CrossFloorWorkflowTests(unittest.TestCase):
    def test_standard_ride_automatically_rebinds_after_real_association(self):
        self.run_standard_ride(manual_retry=False)

    def test_standard_timeout_and_manual_reselection_resume_only_after_fresh_association(self):
        self.run_standard_ride(manual_retry=True)

    def test_elevator_model_transport_failure_resumes_with_new_observation(self):
        self.run_standard_ride(manual_retry=False, network_failure=True)

    def run_standard_ride(self, *, manual_retry, network_failure=False):
        from decision.agent.core.model import ModelTemporarilyUnavailable
        from decision.agent.workflows.floor_handoff import ElevatorRide
        base=Catalog.load(CONFIG_DIR/'simulation.json');floors={}
        for floor in ('floor1','floor2'):
            value=copy.deepcopy(base.value);value.update(floor_id=floor,localization_map_id=floor+'-map')
            if floor=='floor1':
                value['regions'][0]['region_id']='floor1_arrival'
            for index in range(1,5):value['places'].append(dict(value['places'][0],place_id='p-01-'+str(index)))
            floors[floor]=Catalog(value)
        nav1=Navigation(floors['floor2'],'floor2-map','s1',10.)
        nav2=Navigation(floors['floor1'],'floor1-map','s2',100.)
        nav2.state['origin_pose']=[7.,4.,0.]
        standard=dict(map_id='floor1-map',frame_id='map',reference='rslidar',pose_rpy_xyz=[0.,0.,.3,1.,2.,-.14])
        meta=dict(rgb={},lidar={},lidar_in_map=[1.,2.,-.14,.3]);commands=[];requests=[]
        class StandardCamera(Camera):
            def snapshot(self):
                sample=super().snapshot();sample['scan_record']['frame_id']='rslidar';return sample
        def launch(command,**kwargs):
            commands.append(command)
            self.assertIn('ROS_MASTER_URI='+nav1.ros_master_uri,command)
            path=Path(command[command.index('--output')+1])
            (path/'run').mkdir(parents=True)
            if not manual_retry:(path/'run/commands.sock').touch()
            process=MagicMock();process.poll.return_value=None
            return process
        def work(payload,observation,spatial):
            state=payload['current_state'];requests.append(payload)
            if not state['requirements_registered']:
                return Reply.fixture(dict(tool='record_task',arguments=dict(goals=[dict(goal_id='lift',stage='elevator',
                    description='乘电梯到一楼指定区域',floor_id='floor2',to_floor='floor1',
                    conditions=dict(robot_inside_region_id='floor1_arrival'))])))
            if state.get('ride'):
                if network_failure and sum(bool(p['current_state'].get('ride')) for p in requests)==1:
                    raise ModelTemporarilyUnavailable('test connection timeout')
                if not manual_retry and 'decision_feedback' not in state:
                    return Reply.parse(dict(role='assistant',content='临时乘梯画面描述'))
                return Reply.fixture(dict(tool='record_elevator_observation',arguments=dict(
                    judgment='completed',evidence='已经到达标准点',retain_observation=False)))
            if manual_retry and 'decision_feedback' not in state:
                return Reply.parse(dict(role='assistant',content='已取得一楼定位。'))
            return Reply.fixture(dict(tool='complete_subtask',arguments=dict(goal_id='lift',evidence='目标地图关联成立且已停稳')))
        with tempfile.TemporaryDirectory() as root,patch('decision.agent.workflows.floor_handoff.os.kill'), \
             patch('decision.agent.workflows.floor_handoff.observation_owner',return_value=123), \
             patch('decision.agent.workflows.floor_handoff.load_standard_start',return_value=(standard,(meta,b'jpg',b'png'))), \
             patch('decision.agent.adapters.elevator_camera.ElevatorCamera',StandardCamera), \
             patch('decision.agent.adapters.shadow.load_catalog_map'),patch('decision.agent.tools.spatial.render',return_value=b'crop'), \
             patch('decision.agent.workflows.floor_handoff.FloorHandoff._source_stopped',return_value=True), \
             patch('decision.agent.workflows.floor_handoff.subprocess.Popen',side_effect=launch), \
             patch('decision.agent.workflows.floor_handoff.ManualNavigation',return_value=nav2), \
             patch('decision.agent.workflows.floor_handoff.time') as clock, \
             patch('decision.agent.core.loop.time') as model_clock, \
             patch('decision.agent.core.session.robot_context',return_value={}):
            clock.monotonic.return_value=100.
            model_clock.monotonic.return_value=100.
            store=Store(Path(root)/'session.sqlite');session=AgentSession('下楼',floors['floor2'],nav1,store,floor_catalogs=floors)
            session.elevator=ElevatorRide({'floor1':'unused'},'source',root);actor=AgentLoop(session,work)
            try:
                def until(condition):
                    for _ in range(35):
                        model_clock.monotonic.return_value+=1.
                        actor.tick()
                        if actor.model.thread:actor.model.thread.join(1)
                        if condition():return
                    self.fail('Expected cross-floor state was never reached')
                with patch.object(session,'prepare_reference'):
                    if network_failure:
                        until(lambda: session.state.get('reason')=='model_temporarily_unavailable')
                        self.assertEqual(session.state['status'],'waiting_monitor')
                        self.assertIsNone(session.elevator.frame)
                        self.assertFalse(commands)
                    if manual_retry:
                        ride=session.elevator
                        until(lambda: len(commands)==1)
                        model_calls=actor.requests
                        clock.monotonic.return_value=129.99
                        actor.tick()
                        self.assertEqual(len(commands),1)
                        clock.monotonic.return_value=130.
                        until(lambda: len(commands)==2)
                        self.assertEqual(ride.wait_reason,'destination_registration_timeout')
                        for attempt in (1,2):
                            picker=ride.handoff
                            self.assertEqual(picker.status,'waiting_manual_pose')
                            clock.monotonic.return_value+=120.
                            actor.tick()
                            self.assertIs(ride.handoff,picker)
                            self.assertEqual(picker.status,'waiting_manual_pose')
                            (picker.run_dir/'initial_pose.json').write_text(json.dumps(dict(
                                source='confirmed_rviz_initialpose',preview_scan_stamp_s=99.9,
                                confirmed_monotonic_s=clock.monotonic.return_value)))
                            (picker.run_dir/'run/commands.sock').touch()
                            nav2.value['control']['agent_mapped_pose']['association_stamp_s']=99.8
                            actor.tick()
                            self.assertEqual(picker.wait_reason,'destination_localization_not_ready')
                            self.assertEqual(session.state['status'],'waiting_monitor')
                            self.assertIs(session.navigation,nav1)
                            self.assertEqual(actor.requests,model_calls)
                            if attempt==1:
                                clock.monotonic.return_value+=30.
                                until(lambda: len(commands)==3)
                        nav2.value['control']['agent_mapped_pose']['association_stamp_s']=100.
                    until(lambda: session.task_goals.goals and session.task_goals.goals[0]['status']=='completed')
                self.assertEqual(len(commands),3 if manual_retry else 1)
                seed=json.loads(Path(commands[0][commands[0].index('--handoff-seed')+1]).read_text())
                self.assertEqual(seed['source'],'standard_destination_start')
                self.assertEqual(seed['lidar_pose_rpy_xyz'],standard['pose_rpy_xyz'])
                for command in commands[1:]:
                    self.assertNotIn('--handoff-seed',command)
                    self.assertNotIn('--execute',command)
                if manual_retry:
                    self.assertIn('decision_feedback',requests[-1]['current_state'])
                    evidence=requests[-1]['current_state']['completion_evidence']
                    self.assertEqual(evidence['destination_association']['initial_pose_source'],'operator_rviz')
                else:
                    ride_states=[p['current_state'] for p in requests if p['current_state'].get('ride')]
                    self.assertEqual(len(ride_states),3 if network_failure else 2)
                    self.assertIn('decision_feedback',ride_states[-1])
                    self.assertGreater(ride_states[-1]['navigation']['feedback']['stamp_s'],
                                       ride_states[0]['navigation']['feedback']['stamp_s'])
                    if network_failure:
                        self.assertGreaterEqual(ride_states[1]['navigation']['feedback']['stamp_s']-
                                                ride_states[0]['navigation']['feedback']['stamp_s'],5.)
                        self.assertEqual(store.db.execute("SELECT count(*) FROM events WHERE kind='model_retry_scheduled'").fetchone()[0],1)
                    self.assertNotIn('临时乘梯画面描述',str(store.db.execute('SELECT value FROM events').fetchall()))
                self.assertEqual(session.task_goals.goals[0]['status'],'completed')
                checks=session.task_goals.goals[0]['completion']['checks']
                self.assertEqual(checks['completion_region'],dict(floor_id='floor1',region_id='floor1_arrival',
                                                                  status='inside',stamp_s=100.))
                self.assertIs(session.navigation,nav2)
                self.assertTrue(any(p['current_state'].get('ride',{}).get('standard_start') for p in requests))
            finally:actor.model.close();session.elevator.close();store.close()

    def test_elevator_stage_starts_observation_before_context_loss_check(self):
        base=Catalog.load(CONFIG_DIR/'simulation.json')
        value=copy.deepcopy(base.value);value.update(floor_id='floor2',localization_map_id='floor2-map')
        catalog=Catalog(value);nav=Navigation(catalog,'floor2-map','s',10.)
        with tempfile.TemporaryDirectory() as root:
            store=Store(Path(root)/'session.sqlite')
            try:
                session=AgentSession('乘梯',catalog,nav,store)
                session.task_goals.goals=[dict(requirement=dict(goal_id='lobby',stage_type='navigation'),status='completed'),
                                          dict(requirement=dict(goal_id='lift',stage_type='elevator'),status='pending')]
                session.elevator=MagicMock()
                session.elevator.start.return_value=dict(status='accepted')
                nav.state.update(stopped=False,input_stale=True,localization_status='invalid',map_binding=None)
                session.tick()
                self.assertEqual(session.state['status'],'waiting_monitor')
                self.assertTrue(session.state['elevator_active'])
                session.elevator.start.assert_called_once_with(session,'lift')
            finally:store.close()

    def test_elevator_waits_for_both_active_task_and_recording(self):
        catalog = Catalog.load(CONFIG_DIR/'simulation.json')
        nav = Navigation(catalog, 'map', 's', 10.)
        store = Store(':memory:')
        self.addCleanup(store.close)
        session = AgentSession('乘梯', catalog, nav, store)
        session.task_goals.goals = [dict(requirement=dict(goal_id='lift', stage_type='elevator'), status='pending')]
        session.elevator = MagicMock()
        session.elevator.start.return_value = dict(status='accepted')
        active = session.state['status']
        session.state['status'] = 'paused'
        session.tick()
        session.elevator.start.assert_not_called()
        session.state['status'] = active
        session.elevator_start_ready = lambda: False
        session.tick()
        session.elevator.start.assert_not_called()
        session.elevator_start_ready = lambda: True
        session.tick()
        session.elevator.start.assert_called_once()

    def test_single_loop_reselects_after_failed_registration(self):
        from decision.agent.workflows.floor_handoff import ElevatorRide

        base=Catalog.load(CONFIG_DIR/'simulation.json')
        floors={}
        for floor in ('floor1','floor2'):
            value=copy.deepcopy(base.value)
            value.update(floor_id=floor,localization_map_id=floor+'-map')
            for idx in range(1,5):
                value['places'].append(dict(value['places'][0],place_id='p-01-'+str(idx)))
            floors[floor]=Catalog(value)
        nav1=Navigation(floors['floor2'],'floor2-map','s1',10.)
        nav2=Navigation(floors['floor1'],'floor1-map','s2',100.)
        nav1.state.update(status='idle')
        nav2.state.update(status='idle')
        requirements=[
            dict(goal_id='lift',kind='skill',stage_type='elevator',target_id='',description='乘电梯',
                 floor_id='floor2',to_floor='floor1'),
            dict(goal_id='next',kind='point',target_id='elevator',description='前往目标',floor_id='floor1')]
        seeds=[];requests=[];ride_reviews=[]
        class Handoff:
            def __init__(self,*,session,transition,target_catalog,seed,**kwargs):
                self.session,self.transition,self.target=session,transition,target_catalog
                self.run_dir=Path('/tmp/mock-observation')
                seeds.append(seed)
            def tick(self):
                if len(seeds)==1:return dict(status='failed',error='registration_failed')
                association=dict(nav2.binding,local_session_id='s2',local_generation=0,
                                 local_frame='odom',measurement_stamp_s=100.)
                self.transition.accept_localization(association=association,now_s=100.,max_age_s=1.,clock_domain='runtime_live')
                self.session.rebind_manual_floor(self.target,nav2,self.transition)
                return dict(status='complete')
            def close(self):pass

        def work(payload,observation,spatial):
            state=payload['current_state']
            requests.append(payload)
            if not state['requirements_registered']:
                return Reply.fixture(dict(tool='record_task',arguments=dict(goals=requirements)))
            if not state.get('ride'):
                if state['completion_evidence'].get('destination_association'):
                    return Reply.fixture(dict(tool='complete_subtask',arguments=dict(goal_id='lift',evidence='目标楼层关联成立，车辆已停稳。')))
                return Reply.fixture(dict(tool='pause_map_localization',arguments=dict(goal_id='lift')))
            phase=state['ride']['status']
            if phase=='awaiting_destination_localization':
                return Reply.fixture(dict(tool='restart_map_localization',arguments=dict(
                    pose=[4.+len(seeds),5.,1.],evidence='matched corner')))
            ride_reviews.append(phase)
            return Reply.fixture(dict(tool='record_elevator_observation',arguments=dict(
                judgment='not_completed' if len(ride_reviews)==1 else 'completed',evidence='ephemeral',retain_observation=True)))
        with tempfile.TemporaryDirectory() as root, patch('decision.agent.workflows.floor_handoff.os.kill'), \
             patch('decision.agent.workflows.floor_handoff.load_standard_start',return_value=(None,None)), \
             patch('decision.agent.workflows.floor_handoff.observation_owner',return_value=123), \
             patch('decision.agent.adapters.elevator_camera.ElevatorCamera',Camera), \
             patch('decision.agent.adapters.shadow.load_catalog_map'),patch('decision.agent.tools.spatial.render',return_value=b'crop'), \
             patch('decision.agent.workflows.floor_handoff.scan_alignment_preview',return_value=b'overlay'), \
             patch('decision.agent.core.session.robot_context',return_value={}):
            store=Store(Path(root)/'session.sqlite')
            session=AgentSession('下楼',floors['floor2'],nav1,store,floor_catalogs=floors)
            session.elevator=ElevatorRide({'floor1':'unused'},'source',root)
            actor=AgentLoop(session,work)
            try:
                with patch.object(session,'prepare_reference'),patch('decision.agent.workflows.floor_handoff.FloorHandoff',Handoff):
                    operator_reviewed=False
                    for _ in range(25):
                        if session.state.get('elevator_active') and not operator_reviewed:
                            actor.event('review')
                            self.assertEqual(session.state['status'],'waiting_monitor')
                            operator_reviewed=True
                        actor.tick()
                        if actor.model.thread:actor.model.thread.join(1)
                        if session.task_goals.goals and session.task_goals.goals[0]['status']=='completed':break
                self.assertEqual([s['base_pose'] for s in seeds],[[4.,5.,1.],[5.,5.,1.]])
                self.assertTrue(operator_reviewed)
                self.assertEqual(session.task_goals.goals[0]['status'],'completed')
                self.assertEqual(session.task_goals.goals[1]['status'],'pending')
                self.assertFalse(session.state['elevator_active'])
                self.assertIs(session.navigation,nav2)
                rides=[p for p in requests if p.get('ride_inputs')]
                self.assertTrue(all(p['reference_map'] is None for p in rides))
                roles=[[row[0] for row in p['ride_inputs']] for p in rides]
                self.assertIn('historical_elevator_rgb',roles[1])
                self.assertNotIn('destination_waiting_area',roles[0])
                self.assertEqual(roles[-1],['current_elevator_rgb','current_local_lidar','destination_waiting_area','failed_pose_scan_overlay'])
                self.assertEqual(rides[-1]['current_state']['ride']['last_attempt']['result'],'registration_failed')
                self.assertNotIn('ephemeral',str(store.db.execute('SELECT value FROM events').fetchall()))
            finally:
                actor.close();session.elevator.close();store.close()


class FloorRebindTests(unittest.TestCase):
    def test_registration_model_receives_both_floors_and_correct_mode(self):
        original=Catalog.load(CONFIG_DIR/'simulation.json')
        a=copy.deepcopy(original.value);a['floor_id']='floor2'
        b=copy.deepcopy(original.value);b['floor_id']='floor1'
        source,target=Catalog(a),Catalog(b)
        nav=ScriptedFeedback();nav.scope='manual'
        with tempfile.TemporaryDirectory() as root:
            root=Path(root);store=Store(root/'session.sqlite');budget=Budget(root/'budget.sqlite')
            private=root/'private.json';private.write_text(json.dumps(dict(base_url='https://unit.invalid/v1',api_key='fixture')))
            requests=[]
            def handle(request):
                requests.append(json.loads(request.content))
                return httpx.Response(200,text=wire(reply('lookup_places',name='',floor_id='floor1').message['tool_calls']))
            try:
                session=AgentSession('乘电梯到一楼',source,nav,store,floor_catalogs={'floor2':source,'floor1':target})
                result=Model(private,budget,store,transport=httpx.MockTransport(handle)).decide(session.prompt())
                self.assertEqual(result.action['arguments']['floor_id'],'floor1')
                context = json.dumps(requests[0]['messages'][1:], ensure_ascii=False)
                self.assertIn('floor1', context)
                self.assertIn('floor2', context)
            finally:budget.close();store.close()

    def test_ordered_requirements_are_validated_against_their_own_floor(self):
        original=Catalog.load(CONFIG_DIR/'simulation.json')
        a=copy.deepcopy(original.value);a['floor_id']='floor2'
        b=copy.deepcopy(original.value);b['floor_id']='floor1'
        b['regions'][0]['region_id']='floor1_wait'
        b['places'].append(dict(place_id='floor1_only',name='一楼地点',pose=[1.,1.,0.],reference='base_link',status='simulation'))
        source,target=Catalog(a),Catalog(b)
        goals=TaskGoals(source,floor_catalogs={'floor2':source,'floor1':target})
        items=[dict(point_goal('elevator'),floor_id='floor2'),
               dict(goal_id='lift',stage='elevator',description='乘电梯到一楼等候区',
                    floor_id='floor2',to_floor='floor1',conditions=dict(robot_inside_region_id='floor1_wait')),
               dict(goal_id='after',kind='point',target_id='floor1_only',description='到一楼地点',floor_id='floor1')]
        self.assertEqual(len(goals.record(items)),3)
        wrong=TaskGoals(source,floor_catalogs={'floor2':source,'floor1':target})
        with self.assertRaisesRegex(ValueError,"'lobby_area'.*'floor1'"):
            wrong.record([dict(items[1],conditions=dict(robot_inside_region_id='lobby_area'))])
        with self.assertRaisesRegex(ValueError,'current floor'):
            wrong.record([items[0],items[2]])
        single=TaskGoals(source)
        with self.assertRaisesRegex(ValueError,'destination floor'):
            single.record([items[1]])

    def test_task_and_requirements_survive_only_after_matching_destination_localization(self):
        original=Catalog.load(CONFIG_DIR/'simulation.json')
        source_value=copy.deepcopy(original.value);source_value.update(floor_id='floor2',localization_map_id='old-map')
        target_value=copy.deepcopy(original.value);target_value.update(floor_id='floor1',localization_map_id='new-map')
        target_value['regions'][0]['polygon']=[[0.,1.],[2.,1.],[2.,3.],[0.,3.]]
        source,target=Catalog(source_value),Catalog(target_value)
        nav=ScriptedFeedback();nav.scope='manual'
        nav.state.update(origin_pose=[7.,4.,0.],origin_stamp_s=10.,origin_frame_id='sim_odom',
                         map_binding=dict(valid=True,map_id='old-map',map_frame='sim_odom'))
        with tempfile.TemporaryDirectory() as root:
            store=Store(Path(root)/'session.sqlite')
            try:
                session=AgentSession('先乘电梯再到指定地点',source,nav,store,
                                     floor_catalogs={'floor2':source,'floor1':target})
                session.call('record_task',goals=[dict(goal_id='lift',kind='skill',target_id='',
                    description='乘电梯到一楼大厅停靠区',stage_type='elevator',floor_id='floor2',to_floor='floor1',
                    robot_inside_region_id='lobby_area'),
                    dict(point_goal('elevator'),floor_id='floor1')])
                lift=session.task_goals.current('lift')
                # Both floors use the same frame and region IDs. The source pose is inside only upstairs.
                facts,_=stage_evidence(session,lift)
                self.assertEqual(facts['completion_region'],dict(floor_id='floor1',region_id='lobby_area',
                                                                  status='unknown',stamp_s=None))
                transition=ElevatorTransition(task_id=session.state['task_id'],goal_id='lift',from_floor='floor2',
                                              to_floor='floor1',destination_map_id='new-map')
                for seq,judgment in enumerate(('not_completed','completed')):
                    transition.observe(camera_record=dict(source='ros_camera_independent_of_localization',
                        clock_domain='ros_time',frame_id='camera',stamp_s=10.+seq,sequence=seq),
                        image=b'\xff\xd8test\xff\xd9',judgment=judgment,evidence='可见场景')
                transition.clear_observations()
                association=dict(valid=True,map_id='new-map',map_frame='sim_odom',local_session_id='s2',
                                 local_generation=2,local_frame='odom',association_session='assoc',
                                 association_generation=3,measurement_stamp_s=12.)
                transition.accept_localization(association=association,now_s=12.,max_age_s=1.,clock_domain='ros_time')
                binding=dict(valid=True,map_id='new-map',map_frame='sim_odom',association_session='assoc',association_generation=3)
                state=dict(scope='manual',source='runtime_manual_observer',clock_domain='runtime_live',stamp_s=12.,
                    session_id='s2',generation=2,frame_id='odom',localization_status='valid',input_stale=False,
                    origin_pose=[1.,2.,0.],origin_stamp_s=12.,origin_frame_id='sim_odom',map_binding=binding,stopped=True)
                next_nav=MagicMock();next_nav.scope='manual';next_nav.handle=None
                next_nav.tick.return_value=next_nav.snapshot.return_value=state
                next_nav.value=dict(control=dict(agent_mapped_pose=dict(source='current_localization_and_scene_association',
                    association_stamp_s=12.,local_identity=['s2',2,'odom'],map_binding=binding)))
                bad=copy.deepcopy(transition);bad.association['map_id']='other'
                with self.assertRaises(ValueError):
                    session.rebind_manual_floor(target,next_nav,bad)
                task_id=session.state['task_id'];next_goal=copy.deepcopy(session.task_goals.goals[1]['requirement'])
                result=session.rebind_manual_floor(target,next_nav,transition)
                self.assertEqual(result['task_id'],task_id)
                self.assertEqual(session.task_goals.goals[0]['status'],'pending')
                self.assertEqual(session.task_goals.goals[0]['destination_localization']['association'],transition.association)
                self.assertEqual(session.task_goals.goals[1]['requirement'],next_goal)
                self.assertEqual(session.catalog.value['floor_id'],'floor1')
                self.assertIsNone(session.spatial_view)
                self.assertEqual(session.skill.context['local_identity'],['s2',2,'odom'])
                facts,_=stage_evidence(session,lift)
                self.assertEqual(facts['missing'],[])
                self.assertEqual(facts['completion_region'],dict(floor_id='floor1',region_id='lobby_area',
                                                                  status='inside',stamp_s=12.))
                state['origin_pose']=[7.,4.,0.]
                facts,_=stage_evidence(session,lift)
                self.assertIn('completion_region_outside',facts['missing'])
                binding['association_generation']+=1
                facts,_=stage_evidence(session,lift)
                self.assertIn('destination_map_association',facts['missing'])
                self.assertEqual(facts['completion_region']['status'],'unknown')
            finally:store.close()
