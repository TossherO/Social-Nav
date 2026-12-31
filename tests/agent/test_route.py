"""Agent-selected routes and ordered evidence, using synthetic feedback only."""

import copy
import math
import unittest
from unittest.mock import patch

import numpy as np

from decision.agent.core.loop import AgentLoop
from decision.agent.core.route import record_route_visit, validate_route_progress, waypoint_occupancy_diagnostics
from decision.agent.core.session import AgentSession

from tests.fixtures import POSE_SEARCH_LIBRARY
from tests.fixtures.agent import RouteFeedback, query_map, reply
from tests.fixtures.sessions import AgentCase


class RollingTerminalClearanceTests(unittest.TestCase):
    def test_large_static_map_checks_only_terminal_neighborhood(self):
        from navigation.planning.footprint import VehicleGeometry
        from navigation.planning.inputs import load_config
        from navigation.planning.reference import planning_config
        from perception.environment.layers import GridSnapshot

        planning = planning_config(load_config())
        geometry = VehicleGeometry([[-.28,-.33],[.82,-.33],[.82,.33],[-.28,.33]], np.eye(4), source='synthetic')
        cells = np.zeros((2379,2480), np.int8)
        self.assertGreater(cells.size, planning['max_cells'])
        grid = GridSnapshot(dict(frame_id='map', shape=list(cells.shape), resolution=.1,
                                 origin_xy=[-111.,-94.]), dict(occupancy=cells))
        cache = {}

        def terminal(goal):
            return waypoint_occupancy_diagnostics(
                dict(global_grid=grid, geometry=geometry), [[35.36,29.5],goal], planning['safety_margin_m'],
                rolling_config=planning, static_guide_cache=cache)['waypoints'][-1]

        self.assertTrue(terminal([8.4,49.2])['rolling_guide']['passable'])
        self.assertEqual(terminal([-110.95,49.2])['reason'], 'waypoint_outside_map')
        for value in (-1,100):
            cells[1436,1194] = value
            self.assertEqual(terminal([8.45,49.25])['reason'], 'route_terminal_insufficient_guide_clearance')

    def test_long_route_endpoint_requires_guide_clearance(self):
        from navigation.planning.footprint import VehicleGeometry
        from navigation.planning.inputs import load_config
        from navigation.planning.reference import planning_config
        from perception.environment.layers import GridSnapshot

        planning = planning_config(load_config())
        margin = planning['safety_margin_m']
        geometry = VehicleGeometry([[-.28, -.33], [.82, -.33], [.82, .33], [-.28, .33]],
                                   np.eye(4), source='synthetic')
        metadata = dict(frame_id='map', shape=[100, 140], resolution=.1, origin_xy=[0., 0.])
        occupancy = np.zeros(metadata['shape'], np.int8)
        occupancy[44, 100] = -1
        inputs = dict(global_grid=GridSnapshot(metadata, dict(occupancy=occupancy)), geometry=geometry)
        cache = {}

        def terminal(start, goal):
            return waypoint_occupancy_diagnostics(
                inputs, [start, goal], margin, rolling_config=planning, static_guide_cache=cache)['waypoints'][-1]

        blocked = terminal([4.05, 4.05], [10.05, 4.05])
        self.assertEqual(blocked['static_cell'], 'free')
        self.assertEqual(blocked['reason'], 'route_terminal_insufficient_guide_clearance')
        self.assertIsNone(terminal([4.05, 4.05], [9.85, 4.05])['reason'])
        short = terminal([8.05, 4.05], [10.05, 4.05])
        self.assertIsNone(short['reason'])
        self.assertNotIn('rolling_guide', short)

        inputs.update(local_grid=GridSnapshot(metadata, dict(occupancy=np.zeros_like(occupancy))),
                      local_grid_map_from_local=np.eye(4))
        observed = terminal([4.05, 4.05], [10.05, 4.05])
        self.assertIsNone(observed['reason'])
        self.assertTrue(observed['rolling_guide']['current_local']['passable'])
        from navigation.planning.costmap import build_costmap
        with patch('navigation.planning.costmap.build_costmap', wraps=build_costmap) as build:
            inputs['local_grid'].layers['occupancy'][44, 100] = -1
            self.assertEqual(terminal([4.05, 4.05], [10.05, 4.05])['reason'], blocked['reason'])
            self.assertEqual(build.call_count, 1)  # Current local grid only.
            occupancy[44, 100] = 0
            self.assertIsNone(terminal([4.05, 4.05], [10.05, 4.05])['reason'])
            self.assertEqual(build.call_count, 2)
            self.assertIsNone(terminal([4.05, 4.05], [10.05, 4.05])['reason'])
            self.assertEqual(build.call_count, 2)
            planning['safety_margin_m'] += .01
            terminal([4.05, 4.05], [10.05, 4.05])
            self.assertEqual(build.call_count, 3)
            self.assertEqual(len(cache), 1)


class AgentRouteTests(AgentCase):
    def setUp(self):
        super().setUp()
        self.nav=RouteFeedback()
        from perception.environment.layers import GridSnapshot
        grid=GridSnapshot(dict(frame_id='sim_odom',shape=[100,140],resolution=.1,origin_xy=[0.,0.],snapshot_id='unit-static'),
                          dict(occupancy=np.zeros((100,140),np.int8)))
        self.nav.spatial_inputs=lambda:dict(global_grid=grid,scene=None,pose=self.nav.state['pose'],
            stamp_s=self.nav.state['stamp_s'],clock_domain=self.nav.clock_domain)
        self.session=AgentSession('绕区域顺时针一圈',self.catalog,self.nav,self.store)

    def points(self):
        polygon=self.catalog.regions['lobby_area']['polygon'];center=np.mean(polygon,axis=0)
        radius=max(np.linalg.norm(np.asarray(v)-center) for v in polygon)+2
        return [[float(center[0]+radius*math.cos(-2*math.pi*i/8)),
                 float(center[1]+radius*math.sin(-2*math.pi*i/8))] for i in range(9)]

    def test_route_visits_require_order_freshness_and_matching_context(self):
        route=dict(waypoints=[[4.,4.],[5.,4.],[4.,4.]])
        handle=dict(call_id='test')
        visits=[]
        state=dict(origin_pose=[4.,4.,0.],origin_frame_id='sim_odom',stamp_s=10.,origin_stamp_s=10.,
                   clock_domain='simulation',session_id='unit',generation=0,frame_id='sim_odom',
                   source='synthetic_differential_drive_plant')
        self.assertFalse(record_route_visit(route,visits,handle,state,1))
        without_measurement_time = {key:value for key,value in state.items() if key != 'origin_stamp_s'}
        self.assertFalse(record_route_visit(route,visits,handle,without_measurement_time,0))
        state['origin_pose']=[4.,4.3,0.]
        self.assertTrue(record_route_visit(route,visits,handle,state,0))
        state.update(origin_pose=[5.,4.,0.],stamp_s=12.,origin_stamp_s=10.)
        self.assertFalse(record_route_visit(route,visits,handle,state,1))
        state['origin_stamp_s']=12.
        self.assertTrue(record_route_visit(route,visits,handle,state,1))
        state.update(origin_pose=[4.,4.,0.],stamp_s=13.,origin_stamp_s=13.)
        self.assertTrue(record_route_visit(route,visits,handle,state,2))
        proof=dict(route_visits=visits,handle=handle,frame_id='sim_odom',stamp_s=13.,source=state['source'],
                   context=dict(clock_domain='simulation',local_identity=['unit',0,'sim_odom'],map_binding=None))
        self.assertEqual(validate_route_progress(route,proof)['status'],'met')
        strict=dict(route,checkpoint_waypoint_indices=[0])
        self.assertEqual(validate_route_progress(strict,proof)['status'],'unproven')
        altered=copy.deepcopy(proof);altered['route_visits'][1]['local_identity'][1]=1
        self.assertEqual(validate_route_progress(route,altered)['status'],'unproven')
        altered=copy.deepcopy(proof);altered['route_visits'].pop(1)
        self.assertEqual(validate_route_progress(route,altered)['status'],'unproven')

    def pending_route(self):
        self.session.call('record_task', goals=[dict(goal_id='loop', kind='route', target_id='lobby_area',
                                                    description='绕一圈')])
        view = query_map(self.session)
        arguments = dict(goal_id='loop', view_id=view, orientation_source='autonomous',
                         waypoints=self.points(), final_yaw=0., waypoint_reason='合成测试需要逐段验证')
        return dict(tool='navigate_route', arguments=arguments), self.session.context()

    def test_delayed_route_rejects_position_change(self):
        call, context = self.pending_route()
        self.nav.state.update(stamp_s=14., pose=[5., 4., 0.])
        result = self.session.revalidate_route(call, context)
        self.assertEqual(result['reason'], 'robot_pose_changed_since_model_input')
        self.assertIsNone(self.session.skill.record['handle'])

    def test_repeated_failed_route_waits_for_user_instead_of_calling_model_32_times(self):
        self.session.call('record_task',goals=[dict(goal_id='loop',kind='route',target_id='lobby_area',
                                                     description='绕一圈')])
        self.nav.tick=lambda:self.nav.snapshot()
        points=self.points();bad=[points[0],[-1.,-1.],points[4]]
        def work(_payload,_observation,view):
            self.nav.state['stamp_s']+=4.
            return reply('navigate_route',goal_id='loop',view_id=view.record['view_id'],
                         orientation_source='autonomous',waypoints=bad,final_yaw=0.)
        actor=AgentLoop(self.session,work)
        try:
            for _ in range(6):
                actor.tick()
                if actor.model.thread is not None:actor.model.thread.join(2.)
                if self.session.state['status']=='needs_clarification':break
            self.assertEqual(actor.requests,3)
            self.assertEqual(self.session.state['reason'],'repeated_route_refusal')
            self.assertEqual(self.store.db.execute("select count(*) from events where kind='route_repeated_refusal'").fetchone()[0],1)
            self.assertIsNone(self.session.skill.record['handle'])
        finally:actor.close()

    def test_many_waypoints_request_review_but_allow_an_explained_route(self):
        self.session.call('record_task',goals=[dict(goal_id='route',kind='route',target_id='',description='经过多处')])
        view=query_map(self.session)
        points=[[4.,4.],[5.,4.],[6.,4.],[7.,4.],[8.,4.],[9.,4.]]
        args=dict(goal_id='route',view_id=view,orientation_source='autonomous',waypoints=points)
        result=self.session.call('navigate_route',**args)
        self.assertEqual(result['reason'],'route_waypoints_review_required')
        self.assertEqual(result['distinct_waypoints'],6)
        self.assertIsNone(self.session.skill.record['handle'])
        result=self.session.call('navigate_route',**args,waypoint_reason='用户指定依次经过这些地点')
        self.assertEqual(result['status'],'accepted',result)
        route=self.session.task_goals.current('route')['selected']['route']
        self.assertEqual(route['waypoints'],points)
        self.assertEqual(route['waypoint_reason'],'用户指定依次经过这些地点')

    def test_waypoint_reason_never_bypasses_occupied_check(self):
        from perception.environment.layers import GridSnapshot
        occupancy=np.zeros((100,140),np.int8);occupancy[40,90]=100
        grid=GridSnapshot(dict(frame_id='sim_odom',shape=[100,140],resolution=.1,origin_xy=[0.,0.],snapshot_id='occupied'),
                          dict(occupancy=occupancy))
        self.nav.spatial_inputs=lambda:dict(global_grid=grid,scene=None,pose=self.nav.state['pose'],
            stamp_s=self.nav.state['stamp_s'],clock_domain=self.nav.clock_domain)
        self.session.call('record_task',goals=[dict(goal_id='route',kind='route',target_id='',description='经过多处')])
        view=query_map(self.session);points=[[4.,4.],[5.,4.],[6.,4.],[7.,4.],[8.,4.],[9.05,4.05]]
        result=self.session.call('navigate_route',goal_id='route',view_id=view,orientation_source='autonomous',
                                 waypoints=points,waypoint_reason='需要这些位置')
        self.assertEqual(result['reason'],'waypoint_statically_occupied')
        self.assertEqual(result['distinct_waypoints'],6)
        self.assertTrue(result['guidance'].strip())
        self.assertIsNone(self.session.skill.record['handle'])

    def test_waypoint_checks_reject_occupied_and_unknown_without_current_evidence(self):
        from perception.environment.layers import GridSnapshot
        metadata=dict(frame_id='map',shape=[10,10],resolution=1.,origin_xy=[0.,0.],snapshot_id='test')
        cells=np.zeros((10,10),np.int8);cells[2,2]=100;cells[4,4]=-1
        grid=GridSnapshot(metadata,dict(occupancy=cells))
        result=waypoint_occupancy_diagnostics(dict(global_grid=grid),[[2.5,2.5],[4.5,4.5],[6.5,6.5]],0.)
        self.assertEqual([item['reason'] for item in result['waypoints']],
                         ['waypoint_statically_occupied','waypoint_unknown',None])
        self.assertFalse(result['full_footprint_checked'])

    def test_route_rejects_changed_source_instead_of_using_old_view(self):
        self.session.call('record_task',goals=[dict(goal_id='loop',kind='route',target_id='lobby_area',
                                                     description='绕一圈')])
        inputs=self.nav.spatial_inputs();self.nav.spatial_inputs=lambda:inputs
        view=query_map(self.session);inputs['stamp_s']+=.1
        result=self.session.call('navigate_route',goal_id='loop',view_id=view,orientation_source='autonomous',
                                 waypoints=self.points(),final_yaw=0.,waypoint_reason='合成测试需要逐段验证')
        self.assertEqual(result['reason'],'spatial_source_changed')
        self.assertIsNone(self.session.skill.record['handle'])

    def test_user_checkpoints_are_one_task_and_passed_in_order_without_model_calls(self):
        goal=dict(goal_id='visit',kind='sequence',target_id='',description='依次经过电梯口和走廊远端',
                  checkpoints=['elevator','lobby_entrance','corridor_wait'])
        self.assertEqual(self.session.call('record_task',goals=[goal])['status'],'recorded')
        view=query_map(self.session)
        points=[[5.,4.],[6.,4.],[8.,4.]]
        wrong=self.session.call('navigate_route',goal_id='visit',view_id=view,orientation_source='autonomous',
                                waypoints=[points[1],points[0],points[2]],final_yaw=0.)
        self.assertEqual(wrong['reason'],'route_does_not_include_ordered_user_checkpoints')
        extra=[points[0],[5.5,4.],points[1],[6.5,4.],[7.,4.],points[2]]
        review=self.session.call('navigate_route',goal_id='visit',view_id=view,orientation_source='autonomous',
                                 waypoints=extra,final_yaw=0.)
        self.assertEqual(review['reason'],'route_waypoints_review_required')
        self.assertTrue(review['explanation'].strip())
        ack=self.session.call('navigate_route',goal_id='visit',view_id=view,orientation_source='autonomous',
                              waypoints=points,final_yaw=0.)
        self.assertEqual(ack['status'],'accepted')
        for _ in range(4):self.session.tick()
        outcome=self.session.call('check_goal',goal_id='visit')
        self.assertEqual(outcome['status'],'completed')
        self.assertEqual(outcome['checks']['route_progress']['waypoint_count'],3)

    def test_held_route_can_continue_without_cancel(self):
        from decision.agent.tools.places import Catalog
        value=copy.deepcopy(self.catalog.value)
        value['scope']='development_prior'
        for place in value['places']:
            place['status']='manual_annotation'
        nav=self.nav
        nav.scope='live'
        nav.state.update(scope='live',origin_pose=[4.,4.,0.],origin_frame_id='sim_odom',origin_stamp_s=10.,
                         chassis_state='armed',chassis_status_fresh=True,stop_observation=False)
        tick=nav.tick
        def live_tick():
            feedback=tick()
            nav.state.update(origin_pose=feedback['pose'],origin_stamp_s=feedback['stamp_s'],
                             arrival_observation=feedback['status']=='arrived')
            return nav.snapshot()
        nav.tick=live_tick
        nav.hold=lambda handle:nav.state.update(status='stopped',stopped=True,stop_observation=True)
        s=AgentSession('绕一圈',Catalog(value),nav,self.store)
        s.call('record_task',goals=[dict(goal_id='loop',kind='route',target_id='lobby_area',description='绕一圈')])
        def submit(points):
            return s.call('navigate_route',goal_id='loop',view_id=query_map(s),
                          orientation_source='autonomous',waypoints=points)
        first=submit([[5.,4.],[6.,4.]])
        self.assertEqual(first['status'],'accepted',first)
        for _ in range(4):
            s.tick()
        self.assertEqual(s.skill.record['status'],'held')
        tail=[[6.,5.],[4.,4.]]
        nav.state['stop_observation']=False
        self.assertEqual(submit(tail)['status'],'refused')
        nav.state['stop_observation']=True
        self.assertEqual(s.call('cancel_navigation')['reason'],'already_stopped_submit_next_goal_directly')
        self.assertEqual(s.skill.record['status'],'held')
        second=submit(tail)
        self.assertEqual(second['status'],'accepted',second)
        self.assertNotEqual(first['handle'],second['handle'])
        self.assertEqual(nav.route['waypoints'],tail)
        self.assertEqual(s.skill.record['completed'][-1]['handle'],first['handle'])
        s.event('cancel')
        self.assertEqual(nav.state['status'],'stopping')

    def test_route_cancel_never_completes_requirement(self):
        goal=dict(goal_id='visit',kind='sequence',target_id='',description='经过电梯口和大厅门口',
                  checkpoints=['elevator','lobby_entrance'])
        self.session.call('record_task',goals=[goal]);view=query_map(self.session)
        self.session.call('navigate_route',goal_id='visit',view_id=view,orientation_source='autonomous',
                          waypoints=[[5.,4.],[6.,4.]],final_yaw=0.)
        self.session.tick()
        self.assertEqual(self.session.call('cancel_navigation')['status'],'stopping')
        self.nav.stopped();self.session.tick()
        self.assertIsNone(self.session.skill.record['handle'])
        self.assertFalse(self.session.task_goals.finished())
        self.assertEqual(self.session.call('check_goal',goal_id='visit')['status'],'unproven')

    def test_blocked_route_replacement_keeps_endpoint_and_uses_only_new_handle_for_route_progress(self):
        goal=dict(goal_id='visit',kind='sequence',target_id='',description='依次经过电梯口和大厅门口',
                  checkpoints=['elevator','lobby_entrance','corridor_wait'],required_yaw=.1)
        self.session.call('record_task',goals=[goal])
        args=dict(goal_id='visit',orientation_source='user',waypoints=[[5.,4.],[6.,4.],[8.,4.]])
        accepted=self.session.call('navigate_route',view_id=query_map(self.session),**args)
        old_handle=accepted['handle']
        self.session.tick()
        planning=dict(status='blocked',kind='route_blocked',reason='test_blocked_reference',source='reference',
                      goal_binding='unit-route-leg',source_stamp_s=self.nav.state['stamp_s'],
                      valid_until_s=self.nav.state['stamp_s']+5.,blocked_position=[5.5,4.])
        self.nav.state.update(planning_observation=planning,route_index=1)
        self.session.skill.record.update(status='blocked',blockage=dict(planning,handle=old_handle,route_index=1,current=True,
            first_source_stamp_s=planning['source_stamp_s']-3.,observation_count=2))
        self.assertEqual(self.session.call('cancel_navigation')['status'],'stopping')
        stage=self.session.task_goals.current('visit')
        self.assertEqual(self.session.navigation_replacement_gate(stage)['reason'],'awaiting_confirmed_stop_after_blockage')
        self.nav.stopped();self.session.tick()
        archived=stage['route_attempts'][0]
        self.assertEqual(archived['handle'],old_handle)
        self.assertEqual([visit['waypoint'] for visit in archived['visits']],[[5.,4.]])
        self.assertTrue(archived['measured_trajectory'])
        view=query_map(self.session)
        self.assertEqual(self.session.call('navigate_route',view_id=view,**args)['reason'],
                         'route_replacement_repeats_blocked_segment')
        self.assertEqual(self.session.call('navigate_route',view_id=view,**dict(args,waypoints=[[6.,4.],[8.,4.]]))['reason'],
                         'route_replacement_repeats_blocked_segment')
        alternative=[[5.5,5.],[6.,4.],[8.,4.]]
        self.assertEqual(self.session.call('navigate_route',view_id=view,**dict(args,waypoints=alternative,final_yaw=.2))['reason'],
                         'route_replacement_changed_required_final_yaw')
        self.assertEqual(self.session.call('navigate_route',view_id=view,**dict(args,waypoints=[[5.5,5.],[6.,4.],[8.,4.1]]))['reason'],
                         'route_replacement_changed_final_position')
        self.assertEqual(self.session.call('navigate_route',view_id=view,**dict(args,waypoints=[[5.5,4.],*alternative]))['reason'],
                         'route_replacement_uses_blocked_position')
        self.nav.check_route=lambda _:dict(reference_found=False,status='no_path',reason='candidate_preview_failed')
        refusal=self.session.call('navigate_route',view_id=view,**dict(args,waypoints=alternative))
        self.assertEqual(refusal['reason'],'candidate_preview_failed')
        self.assertEqual(stage['selected']['handle'],old_handle)
        self.nav.check_route=RouteFeedback.check_route.__get__(self.nav)
        accepted=self.session.call('navigate_route',view_id=view,**dict(args,waypoints=alternative))
        self.assertEqual(accepted['status'],'accepted',accepted)
        self.assertNotEqual(accepted['handle'],old_handle)
        self.assertEqual(stage['selected']['route']['final_yaw'],.1)
        self.assertEqual(self.nav.state['route_visits'],[])
        for _ in range(4):self.session.tick()
        result=self.session.call('check_goal',goal_id='visit')
        self.assertEqual(result['status'],'completed',result)
        self.assertEqual(result['checks']['sequence_checkpoint_progress'],dict(confirmed_count=3,required_count=3))
        visits=result['checks']['route_progress']['visits']
        self.assertEqual([visit['waypoint'] for visit in visits],alternative)
        self.assertTrue(all(visit['handle']==accepted['handle'] for visit in visits))
        self.assertEqual(len(stage['route_attempts']),1)

    @unittest.skipUnless(POSE_SEARCH_LIBRARY.is_file(),
                         'runtime CPU planner is not available')
    def test_real_simulation_passes_intermediate_point_then_stops_at_final(self):
        from decision.agent.adapters.simulation import SimulationNavigation
        nav=SimulationNavigation()
        place=dict(pose=[5.,4.,0.],route=dict(waypoints=[[4.5,4.],[5.,4.]],final_yaw=0.))
        self.assertTrue(nav.check_route(place)['reference_found'])
        nav.start_route(place,dict(task_id='t',call_id='c',goal_revision=1))
        transition=None
        for _ in range(180):
            state=nav.tick()
            if state['route_index']==1 and transition is None:transition=state
            if state['status'] in ('arrived','stopped','failed'):break
        self.assertIsNotNone(transition)
        self.assertFalse(transition['stopped'])
        self.assertEqual(state['status'],'arrived')
        self.assertTrue(state['stopped'])
