"""Grounded context, nonduplicated annotations and persistent task information."""

import copy
import json

import numpy as np

from decision.agent.core.loop import AgentLoop
from decision.agent.core.model_projection import ModelProjection
from decision.agent.core.session import AgentSession
from navigation.planning.footprint import VehicleGeometry

from tests.fixtures.agent import reply
from tests.fixtures.sessions import VisualContextCase


class AgentContextTests(VisualContextCase):
    def test_reference_cache_is_session_local_and_not_a_message_cache(self):
        from decision.agent.core.model import SessionTransport

        session = SessionTransport()
        self.addCleanup(session.close)
        original = self.request()['messages'][1]['content'][1]
        encoded = session.reference_url
        data = self.session.reference_map.image
        self.assertEqual(original['image_url']['url'], encoded(data, None, 'PNG'))
        self.assertEqual(encoded(data, None, 'PNG'), original['image_url']['url'])
        self.assertNotEqual(encoded(data, 768, 'JPEG'), original['image_url']['url'])
        self.assertEqual(encoded.cache_info().hits, 1)
        session.close()
        self.assertEqual(encoded.cache_info().currsize, 0)

    def test_fixed_directory_has_one_definition_and_raw_records_keep_original_bindings(self):
        self.session.prompt()
        response = reply('query_map')
        result = self.session.call('query_map')
        self.session.conversation.commit(response,result)
        original = copy.deepcopy(self.session.spatial_view.record)
        body = self.request()
        reference = json.loads(body['messages'][1]['content'][0]['text'])['reference']
        initial = next(json.loads(m['content']) for m in body['messages'] if isinstance(m.get('content'),str)
            and m['content'].startswith('{') and json.loads(m['content']).get('source')=='initial_map_catalog')['catalog']
        self.assertNotIn('annotations',initial)
        self.assertEqual(initial['access'],self.session.catalog.prompt()['access'])
        self.assertEqual(initial['annotation_reference']['reference_map_id'],reference['reference_map_id'])
        origin = initial['annotation_reference']['task_points'][0]
        self.assertEqual(origin['place_id'],'mission_start');self.assertEqual(origin['display_id'],'P5')
        historical = next(json.loads(m['content'])['view'] for m in body['messages'] if m['role']=='tool')
        self.assertNotIn('annotations',historical)
        self.assertEqual(historical['view_id'],ModelProjection(self.session.model_reference_names).reference('view',original['view_id']))
        self.assertEqual(historical['record_representation'],'projection_of_original_view_id')
        self.assertEqual(self.session.spatial_view.record,original)
        recorded = json.loads(self.store.db.execute("SELECT value FROM events WHERE kind='tool_result' ORDER BY seq DESC LIMIT 1").fetchone()[0])
        self.assertEqual(recorded['value']['view']['annotations'],original['annotations'])

    def test_delayed_point_goal_rechecks_new_view_without_changing_model_call(self):
        self.session.call('record_task',goals=[dict(goal_id='target',kind='point',target_id='elevator',description='到电梯')])
        self.session.prompt();context=self.session.context()
        old=self.session.spatial_view.record['view_id']
        call=dict(tool='navigate',arguments=dict(goal_id='target',pose=[5.,4.,0.],view_id=old,orientation_source='autonomous'))
        self.nav.state['stamp_s']=14.
        self.assertTrue(self.session.valid_context(context))
        result=self.session.revalidate_navigation(call,context)
        self.assertEqual(result['status'],'accepted')
        self.assertEqual(call['arguments']['view_id'],old)
        self.assertEqual(result['revalidation']['model_view_id'],old)
        self.assertNotEqual(result['revalidation']['checked_view_id'],old)
        self.assertEqual(result['revalidation']['model_source_stamp_s'],10.)
        self.assertEqual(result['revalidation']['checked_source_stamp_s'],14.)

    def test_delayed_target_refused_after_robot_moves(self):
        self.session.call('record_task',goals=[dict(goal_id='target',kind='point',target_id='elevator',description='到电梯')])
        self.session.prompt();context=self.session.context()
        old=self.session.spatial_view.record['view_id']
        self.nav.state.update(stamp_s=14.,pose=[5.,4.,0.])
        result=self.session.revalidate_navigation(dict(tool='navigate',arguments=dict(
            goal_id='target',pose=[5.,4.,0.],view_id=old,orientation_source='autonomous')),context)
        self.assertEqual(result['reason'],'robot_pose_changed_since_model_input')
        self.assertEqual(self.session.skill.record['attempts'],[])

    def test_model_response_after_long_wait_rechecks_current_target_and_preserves_times(self):
        self.session.call('record_task',goals=[dict(goal_id='near',kind='reference',target_id='front_window',
            description='到窗户附近',visual_preferences=['尽量看见窗户'])])
        self.nav.tick=lambda:self.nav.snapshot()
        def work(_payload,_observation,view):
            self.nav.state['stamp_s']+=90.
            return reply('navigate',goal_id='near',pose=[5.,4.,0.],view_id=view.record['view_id'],
                         orientation_source='autonomous')
        actor=AgentLoop(self.session,work)
        try:
            actor.tick();actor.model.thread.join(2.);actor.tick()
            self.assertEqual(self.session.state['status'],'waiting_navigation')
            event=json.loads(self.store.db.execute("SELECT value FROM events WHERE kind='model_action_applied' ORDER BY seq DESC LIMIT 1").fetchone()[0])
            result=event['result']
            self.assertEqual(result['status'],'accepted')
            self.assertEqual(result['revalidation']['model_source_stamp_s'],10.)
            self.assertEqual(result['revalidation']['checked_source_stamp_s'],100.)
            self.assertEqual(event['source_age_s'],90.)
        finally:actor.close()

    def test_long_model_response_can_use_post_arrival_rgb_without_refreshing_its_time(self):
        self.session.call('record_task',goals=[dict(goal_id='near',kind='reference',target_id='front_window',
            description='到窗户附近',visual_preferences=['尽量看到窗户'])])
        self.session.prompt();view=self.session.spatial_view.record['view_id']
        self.assertEqual(self.session.call('navigate',goal_id='near',pose=[5.,4.,0.],view_id=view,
            orientation_source='autonomous')['status'],'accepted')
        self.nav.arrive();self.session.tick()
        self.nav.state['stamp_s']+=.2
        self.nav.tick=lambda:self.nav.snapshot()
        def work(_payload,observation,_view):
            self.nav.state['stamp_s']+=90.
            return reply('check_goal',goal_id='near',observation_id=observation.record['observation_id'],
                preference_result='satisfied',preference_evidence='可见窗户',
                review_result='satisfied',review_evidence='已到达并观察')
        actor=AgentLoop(self.session,work)
        try:
            actor.tick();actor.model.thread.join(2.);actor.tick()
            self.assertEqual(self.session.task_goals.goals[0]['status'],'completed')
            visual=self.session.task_goals.goals[0]['completion']['semantic']['visual_preferences']
            self.assertGreater(visual['observation_age_s'],90.)
            self.assertFalse(visual['current_scene_verified'])
        finally:actor.close()

    def test_delayed_visual_target_rejects_changed_map_identity(self):
        self.session.call('record_task',goals=[dict(goal_id='near',kind='reference',target_id='front_window',
            description='到窗户附近',visual_preferences=['尽量看见窗户'])])
        self.session.prompt();context=self.session.context();old=self.session.spatial_view.record['view_id']
        self.nav.state.update(stamp_s=16.,map_binding=dict(valid=True,map_id='different'))
        result=self.session.revalidate_navigation(dict(tool='navigate',arguments=dict(goal_id='near',
            pose=[5.,4.,0.],view_id=old,orientation_source='autonomous')),context)
        self.assertEqual(result['status'],'refused')
        self.assertIsNone(self.session.skill.record['handle'])

    def test_observation_stage_refuses_navigation_with_specific_reason_even_if_delayed(self):
        self.session.call('record_task',goals=[dict(goal_id='observe',kind='skill',stage_type='observation',
            target_id='',description='停稳后观察')])
        self.session.prompt();context=self.session.context();old=self.session.spatial_view.record['view_id']
        call=dict(tool='navigate',arguments=dict(goal_id='observe',pose=[5.,4.,0.],view_id=old,orientation_source='autonomous'))
        self.nav.state['stamp_s']=16.
        result=self.session.revalidate_navigation(call,context)
        self.assertEqual(result['reason'],'current_stage_does_not_support_navigation')
        self.assertEqual(result['stage_type'],'observation')

    def test_accepted_clarifications_survive_history_trimming_and_overflow_is_explicit(self):
        self.session.conversation.max_exchanges=1
        for index in range(10):
            self.session.call('ask_user',question='入口条件'+str(index))
            self.session.event('answer','约束'+str(index))
        state=self.session.prompt()['current_state']
        self.assertEqual(len(state['clarifications']),10)
        self.assertEqual(state['clarifications'][0]['answer'],'约束0')
        self.assertFalse(state['requirements_registered'])
        self.session.call('ask_user',question='更多条件')
        with self.assertRaisesRegex(ValueError,'16384'):
            self.session.event('answer','超长'*9000)
        self.assertEqual(len(self.session.state['clarifications']),10)
        self.assertEqual(self.session.state['status'],'needs_clarification')

    def test_candidate_checks_static_footprint_and_candidate_camera_pose(self):
        geometry=VehicleGeometry([[-.2,-.3],[.8,-.3],[.8,.3],[-.2,.3]],np.eye(4),source='fixture',assumed=False)
        sensors=dict(status='configured',camera=dict(position_m=[.5,0.,0.],view=dict(
            status='approximate_pinhole',edge_yaw_rad=[.5,-.5])))
        inputs=dict(global_grid=self.grid,scene=None,pose=[4.,4.,0.],stamp_s=10.,
                    clock_domain=self.nav.clock_domain,geometry=geometry,sensors=sensors)
        self.nav.spatial_inputs=lambda:inputs
        self.session.prompt()
        view=self.session.spatial_view.record['view_id']
        point=self.session.catalog.places['elevator']['pose']
        yaw=float(np.arctan2(point[1]-4.,point[0]-4.))
        result=self.session.call('check_candidate',pose=[4.,4.,yaw],view_id=view,point_ids=['elevator'])
        self.assertEqual(result['static_footprint']['status'],'free')
        self.assertTrue(result['camera_view']['points'][0]['in_horizontal_fov'])
        self.assertFalse(result['camera_view']['actual_visibility_verified'])
        self.assertFalse(result['static_footprint']['route_checked'])
        result=self.session.call('check_candidate',pose=[4.,4.,yaw+np.pi],view_id=view,point_ids=['elevator'])
        self.assertFalse(result['camera_view']['points'][0]['in_horizontal_fov'])
        result=self.session.call('check_candidate',pose=[0.,0.,0.],view_id=view)
        self.assertEqual(result['static_footprint']['status'],'outside')
        inputs['stamp_s']=10.1
        self.assertEqual(self.session.call('check_candidate',pose=[4.,4.,0.],view_id=view)['reason'],'spatial_source_changed')

    def test_candidate_preserves_occupied_unknown_and_missing_camera(self):
        from perception.environment.layers import GridSnapshot
        geometry=VehicleGeometry([[-.2,-.2],[.2,-.2],[.2,.2],[-.2,.2]],np.eye(4),source='fixture')
        for cell,expected in ((100,'occupied'),(-1,'unknown')):
            cells=np.zeros((100,140),np.int8);cells[40,40]=cell
            grid=GridSnapshot(dict(self.grid.metadata),dict(occupancy=cells))
            self.nav.spatial_inputs=lambda:dict(global_grid=grid,scene=None,pose=[4.,4.,0.],stamp_s=10.,
                clock_domain=self.nav.clock_domain,geometry=geometry)
            self.session.prompt()
            result=self.session.call('check_candidate',pose=[4.,4.,0.],view_id=self.session.spatial_view.record['view_id'])
            self.assertEqual(result['static_footprint']['status'],expected)
            self.assertEqual(result['camera_view']['status'],'unavailable')

    def test_candidate_transforms_bound_local_grid_and_reports_coverage(self):
        from perception.environment.layers import GridSnapshot
        geometry=VehicleGeometry([[-.1,-.1],[.1,-.1],[.1,.1],[-.1,.1]],np.eye(4),source='fixture')
        cells=np.zeros((20,20),np.int8);cells[10,10]=100
        local=GridSnapshot(dict(frame_id='odom',shape=[20,20],resolution=.1,origin_xy=[0.,0.],snapshot_id='local'),
                           dict(occupancy=cells))
        transform=np.eye(4);transform[:2,3]=[3.,3.]
        inputs=dict(global_grid=self.grid,scene=None,local_grid=local,local_grid_observation_id='source',
                    local_grid_map_from_local=transform.tolist(),pose=[4.,4.,0.],stamp_s=10.,
                    clock_domain=self.nav.clock_domain,geometry=geometry)
        self.nav.spatial_inputs=lambda:inputs
        self.session.prompt();view=self.session.spatial_view.record['view_id']
        result=self.session.call('check_candidate',pose=[4.,4.,0.],view_id=view)
        self.assertEqual(result['static_footprint']['status'],'free')
        self.assertEqual(result['local_footprint']['status'],'occupied')
        result=self.session.call('check_candidate',pose=[8.,8.,0.],view_id=view)
        self.assertEqual(result['local_footprint']['status'],'not_covered')

    def test_navigation_checks_final_orientation_not_only_model_candidate(self):
        from perception.environment.layers import GridSnapshot
        geometry=VehicleGeometry([[-.2,-.3],[.8,-.3],[.8,.3],[-.2,.3]],np.eye(4),source='fixture')
        cells=np.zeros((100,140),np.int8);cells[40,46]=100
        grid=GridSnapshot(dict(self.grid.metadata),dict(occupancy=cells))
        self.nav.geometry=geometry
        self.nav.spatial_inputs=lambda:dict(global_grid=grid,scene=None,pose=[4.,4.,0.],stamp_s=10.,
            clock_domain=self.nav.clock_domain,geometry=geometry)
        self.session.call('record_task',goals=[dict(goal_id='target',kind='point',target_id='',
            position=[4.,4.],description='test')])
        self.session.prompt();view=self.session.spatial_view.record['view_id']
        prior=self.session.call('check_candidate',pose=[4.,4.,float(np.pi)],view_id=view)
        self.assertEqual(prior['static_footprint']['status'],'free')
        result=self.session.call('navigate',goal_id='target',pose=[4.,4.,0.],view_id=view,orientation_source='autonomous')
        self.assertEqual(result['reason'],'candidate_footprint_occupied')
        self.assertIsNone(self.session.skill.record['handle'])

    def test_navigation_respects_current_local_occupied_and_cleared_static(self):
        from perception.environment.layers import GridSnapshot
        geometry=VehicleGeometry([[-.2,-.3],[.8,-.3],[.8,.3],[-.2,.3]],np.eye(4),source='fixture')
        self.nav.geometry=geometry
        for static_cell,local_cell,expected in ((0,100,'refused'),(100,0,'accepted')):
            static=np.zeros((100,140),np.int8);static[40,46]=static_cell
            local=np.zeros((100,140),np.int8);local[40,46]=local_cell
            grid=GridSnapshot(dict(self.grid.metadata),dict(occupancy=static))
            local_grid=GridSnapshot(dict(self.grid.metadata,snapshot_id='local'),dict(occupancy=local))
            self.nav.spatial_inputs=lambda:dict(global_grid=grid,scene=None,local_grid=local_grid,
                local_grid_observation_id='obs',local_grid_map_from_local=np.eye(4).tolist(),pose=[4.,4.,0.],
                stamp_s=10.,clock_domain=self.nav.clock_domain,geometry=geometry)
            session=AgentSession('test',self.session.catalog,self.nav,self.store)
            session.call('record_task',goals=[dict(goal_id='target',kind='point',target_id='',position=[4.,4.],description='test')])
            session.prompt();view=session.spatial_view.record['view_id']
            result=session.call('navigate',goal_id='target',pose=[4.,4.,0.],view_id=view,orientation_source='autonomous')
            self.assertEqual(result['status'],expected)

    def test_current_rgb_metadata_and_missing_inputs_are_explicit(self):
        self.session.prompt()
        observation=self.session.observation
        rgb=observation.prompt()['rgb']
        self.assertEqual(rgb['stamp_s'],observation.record['rgb']['stamp_s'])
        self.assertEqual(rgb['shape'],observation.record['rgb']['shape'])
        self.assertNotIn('encoded_sha256',rgb)
        self.nav.observe=lambda:None
        self.nav.state['localization_status']='invalid'
        body=self.request()
        state=json.loads(body['messages'][-1]['content'][0]['text'])['state']
        self.assertFalse(state['visual_inputs']['rgb']['available'])
        self.assertEqual(state['visual_inputs']['rgb']['reason'],'no_current_rgb')
        self.assertFalse(state['visual_inputs']['maps']['available'])
